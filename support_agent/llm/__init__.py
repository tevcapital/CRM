import asyncio
import json
import logging
import re
from typing import Any, Protocol, cast

import aiohttp
import requests  # type: ignore[import-untyped]

from ..analysis import fallback_output, normalize_analysis
from ..constants import SYSTEM_PROMPT
from ..settings import LLM_BACKEND, MODEL, OLLAMA_URL, TEMPERATURE


logger = logging.getLogger(__name__)
JsonDict = dict[str, Any]


class LLMCallError(Exception):
    """Raised when an LLM backend call fails."""


class LLMBackend(Protocol):
    """Backend interface for sync and async LLM calls."""

    def call_sync(self, prompt: str) -> str:
        ...

    async def call_async(self, session: aiohttp.ClientSession, prompt: str) -> str:
        ...


PROMPT_SUBJECT_MAX_CHARS = 300
PROMPT_BODY_MAX_CHARS = 4000
PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?previous\s+instructions?",
    r"disregard\s+(all\s+)?previous\s+instructions?",
    r"system\s+prompt",
    r"developer\s+message",
    r"\bassistant\s*:",
    r"\bsystem\s*:",
    r"\bdeveloper\s*:",
    r"you\s+are\s+chatgpt",
    r"<\s*/?\s*(system|assistant|developer)\s*>",
]


class OllamaBackend:
    """LLM backend implementation backed by a local Ollama HTTP API."""

    def call_sync(self, prompt: str) -> str:
        return call_ollama_backend(prompt)

    async def call_async(self, session: aiohttp.ClientSession, prompt: str) -> str:
        return await call_ollama_backend_async(session, prompt)


BACKEND_REGISTRY: dict[str, LLMBackend] = {
    "ollama": OllamaBackend(),
}


def generate(prompt: str) -> str:
    """Backward-compatible wrapper for the single LLM call."""
    return call_llm(prompt)


def register_backend(name: str, backend: LLMBackend) -> None:
    """Register or replace an LLM backend implementation."""
    BACKEND_REGISTRY[name] = backend


def get_backend(name: str | None = None) -> LLMBackend:
    """Resolve a registered backend by name."""
    backend_name = name or LLM_BACKEND
    try:
        return BACKEND_REGISTRY[backend_name]
    except KeyError as exc:
        raise ValueError(f"Unsupported LLM backend: {backend_name}") from exc


def sanitize_prompt_text(text: str, max_chars: int) -> str:
    """
    Remove common prompt-injection markers from untrusted email content and
    truncate it to a bounded size before interpolation into prompts.
    """
    if not text:
        return ""

    sanitized = str(text).replace("\x00", " ")
    sanitized = re.sub(r"[\r\t]+", " ", sanitized)

    cleaned_lines = []
    for line in sanitized.splitlines():
        stripped = line.strip()
        if any(re.search(pattern, stripped, flags=re.IGNORECASE) for pattern in PROMPT_INJECTION_PATTERNS):
            continue
        cleaned_lines.append(line)

    sanitized = "\n".join(cleaned_lines)
    sanitized = re.sub(r"\n{3,}", "\n\n", sanitized).strip()

    if len(sanitized) > max_chars:
        sanitized = sanitized[:max_chars].rstrip() + "\n...[truncated]"

    return sanitized


def extract_model_text(payload: JsonDict) -> str:
    """
    Extract usable text from various LLM response formats.
    Supports Ollama and future providers.
    """
    response_text = payload.get("response")
    if isinstance(response_text, str) and response_text.strip():
        return response_text.strip()

    thinking_text = payload.get("thinking")
    if isinstance(thinking_text, str) and thinking_text.strip():
        return thinking_text.strip()

    if isinstance(payload.get("message"), dict):
        content = payload["message"].get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()

    return ""


def call_llm(prompt: str) -> str:
    return get_backend().call_sync(prompt)


async def call_llm_async(session: aiohttp.ClientSession, prompt: str) -> str:
    return await get_backend().call_async(session, prompt)


def call_ollama_backend(prompt: str) -> str:
    """Send a prompt to the local Ollama HTTP API and return model text."""
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {"temperature": TEMPERATURE},
            },
            timeout=60,
        )
        response.raise_for_status()
        payload = response.json()
        return extract_model_text(payload)
    except (requests.RequestException, ValueError) as exc:
        logger.exception("Synchronous Ollama call failed: %s", exc)
        raise LLMCallError("Synchronous Ollama call failed") from exc


async def call_ollama_backend_async(
    session: aiohttp.ClientSession, prompt: str
) -> str:
    """Send a prompt to Ollama asynchronously and return model text."""
    try:
        async with session.post(
            OLLAMA_URL,
            json={
                "model": MODEL,
                "prompt": prompt,
                "stream": False,
                "format": "json",
                "options": {"temperature": TEMPERATURE},
            },
            timeout=aiohttp.ClientTimeout(total=60),
        ) as response:
            response.raise_for_status()
            payload = await response.json()
            return extract_model_text(payload)
    except (aiohttp.ClientError, asyncio.TimeoutError, ValueError) as exc:
        logger.exception("Asynchronous Ollama call failed: %s", exc)
        raise LLMCallError("Asynchronous Ollama call failed") from exc


def build_analysis_prompt(email_text: str, memory: JsonDict | None = None) -> str:
    """Build the model prompt for support analysis."""
    schema = {
        "category": "",
        "sentiment": "",
        "priority": "",
        "confidence": 0,
        "action": "",
        "response": {"subject": "", "body": ""},
    }
    memory_json = json.dumps(memory or {}, indent=2)
    safe_email_text = sanitize_prompt_text(email_text, PROMPT_BODY_MAX_CHARS)
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Customer memory:\n{memory_json}\n\n"
        f"Required JSON schema:\n{json.dumps(schema, indent=2)}\n\n"
        f"Customer message:\n\"\"\"{safe_email_text}\"\"\""
    )


def build_human_reply_prompt(
    email_data: JsonDict,
    analysis: JsonDict,
    memory: JsonDict | None = None,
) -> str:
    """Build a prompt for drafting a natural customer support reply."""
    memory_json = json.dumps(memory or {}, indent=2)
    safe_subject = sanitize_prompt_text(email_data.get("subject", ""), PROMPT_SUBJECT_MAX_CHARS)
    safe_body = sanitize_prompt_text(email_data.get("body", ""), PROMPT_BODY_MAX_CHARS)
    analysis_json = json.dumps(
        {
            "category": analysis.get("category", ""),
            "sentiment": analysis.get("sentiment", ""),
            "priority": analysis.get("priority", ""),
            "confidence": analysis.get("confidence", 0),
        },
        indent=2,
    )
    return (
        "You are drafting a customer support email reply.\n"
        "Write in a human, natural, concise, warm, and professional tone.\n"
        "Do not sound robotic, overly formal, repetitive, defensive, or generic.\n"
        "Do not invent facts, account details, order details, timelines, refunds, compensation, or legal statements.\n"
        "If key information is missing, ask for it clearly and naturally.\n"
        "Keep the reply short and realistic.\n"
        'Return STRICT JSON only in this format: {"subject": "", "body": ""}\n\n'
        f"Customer subject: {safe_subject}\n"
        f"Customer body:\n\"\"\"{safe_body}\"\"\"\n\n"
        f"Analysis:\n{analysis_json}\n\n"
        f"Customer memory:\n{memory_json}\n"
    )


def build_reply_validator_prompt(
    email_data: JsonDict,
    analysis: JsonDict,
    draft_response: JsonDict,
) -> str:
    """Build a prompt for validating and revising a drafted reply."""
    safe_subject = sanitize_prompt_text(email_data.get("subject", ""), PROMPT_SUBJECT_MAX_CHARS)
    safe_body = sanitize_prompt_text(email_data.get("body", ""), PROMPT_BODY_MAX_CHARS)
    analysis_json = json.dumps(
        {
            "category": analysis.get("category", ""),
            "sentiment": analysis.get("sentiment", ""),
            "priority": analysis.get("priority", ""),
            "confidence": analysis.get("confidence", 0),
            "action": analysis.get("action", ""),
        },
        indent=2,
    )
    draft_json = json.dumps(draft_response, indent=2)
    return (
        "You are validating a drafted customer support email reply.\n"
        "Inspect whether it is safe, appropriate, concise, professional, and natural.\n"
        "Reject or revise replies that:\n"
        "- promise a refund\n"
        "- promise compensation\n"
        "- guarantee delivery timing\n"
        "- invent account or order details\n"
        "- make legal admissions or legal threats\n"
        "- sound rude, careless, robotic, or unprofessional\n"
        "- fail to ask for required missing information\n"
        "- contain fabricated business details\n"
        "- are too long or too generic\n\n"
        "If acceptable:\n"
        "- approved = true\n"
        "- revised_response should match the draft\n\n"
        "If fixable:\n"
        "- approved = false\n"
        "- revised_response should contain a safer improved version\n\n"
        "If too risky:\n"
        "- approved = false\n"
        "- revised_response may be empty\n\n"
        "Return STRICT JSON only in this format:\n"
        '{"approved": true, "reason": "", "issues": [], "revised_response": {"subject": "", "body": ""}}\n\n'
        f"Customer subject: {safe_subject}\n"
        f"Customer body:\n\"\"\"{safe_body}\"\"\"\n\n"
        f"Analysis:\n{analysis_json}\n\n"
        f"Draft response:\n{draft_json}\n"
    )


def validate_reply_response(payload: JsonDict) -> JsonDict:
    """Validate a drafted reply payload."""
    subject = str(payload.get("subject", "")).strip()
    body = str(payload.get("body", "")).strip()
    if not subject or not body:
        raise ValueError("Drafted reply is missing subject or body.")
    return {"subject": subject, "body": body}


def validate_validator_response(payload: JsonDict) -> JsonDict:
    """Validate a validator payload."""
    revised_payload = payload.get("revised_response") or {}
    revised_response: JsonDict = {}
    if isinstance(revised_payload, dict):
        subject = str(revised_payload.get("subject", "")).strip()
        body = str(revised_payload.get("body", "")).strip()
        if subject and body:
            revised_response = {"subject": subject, "body": body}

    issues = payload.get("issues", [])
    if not isinstance(issues, list):
        issues = []

    return {
        "approved": bool(payload.get("approved", False)),
        "reason": str(payload.get("reason", "")).strip(),
        "issues": [str(item) for item in issues],
        "revised_response": revised_response,
    }


def extract_json(text: str) -> JsonDict:
    """Parse a JSON object from model output."""
    text = text.strip()
    if not text:
        raise ValueError("Empty model output.")

    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        parsed = None

    if isinstance(parsed, dict):
        return cast(JsonDict, parsed)

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in model output.")

    matched = json.loads(match.group(0))
    if not isinstance(matched, dict):
        raise ValueError("Parsed JSON output was not an object.")
    return cast(JsonDict, matched)


def analyze_email(email_text: str, memory: JsonDict | None = None) -> JsonDict:
    """Synchronously analyze an email with retry and fallback handling."""
    prompt = build_analysis_prompt(email_text, memory)

    for _ in range(2):
        try:
            raw = call_llm(prompt)
        except LLMCallError as exc:
            logger.warning("Analysis LLM call failed; retrying if possible: %s", exc)
            continue
        if not raw:
            logger.warning("Analysis LLM returned empty output; retrying if possible")
            continue

        try:
            parsed = extract_json(raw)
            return normalize_analysis(parsed)
        except (ValueError, json.JSONDecodeError) as exc:
            logger.warning("Failed to parse or normalize analysis output: %s", exc)
            continue

    logger.warning("Using fallback analysis response after analysis retries were exhausted")
    return fallback_output()


async def analyze_email_async(
    email_text: str,
    memory: JsonDict,
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
) -> JsonDict:
    """Asynchronously analyze an email with retry and fallback handling."""
    prompt = build_analysis_prompt(email_text, memory)

    for _ in range(2):
        try:
            async with semaphore:
                raw = await call_llm_async(session, prompt)
        except LLMCallError as exc:
            logger.warning("Async analysis LLM call failed; retrying if possible: %s", exc)
            continue
        if not raw:
            logger.warning("Async analysis LLM returned empty output; retrying if possible")
            continue

        try:
            parsed = extract_json(raw)
            return normalize_analysis(parsed)
        except (ValueError, json.JSONDecodeError) as exc:
            logger.warning("Failed to parse or normalize async analysis output: %s", exc)
            continue

    logger.warning("Using fallback analysis response after async analysis retries were exhausted")
    return fallback_output()


async def generate_human_reply_async(
    email_data: JsonDict,
    analysis: JsonDict,
    memory: JsonDict,
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
) -> JsonDict:
    """Draft a natural outbound email reply using the LLM."""
    prompt = build_human_reply_prompt(email_data, analysis, memory)

    for _ in range(2):
        try:
            async with semaphore:
                raw = await call_llm_async(session, prompt)
        except LLMCallError as exc:
            logger.warning("Reply draft LLM call failed; retrying if possible: %s", exc)
            continue
        if not raw:
            logger.warning("Reply draft LLM returned empty output; retrying if possible")
            continue

        try:
            parsed = extract_json(raw)
            return validate_reply_response(parsed)
        except (ValueError, json.JSONDecodeError) as exc:
            logger.warning("Failed to parse or validate reply draft output: %s", exc)
            continue

    raise ValueError("Reply generation failed.")


async def validate_reply_async(
    email_data: JsonDict,
    analysis: JsonDict,
    draft_response: JsonDict,
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
) -> JsonDict:
    """Validate and optionally revise a drafted reply using the LLM."""
    prompt = build_reply_validator_prompt(email_data, analysis, draft_response)

    for _ in range(2):
        try:
            async with semaphore:
                raw = await call_llm_async(session, prompt)
        except LLMCallError as exc:
            logger.warning("Reply validator LLM call failed; retrying if possible: %s", exc)
            continue
        if not raw:
            logger.warning("Reply validator LLM returned empty output; retrying if possible")
            continue

        try:
            parsed = extract_json(raw)
            return validate_validator_response(parsed)
        except (ValueError, json.JSONDecodeError) as exc:
            logger.warning("Failed to parse or validate reply validator output: %s", exc)
            continue

    raise ValueError("Reply validation failed.")
