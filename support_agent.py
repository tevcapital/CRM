import asyncio
import csv
import email
import imaplib
import json
import os
import re
import smtplib
import sqlite3
import sys
from abc import ABC, abstractmethod
from datetime import datetime, timedelta, timezone
from email.header import decode_header, make_header
from email.message import EmailMessage
from email.utils import parseaddr

import aiohttp
import requests


OLLAMA_URL = "http://localhost:11434/api/generate"
MODEL = "qwen3.5:4b"
LLM_BACKEND = os.environ.get("LLM_BACKEND", "ollama")
TEMPERATURE = 0.2
LOG_FILE = "support_logs.csv"
MEMORY_DB = "support_memory.db"
ALLOWED_AUTO_CATEGORIES = {"inquiry", "order_status"}
BLOCKED_PHRASES = [
    "refund approved",
    "we will refund",
    "guarantee",
    "legal action",
    "compensation",
    "we promise",
]
CANONICAL_CATEGORIES = {
    "refund",
    "billing",
    "technical_support",
    "complaint",
    "inquiry",
    "order_status",
    "other",
}
CANONICAL_SENTIMENTS = {
    "positive",
    "neutral",
    "frustrated",
    "angry",
    "urgent",
}
CANONICAL_PRIORITIES = {
    "low",
    "normal",
    "high",
    "critical",
}
CANONICAL_ACTIONS = {
    "auto_reply",
    "review",
    "escalate",
}

CATEGORY_MAP = {
    "refund": "refund",
    "refund request": "refund",
    "billing": "billing",
    "payment": "billing",
    "technical support": "technical_support",
    "technical issue": "technical_support",
    "bug": "technical_support",
    "error": "technical_support",
    "complaint": "complaint",
    "issue": "complaint",
    "inquiry": "inquiry",
    "question": "inquiry",
    "order status": "order_status",
    "order tracking": "order_status",
    "order inquiry": "order_status",
    "tracking": "order_status",
}

SENTIMENT_MAP = {
    "positive": "positive",
    "neutral": "neutral",
    "negative": "angry",
    "frustrated": "frustrated",
    "angry": "angry",
    "urgent": "urgent",
}

PRIORITY_MAP = {
    "low": "low",
    "medium": "normal",
    "normal": "normal",
    "high": "high",
    "urgent": "high",
    "critical": "critical",
}

ACTION_MAP = {
    "auto_reply": "auto_reply",
    "auto reply": "auto_reply",
    "respond": "auto_reply",
    "reply": "auto_reply",
    "provide information": "auto_reply",
    "provide tracking information": "auto_reply",
    "request additional details": "review",
    "review": "review",
    "manual review": "review",
    "escalate": "escalate",
    "escalate to human": "escalate",
    "escalate and offer resolution": "escalate",
}
SYSTEM_PROMPT = """You are an intelligent and professional AI customer support assistant.

Read the customer's message carefully and reason about it contextually. Infer the customer's likely intent, emotional tone, urgency, and the most appropriate support handling based on the full meaning of the message, not on rigid rules or keyword matching.

Return exactly one JSON object and nothing else. Do not include markdown, code fences, labels, commentary, or any text before or after the JSON.

Your output must exactly match this schema:
{
  "category": "",
  "sentiment": "",
  "priority": "",
  "confidence": 0,
  "action": "",
  "response": {
    "subject": "",
    "body": ""
  }
}

Requirements:
- Choose the most appropriate category for the request.
- Determine sentiment based on tone and context.
- Determine priority based on urgency, customer impact, and seriousness.
- Set confidence as an integer from 0 to 100 based on how certain the analysis is.
- Choose the most appropriate action.
- Write a professional email reply inside the "response" object.
- Do not invent facts, account details, order details, timelines, or personal information.
- If important information is missing, politely ask for clarification in "response.body".
- Ensure "response.subject" is concise and appropriate.
- Ensure "response.body" is clear, professional, and helpful.

The output must be valid parseable JSON only."""


def normalize_value(value: str, mapping: dict, allowed: set, default: str) -> str:
    """Normalize LLM output into canonical values."""
    if not value:
        return default

    cleaned = value.strip().lower()
    normalized = mapping.get(cleaned, cleaned)

    if normalized in allowed:
        return normalized

    return default


def normalize_confidence(value) -> int:
    """Ensure confidence is an integer between 0 and 100."""
    try:
        confidence = int(value)
    except (TypeError, ValueError):
        confidence = 0
    return max(0, min(100, confidence))


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO format."""
    return datetime.now(timezone.utc).isoformat()


def generate(prompt: str) -> str:
    """Backward-compatible wrapper for the single LLM call."""
    return call_llm(prompt)


def extract_model_text(payload: dict) -> str:
    """
    Extract usable text from various LLM response formats.
    Supports Ollama and future providers.
    """
    if isinstance(payload.get("response"), str) and payload["response"].strip():
        return payload["response"].strip()

    if isinstance(payload.get("thinking"), str) and payload["thinking"].strip():
        return payload["thinking"].strip()

    if isinstance(payload.get("message"), dict):
        content = payload["message"].get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()

    return ""


def call_llm(prompt: str) -> str:
    if LLM_BACKEND == "ollama":
        return call_ollama_backend(prompt)
    raise ValueError(f"Unsupported LLM backend: {LLM_BACKEND}")


async def call_llm_async(session, prompt: str) -> str:
    if LLM_BACKEND == "ollama":
        return await call_ollama_backend_async(session, prompt)
    raise ValueError(f"Unsupported LLM backend: {LLM_BACKEND}")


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
    except Exception:
        return ""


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
    except Exception:
        return ""


def build_analysis_prompt(email_text: str, memory: dict | None = None) -> str:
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
    return (
        f"{SYSTEM_PROMPT}\n\n"
        f"Customer memory:\n{memory_json}\n\n"
        f"Required JSON schema:\n{json.dumps(schema, indent=2)}\n\n"
        f"Customer message:\n\"\"\"{email_text}\"\"\""
    )


def extract_json(text: str) -> dict:
    """Parse a JSON object from model output."""
    text = text.strip()
    if not text:
        raise ValueError("Empty model output.")

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError("No JSON object found in model output.")

    return json.loads(match.group(0))


def fallback_output() -> dict:
    """Return a safe fallback analysis."""
    return {
        "category": "other",
        "sentiment": "neutral",
        "priority": "normal",
        "confidence": 0,
        "action": "review",
        "response": {
            "subject": "Re: Your Support Request",
            "body": (
                "Hello,\n\n"
                "Thank you for contacting support. We received your message and "
                "need a little more information before we can help further. "
                "Please reply with any relevant details, including your account, "
                "order, or issue details if available.\n\n"
                "Best regards,\nSupport Team"
            ),
        },
    }


def apply_action_rules(analysis: dict) -> dict:
    """Apply routing and confidence automation rules to the model output."""
    priority = analysis["priority"].lower()
    sentiment = analysis["sentiment"].lower()
    confidence = analysis["confidence"]

    if priority == "critical":
        analysis["action"] = "escalate"
    elif priority == "high" and sentiment in {"angry", "urgent"}:
        analysis["action"] = "review"
    elif priority == "low" and confidence >= 85:
        analysis["action"] = "auto_reply"

    if confidence < 60:
        analysis["action"] = "review"
    elif confidence >= 85 and priority in {"low", "normal"}:
        analysis["action"] = "auto_reply"

    if priority == "critical" or (sentiment == "angry" and confidence < 90):
        analysis["action"] = "escalate"

    return analysis


def normalize_analysis(data: dict) -> dict:
    """Normalize model output into the expected internal schema."""
    response = data.get("response") or {}

    category = normalize_value(
        data.get("category"),
        CATEGORY_MAP,
        CANONICAL_CATEGORIES,
        "other",
    )

    sentiment = normalize_value(
        data.get("sentiment"),
        SENTIMENT_MAP,
        CANONICAL_SENTIMENTS,
        "neutral",
    )

    priority = normalize_value(
        data.get("priority"),
        PRIORITY_MAP,
        CANONICAL_PRIORITIES,
        "normal",
    )

    action = normalize_value(
        data.get("action"),
        ACTION_MAP,
        CANONICAL_ACTIONS,
        "review",
    )

    confidence = normalize_confidence(data.get("confidence"))

    subject = str(response.get("subject") or "Re: Your Support Request").strip()
    body = str(response.get("body") or "").strip()
    if not body:
        raise ValueError("Missing response body.")

    analysis = {
        "category": category,
        "sentiment": sentiment,
        "priority": priority,
        "confidence": confidence,
        "action": action,
        "response": {
            "subject": subject,
            "body": body,
        },
    }
    return apply_action_rules(analysis)


def analyze_email(email_text: str, memory: dict | None = None) -> dict:
    """Synchronously analyze an email with retry and fallback handling."""
    prompt = build_analysis_prompt(email_text, memory)

    for _ in range(2):
        raw = call_llm(prompt)
        if not raw:
            continue

        try:
            parsed = extract_json(raw)
            return normalize_analysis(parsed)
        except Exception:
            continue

    return fallback_output()


async def analyze_email_async(
    email_text: str,
    memory: dict,
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
) -> dict:
    """Asynchronously analyze an email with retry and fallback handling."""
    prompt = build_analysis_prompt(email_text, memory)

    for _ in range(2):
        async with semaphore:
            raw = await call_llm_async(session, prompt)
        if not raw:
            continue

        try:
            parsed = extract_json(raw)
            return normalize_analysis(parsed)
        except Exception:
            continue

    return fallback_output()


def log_result(subject: str, analysis: dict) -> None:
    """Append a support analysis row to the CSV log file."""
    file_exists = os.path.exists(LOG_FILE)

    with open(LOG_FILE, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        if not file_exists:
            writer.writerow(
                [
                    "timestamp",
                    "subject",
                    "category",
                    "sentiment",
                    "priority",
                    "confidence",
                    "action",
                ]
            )

        writer.writerow(
            [
                utc_now_iso(),
                subject,
                analysis["category"],
                analysis["sentiment"],
                analysis["priority"],
                analysis["confidence"],
                analysis["action"],
            ]
        )


def decode_mime_header(value: str) -> str:
    """Decode a MIME-encoded header into plain text."""
    if not value:
        return ""
    try:
        return str(make_header(decode_header(value)))
    except Exception:
        return value


def extract_text_from_message(message: email.message.Message) -> str:
    """Extract the text/plain body from an email message."""
    if message.is_multipart():
        for part in message.walk():
            if part.get_content_maintype() == "multipart":
                continue
            if part.get_content_type() != "text/plain":
                continue
            if part.get("Content-Disposition", "").lower().startswith("attachment"):
                continue
            payload = part.get_payload(decode=True) or b""
            charset = part.get_content_charset() or "utf-8"
            try:
                return payload.decode(charset, errors="ignore").strip()
            except Exception:
                return payload.decode("utf-8", errors="ignore").strip()

    payload = message.get_payload(decode=True) or b""
    charset = message.get_content_charset() or "utf-8"
    try:
        return payload.decode(charset, errors="ignore").strip()
    except Exception:
        return payload.decode("utf-8", errors="ignore").strip()


def init_memory_db() -> None:
    """Create the customer memory database if it does not exist."""
    try:
        with sqlite3.connect(MEMORY_DB) as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS customers (
                    email TEXT PRIMARY KEY,
                    total_contacts INTEGER DEFAULT 0,
                    angry_count INTEGER DEFAULT 0,
                    escalation_count INTEGER DEFAULT 0,
                    last_sentiment TEXT,
                    last_priority TEXT,
                    last_contact_at TEXT
                )
                """
            )
            conn.commit()
    except Exception:
        pass


def default_memory(email_address: str) -> dict:
    """Return a default in-memory customer record."""
    return {
        "email": email_address,
        "total_contacts": 0,
        "angry_count": 0,
        "escalation_count": 0,
        "last_sentiment": None,
        "last_priority": None,
        "last_contact_at": None,
    }


def load_customer_memory(email_address: str) -> dict:
    """Load customer memory from SQLite, falling back safely on failure."""
    try:
        init_memory_db()
        with sqlite3.connect(MEMORY_DB) as conn:
            conn.row_factory = sqlite3.Row
            row = conn.execute(
                """
                SELECT email, total_contacts, angry_count, escalation_count,
                       last_sentiment, last_priority, last_contact_at
                FROM customers
                WHERE email = ?
                """,
                (email_address,),
            ).fetchone()
            if not row:
                return default_memory(email_address)
            return dict(row)
    except Exception:
        return default_memory(email_address)


def update_customer_memory(email_address: str, analysis: dict, memory: dict) -> None:
    """Update customer memory in SQLite after final action selection."""
    try:
        init_memory_db()
        total_contacts = int(memory.get("total_contacts", 0)) + 1
        angry_count = int(memory.get("angry_count", 0))
        escalation_count = int(memory.get("escalation_count", 0))

        if analysis["sentiment"].lower() == "angry":
            angry_count += 1

        if analysis["action"].lower() == "escalate":
            escalation_count += 1

        with sqlite3.connect(MEMORY_DB) as conn:
            conn.execute(
                """
                INSERT INTO customers (
                    email,
                    total_contacts,
                    angry_count,
                    escalation_count,
                    last_sentiment,
                    last_priority,
                    last_contact_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(email) DO UPDATE SET
                    total_contacts = excluded.total_contacts,
                    angry_count = excluded.angry_count,
                    escalation_count = excluded.escalation_count,
                    last_sentiment = excluded.last_sentiment,
                    last_priority = excluded.last_priority,
                    last_contact_at = excluded.last_contact_at
                """,
                (
                    email_address,
                    total_contacts,
                    angry_count,
                    escalation_count,
                    analysis["sentiment"],
                    analysis["priority"],
                    utc_now_iso(),
                ),
            )
            conn.commit()
    except Exception:
        pass


def apply_memory_rules(analysis: dict, memory: dict) -> dict:
    """Apply deterministic customer-memory routing overrides."""
    try:
        last_contact_at = memory.get("last_contact_at")
        recent_window = False
        if last_contact_at:
            last_dt = datetime.fromisoformat(last_contact_at)
            recent_window = datetime.now(timezone.utc) - last_dt <= timedelta(days=7)

        if recent_window and int(memory.get("angry_count", 0)) >= 2:
            analysis["action"] = "escalate"

        if int(memory.get("escalation_count", 0)) >= 2:
            analysis["action"] = "escalate"

        if recent_window and int(memory.get("total_contacts", 0)) >= 3:
            analysis["action"] = "escalate"
    except Exception:
        return analysis

    return analysis


def apply_policy_guardrails(analysis: dict, autonomous_mode: bool) -> dict:
    """Apply deterministic automation policy checks before execution."""
    if analysis["category"].lower() not in ALLOWED_AUTO_CATEGORIES:
        if analysis["action"] == "auto_reply":
            analysis["action"] = "review"

    if analysis["confidence"] < 85:
        analysis["action"] = "review"

    body = analysis["response"]["body"]
    lowered_body = body.lower()
    if any(phrase in lowered_body for phrase in BLOCKED_PHRASES):
        analysis["action"] = "review"

    if len(body) > 1200:
        analysis["action"] = "review"

    if not autonomous_mode and analysis["action"] == "auto_reply":
        analysis["action"] = "review"

    return analysis


class EmailProvider(ABC):
    @abstractmethod
    async def fetch_unread(self) -> list[dict]:
        pass

    @abstractmethod
    async def send_reply(self, email: dict, subject: str, body: str):
        pass

    @abstractmethod
    async def mark_processed(self, email: dict):
        pass


class IMAPSMTPProvider(EmailProvider):
    """Provider implementation using IMAP for reads and SMTP for sends."""

    def __init__(self):
        self.email_host = os.environ["EMAIL_HOST"]
        self.email_port = int(os.environ.get("EMAIL_PORT", "993"))
        self.email_username = os.environ["EMAIL_USERNAME"]
        self.email_password = os.environ["EMAIL_PASSWORD"]
        self.smtp_host = os.environ["SMTP_HOST"]
        self.smtp_port = int(os.environ.get("SMTP_PORT", "587"))

    def _imap_login(self):
        mail = imaplib.IMAP4_SSL(self.email_host, self.email_port)
        mail.login(self.email_username, self.email_password)
        mail.select("INBOX")
        return mail

    def _fetch_unread_sync(self) -> list[dict]:
        mail = self._imap_login()
        try:
            status, data = mail.uid("search", None, "UNSEEN")
            if status != "OK":
                return []

            emails = []
            for uid in data[0].split()[:10]:
                fetch_status, msg_data = mail.uid("fetch", uid, "(RFC822)")
                if fetch_status != "OK" or not msg_data:
                    continue

                raw_message = b""
                for part in msg_data:
                    if isinstance(part, tuple) and len(part) > 1:
                        raw_message = part[1]
                        break
                if not raw_message:
                    continue

                message = email.message_from_bytes(raw_message)
                sender = parseaddr(message.get("From", ""))[1]
                subject = decode_mime_header(message.get("Subject", ""))
                body = extract_text_from_message(message)
                thread_id = message.get("Message-ID")

                emails.append(
                    {
                        "id": uid.decode(),
                        "from": sender,
                        "subject": subject,
                        "body": body,
                        "thread_id": thread_id,
                    }
                )

            return emails
        finally:
            try:
                mail.close()
            except Exception:
                pass
            mail.logout()

    async def fetch_unread(self) -> list[dict]:
        return await asyncio.to_thread(self._fetch_unread_sync)

    def _send_reply_sync(self, email_data: dict, subject: str, body: str):
        recipient = email_data["from"]
        message = EmailMessage()
        message["From"] = self.email_username
        message["To"] = recipient
        message["Subject"] = subject if subject.lower().startswith("re:") else f"Re: {subject}"
        if email_data.get("thread_id"):
            message["In-Reply-To"] = email_data["thread_id"]
            message["References"] = email_data["thread_id"]
        message.set_content(body)

        with smtplib.SMTP(self.smtp_host, self.smtp_port) as smtp:
            smtp.starttls()
            smtp.login(self.email_username, self.email_password)
            smtp.send_message(message)

    async def send_reply(self, email: dict, subject: str, body: str):
        await asyncio.to_thread(self._send_reply_sync, email, subject, body)

    def _mark_processed_sync(self, email_data: dict):
        mail = self._imap_login()
        try:
            mail.uid("store", email_data["id"], "+FLAGS", "(\\Seen)")
        finally:
            try:
                mail.close()
            except Exception:
                pass
            mail.logout()

    async def mark_processed(self, email: dict):
        await asyncio.to_thread(self._mark_processed_sync, email)


async def process_single_email(
    email_data: dict, memory: dict, session: aiohttp.ClientSession, semaphore: asyncio.Semaphore
) -> dict:
    """Analyze one provider email asynchronously."""
    analysis = await analyze_email_async(email_data["body"], memory, session, semaphore)
    return {"email": email_data, "memory": memory, "analysis": analysis}


async def process_provider(provider: EmailProvider):
    """Fetch unread emails, analyze them concurrently, handle routing, and log."""
    init_memory_db()
    autonomous_mode = os.environ.get("AUTONOMOUS_MODE", "false").lower() == "true"
    simulation_mode = os.environ.get("SIMULATION_MODE", "false").lower() == "true"
    emails = await provider.fetch_unread()
    semaphore = asyncio.Semaphore(5)
    enriched_emails = []

    for email_data in emails:
        memory = load_customer_memory(email_data["from"])
        enriched_emails.append({"email": email_data, "memory": memory})

    async with aiohttp.ClientSession() as session:
        tasks = [
            process_single_email(item["email"], item["memory"], session, semaphore)
            for item in enriched_emails
        ]
        results = await asyncio.gather(*tasks)

    escalation_email = os.environ.get("ESCALATION_EMAIL", "").strip()

    for result in results:
        email_data = result["email"]
        memory = result["memory"]
        analysis = apply_memory_rules(result["analysis"], memory)

        if analysis["priority"].lower() == "critical":
            analysis["action"] = "escalate"
        if analysis["sentiment"].lower() == "angry" and analysis["confidence"] < 90:
            analysis["action"] = "escalate"
        analysis = apply_policy_guardrails(analysis, autonomous_mode)

        if simulation_mode:
            print(
                json.dumps(
                    {
                        "SIMULATION": True,
                        "from": email_data["from"],
                        "subject": email_data["subject"],
                        **analysis,
                    },
                    indent=2,
                )
            )
            log_result(email_data["subject"], analysis)
            continue

        if analysis["action"] == "auto_reply":
            await provider.send_reply(
                email_data,
                analysis["response"]["subject"],
                analysis["response"]["body"],
            )
        elif analysis["action"] == "escalate" and escalation_email:
            escalation_message = {
                "from": escalation_email,
                "subject": email_data["subject"],
                "body": email_data["body"],
            }
            await provider.send_reply(
                escalation_message,
                f"ESCALATION: {email_data['subject']}",
                (
                    "Escalated Support Case\n\n"
                    f"From: {email_data['from']}\n"
                    f"Subject: {email_data['subject']}\n\n"
                    f"AI Category: {analysis['category']}\n"
                    f"Priority: {analysis['priority']}\n"
                    f"Confidence: {analysis['confidence']}\n\n"
                    "Original Message:\n"
                    f"{email_data['body']}"
                ),
            )

        update_customer_memory(email_data["from"], analysis, memory)
        await provider.mark_processed(email_data)
        print(
            json.dumps(
                {
                    "from": email_data["from"],
                    "subject": email_data["subject"],
                    **analysis,
                },
                indent=2,
            )
        )
        log_result(email_data["subject"], analysis)


def process_direct_cli_input(email_text: str) -> None:
    """Synchronously analyze direct CLI input and print JSON output."""
    analysis = analyze_email(email_text)
    print(json.dumps(analysis, indent=2))


def main() -> None:
    """Entry point for CLI mode and provider-backed async processing."""
    if len(sys.argv) > 1:
        email_text = " ".join(sys.argv[1:]).strip()
        if not email_text:
            print(json.dumps({"error": "Empty email text."}))
            sys.exit(1)
        process_direct_cli_input(email_text)
        return

    try:
        provider = IMAPSMTPProvider()
        asyncio.run(process_provider(provider))
    except Exception as exc:
        print(json.dumps({"error": f"Provider processing failed: {exc}"}))
        sys.exit(1)


if __name__ == "__main__":
    main()
