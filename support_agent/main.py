import asyncio
import json
import logging
import os
import sys
from dataclasses import dataclass
from typing import Any

import aiohttp

from .analysis import (
    deterministic_route,
    fallback_output,
    handle_escalation,
    resolve_final_action,
)
from .settings import CONFIDENCE_THRESHOLD, PROCESSED_FILE
from .email_provider import EmailProvider, IMAPSMTPProvider
from .llm import (
    analyze_email,
    analyze_email_async,
    generate_human_reply_async,
    validate_reply_async,
)
from .logging_utils import log_result, log_run_metrics, utc_now_iso
from .memory import init_memory_db, load_customer_memory, update_customer_memory


logger = logging.getLogger(__name__)
AnalysisDict = dict[str, Any]
EmailData = dict[str, Any]
MemoryRecord = dict[str, Any]


@dataclass
class RunMetrics:
    total_fetched: int
    auto_reply: int = 0
    review: int = 0
    escalate: int = 0
    errors: int = 0

    def record_action(self, action: str) -> None:
        if action == "auto_reply":
            self.auto_reply += 1
        elif action == "review":
            self.review += 1
        elif action == "escalate":
            self.escalate += 1

    def record_error(self) -> None:
        self.errors += 1

    def to_summary(self, simulation_mode: bool, autonomous_mode: bool) -> dict[str, Any]:
        return {
            "run_completed_at": utc_now_iso(),
            "total_fetched": self.total_fetched,
            "auto_reply": self.auto_reply,
            "review": self.review,
            "escalate": self.escalate,
            "errors": self.errors,
            "simulation_mode": simulation_mode,
            "autonomous_mode": autonomous_mode,
        }


def build_deterministic_classification(route: AnalysisDict) -> AnalysisDict:
    """Build a schema-compatible classification from deterministic routing."""
    return {
        "category": route["category"],
        "sentiment": route["sentiment"],
        "priority": route["priority"],
        "confidence": route["confidence"],
        "action": "review",
        "response": fallback_output()["response"],
    }


def initialize_analysis_state(analysis: AnalysisDict) -> AnalysisDict:
    """Attach draft and validator bookkeeping fields to an analysis payload."""
    analysis["draft_generated"] = False
    analysis["validation_revised"] = False
    analysis["validator_approved"] = False
    return analysis


def load_processed_ids() -> set[str]:
    """Load processed message IDs from disk, falling back to an empty cache."""
    if not os.path.exists(PROCESSED_FILE):
        return set()

    try:
        with open(PROCESSED_FILE, "r", encoding="utf-8") as file_obj:
            return set(json.load(file_obj))
    except (OSError, json.JSONDecodeError) as exc:
        logger.warning(
            "Failed to load processed ID cache %r; starting with empty cache: %s",
            PROCESSED_FILE,
            exc,
        )
        return set()


def write_processed_ids(processed_ids: set[str]) -> None:
    """Persist processed message IDs to disk."""
    try:
        with open(PROCESSED_FILE, "w", encoding="utf-8") as file_obj:
            json.dump(list(processed_ids), file_obj)
        logger.info("Processed ID cache written successfully to %r", PROCESSED_FILE)
    except Exception as exc:
        logger.exception("Failed writing processed_ids file: %s", exc)


def format_result_output(
    email_data: EmailData,
    analysis: AnalysisDict,
    simulation_mode: bool = False,
) -> str:
    """Format a result payload for console output."""
    payload = {
        "from": email_data["from"],
        "subject": email_data["subject"],
        **analysis,
    }
    if simulation_mode:
        payload = {"SIMULATION": True, **payload}
    return json.dumps(payload, indent=2)


def log_final_decision(
    email_data: EmailData,
    analysis: AnalysisDict,
    simulation_mode: bool,
) -> None:
    """Emit classification and final action logs for one processed email."""
    logger.info(
        "Classification result from=%s subject=%r category=%s sentiment=%s priority=%s confidence=%s",
        email_data["from"],
        email_data["subject"],
        analysis["category"],
        analysis["sentiment"],
        analysis["priority"],
        analysis["confidence"],
    )
    logger.info(
        "Final action decision from=%s subject=%r action=%s simulation_mode=%s",
        email_data["from"],
        email_data["subject"],
        analysis["action"],
        simulation_mode,
    )


def apply_draft_failure_fallback(analysis: AnalysisDict, subject: str) -> AnalysisDict:
    """Apply the standard fallback path after draft generation fails."""
    logger.info(
        "Using fallback response and downgrading to review after draft failure for subject=%r",
        subject,
    )
    analysis["response"] = fallback_output()["response"]
    analysis["action"] = "review"
    return analysis


def apply_validator_failure_fallback(analysis: AnalysisDict, subject: str) -> AnalysisDict:
    """Apply the standard fallback path after validator execution fails."""
    logger.info(
        "Using fallback response and downgrading to review after validator failure for subject=%r",
        subject,
    )
    analysis["response"] = fallback_output()["response"]
    analysis["action"] = "review"
    logger.info("Validator forced review for subject=%r", subject)
    return analysis


def apply_validator_result(
    analysis: AnalysisDict,
    validation: AnalysisDict,
    draft_response: AnalysisDict,
    subject: str,
) -> AnalysisDict:
    """Merge validator output back into the current analysis payload."""
    revised_response = validation.get("revised_response", {})
    if validation["approved"]:
        analysis["response"] = revised_response or draft_response
        analysis["validator_approved"] = True
        logger.info("Validator approved for subject=%r", subject)
        return analysis

    if revised_response.get("subject") and revised_response.get("body"):
        analysis["response"] = revised_response
        analysis["validation_revised"] = True
        logger.info("Validator revised for subject=%r", subject)
        return analysis

    analysis["response"] = fallback_output()["response"]
    analysis["action"] = "review"
    logger.info(
        "Using fallback response after validator returned no usable revision for subject=%r",
        subject,
    )
    logger.info("Validator forced review for subject=%r", subject)
    return analysis


async def process_single_email(
    email_data: EmailData,
    memory: MemoryRecord,
    session: aiohttp.ClientSession,
    semaphore: asyncio.Semaphore,
    autonomous_mode: bool,
    confidence_threshold: int,
) -> dict[str, Any]:
    """Analyze one provider email asynchronously."""
    subject = email_data.get("subject", "")
    route = deterministic_route(subject)

    if route:
        logger.info("Deterministic routing applied for subject=%r", subject)
        classification = build_deterministic_classification(route)
    else:
        classification = await analyze_email_async(
            email_data["body"],
            memory,
            session,
            semaphore,
        )

    analysis = resolve_final_action(
        classification,
        memory,
        autonomous_mode,
        confidence_threshold,
    )
    analysis = initialize_analysis_state(analysis)

    if analysis["action"] == "escalate":
        logger.info(
            "Escalation suppressed outbound reply for subject=%r",
            email_data.get("subject", ""),
        )
        return {"email": email_data, "memory": memory, "analysis": analysis}

    if analysis["action"] not in {"auto_reply", "review"}:
        return {"email": email_data, "memory": memory, "analysis": analysis}

    logger.info("Draft generation started for subject=%r", subject)
    try:
        draft_response = await generate_human_reply_async(
            email_data,
            analysis,
            memory,
            session,
            semaphore,
        )
        analysis["draft_generated"] = True
        logger.info("Draft generation succeeded for subject=%r", subject)
    except Exception as exc:
        logger.exception("Draft generation failed for subject=%r: %s", subject, exc)
        analysis = apply_draft_failure_fallback(analysis, subject)
        return {"email": email_data, "memory": memory, "analysis": analysis}

    logger.info("Validator started for subject=%r", subject)
    try:
        validation = await validate_reply_async(
            email_data,
            analysis,
            draft_response,
            session,
            semaphore,
        )
    except Exception as exc:
        logger.exception("Validator failed for subject=%r: %s", subject, exc)
        analysis = apply_validator_failure_fallback(analysis, subject)
        return {"email": email_data, "memory": memory, "analysis": analysis}

    analysis = apply_validator_result(analysis, validation, draft_response, subject)

    return {"email": email_data, "memory": memory, "analysis": analysis}


async def process_provider(provider: EmailProvider) -> None:
    """Fetch unread emails, analyze them concurrently, handle routing, and log."""
    init_memory_db()
    autonomous_mode = os.environ.get("AUTONOMOUS_MODE", "false").lower() == "true"
    simulation_mode = os.environ.get("SIMULATION_MODE", "false").lower() == "true"
    reset_processed_on_start = (
        os.environ.get("RESET_PROCESSED_ON_START", "false").lower() == "true"
    )
    if reset_processed_on_start and os.path.exists(PROCESSED_FILE):
        os.remove(PROCESSED_FILE)
        logger.info("Processed ID cache cleared (RESET_PROCESSED_ON_START=true)")
    if not simulation_mode and autonomous_mode:
        print("\n⚠️ AUTONOMOUS MODE ACTIVE — REAL EMAILS WILL BE SENT\n")
    processed_ids = load_processed_ids()
    logger.info(
        "Starting provider run simulation_mode=%s autonomous_mode=%s",
        simulation_mode,
        autonomous_mode,
    )
    emails = await provider.fetch_unread()
    semaphore = asyncio.Semaphore(5)
    enriched_emails = []

    for email_data in emails:
        if email_data["id"] in processed_ids:
            logger.info(
                "Skipping already processed message uid=%s subject=%r",
                email_data["id"],
                email_data["subject"],
            )
            continue
        memory = load_customer_memory(email_data["from"])
        enriched_emails.append({"email": email_data, "memory": memory})

    async with aiohttp.ClientSession() as session:
        tasks = [
            process_single_email(
                item["email"],
                item["memory"],
                session,
                semaphore,
                autonomous_mode,
                CONFIDENCE_THRESHOLD,
            )
            for item in enriched_emails
        ]
        results = await asyncio.gather(*tasks)

    metrics = RunMetrics(total_fetched=len(results))

    for result in results:
        try:
            email_data = result["email"]
            memory = result["memory"]
            analysis = result["analysis"]

            metrics.record_action(analysis["action"])
            log_final_decision(email_data, analysis, simulation_mode)

            if simulation_mode:
                logger.info(
                    "Simulation mode enabled; not sending or marking processed for from=%s subject=%r",
                    email_data["from"],
                    email_data["subject"],
                )
                print(format_result_output(email_data, analysis, simulation_mode=True))
                log_result(email_data["subject"], analysis)
                processed_ids.add(email_data["id"])
                continue

            if analysis["action"] == "auto_reply":
                await provider.send_reply(
                    email_data,
                    analysis["response"]["subject"],
                    analysis["response"]["body"],
                )
            elif analysis["action"] == "escalate":
                handle_escalation(email_data)

            update_customer_memory(email_data["from"], analysis, memory)
            await provider.mark_processed(email_data)
            print(format_result_output(email_data, analysis))
            log_result(email_data["subject"], analysis)
            processed_ids.add(email_data["id"])
        except Exception as exc:
            metrics.record_error()
            logger.exception(
                "Failed processing message from=%s subject=%r: %s",
                result.get("email", {}).get("from", ""),
                result.get("email", {}).get("subject", ""),
                exc,
            )

    write_processed_ids(processed_ids)

    summary = metrics.to_summary(simulation_mode, autonomous_mode)
    logger.info("Run summary: %s", json.dumps(summary))
    try:
        log_run_metrics(summary)
    except Exception as exc:
        logger.exception("Failed writing run metrics file: %s", exc)
    print("\n=== RUN SUMMARY ===")
    print(json.dumps(summary, indent=2))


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
