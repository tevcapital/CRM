import logging
from datetime import datetime, timedelta, timezone
from typing import Any, cast

from ..constants import (
    ACTION_MAP,
    ALLOWED_AUTO_CATEGORIES,
    BLOCKED_PHRASES,
    CANONICAL_ACTIONS,
    CANONICAL_CATEGORIES,
    CANONICAL_PRIORITIES,
    CANONICAL_SENTIMENTS,
    CATEGORY_MAP,
    PRIORITY_MAP,
    SENTIMENT_MAP,
)


logger = logging.getLogger(__name__)
AnalysisDict = dict[str, Any]
MemoryRecord = dict[str, Any]


def deterministic_route(subject: str) -> AnalysisDict | None:
    if not subject:
        return None

    subject_lower = subject.lower()

    if "pricing" in subject_lower:
        return {
            "category": "inquiry",
            "sentiment": "neutral",
            "priority": "normal",
            "confidence": 100,
        }

    if "refund" in subject_lower:
        return {
            "category": "refund",
            "sentiment": "neutral",
            "priority": "high",
            "confidence": 100,
        }

    if "order" in subject_lower:
        return {
            "category": "order_status",
            "sentiment": "neutral",
            "priority": "normal",
            "confidence": 100,
        }

    if "legal" in subject_lower:
        return {
            "category": "escalation",
            "sentiment": "angry",
            "priority": "high",
            "confidence": 100,
        }

    return None


def handle_escalation(email_data: dict[str, Any]) -> None:
    logger.warning("ESCALATION TRIGGERED for subject=%r", email_data.get("subject"))
    # Placeholder for future Slack/email alert integration


def normalize_value(
    value: str | None,
    mapping: dict[str, str],
    allowed: set[str],
    default: str,
) -> str:
    """Normalize LLM output into canonical values."""
    if not value:
        return default

    cleaned = value.strip().lower()
    normalized = mapping.get(cleaned, cleaned)

    if normalized in allowed:
        return normalized

    return default


def normalize_confidence(value: object) -> int:
    """Ensure confidence is an integer between 0 and 100."""
    try:
        confidence_value = int(cast(Any, value))
    except (TypeError, ValueError):
        confidence_value = 0
    return int(max(0, min(100, confidence_value)))


def fallback_output() -> AnalysisDict:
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


def apply_action_rules(analysis: AnalysisDict) -> AnalysisDict:
    """Apply routing and confidence automation rules to the model output."""
    category = analysis["category"].lower()
    priority = analysis["priority"].lower()
    sentiment = analysis["sentiment"].lower()
    confidence = analysis["confidence"]

    if category == "escalation":
        analysis["action"] = "escalate"
        return analysis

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


def normalize_analysis(data: dict[str, Any]) -> AnalysisDict:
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

    return {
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


def apply_memory_rules(analysis: AnalysisDict, memory: MemoryRecord) -> AnalysisDict:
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
    except (TypeError, ValueError, KeyError) as exc:
        logger.warning("Failed to apply memory rules; leaving analysis unchanged: %s", exc)
        return analysis

    return analysis


def apply_policy_guardrails(analysis: AnalysisDict, autonomous_mode: bool) -> AnalysisDict:
    """Apply deterministic automation policy checks before execution."""
    if analysis["category"].lower() == "escalation" or analysis["action"] == "escalate":
        analysis["action"] = "escalate"
        return analysis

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


def resolve_final_action(
    analysis: AnalysisDict,
    memory: MemoryRecord,
    autonomous_mode: bool,
    confidence_threshold: int,
) -> AnalysisDict:
    """
    Resolve the final action for an analyzed email using the system's full precedence order.

    Precedence rules:
    1. `apply_action_rules()` establishes the base action from category, sentiment,
       priority, and confidence. This is where escalation is hard-pinned first.
    2. `apply_memory_rules()` may escalate based on recent customer history and
       repeated high-friction interactions.
    3. `apply_policy_guardrails()` applies operational policy. It may downgrade
       automation to review, but it must preserve escalation.
    4. The global confidence threshold is enforced last and may downgrade a
       non-escalation action to review.

    Escalation is mathematically irreversible throughout this resolver: once the
    category or action indicates escalation, later stages must not downgrade it.
    """
    analysis = apply_action_rules(analysis)
    analysis = apply_memory_rules(analysis, memory)
    analysis = apply_policy_guardrails(analysis, autonomous_mode)

    if (
        analysis["confidence"] < confidence_threshold
        and analysis["action"] != "escalate"
    ):
        logger.info(
            "Confidence below threshold (%s < %s); forcing review",
            analysis["confidence"],
            confidence_threshold,
        )
        analysis["action"] = "review"

    return analysis
