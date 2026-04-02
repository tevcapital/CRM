from dataclasses import dataclass


@dataclass(frozen=True)
class DomainOption:
    canonical: str
    aliases: tuple[str, ...] = ()


def _build_domain(option_specs: tuple[DomainOption, ...]) -> tuple[set[str], dict[str, str]]:
    canonical_values: set[str] = set()
    alias_map: dict[str, str] = {}

    for option in option_specs:
        canonical_values.add(option.canonical)
        alias_map[option.canonical] = option.canonical
        for alias in option.aliases:
            alias_map[alias] = option.canonical

    return canonical_values, alias_map


CATEGORY_OPTIONS: tuple[DomainOption, ...] = (
    DomainOption("refund", ("refund request",)),
    DomainOption("billing", ("payment",)),
    DomainOption("technical_support", ("technical support", "technical issue", "bug", "error")),
    DomainOption("complaint", ("issue",)),
    DomainOption("inquiry", ("question",)),
    DomainOption("order_status", ("order status", "order tracking", "order inquiry", "tracking")),
    DomainOption("other"),
)
CANONICAL_CATEGORIES, CATEGORY_MAP = _build_domain(CATEGORY_OPTIONS)

SENTIMENT_OPTIONS: tuple[DomainOption, ...] = (
    DomainOption("positive"),
    DomainOption("neutral"),
    DomainOption("frustrated"),
    DomainOption("angry", ("negative",)),
    DomainOption("urgent"),
)
CANONICAL_SENTIMENTS, SENTIMENT_MAP = _build_domain(SENTIMENT_OPTIONS)

PRIORITY_OPTIONS: tuple[DomainOption, ...] = (
    DomainOption("low"),
    DomainOption("normal", ("medium",)),
    DomainOption("high", ("urgent",)),
    DomainOption("critical"),
)
CANONICAL_PRIORITIES, PRIORITY_MAP = _build_domain(PRIORITY_OPTIONS)

ACTION_OPTIONS: tuple[DomainOption, ...] = (
    DomainOption(
        "auto_reply",
        (
            "auto reply",
            "respond",
            "reply",
            "provide information",
            "provide tracking information",
        ),
    ),
    DomainOption("review", ("request additional details", "manual review")),
    DomainOption("escalate", ("escalate to human", "escalate and offer resolution")),
)
CANONICAL_ACTIONS, ACTION_MAP = _build_domain(ACTION_OPTIONS)

SYSTEM_SENDERS: list[str] = [
    "mailer-daemon",
    "postmaster",
    "noreply@zohoaccounts.com",
    "welcome@zoho.com",
    "notifications@link.com",
]

ALLOWED_AUTO_CATEGORIES: set[str] = {"inquiry", "order_status"}

BLOCKED_PHRASES: list[str] = [
    "refund approved",
    "we will refund",
    "guarantee",
    "legal action",
    "compensation",
    "we promise",
]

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
