AI TIER-0 SUPPORT AGENT

PROJECT OVERVIEW

AI Tier-0 Support Agent is a local, policy-controlled support automation engine written in Python. It ingests customer email content, analyzes intent and tone with an LLM, normalizes model output into a canonical schema, applies deterministic routing policies, and then decides whether to auto-reply, escalate, or hold for review.

The system supports direct CLI testing and asynchronous provider-driven email processing. It is designed to operate with explicit operational controls such as autonomous mode, simulation mode, blocked response phrases, customer-memory escalation rules, and provider abstraction.

This system does not replace human support operations for high-risk cases. It does not approve refunds, make account changes, execute business transactions, or infer facts not present in the customer message. It does not depend on a single email provider or a single model output style.

CORE FEATURES

- LLM-powered intent, sentiment, priority, confidence, and action analysis
- Canonical normalization layer for consistent structured outputs
- Deterministic routing engine layered on top of model output
- Guardrails for blocked phrases and response-size limits
- Customer memory stored locally in SQLite
- Autonomous mode toggle for controlled auto-reply behavior
- Simulation mode for no-side-effect dry runs
- Provider-agnostic email processing architecture
- CSV logging of final support decisions

ARCHITECTURE OVERVIEW

LLM BACKEND ABSTRACTION
The LLM layer is isolated behind a backend call interface. The current implementation targets Ollama, but the response parsing path is structured to support additional providers without changing business rules.

POLICY LAYER
Model output is not trusted directly. All analysis passes through deterministic normalization, routing logic, confidence gating, category policy, blocked phrase checks, and execution guardrails before any outbound reply is sent.

MEMORY LAYER
A lightweight SQLite database stores per-customer operational memory. The system tracks contact count, angry interactions, escalation history, and recent sentiment and priority signals. This memory is used only for routing and escalation decisions.

EMAIL PROVIDER INTERFACE
The execution layer depends on an abstract provider interface for fetching unread messages, sending replies, and marking messages processed. The current implementation uses IMAP for inbound email and SMTP for outbound replies.

EXECUTION FLOW
1. Fetch unread emails from the configured provider.
2. Load customer memory for each sender.
3. Analyze emails asynchronously through the LLM layer.
4. Normalize output into canonical schema values.
5. Apply memory rules and deterministic policy checks.
6. Auto-reply, escalate, or hold for review based on final action.
7. Update memory and write a CSV log entry unless running in simulation mode.

ENVIRONMENT VARIABLES

LLM_BACKEND
LLM backend selector. Default: ollama

AUTONOMOUS_MODE
Enables real auto-replies when set to true. Default: false

SIMULATION_MODE
Disables outbound side effects while preserving analysis and console output when set to true. Default: false

EMAIL_HOST
IMAP server hostname

EMAIL_PORT
IMAP server port. Typical default: 993

EMAIL_USERNAME
Mailbox username used for IMAP and SMTP authentication

EMAIL_PASSWORD
Mailbox password or application-specific password

SMTP_HOST
SMTP server hostname

SMTP_PORT
SMTP server port. Typical default: 587

ESCALATION_EMAIL
Email address that receives escalated cases

HOW TO RUN

CLI SINGLE-MESSAGE TEST
Run a direct one-message analysis without sending email:

python3.11 support_agent.py "Where is my order?"

PROVIDER MODE
Run the provider-backed async processing loop:

python3.11 support_agent.py

SIMULATION MODE
Run full provider processing with no replies sent, no messages marked processed, and no memory updates:

SIMULATION_MODE=true python3.11 support_agent.py

COMPILE CHECK
Verify syntax:

python3.11 -m py_compile support_agent.py

SAFETY MODEL

CONFIDENCE THRESHOLD
Low-confidence model outputs are downgraded to review. Confidence is normalized into a bounded integer range before routing decisions are applied.

CATEGORY RESTRICTIONS
Only explicitly allowed categories may auto-send. Higher-risk categories such as refund and complaint are prevented from auto-reply through deterministic policy checks.

MEMORY-BASED ESCALATION
Repeat contacts, repeated anger signals, and prior escalations can force escalation regardless of the current model suggestion.

GUARDRAILS BEFORE AUTO-SEND
Auto-send is blocked if the response body contains restricted phrases, exceeds the response length limit, fails confidence checks, violates category policy, or autonomous mode is disabled.

ROADMAP

- CRM integration
- Order system integration
- Multi-division template support
