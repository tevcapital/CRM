import logging
import os
import sqlite3
from typing import Any

from ..settings import MEMORY_DB
from ..logging_utils import utc_now_iso


logger = logging.getLogger(__name__)
_MEMORY_DB_INITIALIZED = False
AnalysisDict = dict[str, Any]
MemoryRecord = dict[str, Any]


class MemoryStoreError(Exception):
    """Raised when a SQLite memory operation fails."""


def init_memory_db() -> None:
    """
    Create the customer memory database if it does not exist.

    Note: this SQLite file may contain customer metadata. Keep filesystem
    permissions restrictive so the DB is not group/world-readable.
    """
    global _MEMORY_DB_INITIALIZED
    if _MEMORY_DB_INITIALIZED:
        return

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
        if os.path.exists(MEMORY_DB):
            mode = os.stat(MEMORY_DB).st_mode & 0o777
            if mode & 0o077:
                logger.warning(
                    "SQLite memory DB %r is accessible by group/others (mode=%o); consider chmod 600",
                    MEMORY_DB,
                    mode,
                )
        _MEMORY_DB_INITIALIZED = True
    except sqlite3.Error as exc:
        logger.exception("Failed to initialize memory database %r: %s", MEMORY_DB, exc)
        raise MemoryStoreError(f"Failed to initialize memory database {MEMORY_DB}") from exc


def default_memory(email_address: str) -> MemoryRecord:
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


def load_customer_memory(email_address: str) -> MemoryRecord:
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
    except MemoryStoreError as exc:
        logger.warning(
            "Falling back to default memory for %s after init failure: %s",
            email_address,
            exc,
        )
        return default_memory(email_address)
    except sqlite3.Error as exc:
        logger.exception(
            "Failed to load customer memory for %s; using defaults: %s",
            email_address,
            exc,
        )
        return default_memory(email_address)


def update_customer_memory(
    email_address: str,
    analysis: AnalysisDict,
    memory: MemoryRecord,
) -> None:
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
    except (MemoryStoreError, sqlite3.Error) as exc:
        logger.exception(
            "Failed to update customer memory for %s: %s",
            email_address,
            exc,
        )
