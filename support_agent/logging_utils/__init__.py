import csv
import os
from datetime import datetime, timezone
from typing import Any

from ..settings import LOG_FILE, RUN_METRICS_FILE


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO format."""
    return datetime.now(timezone.utc).isoformat()


def log_result(subject: str, analysis: dict[str, Any]) -> None:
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


def log_run_metrics(summary: dict[str, Any]) -> None:
    """Append one row of provider run metrics to the CSV log file."""
    file_exists = os.path.exists(RUN_METRICS_FILE)

    with open(RUN_METRICS_FILE, "a", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        if not file_exists:
            writer.writerow(
                [
                    "timestamp",
                    "total_fetched",
                    "auto_reply",
                    "review",
                    "escalate",
                    "errors",
                    "simulation_mode",
                    "autonomous_mode",
                ]
            )

        writer.writerow(
            [
                summary["run_completed_at"],
                summary["total_fetched"],
                summary["auto_reply"],
                summary["review"],
                summary["escalate"],
                summary["errors"],
                summary["simulation_mode"],
                summary["autonomous_mode"],
            ]
        )
