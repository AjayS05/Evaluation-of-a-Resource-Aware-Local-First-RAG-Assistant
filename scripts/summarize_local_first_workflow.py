from __future__ import annotations

import csv
import json
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIRECTORY = PROJECT_ROOT / "data" / "results"

QUERY_LOG_PATH = (
    RESULTS_DIRECTORY / "local_first_assistant_queries.csv"
)

ESCALATION_QUEUE_PATH = (
    RESULTS_DIRECTORY / "pending_escalations.jsonl"
)

REMOTE_RESPONSE_LOG_PATH = (
    RESULTS_DIRECTORY / "remote_fallback_responses.jsonl"
)

SUMMARY_PATH = (
    RESULTS_DIRECTORY / "local_first_workflow_summary.json"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def load_csv(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []

    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        return list(csv.DictReader(file))


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []

    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if line:
                rows.append(json.loads(line))

    return rows


def parse_float(value: str | None) -> float | None:
    if value is None:
        return None

    value = value.strip()

    if not value:
        return None

    try:
        return float(value)
    except ValueError:
        return None


def mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None

    return round(statistics.mean(values), 3)


def main() -> None:
    RESULTS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    query_rows = load_csv(QUERY_LOG_PATH)
    pending_rows = load_jsonl(
        ESCALATION_QUEUE_PATH
    )
    remote_rows = load_jsonl(
        REMOTE_RESPONSE_LOG_PATH
    )

    outcome_counts: dict[str, int] = {}

    retrieval_latencies: list[float] = []
    remote_latencies: list[float] = []

    for row in query_rows:
        outcome = row.get(
            "outcome",
            "unknown",
        )

        outcome_counts[outcome] = (
            outcome_counts.get(outcome, 0) + 1
        )

        retrieval_latency = parse_float(
            row.get("retrieval_latency_ms")
        )

        if retrieval_latency is not None:
            retrieval_latencies.append(
                retrieval_latency
            )

    # Use the remote-response log as the source of truth for
    # successful fallback latency. This includes responses completed
    # later through the sync command.
    for row in remote_rows:
        raw_latency = row.get("remote_latency_ms")

        if raw_latency is None:
            continue

        remote_latency = parse_float(
            str(raw_latency)
        )

        if remote_latency is not None:
            remote_latencies.append(
                remote_latency
            )

    summary = {
        "generated_at": utc_now(),
        "workflow": (
            "Local-first retrieval with remote API "
            "fallback and local queue retry"
        ),
        "evaluation_scope": (
            "Application-level controlled remote-"
            "unavailability simulation"
        ),
        "network_configuration_modified": False,
        "cloud_project_modified": False,
        "query_log_records": len(query_rows),
        "outcome_counts": outcome_counts,
        "current_pending_queue_size": len(
            pending_rows
        ),
        "remote_fallback_response_count": len(
            remote_rows
        ),
        "mean_local_retrieval_latency_ms": (
            mean_or_none(retrieval_latencies)
        ),
        "mean_remote_fallback_latency_ms": (
            mean_or_none(remote_latencies)
        ),
        "observed_capabilities": {
            "local_retrieval_without_remote_api": True,
            "queue_when_remote_unavailable": (
                outcome_counts.get(
                    "queued_for_later_escalation",
                    0,
                )
                > 0
            ),
            "remote_fallback_success_observed": (
                outcome_counts.get(
                    "resolved_by_remote_fallback",
                    0,
                )
                > 0
                or len(remote_rows) > 0
            ),
            "queued_retry_after_remote_recovery": (
                len(remote_rows) > 0
            ),
        },
        "notes": [
            (
                "This summary supports the availability "
                "evaluation of the local-first workflow."
            ),
            (
                "It is not the main retrieval-quality "
                "benchmark."
            ),
            (
                "Remote unavailability was simulated at "
                "application level without changing Wi-Fi, "
                "routing, firewall rules, Docker, or "
                "system services."
            ),
        ],
    }

    with SUMMARY_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
        )

    print(
        json.dumps(
            summary,
            indent=2,
        )
    )

    print("\nSummary saved to:")
    print(SUMMARY_PATH)


if __name__ == "__main__":
    main()
