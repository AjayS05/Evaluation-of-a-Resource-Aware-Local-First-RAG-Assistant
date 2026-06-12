from __future__ import annotations

import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIRECTORY = PROJECT_ROOT / "data" / "results"

LOCAL_LLM_LOG_PATH = (
    RESULTS_DIRECTORY / "local_llm_responses.jsonl"
)

SUMMARY_PATH = (
    RESULTS_DIRECTORY / "local_llm_metrics_summary.json"
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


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


def percentile(
    values: list[float],
    percentage: float,
) -> float | None:
    if not values:
        return None

    ordered = sorted(values)

    index = math.ceil(
        (percentage / 100) * len(ordered)
    ) - 1

    index = max(
        0,
        min(index, len(ordered) - 1),
    )

    return ordered[index]


def rounded(
    value: float | None,
) -> float | None:
    if value is None:
        return None

    return round(value, 3)


def main() -> None:
    RESULTS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    rows = load_jsonl(
        LOCAL_LLM_LOG_PATH
    )

    latencies = [
        float(
            row["local_generation_latency_ms"]
        )
        for row in rows
        if row.get(
            "local_generation_latency_ms"
        )
        is not None
    ]

    refusal_count = sum(
        1
        for row in rows
        if str(
            row.get("answer", "")
        ).strip().lower()
        == "insufficient local evidence."
    )

    summary = {
        "generated_at": utc_now(),
        "local_llm": "Qwen3-0.6B-Q8_0",
        "runtime": "llama.cpp loopback-only server",
        "evaluation_scope": (
            "Supporting local-generation latency "
            "measurement from interactive assistant tests"
        ),
        "local_llm_response_count": len(rows),
        "refusal_response_count": refusal_count,
        "mean_generation_latency_ms": rounded(
            statistics.mean(latencies)
            if latencies
            else None
        ),
        "median_generation_latency_ms": rounded(
            statistics.median(latencies)
            if latencies
            else None
        ),
        "p95_generation_latency_ms": rounded(
            percentile(latencies, 95)
        ),
        "minimum_generation_latency_ms": rounded(
            min(latencies)
            if latencies
            else None
        ),
        "maximum_generation_latency_ms": rounded(
            max(latencies)
            if latencies
            else None
        ),
        "notes": [
            (
                "Local generation latency is reported "
                "separately from retrieval latency."
            ),
            (
                "This is a supporting interactive "
                "measurement, not a benchmark of "
                "language-model answer quality."
            ),
            (
                "The local Qwen model is used for "
                "grounded answer generation from "
                "retrieved vehicle-manual passages."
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
