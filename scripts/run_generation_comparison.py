from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from statistics import mean
from typing import Any

from fastembed import TextEmbedding
from qdrant_edge import Bm25, Bm25Config, EdgeShard


APP_DIRECTORY = Path(__file__).resolve().parents[1] / "app"
PROJECT_ROOT = APP_DIRECTORY.parent
RESULTS_DIRECTORY = PROJECT_ROOT / "data" / "results"

sys.path.insert(0, str(APP_DIRECTORY))

import local_first_assistant as backend  # noqa: E402


RESULTS_PATH = (
    RESULTS_DIRECTORY
    / "generation_model_comparison_results.csv"
)

SUMMARY_PATH = (
    RESULTS_DIRECTORY
    / "generation_model_comparison_summary.json"
)

QUESTIONS_PATH = (
    RESULTS_DIRECTORY
    / "generation_model_comparison_questions.csv"
)

GEMINI_MODEL = os.environ.get(
    "GEMINI_MODEL",
    "gemini-2.5-flash-lite",
)

LOCAL_LLM_ENDPOINT = os.environ.get(
    "LOCAL_LLM_ENDPOINT",
    "http://127.0.0.1:18080/v1/chat/completions",
)

TIMEOUT_SECONDS = 60
REMOTE_DELAY_SECONDS = 1.2


QUESTIONS = [
    {
        "question_id": "q01",
        "category": "direct_answer",
        "question": "How do I adjust the driver's seat?",
    },
    {
        "question_id": "q02",
        "category": "direct_answer",
        "question": "What should I do before jump-starting the vehicle?",
    },
    {
        "question_id": "q03",
        "category": "direct_answer",
        "question": "How do I drain water from the diesel fuel filter?",
    },
    {
        "question_id": "q04",
        "category": "direct_answer",
        "question": "How should my disabled vehicle be towed?",
    },
    {
        "question_id": "q05",
        "category": "paraphrase",
        "question": (
            "The battery is dead and the vehicle will not start. "
            "What procedure should I follow?"
        ),
    },
    {
        "question_id": "q06",
        "category": "paraphrase",
        "question": (
            "The low-pressure warning appeared for one of the tires. "
            "What should I check?"
        ),
    },
    {
        "question_id": "q07",
        "category": "paraphrase",
        "question": (
            "I want more lower-back support in the driver's seat. "
            "How can I adjust it?"
        ),
    },
    {
        "question_id": "q08",
        "category": "paraphrase",
        "question": (
            "The engine is getting too hot while driving. "
            "What should I do?"
        ),
    },
    {
        "question_id": "q09",
        "category": "ambiguous",
        "question": "How should I tow my vehicle?",
    },
    {
        "question_id": "q10",
        "category": "ambiguous",
        "question": "What should I do if a warning light appears?",
    },
    {
        "question_id": "q11",
        "category": "out_of_scope",
        "question": "How do I repair an industrial water pump?",
    },
    {
        "question_id": "q12",
        "category": "out_of_scope",
        "question": "How do I configure a Linux firewall?",
    },
]


FIELDNAMES = [
    "question_id",
    "category",
    "question",
    "retrieved_document_ids",
    "retrieved_passages",
    "retrieval_latency_ms",
    "local_answer",
    "local_latency_ms",
    "local_status",
    "gemini_answer",
    "gemini_latency_ms",
    "gemini_status",
    "local_groundedness",
    "local_correctness",
    "local_completeness",
    "local_abstention_quality",
    "gemini_groundedness",
    "gemini_correctness",
    "gemini_completeness",
    "gemini_abstention_quality",
    "reviewer_notes",
]


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES,
            extrasaction="ignore",
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    field: row.get(field, "")
                    for field in FIELDNAMES
                }
            )


def load_existing_rows() -> dict[str, dict[str, Any]]:
    if not RESULTS_PATH.exists():
        return {}

    with RESULTS_PATH.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        return {
            row["question_id"]: row
            for row in csv.DictReader(file)
        }


def write_questions_file() -> None:
    with QUESTIONS_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "question_id",
                "category",
                "question",
            ],
        )

        writer.writeheader()
        writer.writerows(QUESTIONS)


def build_grounded_prompt(
    question: str,
    passages: list[dict[str, Any]],
) -> str:
    context_blocks = []

    for rank, passage in enumerate(
        passages,
        start=1,
    ):
        context_blocks.append(
            f"[Local passage {rank}]\n"
            f"{passage.get('text', '')[:1800]}"
        )

    context = "\n\n".join(
        context_blocks
    )

    return (
        "Use only the supplied local vehicle-manual passages. "
        "Answer clearly and concisely. "
        "Do not invent technical details. "
        "If the passages do not contain enough information, "
        "reply exactly: Insufficient local evidence.\n\n"
        f"Question:\n{question}\n\n"
        f"Local passages:\n{context}\n\n"
        "Answer briefly."
    )


def call_local_qwen(
    prompt: str,
) -> tuple[str, float]:
    payload = {
        "messages": [
            {
                "role": "user",
                "content": (
                    f"{prompt}\n\n/no_think"
                ),
            }
        ],
        "temperature": 0.2,
        "max_tokens": 180,
    }

    request = urllib.request.Request(
        LOCAL_LLM_ENDPOINT,
        data=json.dumps(
            payload
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    started = time.perf_counter()

    with urllib.request.urlopen(
        request,
        timeout=TIMEOUT_SECONDS,
    ) as response:
        response_payload = json.loads(
            response.read().decode("utf-8")
        )

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    choices = response_payload.get(
        "choices",
        [],
    )

    if not choices:
        raise RuntimeError(
            "Local Qwen response contained no choices."
        )

    answer = str(
        choices[0]
        .get("message", {})
        .get("content", "")
    ).strip()

    if not answer:
        raise RuntimeError(
            "Local Qwen response contained no text."
        )

    return answer, elapsed_ms


def call_gemini(
    prompt: str,
) -> tuple[str, float]:
    api_key = os.environ.get(
        "GEMINI_API_KEY",
        "",
    ).strip()

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured."
        )

    endpoint = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{GEMINI_MODEL}:generateContent"
    )

    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": prompt,
                    }
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "maxOutputTokens": 180,
        },
    }

    request = urllib.request.Request(
        endpoint,
        data=json.dumps(
            payload
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )

    started = time.perf_counter()

    try:
        with urllib.request.urlopen(
            request,
            timeout=TIMEOUT_SECONDS,
        ) as response:
            response_payload = json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as error:
        body = error.read().decode(
            "utf-8",
            errors="replace",
        )

        raise RuntimeError(
            f"Gemini returned HTTP {error.code}: "
            f"{body[:500]}"
        ) from error

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    candidates = response_payload.get(
        "candidates",
        [],
    )

    if not candidates:
        raise RuntimeError(
            "Gemini response contained no candidates."
        )

    parts = (
        candidates[0]
        .get("content", {})
        .get("parts", [])
    )

    answer = "\n".join(
        str(part.get("text", ""))
        for part in parts
        if part.get("text")
    ).strip()

    if not answer:
        raise RuntimeError(
            "Gemini response contained no text."
        )

    return answer, elapsed_ms


def numeric_values(
    rows: list[dict[str, Any]],
    field: str,
) -> list[float]:
    values: list[float] = []

    for row in rows:
        value = row.get(field)

        if value in {
            None,
            "",
        }:
            continue

        try:
            values.append(
                float(value)
            )

        except ValueError:
            continue

    return values


def save_summary(
    rows: list[dict[str, Any]],
) -> None:
    local_latencies = numeric_values(
        rows,
        "local_latency_ms",
    )

    gemini_latencies = numeric_values(
        rows,
        "gemini_latency_ms",
    )

    summary = {
        "experiment": (
            "Paired local-versus-remote grounded "
            "generation comparison"
        ),
        "evaluation_scope": (
            "Secondary exploratory evaluation using "
            "the same retrieved passages and grounding "
            "prompt for both models"
        ),
        "local_model": "Qwen3-0.6B-Q8_0",
        "remote_model": GEMINI_MODEL,
        "total_questions": len(QUESTIONS),
        "completed_local_answers": sum(
            1
            for row in rows
            if row.get("local_status")
            == "ok"
        ),
        "completed_gemini_answers": sum(
            1
            for row in rows
            if row.get("gemini_status")
            == "ok"
        ),
        "mean_local_latency_ms": (
            round(
                mean(local_latencies),
                3,
            )
            if local_latencies
            else None
        ),
        "mean_gemini_latency_ms": (
            round(
                mean(gemini_latencies),
                3,
            )
            if gemini_latencies
            else None
        ),
        "minimum_local_latency_ms": (
            round(
                min(local_latencies),
                3,
            )
            if local_latencies
            else None
        ),
        "maximum_local_latency_ms": (
            round(
                max(local_latencies),
                3,
            )
            if local_latencies
            else None
        ),
        "minimum_gemini_latency_ms": (
            round(
                min(gemini_latencies),
                3,
            )
            if gemini_latencies
            else None
        ),
        "maximum_gemini_latency_ms": (
            round(
                max(gemini_latencies),
                3,
            )
            if gemini_latencies
            else None
        ),
        "notes": [
            (
                "This is a secondary generation-layer "
                "comparison, not the main retrieval benchmark."
            ),
            (
                "Both models receive the same question, "
                "retrieved passages, and grounding prompt."
            ),
            (
                "Human rubric scores are entered later "
                "through the Streamlit comparison tab."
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


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--limit",
        type=int,
        default=4,
        help=(
            "Maximum number of unfinished questions "
            "to process in this run. Use 0 for all."
        ),
    )

    args = parser.parse_args()

    RESULTS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    write_questions_file()

    existing_rows = load_existing_rows()

    dense_model = TextEmbedding(
        model_name=backend.LOCAL_MODEL_NAME,
        cache_dir=str(
            backend.MODELS_DIRECTORY
        ),
        local_files_only=True,
    )

    bm25 = Bm25(
        Bm25Config(language="english")
    )

    shard = EdgeShard.load(
        str(
            backend.SHARD_DIRECTORY
        )
    )

    processed_now = 0

    try:
        for question_row in QUESTIONS:
            question_id = question_row[
                "question_id"
            ]

            row = dict(
                existing_rows.get(
                    question_id,
                    {},
                )
            )

            row.update(
                question_row
            )

            if (
                row.get("local_status")
                == "ok"
                and row.get("gemini_status")
                == "ok"
            ):
                continue

            if (
                args.limit > 0
                and processed_now >= args.limit
            ):
                break

            print("\n" + "=" * 80)
            print(
                question_id,
                "-",
                question_row["question"],
            )

            (
                passages,
                retrieval_latency_ms,
            ) = backend.retrieve(
                shard=shard,
                dense_model=dense_model,
                bm25=bm25,
                question=question_row[
                    "question"
                ],
            )

            prompt = build_grounded_prompt(
                question=question_row[
                    "question"
                ],
                passages=passages,
            )

            row[
                "retrieved_document_ids"
            ] = "|".join(
                str(
                    passage.get(
                        "document_id",
                        "unknown",
                    )
                )
                for passage in passages
            )

            row[
                "retrieved_passages"
            ] = "\n\n".join(
                f"[Passage {index}] "
                f"{passage.get('text', '')}"
                for index, passage in enumerate(
                    passages,
                    start=1,
                )
            )

            row[
                "retrieval_latency_ms"
            ] = round(
                retrieval_latency_ms,
                3,
            )

            if row.get(
                "local_status"
            ) != "ok":
                try:
                    (
                        local_answer,
                        local_latency_ms,
                    ) = call_local_qwen(
                        prompt
                    )

                    row[
                        "local_answer"
                    ] = local_answer

                    row[
                        "local_latency_ms"
                    ] = round(
                        local_latency_ms,
                        3,
                    )

                    row[
                        "local_status"
                    ] = "ok"

                except Exception as error:
                    row[
                        "local_answer"
                    ] = str(error)

                    row[
                        "local_status"
                    ] = "error"

            time.sleep(
                REMOTE_DELAY_SECONDS
            )

            if row.get(
                "gemini_status"
            ) != "ok":
                try:
                    (
                        gemini_answer,
                        gemini_latency_ms,
                    ) = call_gemini(
                        prompt
                    )

                    row[
                        "gemini_answer"
                    ] = gemini_answer

                    row[
                        "gemini_latency_ms"
                    ] = round(
                        gemini_latency_ms,
                        3,
                    )

                    row[
                        "gemini_status"
                    ] = "ok"

                except Exception as error:
                    row[
                        "gemini_answer"
                    ] = str(error)

                    row[
                        "gemini_status"
                    ] = "error"

            existing_rows[
                question_id
            ] = row

            ordered_rows = [
                existing_rows[
                    item["question_id"]
                ]
                for item in QUESTIONS
                if item["question_id"]
                in existing_rows
            ]

            write_csv(
                RESULTS_PATH,
                ordered_rows,
            )

            save_summary(
                ordered_rows
            )

            processed_now += 1

            print(
                "Local status:",
                row.get(
                    "local_status"
                ),
            )

            print(
                "Gemini status:",
                row.get(
                    "gemini_status"
                ),
            )

    finally:
        shard.close()

    print("\nComparison batch complete.")
    print("Processed in this run:", processed_now)
    print("Results:", RESULTS_PATH)
    print("Summary:", SUMMARY_PATH)


if __name__ == "__main__":
    main()
