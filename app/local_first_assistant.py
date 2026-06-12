from __future__ import annotations

import csv
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastembed import TextEmbedding
from qdrant_edge import (
    Bm25,
    Bm25Config,
    EdgeShard,
    Fusion,
    Prefetch,
    Query,
    QueryRequest,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]

SHARD_DIRECTORY = (
    PROJECT_ROOT / "data" / "qdrant-edge" / "delucionqa-hybrid"
)

MODELS_DIRECTORY = PROJECT_ROOT / "data" / "models"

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

LOCAL_LLM_RESPONSE_LOG_PATH = (
    RESULTS_DIRECTORY / "local_llm_responses.jsonl"
)

LOCAL_LLM_ENDPOINT = os.environ.get(
    "LOCAL_LLM_ENDPOINT",
    "http://127.0.0.1:18080/v1/chat/completions",
)

LOCAL_MODEL_NAME = "BAAI/bge-small-en-v1.5"

REMOTE_MODEL_NAME = os.environ.get(
    "GEMINI_MODEL",
    "gemini-2.5-flash",
)

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"

PREFETCH_LIMIT = 20
FINAL_LIMIT = 3

REMOTE_TIMEOUT_SECONDS = 20


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(
            json.dumps(row, ensure_ascii=False) + "\n"
        )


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


def rewrite_jsonl(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    temporary_path = path.with_suffix(
        path.suffix + ".tmp"
    )

    with temporary_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        for row in rows:
            file.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

    temporary_path.replace(path)


def append_query_log(row: dict[str, Any]) -> None:
    file_exists = QUERY_LOG_PATH.exists()

    with QUERY_LOG_PATH.open(
        "a",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=[
                "timestamp",
                "question",
                "retrieval_latency_ms",
                "results_returned",
                "outcome",
                "remote_latency_ms",
            ],
        )

        if not file_exists:
            writer.writeheader()

        writer.writerow(row)


def retrieve(
    shard: EdgeShard,
    dense_model: TextEmbedding,
    bm25: Bm25,
    question: str,
) -> tuple[list[dict[str, Any]], float]:
    started = time.perf_counter()

    dense_vector = list(
        dense_model.embed([question])
    )[0].tolist()

    sparse_vector = bm25.embed_query(question)

    results = shard.query(
        QueryRequest(
            prefetches=[
                Prefetch(
                    prefetches=[],
                    query=Query.Nearest(
                        dense_vector,
                        using=DENSE_VECTOR_NAME,
                    ),
                    limit=PREFETCH_LIMIT,
                    params=None,
                    filter=None,
                    score_threshold=None,
                ),
                Prefetch(
                    prefetches=[],
                    query=Query.Nearest(
                        sparse_vector,
                        using=SPARSE_VECTOR_NAME,
                    ),
                    limit=PREFETCH_LIMIT,
                    params=None,
                    filter=None,
                    score_threshold=None,
                ),
            ],
            query=Fusion.Rrf(k=60),
            filter=None,
            score_threshold=None,
            limit=FINAL_LIMIT,
            offset=0,
            params=None,
            with_vector=False,
            with_payload=True,
        )
    )

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    passages: list[dict[str, Any]] = []

    for result in results:
        payload = result.payload or {}

        passages.append(
            {
                "document_id": payload.get(
                    "document_id",
                    "unknown",
                ),
                "score": float(result.score),
                "text": str(
                    payload.get("text", "")
                ),
            }
        )

    return passages, elapsed_ms


def print_passages(
    passages: list[dict[str, Any]],
    elapsed_ms: float,
) -> None:
    print("\n" + "=" * 80)
    print(
        f"Local retrieval time: "
        f"{elapsed_ms:.2f} ms"
    )
    print(
        f"Retrieved passages: {len(passages)}"
    )

    for rank, passage in enumerate(
        passages,
        start=1,
    ):
        print("\n" + "-" * 80)
        print(f"Rank {rank}")
        print(
            f"Document ID: "
            f"{passage['document_id']}"
        )
        print(
            f"Fusion score: "
            f"{passage['score']:.6f}"
        )
        print("\nSupporting passage:")
        print(passage["text"][:1200])

    print("\n" + "=" * 80)


def build_local_prompt(
    question: str,
    passages: list[dict[str, Any]],
) -> str:
    context_blocks: list[str] = []

    for rank, passage in enumerate(
        passages,
        start=1,
    ):
        context_blocks.append(
            f"[Local passage {rank}]\n"
            f"{passage.get('text', '')[:1600]}"
        )

    local_context = "\n\n".join(context_blocks)

    return (
        "Use only the supplied local vehicle-manual passages. "
        "Answer the question clearly and concisely. "
        "If the passages do not contain enough information, "
        "reply exactly: Insufficient local evidence. "
        "Do not invent technical details.\n\n"
        f"Question:\n{question}\n\n"
        f"Local passages:\n{local_context}\n\n"
        "Answer briefly. /no_think"
    )


def call_local_llm(
    question: str,
    passages: list[dict[str, Any]],
) -> tuple[str, float]:
    request_payload = {
        "messages": [
            {
                "role": "user",
                "content": build_local_prompt(
                    question=question,
                    passages=passages,
                ),
            }
        ],
        "temperature": 0.1,
        "max_tokens": 96,
    }

    request = urllib.request.Request(
        LOCAL_LLM_ENDPOINT,
        data=json.dumps(
            request_payload
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    started = time.perf_counter()

    try:
        with urllib.request.urlopen(
            request,
            timeout=REMOTE_TIMEOUT_SECONDS,
        ) as response:
            response_payload = json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.URLError as error:
        raise RuntimeError(
            "Local LLM server is unavailable: "
            f"{error.reason}"
        ) from error

    choices = response_payload.get(
        "choices",
        [],
    )

    if not choices:
        raise RuntimeError(
            "Local LLM response contained no choices."
        )

    answer = str(
        choices[0]
        .get("message", {})
        .get("content", "")
    ).strip()

    if not answer:
        raise RuntimeError(
            "Local LLM response contained no text."
        )

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    append_jsonl(
        LOCAL_LLM_RESPONSE_LOG_PATH,
        {
            "timestamp": utc_now(),
            "question": question,
            "local_llm_endpoint": LOCAL_LLM_ENDPOINT,
            "local_generation_latency_ms": round(
                elapsed_ms,
                3,
            ),
            "answer": answer,
        },
    )

    return answer, elapsed_ms


def build_remote_prompt(
    question: str,
    passages: list[dict[str, Any]],
    clarification_question: str | None = None,
    clarification_answer: str | None = None,
) -> str:
    context_blocks: list[str] = []

    for rank, passage in enumerate(
        passages,
        start=1,
    ):
        context_blocks.append(
            f"[Local passage {rank}]\n"
            f"{passage.get('text', '')[:1800]}"
        )

    local_context = "\n\n".join(
        context_blocks
    )

    clarification_block = ""

    if clarification_question and clarification_answer:
        clarification_block = (
            "\n\nPrevious clarification exchange:\n"
            "Remote assistant asked:\n"
            f"{clarification_question}\n\n"
            "User replied:\n"
            f"{clarification_answer}\n\n"
            "Use this clarification to answer the original "
            "question. Do not ask the same clarification "
            "question again."
        )

    return (
        "You are a remote escalation assistant for "
        "vehicle-manual support. Classify the outcome.\n\n"
        "Use status='resolved' only when you can provide "
        "a complete answer.\n"
        "Use status='needs_clarification' only when one "
        "specific user reply could make the request "
        "answerable.\n"
        "Use status='unable_to_answer' when the request "
        "cannot be answered safely from the available "
        "information or is outside the vehicle-manual "
        "support scope.\n\n"
        "Do not invent technical details. "
        "For status='resolved', set follow_up_question "
        "to an empty string.\n\n"
        f"Question:\n{question}\n\n"
        f"Local passages:\n{local_context}"
        f"{clarification_block}"
    )


def extract_remote_result(
    response_payload: dict[str, Any],
) -> dict[str, str]:
    candidates = response_payload.get(
        "candidates",
        [],
    )

    if not candidates:
        raise RuntimeError(
            "Gemini response contained no candidates."
        )

    content = candidates[0].get(
        "content",
        {},
    )

    parts = content.get("parts", [])

    raw_text = "\n".join(
        str(part.get("text", ""))
        for part in parts
        if part.get("text")
    ).strip()

    if not raw_text:
        raise RuntimeError(
            "Gemini response contained no text."
        )

    try:
        result = json.loads(raw_text)
    except json.JSONDecodeError as error:
        raise RuntimeError(
            "Gemini structured response was not "
            "valid JSON."
        ) from error

    status = str(
        result.get("status", "")
    ).strip()

    allowed_statuses = {
        "resolved",
        "needs_clarification",
        "unable_to_answer",
    }

    if status not in allowed_statuses:
        raise RuntimeError(
            f"Unexpected Gemini status: {status!r}"
        )

    return {
        "status": status,
        "answer": str(
            result.get("answer", "")
        ).strip(),
        "follow_up_question": str(
            result.get("follow_up_question", "")
        ).strip(),
    }


def call_remote_fallback(
    question: str,
    passages: list[dict[str, Any]],
    clarification_question: str | None = None,
    clarification_answer: str | None = None,
) -> tuple[dict[str, str], float]:
    simulate_remote_unavailable = os.environ.get(
        "SIMULATE_REMOTE_UNAVAILABLE",
        "",
    ).strip().lower() in {"1", "true", "yes"}

    if simulate_remote_unavailable:
        raise RuntimeError(
            "Remote fallback is intentionally unavailable "
            "for the controlled outage simulation."
        )

    api_key = os.environ.get(
        "GEMINI_API_KEY",
        "",
    ).strip()

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set in this "
            "terminal session."
        )

    endpoint = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{REMOTE_MODEL_NAME}:"
        "generateContent"
    )

    request_payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": build_remote_prompt(
                            question=question,
                            passages=passages,
                            clarification_question=(
                                clarification_question
                            ),
                            clarification_answer=(
                                clarification_answer
                            ),
                        )
                    }
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "status": {
                        "type": "STRING",
                        "enum": [
                            "resolved",
                            "needs_clarification",
                            "unable_to_answer",
                        ],
                    },
                    "answer": {
                        "type": "STRING",
                    },
                    "follow_up_question": {
                        "type": "STRING",
                    },
                },
                "required": [
                    "status",
                    "answer",
                    "follow_up_question",
                ],
            },
        },
    }

    request = urllib.request.Request(
        endpoint,
        data=json.dumps(
            request_payload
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
            timeout=REMOTE_TIMEOUT_SECONDS,
        ) as response:
            response_payload = json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as error:
        error_body = error.read().decode(
            "utf-8",
            errors="replace",
        )

        raise RuntimeError(
            f"Gemini API returned HTTP "
            f"{error.code}: {error_body[:300]}"
        ) from error

    except urllib.error.URLError as error:
        raise RuntimeError(
            "Remote fallback is currently "
            f"unavailable: {error.reason}"
        ) from error

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    return (
        extract_remote_result(response_payload),
        elapsed_ms,
    )


def build_pending_record(
    question: str,
    passages: list[dict[str, Any]],
) -> dict[str, Any]:
    return {
        "escalation_id": uuid.uuid4().hex[:12],
        "timestamp": utc_now(),
        "question": question,
        "passages": passages,
        "status": "pending_remote_escalation",
    }


def log_remote_response(
    record: dict[str, Any],
    result: dict[str, str],
    remote_latency_ms: float,
) -> None:
    append_jsonl(
        REMOTE_RESPONSE_LOG_PATH,
        {
            "escalation_id": record.get(
                "escalation_id",
                uuid.uuid4().hex[:12],
            ),
            "queued_timestamp": record.get(
                "timestamp",
            ),
            "resolved_timestamp": utc_now(),
            "question": record["question"],
            "status": result["status"],
            "remote_model": REMOTE_MODEL_NAME,
            "remote_latency_ms": round(
                remote_latency_ms,
                3,
            ),
            "answer": result.get(
                "answer",
                "",
            ),
            "follow_up_question": result.get(
                "follow_up_question",
                "",
            ),
        },
    )


def attempt_remote_resolution(
    record: dict[str, Any],
    clarification_question: str | None = None,
    clarification_answer: str | None = None,
) -> tuple[str, dict[str, str], float]:
    try:
        result, remote_latency_ms = (
            call_remote_fallback(
                question=str(record["question"]),
                passages=list(
                    record.get("passages", [])
                ),
                clarification_question=(
                    clarification_question
                ),
                clarification_answer=(
                    clarification_answer
                ),
            )
        )

        # The remote API call succeeded. Remove any stale error
        # left by an earlier rate-limit or connectivity failure.
        record.pop("last_error", None)
        record.pop("last_attempt_timestamp", None)

        log_remote_response(
            record=record,
            result=result,
            remote_latency_ms=remote_latency_ms,
        )

        return (
            result["status"],
            result,
            remote_latency_ms,
        )

    except Exception as error:
        record["last_attempt_timestamp"] = (
            utc_now()
        )
        record["last_error"] = str(error)[:500]

        return (
            "unavailable",
            {
                "status": "unavailable",
                "answer": "",
                "follow_up_question": "",
                "error": str(error),
            },
            0.0,
        )


def resolve_remote_interactively(
    record: dict[str, Any],
) -> tuple[str, dict[str, str], float]:
    status, result, total_latency_ms = (
        attempt_remote_resolution(record)
    )

    if status != "needs_clarification":
        return status, result, total_latency_ms

    follow_up_question = result.get(
        "follow_up_question",
        "",
    )

    print("\nRemote clarification required:")
    print(follow_up_question)

    clarification_answer = input(
        "\nYour clarification: "
    ).strip()

    if not clarification_answer:
        return status, result, total_latency_ms

    record["clarification_question"] = (
        follow_up_question
    )

    record["clarification_answer"] = (
        clarification_answer
    )

    (
        second_status,
        second_result,
        second_latency_ms,
    ) = attempt_remote_resolution(
        record=record,
        clarification_question=follow_up_question,
        clarification_answer=clarification_answer,
    )

    return (
        second_status,
        second_result,
        total_latency_ms + second_latency_ms,
    )


def show_pending_escalations() -> None:
    rows = load_jsonl(
        ESCALATION_QUEUE_PATH
    )

    if not rows:
        print(
            "\nNo unresolved questions are "
            "currently queued."
        )
        return

    print(
        f"\nQueued unresolved questions: "
        f"{len(rows)}"
    )

    for row in rows:
        print("\n" + "-" * 80)
        print(
            "Escalation ID:",
            row.get(
                "escalation_id",
                "legacy-record",
            ),
        )
        print(
            "Timestamp:",
            row.get("timestamp", "unknown"),
        )
        print("Question:", row["question"])
        print(
            "Status:",
            row.get(
                "status",
                "pending_remote_escalation",
            ),
        )


def sync_pending_escalations() -> None:
    rows = load_jsonl(
        ESCALATION_QUEUE_PATH
    )

    if not rows:
        print(
            "\nNo pending escalations to sync."
        )
        return

    print(
        f"\nAttempting to sync "
        f"{len(rows)} pending escalation(s)..."
    )

    remaining_rows: list[dict[str, Any]] = []
    resolved_count = 0

    for row in rows:
        row.setdefault(
            "escalation_id",
            uuid.uuid4().hex[:12],
        )

        row.setdefault(
            "passages",
            [],
        )

        print("\n" + "-" * 80)
        print(
            "Escalation ID:",
            row["escalation_id"],
        )
        print("Question:", row["question"])

        if (
            row.get("status")
            == "needs_clarification"
            and not row.get(
                "clarification_answer"
            )
        ):
            remaining_rows.append(row)

            print(
                "Still queued locally."
            )
            print(
                "Clarification required:",
                row.get(
                    "follow_up_question",
                    "Additional information is required.",
                ),
            )

            continue

        status, result, latency_ms = (
            attempt_remote_resolution(
                record=row,
                clarification_answer=row.get(
                    "clarification_answer"
                ),
            )
        )

        if status == "resolved":
            resolved_count += 1

            print(
                "Remote fallback completed "
                f"in {latency_ms:.2f} ms."
            )
            print("\nRemote answer:")
            print(
                result.get(
                    "answer",
                    "",
                )
            )

        else:
            row["status"] = status

            if result.get(
                "follow_up_question"
            ):
                row["follow_up_question"] = (
                    result["follow_up_question"]
                )

            remaining_rows.append(row)

            print(
                "Still queued locally."
            )

            if status == "needs_clarification":
                print(
                    "Clarification required:",
                    result.get(
                        "follow_up_question",
                        "",
                    ),
                )

            elif status == "unable_to_answer":
                print(
                    "Remote fallback could not "
                    "answer this request safely."
                )

            else:
                print(
                    "Reason:",
                    result.get(
                        "error",
                        "Remote fallback unavailable.",
                    ),
                )

    rewrite_jsonl(
        ESCALATION_QUEUE_PATH,
        remaining_rows,
    )

    print("\n" + "=" * 80)
    print(
        f"Resolved remotely: {resolved_count}"
    )
    print(
        f"Still queued locally: "
        f"{len(remaining_rows)}"
    )


def main() -> None:
    RESULTS_DIRECTORY.mkdir(
        parents=True,
        exist_ok=True,
    )

    if not SHARD_DIRECTORY.exists():
        raise FileNotFoundError(
            f"Missing local Qdrant Edge shard: "
            f"{SHARD_DIRECTORY}\n"
            "Run scripts/ingest_delucionqa.py first."
        )

    print(
        "Loading cached local embedding model..."
    )

    dense_model = TextEmbedding(
        model_name=LOCAL_MODEL_NAME,
        cache_dir=str(MODELS_DIRECTORY),
        local_files_only=True,
    )

    print("Loading local BM25 embedder...")

    bm25 = Bm25(
        Bm25Config(language="english")
    )

    print(
        "Opening local Qdrant Edge shard..."
    )

    shard = EdgeShard.load(
        str(SHARD_DIRECTORY)
    )

    print(
        "\nLocal-first vehicle-manual "
        "assistant is ready."
    )
    print(
        "Local retrieval does not require "
        "internet access."
    )
    print(
        "Unresolved questions use remote "
        "fallback when available."
    )
    print(
        "Unavailable fallback requests are "
        "queued locally."
    )

    print("\nCommands:")
    print(
        "  pending  - show queued escalations"
    )
    print(
        "  sync     - retry queued escalations"
    )
    print(
        "  exit     - close the assistant"
    )

    try:
        while True:
            question = input(
                "\nEnter a vehicle-manual "
                "question: "
            ).strip()

            if not question:
                continue

            if question.lower() in {
                "exit",
                "quit",
            }:
                break

            if question.lower() == "pending":
                show_pending_escalations()
                continue

            if question.lower() == "sync":
                sync_pending_escalations()
                continue

            passages, retrieval_latency_ms = (
                retrieve(
                    shard=shard,
                    dense_model=dense_model,
                    bm25=bm25,
                    question=question,
                )
            )

            print_passages(
                passages=passages,
                elapsed_ms=retrieval_latency_ms,
            )

            try:
                local_answer, local_generation_ms = (
                    call_local_llm(
                        question=question,
                        passages=passages,
                    )
                )

                print(
                    "\nLocal Qwen answer "
                    f"({local_generation_ms:.2f} ms):"
                )
                print(local_answer)

            except Exception as error:
                print(
                    "\nLocal LLM generation is "
                    "currently unavailable."
                )
                print("Reason:", error)

            resolved = input(
                "\nDid the local answer resolve "
                "the question? [y/n]: "
            ).strip().lower()

            if resolved == "y":
                append_query_log(
                    {
                        "timestamp": utc_now(),
                        "question": question,
                        "retrieval_latency_ms": round(
                            retrieval_latency_ms,
                            3,
                        ),
                        "results_returned": len(
                            passages
                        ),
                        "outcome": (
                            "resolved_locally"
                        ),
                        "remote_latency_ms": "",
                    }
                )

                print(
                    "\nQuestion resolved from the "
                    "local knowledge base."
                )

                continue

            record = build_pending_record(
                question=question,
                passages=passages,
            )

            status, result, remote_ms = (
                resolve_remote_interactively(
                    record
                )
            )

            if status == "resolved":
                append_query_log(
                    {
                        "timestamp": utc_now(),
                        "question": question,
                        "retrieval_latency_ms": round(
                            retrieval_latency_ms,
                            3,
                        ),
                        "results_returned": len(
                            passages
                        ),
                        "outcome": (
                            "resolved_by_remote_fallback"
                        ),
                        "remote_latency_ms": round(
                            remote_ms,
                            3,
                        ),
                    }
                )

                print(
                    "\nRemote fallback completed "
                    f"in {remote_ms:.2f} ms."
                )
                print("\nRemote answer:")
                print(
                    result.get(
                        "answer",
                        "",
                    )
                )

            else:
                record["status"] = status

                if result.get(
                    "follow_up_question"
                ):
                    record["follow_up_question"] = (
                        result["follow_up_question"]
                    )

                if result.get("error"):
                    record["last_error"] = (
                        result["error"][:500]
                    )

                append_jsonl(
                    ESCALATION_QUEUE_PATH,
                    record,
                )

                outcome_by_status = {
                    "needs_clarification": (
                        "queued_for_user_clarification"
                    ),
                    "unable_to_answer": (
                        "queued_for_manual_review"
                    ),
                    "unavailable": (
                        "queued_for_later_escalation"
                    ),
                }

                append_query_log(
                    {
                        "timestamp": utc_now(),
                        "question": question,
                        "retrieval_latency_ms": round(
                            retrieval_latency_ms,
                            3,
                        ),
                        "results_returned": len(
                            passages
                        ),
                        "outcome": outcome_by_status.get(
                            status,
                            "queued_for_later_escalation",
                        ),
                        "remote_latency_ms": (
                            round(remote_ms, 3)
                            if remote_ms
                            else ""
                        ),
                    }
                )

                print(
                    "\nThe request remains unresolved "
                    "and has been queued locally."
                )

                if status == "needs_clarification":
                    print(
                        "Required clarification:",
                        result.get(
                            "follow_up_question",
                            "",
                        ),
                    )

                elif status == "unable_to_answer":
                    print(
                        "Remote fallback could not "
                        "answer this request safely."
                    )

                else:
                    print(
                        "Reason:",
                        result.get(
                            "error",
                            "Remote fallback unavailable.",
                        ),
                    )

    finally:
        shard.close()

    print("\nAssistant closed safely.")


if __name__ == "__main__":
    main()
