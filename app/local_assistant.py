from __future__ import annotations

import csv
import json
import time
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

QUERY_LOG_PATH = RESULTS_DIRECTORY / "local_assistant_queries.csv"

ESCALATION_QUEUE_PATH = (
    RESULTS_DIRECTORY / "pending_escalations.jsonl"
)

MODEL_NAME = "BAAI/bge-small-en-v1.5"

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"

PREFETCH_LIMIT = 20
FINAL_LIMIT = 3


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def append_jsonl(path: Path, row: dict[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as file:
        file.write(json.dumps(row, ensure_ascii=False) + "\n")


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
                "resolved_locally",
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
                "text": str(payload.get("text", "")),
            }
        )

    return passages, elapsed_ms


def print_passages(
    passages: list[dict[str, Any]],
    elapsed_ms: float,
) -> None:
    print("\n" + "=" * 80)
    print(f"Local retrieval time: {elapsed_ms:.2f} ms")
    print(f"Retrieved passages: {len(passages)}")

    for rank, passage in enumerate(passages, start=1):
        print("\n" + "-" * 80)
        print(f"Rank {rank}")
        print(f"Document ID: {passage['document_id']}")
        print(f"Fusion score: {passage['score']:.6f}")
        print("\nSupporting passage:")
        print(passage["text"][:1200])

    print("\n" + "=" * 80)


def show_pending_escalations() -> None:
    if not ESCALATION_QUEUE_PATH.exists():
        print("\nNo unresolved questions are currently queued.")
        return

    with ESCALATION_QUEUE_PATH.open(
        "r",
        encoding="utf-8",
    ) as file:
        rows = [
            json.loads(line)
            for line in file
            if line.strip()
        ]

    if not rows:
        print("\nNo unresolved questions are currently queued.")
        return

    print(f"\nQueued unresolved questions: {len(rows)}")

    for row in rows:
        print("\n" + "-" * 80)
        print("Timestamp:", row["timestamp"])
        print("Question:", row["question"])
        print("Status:", row["status"])


def main() -> None:
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)

    if not SHARD_DIRECTORY.exists():
        raise FileNotFoundError(
            f"Missing local Qdrant Edge shard: {SHARD_DIRECTORY}\n"
            "Run scripts/ingest_delucionqa.py first."
        )

    print("Loading cached local embedding model...")

    dense_model = TextEmbedding(
        model_name=MODEL_NAME,
        cache_dir=str(MODELS_DIRECTORY),
        local_files_only=True,
    )

    print("Loading local BM25 embedder...")

    bm25 = Bm25(
        Bm25Config(language="english")
    )

    print("Opening local Qdrant Edge shard...")

    shard = EdgeShard.load(str(SHARD_DIRECTORY))

    print("\nLocal-first vehicle-manual assistant is ready.")
    print("No external API calls are used.")
    print("\nCommands:")
    print("  pending  - show unresolved queued questions")
    print("  exit     - close the assistant")

    try:
        while True:
            question = input(
                "\nEnter a vehicle-manual question: "
            ).strip()

            if not question:
                continue

            if question.lower() in {"exit", "quit"}:
                break

            if question.lower() == "pending":
                show_pending_escalations()
                continue

            passages, elapsed_ms = retrieve(
                shard=shard,
                dense_model=dense_model,
                bm25=bm25,
                question=question,
            )

            print_passages(
                passages=passages,
                elapsed_ms=elapsed_ms,
            )

            resolved = input(
                "\nDid the retrieved passages resolve "
                "the question? [y/n]: "
            ).strip().lower()

            resolved_locally = resolved == "y"

            append_query_log(
                {
                    "timestamp": utc_now(),
                    "question": question,
                    "retrieval_latency_ms": round(
                        elapsed_ms,
                        3,
                    ),
                    "results_returned": len(passages),
                    "resolved_locally": int(
                        resolved_locally
                    ),
                }
            )

            if resolved_locally:
                print(
                    "\nQuestion resolved from the local "
                    "knowledge base."
                )
            else:
                append_jsonl(
                    ESCALATION_QUEUE_PATH,
                    {
                        "timestamp": utc_now(),
                        "question": question,
                        "status": "pending_remote_escalation",
                    },
                )

                print(
                    "\nThe question has been saved locally "
                    "for later escalation."
                )

    finally:
        shard.close()

    print("\nAssistant closed safely.")


if __name__ == "__main__":
    main()
