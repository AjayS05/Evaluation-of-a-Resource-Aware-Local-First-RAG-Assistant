from __future__ import annotations

import csv
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import psutil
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

TEST_RELEVANCE_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "delucionqa"
    / "test_relevance.jsonl"
)

RESULTS_DIRECTORY = PROJECT_ROOT / "data" / "results"

DETAILED_RESULTS_PATH = (
    RESULTS_DIRECTORY / "retrieval_ablation_query_results.csv"
)

SUMMARY_PATH = (
    RESULTS_DIRECTORY / "retrieval_ablation_summary.json"
)

MODEL_NAME = "BAAI/bge-small-en-v1.5"

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"

PREFETCH_LIMIT = 20
FINAL_LIMIT = 5

METHODS = (
    "dense_only",
    "bm25_only",
    "hybrid_rrf",
)


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")

    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ValueError(
                    f"Invalid JSON on line {line_number} of {path}"
                ) from error

    if not rows:
        raise ValueError(f"No records found in {path}")

    return rows


def reciprocal_rank(
    retrieved_document_ids: list[str],
    relevant_document_ids: set[str],
) -> float:
    for rank, document_id in enumerate(retrieved_document_ids, start=1):
        if document_id in relevant_document_ids:
            return 1.0 / rank

    return 0.0


def contains_relevant_document(
    retrieved_document_ids: list[str],
    relevant_document_ids: set[str],
    limit: int,
) -> bool:
    return bool(
        set(retrieved_document_ids[:limit])
        & relevant_document_ids
    )


def percentile(values: list[float], value: float) -> float:
    return float(np.percentile(values, value))


def extract_document_ids(results: Any) -> list[str]:
    retrieved_document_ids: list[str] = []

    for result in results:
        payload = result.payload or {}
        document_id = payload.get("document_id")

        if document_id:
            retrieved_document_ids.append(str(document_id))

    return retrieved_document_ids


def search_dense_only(
    shard: EdgeShard,
    dense_model: TextEmbedding,
    query_text: str,
) -> tuple[list[str], float]:
    started = time.perf_counter()

    dense_vector = list(
        dense_model.embed([query_text])
    )[0].tolist()

    results = shard.query(
        QueryRequest(
            query=Query.Nearest(
                dense_vector,
                using=DENSE_VECTOR_NAME,
            ),
            limit=FINAL_LIMIT,
            with_vector=False,
            with_payload=True,
        )
    )

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    return extract_document_ids(results), elapsed_ms


def search_bm25_only(
    shard: EdgeShard,
    bm25: Bm25,
    query_text: str,
) -> tuple[list[str], float]:
    started = time.perf_counter()

    sparse_vector = bm25.embed_query(query_text)

    results = shard.query(
        QueryRequest(
            query=Query.Nearest(
                sparse_vector,
                using=SPARSE_VECTOR_NAME,
            ),
            limit=FINAL_LIMIT,
            with_vector=False,
            with_payload=True,
        )
    )

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    return extract_document_ids(results), elapsed_ms


def search_hybrid_rrf(
    shard: EdgeShard,
    dense_model: TextEmbedding,
    bm25: Bm25,
    query_text: str,
) -> tuple[list[str], float]:
    started = time.perf_counter()

    dense_vector = list(
        dense_model.embed([query_text])
    )[0].tolist()

    sparse_vector = bm25.embed_query(query_text)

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

    return extract_document_ids(results), elapsed_ms


def run_search(
    method: str,
    shard: EdgeShard,
    dense_model: TextEmbedding,
    bm25: Bm25,
    query_text: str,
) -> tuple[list[str], float]:
    if method == "dense_only":
        return search_dense_only(
            shard=shard,
            dense_model=dense_model,
            query_text=query_text,
        )

    if method == "bm25_only":
        return search_bm25_only(
            shard=shard,
            bm25=bm25,
            query_text=query_text,
        )

    if method == "hybrid_rrf":
        return search_hybrid_rrf(
            shard=shard,
            dense_model=dense_model,
            bm25=bm25,
            query_text=query_text,
        )

    raise ValueError(f"Unsupported retrieval method: {method}")


def evaluate_method(
    method: str,
    shard: EdgeShard,
    dense_model: TextEmbedding,
    bm25: Bm25,
    evaluation_rows: list[dict[str, Any]],
    process: psutil.Process,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    print(f"\nRunning warm-up query for {method}...")

    run_search(
        method=method,
        shard=shard,
        dense_model=dense_model,
        bm25=bm25,
        query_text=str(evaluation_rows[0]["question"]),
    )

    print(f"Running benchmark for {method}...")

    detailed_rows: list[dict[str, Any]] = []
    latencies_ms: list[float] = []
    reciprocal_ranks: list[float] = []

    hit_at_1_count = 0
    hit_at_3_count = 0
    hit_at_5_count = 0

    for index, row in enumerate(evaluation_rows, start=1):
        question = str(row["question"])

        relevant_document_ids = set(
            row["relevant_document_ids"]
        )

        retrieved_document_ids, elapsed_ms = run_search(
            method=method,
            shard=shard,
            dense_model=dense_model,
            bm25=bm25,
            query_text=question,
        )

        hit_at_1 = contains_relevant_document(
            retrieved_document_ids,
            relevant_document_ids,
            limit=1,
        )

        hit_at_3 = contains_relevant_document(
            retrieved_document_ids,
            relevant_document_ids,
            limit=3,
        )

        hit_at_5 = contains_relevant_document(
            retrieved_document_ids,
            relevant_document_ids,
            limit=5,
        )

        rr = reciprocal_rank(
            retrieved_document_ids,
            relevant_document_ids,
        )

        hit_at_1_count += int(hit_at_1)
        hit_at_3_count += int(hit_at_3)
        hit_at_5_count += int(hit_at_5)

        latencies_ms.append(elapsed_ms)
        reciprocal_ranks.append(rr)

        detailed_rows.append(
            {
                "retrieval_method": method,
                "query_id": row["query_id"],
                "question": question,
                "relevant_document_ids": "|".join(
                    sorted(relevant_document_ids)
                ),
                "retrieved_document_ids": "|".join(
                    retrieved_document_ids
                ),
                "annotated_hit_at_1": int(hit_at_1),
                "annotated_hit_at_3": int(hit_at_3),
                "annotated_hit_at_5": int(hit_at_5),
                "reciprocal_rank": round(rr, 6),
                "retrieval_latency_ms": round(
                    elapsed_ms, 3
                ),
            }
        )

        if (
            index == 1
            or index % 25 == 0
            or index == len(evaluation_rows)
        ):
            print(
                f"{method}: processed "
                f"{index}/{len(evaluation_rows)} queries"
            )

    query_count = len(evaluation_rows)

    process_memory_mb = (
        process.memory_info().rss / (1024 * 1024)
    )

    summary = {
        "retrieval_method": method,
        "queries_evaluated": query_count,
        "annotated_hit_at_1": round(
            hit_at_1_count / query_count, 6
        ),
        "annotated_hit_at_3": round(
            hit_at_3_count / query_count, 6
        ),
        "annotated_hit_at_5": round(
            hit_at_5_count / query_count, 6
        ),
        "mean_reciprocal_rank": round(
            statistics.mean(reciprocal_ranks), 6
        ),
        "mean_retrieval_latency_ms": round(
            statistics.mean(latencies_ms), 3
        ),
        "median_retrieval_latency_ms": round(
            statistics.median(latencies_ms), 3
        ),
        "p95_retrieval_latency_ms": round(
            percentile(latencies_ms, 95), 3
        ),
        "maximum_retrieval_latency_ms": round(
            max(latencies_ms), 3
        ),
        "process_memory_mb_after_method": round(
            process_memory_mb, 3
        ),
        "local_processing_rate": 1.0,
        "external_api_calls": 0,
    }

    return summary, detailed_rows


def main() -> None:
    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)

    if not SHARD_DIRECTORY.exists():
        raise FileNotFoundError(
            f"Missing Qdrant Edge shard: {SHARD_DIRECTORY}\n"
            "Run scripts/ingest_delucionqa.py first."
        )

    print("Loading test relevance mapping...")
    relevance_rows = load_jsonl(TEST_RELEVANCE_PATH)

    evaluation_rows = [
        row
        for row in relevance_rows
        if row.get("has_annotated_relevance")
        and row.get("relevant_document_ids")
    ]

    skipped_rows = len(relevance_rows) - len(evaluation_rows)

    print("Total test queries:", len(relevance_rows))
    print(
        "Queries used for retrieval-quality evaluation:",
        len(evaluation_rows),
    )
    print(
        "Queries skipped because no annotated relevance exists:",
        skipped_rows,
    )

    if not evaluation_rows:
        raise RuntimeError(
            "No queries with annotated relevance were available."
        )

    print("\nLoading cached local embedding model...")
    dense_model = TextEmbedding(
        model_name=MODEL_NAME,
        cache_dir=str(MODELS_DIRECTORY),
        local_files_only=True,
    )

    print("Loading local BM25 embedder...")
    bm25 = Bm25(
        Bm25Config(language="english")
    )

    print("Opening existing local Qdrant Edge shard...")
    shard = EdgeShard.load(str(SHARD_DIRECTORY))

    process = psutil.Process()

    method_summaries: list[dict[str, Any]] = []
    all_detailed_rows: list[dict[str, Any]] = []

    try:
        for method in METHODS:
            method_summary, detailed_rows = evaluate_method(
                method=method,
                shard=shard,
                dense_model=dense_model,
                bm25=bm25,
                evaluation_rows=evaluation_rows,
                process=process,
            )

            method_summaries.append(method_summary)
            all_detailed_rows.extend(detailed_rows)

    finally:
        shard.close()

    summary = {
        "dataset": "RAGBench DelucionQA",
        "evaluation_type": (
            "Retrieval ablation comparison using an unchanged "
            "local Qdrant Edge shard"
        ),
        "evaluation_scope": (
            "Queries from the test split with at least one "
            "RAGBench-annotated relevant context passage"
        ),
        "embedding_model": MODEL_NAME,
        "edge_database": "Qdrant Edge",
        "test_queries_total": len(relevance_rows),
        "queries_evaluated_per_method": len(evaluation_rows),
        "queries_without_annotated_relevance_skipped": skipped_rows,
        "final_limit": FINAL_LIMIT,
        "hybrid_prefetch_limit_per_retriever": PREFETCH_LIMIT,
        "hybrid_fusion": "Reciprocal Rank Fusion with k=60",
        "local_processing_rate": 1.0,
        "external_api_calls": 0,
        "results": method_summaries,
    }

    with DETAILED_RESULTS_PATH.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=all_detailed_rows[0].keys(),
        )

        writer.writeheader()
        writer.writerows(all_detailed_rows)

    with SUMMARY_PATH.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(summary, file, indent=2)

    print("\nAblation benchmark completed successfully.")
    print(json.dumps(summary, indent=2))

    print("\nDetailed results:")
    print(DETAILED_RESULTS_PATH)

    print("\nSummary:")
    print(SUMMARY_PATH)


if __name__ == "__main__":
    main()
