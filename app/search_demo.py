from __future__ import annotations

import sys
import time
from pathlib import Path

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
SHARD_DIRECTORY = PROJECT_ROOT / "data" / "qdrant-edge" / "delucionqa-hybrid"
MODELS_DIRECTORY = PROJECT_ROOT / "data" / "models"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"

PREFETCH_LIMIT = 20
FINAL_LIMIT = 5


def search(query_text: str) -> None:
    if not SHARD_DIRECTORY.exists():
        raise FileNotFoundError(
            "The local shard is missing. Run scripts/ingest_delucionqa.py first."
        )

    dense_model = TextEmbedding(
        model_name=MODEL_NAME,
        cache_dir=str(MODELS_DIRECTORY),
        local_files_only=True,
    )

    bm25 = Bm25(Bm25Config(language="english"))
    shard = EdgeShard.load(str(SHARD_DIRECTORY))

    try:
        started = time.perf_counter()

        dense_vector = list(dense_model.embed([query_text]))[0].tolist()
        sparse_vector = bm25.embed_query(query_text)

        results = shard.query(
            QueryRequest(
                prefetches=[
                    Prefetch(
                        query=Query.Nearest(
                            dense_vector,
                            using=DENSE_VECTOR_NAME,
                        ),
                        limit=PREFETCH_LIMIT,
                    ),
                    Prefetch(
                        query=Query.Nearest(
                            sparse_vector,
                            using=SPARSE_VECTOR_NAME,
                        ),
                        limit=PREFETCH_LIMIT,
                    ),
                ],
                query=Fusion.Rrf(k=60),
                limit=FINAL_LIMIT,
                with_vector=False,
                with_payload=True,
            )
        )

        elapsed_ms = (time.perf_counter() - started) * 1000

        print("\nQuery:")
        print(query_text)

        print(f"\nHybrid retrieval time: {elapsed_ms:.2f} ms")
        print(f"Results returned: {len(results)}")

        for rank, result in enumerate(results, start=1):
            payload = result.payload or {}

            print("\n" + "=" * 80)
            print(f"Rank: {rank}")
            print(f"Score: {result.score:.6f}")
            print("Document ID:", payload.get("document_id", "unknown"))
            print("\nText:")
            print(str(payload.get("text", ""))[:900])

    finally:
        shard.close()


def main() -> None:
    if len(sys.argv) > 1:
        query_text = " ".join(sys.argv[1:])
    else:
        query_text = input("Enter a vehicle-manual question: ").strip()

    if not query_text:
        raise ValueError("A non-empty query is required.")

    search(query_text)


if __name__ == "__main__":
    main()
