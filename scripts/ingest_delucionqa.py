from __future__ import annotations

import argparse
import json
import shutil
import time
from pathlib import Path
from typing import Any, Iterable

import psutil
from fastembed import TextEmbedding
from qdrant_edge import (
    Bm25,
    Bm25Config,
    Distance,
    EdgeConfig,
    EdgeShard,
    EdgeSparseVectorParams,
    EdgeVectorParams,
    Modifier,
    Point,
    UpdateOperation,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "delucionqa" / "corpus.jsonl"
SHARD_DIRECTORY = PROJECT_ROOT / "data" / "qdrant-edge" / "delucionqa-hybrid"
MODELS_DIRECTORY = PROJECT_ROOT / "data" / "models"
RESULTS_DIRECTORY = PROJECT_ROOT / "data" / "results"

DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "bm25"

MODEL_NAME = "BAAI/bge-small-en-v1.5"
VECTOR_DIMENSION = 384
BATCH_SIZE = 32


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing required file: {path}")

    rows: list[dict[str, Any]] = []

    with path.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            line = line.strip()

            if not line:
                continue

            row = json.loads(line)

            if "document_id" not in row or "text" not in row:
                raise ValueError(
                    f"Line {line_number} must contain document_id and text fields."
                )

            rows.append(row)

    if not rows:
        raise ValueError("The corpus is empty.")

    return rows


def batches(rows: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Delete and rebuild only this project's local DelucionQA shard.",
    )
    args = parser.parse_args()

    RESULTS_DIRECTORY.mkdir(parents=True, exist_ok=True)
    SHARD_DIRECTORY.parent.mkdir(parents=True, exist_ok=True)
    MODELS_DIRECTORY.mkdir(parents=True, exist_ok=True)

    if SHARD_DIRECTORY.exists():
        if not args.rebuild:
            raise FileExistsError(
                f"{SHARD_DIRECTORY} already exists.\n"
                "Run with --rebuild only when you intentionally want to recreate it."
            )

        print("Removing existing project-local shard:", SHARD_DIRECTORY)
        shutil.rmtree(SHARD_DIRECTORY)

    SHARD_DIRECTORY.mkdir(parents=True, exist_ok=True)

    print("Loading corpus:", CORPUS_PATH)
    documents = load_jsonl(CORPUS_PATH)

    print("Documents:", len(documents))
    print("Loading cached dense embedding model:", MODEL_NAME)

    dense_model = TextEmbedding(
        model_name=MODEL_NAME,
        cache_dir=str(MODELS_DIRECTORY),
        local_files_only=True,
    )

    bm25 = Bm25(Bm25Config(language="english"))

    config = EdgeConfig(
        vectors={
            DENSE_VECTOR_NAME: EdgeVectorParams(
                size=VECTOR_DIMENSION,
                distance=Distance.Cosine,
            )
        },
        sparse_vectors={
            SPARSE_VECTOR_NAME: EdgeSparseVectorParams(
                modifier=Modifier.Idf,
            )
        },
    )

    shard = EdgeShard.create(str(SHARD_DIRECTORY), config)

    start_time = time.perf_counter()
    process = psutil.Process()

    try:
        inserted = 0

        for batch_number, batch in enumerate(batches(documents, BATCH_SIZE), start=1):
            texts = [str(row["text"]).strip() for row in batch]
            dense_vectors = list(dense_model.embed(texts))

            points = []

            for row, text, dense_vector in zip(batch, texts, dense_vectors):
                inserted += 1

                points.append(
                    Point(
                        id=inserted,
                        vector={
                            DENSE_VECTOR_NAME: dense_vector.tolist(),
                            SPARSE_VECTOR_NAME: bm25.embed_document(text),
                        },
                        payload={
                            "document_id": row["document_id"],
                            "text": text,
                        },
                    )
                )

            shard.update(UpdateOperation.upsert_points(points))

            print(
                f"Batch {batch_number}: "
                f"inserted {inserted}/{len(documents)} documents"
            )

        print("Optimizing local Qdrant Edge shard...")
        shard.optimize()

        elapsed_seconds = time.perf_counter() - start_time
        memory_mb = process.memory_info().rss / (1024 * 1024)

        stats = {
            "corpus_path": str(CORPUS_PATH),
            "shard_directory": str(SHARD_DIRECTORY),
            "document_count": len(documents),
            "embedding_model": MODEL_NAME,
            "vector_dimension": VECTOR_DIMENSION,
            "batch_size": BATCH_SIZE,
            "indexing_time_seconds": round(elapsed_seconds, 3),
            "process_memory_mb_after_indexing": round(memory_mb, 3),
        }

        output_path = RESULTS_DIRECTORY / "indexing_stats.json"

        with output_path.open("w", encoding="utf-8") as file:
            json.dump(stats, file, indent=2)

        print("\nIndexing completed successfully.")
        print(json.dumps(stats, indent=2))
        print("\nShard info:")
        print(shard.info())

    finally:
        shard.close()


if __name__ == "__main__":
    main()
