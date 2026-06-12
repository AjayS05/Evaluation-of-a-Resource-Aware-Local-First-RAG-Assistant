from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "data" / "hf-cache"
OUTPUT_DIR = PROJECT_ROOT / "data" / "processed" / "delucionqa"

DATASET_NAME = "galileo-ai/ragbench"
DATASET_CONFIG = "delucionqa"
SPLITS = ("train", "validation", "test")


def create_document_id(text: str) -> str:
    """Create a stable identifier from document content."""
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return f"doc_{digest[:16]}"


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    """Write dictionaries to a JSON Lines file."""
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    os.environ["HF_HOME"] = str(CACHE_DIR)

    print("Downloading or loading DelucionQA from the local cache...")
    dataset = load_dataset(
        DATASET_NAME,
        DATASET_CONFIG,
        cache_dir=str(CACHE_DIR),
    )

    corpus: dict[str, dict[str, str]] = {}
    split_summaries: dict[str, Any] = {}

    for split_name in SPLITS:
        split = dataset[split_name]
        prepared_queries: list[dict[str, Any]] = []

        for row_index, row in enumerate(split):
            document_ids: list[str] = []

            for document in row["documents"]:
                document_text = str(document).strip()

                if not document_text:
                    continue

                document_id = create_document_id(document_text)
                document_ids.append(document_id)

                if document_id not in corpus:
                    corpus[document_id] = {
                        "document_id": document_id,
                        "text": document_text,
                    }

            prepared_queries.append(
                {
                    "query_id": f"{split_name}_{row_index:04d}",
                    "source_id": row.get("id"),
                    "question": row["question"],
                    "candidate_document_ids": document_ids,
                    "all_relevant_sentence_keys": row.get(
                        "all_relevant_sentence_keys", []
                    ),
                    "relevance_score": row.get("relevance_score"),
                    "dataset_split": split_name,
                }
            )

        output_path = OUTPUT_DIR / f"{split_name}_queries.jsonl"
        write_jsonl(output_path, prepared_queries)

        split_summaries[split_name] = {
            "query_count": len(prepared_queries),
            "output_file": output_path.name,
        }

    corpus_rows = sorted(
        corpus.values(),
        key=lambda row: row["document_id"],
    )

    corpus_path = OUTPUT_DIR / "corpus.jsonl"
    write_jsonl(corpus_path, corpus_rows)

    summary = {
        "dataset": DATASET_NAME,
        "config": DATASET_CONFIG,
        "unique_document_count": len(corpus_rows),
        "splits": split_summaries,
        "corpus_file": corpus_path.name,
    }

    summary_path = OUTPUT_DIR / "dataset_summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)

    print("\nDataset preparation completed.")
    print(json.dumps(summary, indent=2))

    print("\nFirst corpus document preview:")
    if corpus_rows:
        print("Document ID:", corpus_rows[0]["document_id"])
        print(corpus_rows[0]["text"][:500])

    print("\nFirst test query preview:")
    test_query_path = OUTPUT_DIR / "test_queries.jsonl"

    with test_query_path.open("r", encoding="utf-8") as file:
        first_test_query = json.loads(file.readline())

    print(json.dumps(first_test_query, indent=2))


if __name__ == "__main__":
    main()
