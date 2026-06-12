from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from datasets import load_dataset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = PROJECT_ROOT / "data" / "hf-cache"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "delucionqa"

CORPUS_PATH = PROCESSED_DIR / "corpus.jsonl"
OUTPUT_PATH = PROCESSED_DIR / "test_relevance.jsonl"
SUMMARY_PATH = PROCESSED_DIR / "test_relevance_summary.json"

DATASET_NAME = "rungalileo/ragbench"
DATASET_CONFIG = "delucionqa"
DATASET_SPLIT = "test"


def create_document_id(text: str) -> str:
    """Create the same stable ID used during corpus preparation."""
    digest = hashlib.sha256(text.strip().encode("utf-8")).hexdigest()
    return f"doc_{digest[:16]}"


def load_corpus_ids() -> set[str]:
    if not CORPUS_PATH.exists():
        raise FileNotFoundError(
            f"Missing corpus: {CORPUS_PATH}\n"
            "Run scripts/prepare_delucionqa.py first."
        )

    corpus_ids: set[str] = set()

    with CORPUS_PATH.open("r", encoding="utf-8") as file:
        for line in file:
            line = line.strip()

            if not line:
                continue

            row = json.loads(line)
            corpus_ids.add(row["document_id"])

    return corpus_ids


def document_index_from_sentence_key(sentence_key: str) -> int | None:
    """
    Convert a RAGBench sentence key such as '0a' or '12b'
    into the index of the corresponding context document.
    """
    match = re.match(r"^(\d+)", str(sentence_key))

    if not match:
        return None

    return int(match.group(1))


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    print("Loading local corpus IDs...")
    corpus_ids = load_corpus_ids()

    print("Local corpus documents:", len(corpus_ids))
    print("Loading RAGBench DelucionQA test split...")

    dataset = load_dataset(
        DATASET_NAME,
        DATASET_CONFIG,
        split=DATASET_SPLIT,
        cache_dir=str(CACHE_DIR),
    )

    prepared_rows: list[dict[str, Any]] = []

    answerable_count = 0
    no_annotated_relevance_count = 0
    missing_from_corpus_count = 0

    for row_index, row in enumerate(dataset):
        query_id = f"test_{row_index:04d}"
        documents = [str(text).strip() for text in row["documents"]]

        candidate_document_ids = [
            create_document_id(document)
            for document in documents
            if document
        ]

        relevant_sentence_keys = row.get("all_relevant_sentence_keys", []) or []

        relevant_document_indexes: set[int] = set()

        for sentence_key in relevant_sentence_keys:
            document_index = document_index_from_sentence_key(sentence_key)

            if document_index is None:
                continue

            if 0 <= document_index < len(documents):
                relevant_document_indexes.add(document_index)

        relevant_document_ids = sorted(
            {
                create_document_id(documents[index])
                for index in relevant_document_indexes
                if documents[index]
            }
        )

        missing_ids = [
            document_id
            for document_id in relevant_document_ids
            if document_id not in corpus_ids
        ]

        if missing_ids:
            missing_from_corpus_count += len(missing_ids)

        has_annotated_relevance = bool(relevant_document_ids)

        if has_annotated_relevance:
            answerable_count += 1
        else:
            no_annotated_relevance_count += 1

        prepared_rows.append(
            {
                "query_id": query_id,
                "question": row["question"],
                "candidate_document_ids": candidate_document_ids,
                "relevant_document_ids": relevant_document_ids,
                "relevant_sentence_keys": relevant_sentence_keys,
                "has_annotated_relevance": has_annotated_relevance,
            }
        )

    write_jsonl(OUTPUT_PATH, prepared_rows)

    summary = {
        "dataset": DATASET_NAME,
        "config": DATASET_CONFIG,
        "split": DATASET_SPLIT,
        "test_query_count": len(prepared_rows),
        "queries_with_annotated_relevance": answerable_count,
        "queries_without_annotated_relevance": no_annotated_relevance_count,
        "relevant_documents_missing_from_local_corpus": missing_from_corpus_count,
        "output_file": OUTPUT_PATH.name,
    }

    with SUMMARY_PATH.open("w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)

    print("\nRelevance mapping completed.")
    print(json.dumps(summary, indent=2))

    print("\nFirst mapped test query:")
    print(json.dumps(prepared_rows[0], indent=2)[:3000])

    if missing_from_corpus_count:
        raise RuntimeError(
            "\nSome labelled relevant documents are absent from the local corpus. "
            "Do not run the benchmark until the corpus preparation is corrected."
        )


if __name__ == "__main__":
    main()
