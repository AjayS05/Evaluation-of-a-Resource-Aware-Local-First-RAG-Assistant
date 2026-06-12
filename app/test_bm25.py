from pathlib import Path
import shutil

from qdrant_edge import (
    Bm25,
    Bm25Config,
    EdgeConfig,
    EdgeShard,
    EdgeSparseVectorParams,
    Modifier,
    Point,
    Query,
    QueryRequest,
    UpdateOperation,
)

SHARD_DIRECTORY = Path("data/qdrant-edge/bm25-test")

# Remove only the disposable database created by this test script.
if SHARD_DIRECTORY.exists():
    shutil.rmtree(SHARD_DIRECTORY)

SHARD_DIRECTORY.mkdir(parents=True, exist_ok=True)

config = EdgeConfig(
    sparse_vectors={
        "text": EdgeSparseVectorParams(modifier=Modifier.Idf)
    }
)

shard = EdgeShard.create(str(SHARD_DIRECTORY), config)

bm25 = Bm25(Bm25Config(language="english"))

documents = [
    {
        "id": 1,
        "title": "Fault code E17",
        "content": (
            "Fault code E17 indicates low inlet pressure. "
            "Inspect the inlet valve, filter, and inlet pipe for blockages or leaks."
        ),
    },
    {
        "id": 2,
        "title": "Pump overheating",
        "content": (
            "If the pump overheats after startup, inspect the cooling path, "
            "lubricant level, and motor ventilation."
        ),
    },
    {
        "id": 3,
        "title": "Excessive vibration",
        "content": (
            "Excessive vibration may be caused by misalignment, loose mounting bolts, "
            "bearing wear, or cavitation."
        ),
    },
]

points = [
    Point(
        document["id"],
        {"text": bm25.embed_document(document["content"])},
        {
            "title": document["title"],
            "content": document["content"],
        },
    )
    for document in documents
]

shard.update(UpdateOperation.upsert_points(points))
shard.optimize()

query_text = "What does fault code E17 mean?"

results = shard.query(
    QueryRequest(
        query=Query.Nearest(
            bm25.embed_query(query_text),
            using="text",
        ),
        limit=3,
        with_payload=True,
    )
)

print("\nQuery:", query_text)
print("\nRetrieved results:")

for index, result in enumerate(results, start=1):
    print(f"\n{index}. Score: {result.score:.4f}")
    print("   Title:", result.payload["title"])
    print("   Content:", result.payload["content"])

shard.close()
