# Resource-Aware Local-First Edge RAG Assistant

A Raspberry Pi 5 prototype for vehicle-manual support under intermittent connectivity.

The system performs hybrid retrieval and grounded answer generation locally on an edge device. When local assistance is insufficient and internet access is available, an optional Gemini Flash-Lite fallback can be used. The prototype also includes a local queue for unresolved requests, clarification handling, a Streamlit chatbot interface, retrieval benchmarks, and a resource-aware local-generation experiment.

## Research Question

**How do hybrid local retrieval and resource-aware local generation on a Raspberry Pi 5 affect retrieval quality, response time, and resource usage for vehicle-manual support in intermittent-connectivity settings?**

## Architecture

```text
Vehicle-manual question
        ↓
Dense query embedding + BM25 sparse query
        ↓
Local Qdrant Edge knowledge base
Dense vector index + BM25 sparse index
        ↓
Dense ranked results + sparse ranked results
        ↓
Reciprocal Rank Fusion (RRF)
        ↓
Top-3 local passages
        ↓
Local Qwen3-0.6B-Q8_0 grounded answer
        ↓
Is the local answer sufficient?
   ├── Yes → return local answer
   └── No
        ↓
   Optional Gemini 2.5 Flash-Lite fallback
        ├── resolved → return remote answer
        ├── clarification required → ask follow-up question
        ├── unavailable → queue locally and retry later
        └── out of scope → archive after review
```

## Core Technologies

* **Edge device:** Raspberry Pi 5
* **Local database:** Qdrant Edge embedded shard
* **Dense embedding model:** `BAAI/bge-small-en-v1.5`
* **Sparse retrieval:** BM25
* **Fusion method:** Reciprocal Rank Fusion with `k=60`
* **Local LLM:** `Qwen3-0.6B-Q8_0`
* **Local inference runtime:** `llama.cpp`
* **Optional remote fallback:** Gemini 2.5 Flash-Lite
* **Demo interface:** Streamlit
* **Evaluation dataset:** DelucionQA subset of RAGBench

## Retrieval Results

The retrieval benchmark evaluated 183 annotated queries from the DelucionQA test split.

| Method     |    Hit@1 |    Hit@3 |    Hit@5 |      MRR | Mean latency |
| ---------- | -------: | -------: | -------: | -------: | -----------: |
| Dense only | 0.683060 | 0.918033 | 0.950820 | 0.794353 |    18.463 ms |
| BM25 only  | 0.551913 | 0.748634 | 0.846995 | 0.662842 |     0.098 ms |
| Hybrid RRF | 0.721311 | 0.896175 | 0.945355 | 0.809836 |    19.904 ms |

Hybrid RRF achieved the highest Hit@1 and MRR values, while dense-only retrieval remained slightly stronger at deeper ranks.

## Resource-Aware Local Generation

Local answer generation was the dominant response-time bottleneck. A controlled experiment compared two profiles while preserving the same retrieved context, prompt structure, model, sampling settings, and four-thread CPU allocation.

| Metric                        |    Baseline | Output-limited |
| ----------------------------- | ----------: | -------------: |
| Maximum output tokens         |         180 |             96 |
| Mean generation latency       |    25.009 s |        6.449 s |
| Median generation latency     |    24.699 s |        2.560 s |
| P95 generation latency        |    36.640 s |       16.655 s |
| Mean CPU time                 |    88.316 s |       21.521 s |
| Peak RSS memory               | 2767.391 MB |    2849.875 MB |
| In-scope answer rate          |       50.0% |          50.0% |
| Out-of-scope refusal accuracy |        100% |           100% |

Reducing the output-token cap from `180` to `96` lowered mean generation latency by approximately **74.2%** and mean CPU time by approximately **75.6%**. Direct battery-energy consumption was not measured; latency and CPU time are treated as resource-use proxies.

## Repository Structure

```text
app/
├── local_assistant.py
├── local_first_assistant.py
├── streamlit_chatbot.py
├── generation_comparison_panel.py
└── resource_optimization_panel.py

scripts/
├── prepare_delucionqa.py
├── ingest_delucionqa.py
├── build_test_relevance.py
├── benchmark_hybrid_retrieval.py
├── benchmark_retrieval_ablation.py
├── run_generation_comparison.py
├── benchmark_local_generation_profiles.py
├── summarize_local_first_workflow.py
└── summarize_local_llm_metrics.py

docs/
└── results/
    ├── indexing_stats.json
    ├── retrieval_ablation_summary.json
    ├── hybrid_retrieval_summary.json
    └── local_generation_profile_summary.json
```

## Setup

### 1. Create a Python virtual environment

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 2. Prepare the local model directory

The GGUF model and `llama.cpp` build should remain outside the Git repository. In this implementation, they are stored on an SSD mounted at:

```text
/srv/nfs/edge-rag-local-llm
```

Expected local model path:

```text
/srv/nfs/edge-rag-local-llm/models/Qwen3-0.6B-Q8_0.gguf
```

### 3. Start the local Qwen server

```bash
cd /srv/nfs/edge-rag-local-llm

./llama.cpp/build/bin/llama-server \
  -m models/Qwen3-0.6B-Q8_0.gguf \
  --host 127.0.0.1 \
  --port 18080 \
  --jinja \
  -c 2048 \
  -np 1 \
  --threads 4 \
  --threads-batch 4
```

### 4. Configure the optional Gemini fallback

Open a second terminal:

```bash
cd "$HOME/edge-rag-maintenance"
source .venv/bin/activate

read -s -p "Paste GEMINI_API_KEY: " GEMINI_API_KEY
echo
export GEMINI_API_KEY

export GEMINI_MODEL="gemini-2.5-flash-lite"
unset SIMULATE_REMOTE_UNAVAILABLE
```

Do not store the API key in source code or commit it to GitHub.

### 5. Start the Streamlit chatbot

```bash
streamlit run \
  app/streamlit_chatbot.py \
  --server.address 127.0.0.1 \
  --server.port 18501
```

Open:

```text
http://127.0.0.1:18501
```

## Rebuild the Local Knowledge Base

Dataset files are intentionally excluded from the Git repository. Download and use the DelucionQA subset of RAGBench according to its dataset terms.

Run:

```bash
python scripts/prepare_delucionqa.py
python scripts/ingest_delucionqa.py
python scripts/build_test_relevance.py
```

## Run Retrieval Evaluation

### Hybrid retrieval benchmark

```bash
python scripts/benchmark_hybrid_retrieval.py
```

### Retrieval ablation

```bash
python scripts/benchmark_retrieval_ablation.py
```

## Run Resource-Aware Generation Evaluation

Keep `llama-server` running before executing the following commands.

```bash
python scripts/benchmark_local_generation_profiles.py \
  --profile baseline

python scripts/benchmark_local_generation_profiles.py \
  --profile output_limited
```

## Important Runtime Rule

Only one process should open the embedded Qdrant Edge shard at a time.

Run only one of these at a time:

```text
Streamlit chatbot
OR
CLI assistant
OR
retrieval benchmark
```

The separate `llama-server` process can remain running.

## Security Notes

The following files must not be committed:

* Gemini API keys
* `.env` files
* GGUF model files
* local `llama.cpp` builds
* Qdrant Edge shard files
* raw datasets
* embedding caches
* escalation queue contents
* debug logs

## Limitations

* The evaluation uses one vehicle-manual benchmark subset.
* Direct battery-energy consumption was not measured.
* The local-generation experiment uses a small representative question set.
* The optional fallback depends on remote connectivity and API availability.
* A larger human-reviewed answer-quality evaluation is needed before safety-critical deployment.

## References

* RAGBench dataset: https://huggingface.co/datasets/galileo-ai/ragbench
* Qdrant Edge documentation: https://qdrant.tech/documentation/edge/
* FastEmbed documentation: https://qdrant.github.io/fastembed/
* Qwen3-0.6B GGUF model card: https://huggingface.co/Qwen/Qwen3-0.6B-GGUF
* llama.cpp: https://github.com/ggml-org/llama.cpp

## Author

Ajay Somaiya
