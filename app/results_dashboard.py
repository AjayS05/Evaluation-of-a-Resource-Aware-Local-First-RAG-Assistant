from __future__ import annotations

import json
from pathlib import Path
from statistics import mean
from typing import Any

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "data" / "results"

INDEXING_PATH = RESULTS_DIR / "indexing_stats.json"
ABLATION_PATH = RESULTS_DIR / "retrieval_ablation_summary.json"
HYBRID_PATH = RESULTS_DIR / "hybrid_retrieval_summary.json"
WORKFLOW_PATH = RESULTS_DIR / "local_first_workflow_summary.json"
LOCAL_LLM_PATH = RESULTS_DIR / "local_llm_metrics_summary.json"

REPEATED_RUNS_DIR = RESULTS_DIR / "hybrid_repeated_runs"


def load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}

    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def display_value(
    value: Any,
    digits: int = 3,
    suffix: str = "",
) -> str:
    if value is None:
        return "Not available"

    if isinstance(value, float):
        return f"{value:.{digits}f}{suffix}"

    return f"{value}{suffix}"


def load_repeated_hybrid_runs() -> list[dict[str, Any]]:
    if not REPEATED_RUNS_DIR.exists():
        return []

    rows: list[dict[str, Any]] = []

    for path in sorted(
        REPEATED_RUNS_DIR.glob(
            "hybrid_summary_run_*.json"
        )
    ):
        row = load_json(path)

        if row:
            rows.append(row)

    return rows


def repeated_mean(
    rows: list[dict[str, Any]],
    key: str,
) -> float | None:
    values = [
        float(row[key])
        for row in rows
        if row.get(key) is not None
    ]

    if not values:
        return None

    return mean(values)


st.set_page_config(
    page_title="Edge RAG Evaluation Dashboard",
    layout="wide",
)

st.title("Local-First Edge RAG Evaluation")
st.caption(
    "Raspberry Pi 5 prototype for resilient "
    "vehicle-manual support under intermittent connectivity"
)

indexing = load_json(INDEXING_PATH)
ablation = load_json(ABLATION_PATH)
hybrid = load_json(HYBRID_PATH)
workflow = load_json(WORKFLOW_PATH)
local_llm = load_json(LOCAL_LLM_PATH)
repeated_runs = load_repeated_hybrid_runs()

overview_tab, retrieval_tab, workflow_tab, llm_tab = st.tabs(
    [
        "Overview",
        "Retrieval Evaluation",
        "Local-First Workflow",
        "Local LLM",
    ]
)


with overview_tab:
    st.header("Prototype Overview")

    st.markdown(
        """
        **Architecture**

        Vehicle-manual question → local Qdrant Edge retrieval →
        local Qwen answer → Gemini fallback when needed →
        local queue when remote fallback is unavailable
        """
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Indexed passages",
        display_value(
            indexing.get("document_count")
        ),
    )

    col2.metric(
        "Embedding dimension",
        display_value(
            indexing.get("vector_dimension")
        ),
    )

    col3.metric(
        "Indexing duration",
        display_value(
            indexing.get(
                "indexing_time_seconds"
            ),
            suffix=" s",
        ),
    )

    col4.metric(
        "Memory after indexing",
        display_value(
            indexing.get(
                "process_memory_mb_after_indexing"
            ),
            suffix=" MB",
        ),
    )

    st.subheader("Frozen Hybrid Baseline")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Mean Hit@1",
        display_value(
            repeated_mean(
                repeated_runs,
                "annotated_hit_at_1",
            ),
            digits=6,
        ),
    )

    col2.metric(
        "Mean Hit@3",
        display_value(
            repeated_mean(
                repeated_runs,
                "annotated_hit_at_3",
            ),
            digits=6,
        ),
    )

    col3.metric(
        "Mean Hit@5",
        display_value(
            repeated_mean(
                repeated_runs,
                "annotated_hit_at_5",
            ),
            digits=6,
        ),
    )

    col4.metric(
        "Mean retrieval latency",
        display_value(
            repeated_mean(
                repeated_runs,
                "mean_retrieval_latency_ms",
            ),
            suffix=" ms",
        ),
    )

    st.info(
        "Retrieval benchmarks ran locally with zero "
        "external API calls."
    )


with retrieval_tab:
    st.header("Retrieval Ablation")

    ablation_rows = ablation.get(
        "results",
        [],
    )

    if ablation_rows:
        table = pd.DataFrame(
            ablation_rows
        ).rename(
            columns={
                "retrieval_method": "Method",
                "annotated_hit_at_1": "Hit@1",
                "annotated_hit_at_3": "Hit@3",
                "annotated_hit_at_5": "Hit@5",
                "mean_reciprocal_rank": "MRR",
                "mean_retrieval_latency_ms": (
                    "Mean latency (ms)"
                ),
                "p95_retrieval_latency_ms": (
                    "P95 latency (ms)"
                ),
            }
        )

        visible_columns = [
            "Method",
            "Hit@1",
            "Hit@3",
            "Hit@5",
            "MRR",
            "Mean latency (ms)",
            "P95 latency (ms)",
        ]

        st.dataframe(
            table[visible_columns],
            use_container_width=True,
            hide_index=True,
        )

        quality_chart = (
            table[
                [
                    "Method",
                    "Hit@1",
                    "Hit@3",
                    "Hit@5",
                    "MRR",
                ]
            ]
            .set_index("Method")
        )

        st.subheader("Retrieval Quality")
        st.bar_chart(
            quality_chart
        )

        latency_chart = (
            table[
                [
                    "Method",
                    "Mean latency (ms)",
                ]
            ]
            .set_index("Method")
        )

        st.subheader("Mean Retrieval Latency")
        st.bar_chart(
            latency_chart
        )

        st.markdown(
            """
            **Interpretation**

            Hybrid RRF provides the strongest top-ranked
            retrieval quality and MRR with only a small
            latency increase over dense retrieval.
            Dense-only retrieval remains slightly stronger
            at deeper ranks. BM25 is extremely fast but
            materially weaker in retrieval quality.
            """
        )

    else:
        st.warning(
            "Ablation summary is unavailable."
        )


with workflow_tab:
    st.header("Local-First Workflow")

    col1, col2, col3, col4 = st.columns(4)

    outcome_counts = workflow.get(
        "outcome_counts",
        {},
    )

    col1.metric(
        "Resolved locally",
        display_value(
            outcome_counts.get(
                "resolved_locally",
                0,
            )
        ),
    )

    col2.metric(
        "Queued during outage",
        display_value(
            outcome_counts.get(
                "queued_for_later_escalation",
                0,
            )
        ),
    )

    col3.metric(
        "Immediate remote resolutions",
        display_value(
            outcome_counts.get(
                "resolved_by_remote_fallback",
                0,
            )
        ),
    )

    col4.metric(
        "Pending after recovery",
        display_value(
            workflow.get(
                "current_pending_queue_size",
                0,
            )
        ),
    )

    st.subheader("Workflow Evidence")

    capabilities = workflow.get(
        "observed_capabilities",
        {},
    )

    capability_rows = [
        {
            "Capability": key.replace(
                "_",
                " ",
            ).title(),
            "Observed": bool(value),
        }
        for key, value in capabilities.items()
    ]

    st.dataframe(
        pd.DataFrame(
            capability_rows
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.metric(
        "Mean remote fallback latency",
        display_value(
            workflow.get(
                "mean_remote_fallback_latency_ms"
            ),
            suffix=" ms",
        ),
    )

    st.caption(
        "Remote unavailability was simulated at application "
        "level without modifying Wi-Fi, routing, firewall "
        "rules, Docker, or system services."
    )


with llm_tab:
    st.header("Local Qwen Generation")

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Local responses",
        display_value(
            local_llm.get(
                "local_llm_response_count"
            )
        ),
    )

    col2.metric(
        "Refusal responses",
        display_value(
            local_llm.get(
                "refusal_response_count"
            )
        ),
    )

    col3.metric(
        "Median generation latency",
        display_value(
            local_llm.get(
                "median_generation_latency_ms"
            ),
            suffix=" ms",
        ),
    )

    col4.metric(
        "Maximum generation latency",
        display_value(
            local_llm.get(
                "maximum_generation_latency_ms"
            ),
            suffix=" ms",
        ),
    )

    latency_rows = pd.DataFrame(
        [
            {
                "Metric": "Minimum",
                "Latency (ms)": local_llm.get(
                    "minimum_generation_latency_ms"
                ),
            },
            {
                "Metric": "Median",
                "Latency (ms)": local_llm.get(
                    "median_generation_latency_ms"
                ),
            },
            {
                "Metric": "Mean",
                "Latency (ms)": local_llm.get(
                    "mean_generation_latency_ms"
                ),
            },
            {
                "Metric": "P95",
                "Latency (ms)": local_llm.get(
                    "p95_generation_latency_ms"
                ),
            },
            {
                "Metric": "Maximum",
                "Latency (ms)": local_llm.get(
                    "maximum_generation_latency_ms"
                ),
            },
        ]
    ).set_index("Metric")

    st.subheader("Local Generation Latency")
    st.bar_chart(
        latency_rows
    )

    st.markdown(
        """
        **Interpretation**

        The local Qwen model preserves grounded answer
        generation during remote unavailability, but local
        CPU generation is much slower than retrieval.
        The local model is a resilience layer rather than
        a replacement for a larger remote model.
        """
    )
