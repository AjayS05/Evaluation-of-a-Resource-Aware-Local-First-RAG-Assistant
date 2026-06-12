from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIRECTORY = (
    PROJECT_ROOT / "data" / "results"
)

SUMMARY_PATH = (
    RESULTS_DIRECTORY
    / "local_generation_profile_summary.json"
)


def load_json(
    path: Path,
) -> dict[str, Any]:
    if not path.exists():
        return {}

    with path.open(
        "r",
        encoding="utf-8",
    ) as file:
        return json.load(file)


def percentage_reduction(
    baseline: float | None,
    optimized: float | None,
) -> float | None:
    if (
        baseline is None
        or optimized is None
        or baseline == 0
    ):
        return None

    return round(
        (
            (
                float(baseline)
                - float(optimized)
            )
            / float(baseline)
        )
        * 100,
        2,
    )


def formatted_reduction(
    value: float | None,
) -> str:
    if value is None:
        return "Not available"

    return f"{value:.2f}%"


def profile_by_name(
    profiles: list[dict[str, Any]],
    name: str,
) -> dict[str, Any]:
    for profile in profiles:
        if profile.get("profile") == name:
            return profile

    return {}


def render_resource_optimization() -> None:
    st.header(
        "Resource-Aware Local Generation"
    )

    st.caption(
        "Raspberry Pi 5 profile comparison for local "
        "Qwen answer generation. Retrieval configuration "
        "remained unchanged."
    )

    summary = load_json(
        SUMMARY_PATH
    )

    if not summary:
        st.warning(
            "Resource-profile summary is unavailable. "
            "Run `scripts/benchmark_local_generation_profiles.py`."
        )

        return

    profiles = summary.get(
        "profiles",
        [],
    )

    baseline = profile_by_name(
        profiles,
        "baseline",
    )

    optimized = profile_by_name(
        profiles,
        "output_limited",
    )

    if not baseline or not optimized:
        st.warning(
            "Both `baseline` and `output_limited` profiles "
            "must exist in the summary."
        )

        return

    latency_reduction = percentage_reduction(
        baseline.get(
            "mean_latency_ms"
        ),
        optimized.get(
            "mean_latency_ms"
        ),
    )

    cpu_reduction = percentage_reduction(
        baseline.get(
            "mean_cpu_time_seconds"
        ),
        optimized.get(
            "mean_cpu_time_seconds"
        ),
    )

    memory_change = percentage_reduction(
        baseline.get(
            "maximum_peak_rss_mb"
        ),
        optimized.get(
            "maximum_peak_rss_mb"
        ),
    )

    st.subheader(
        "Selected Optimization"
    )

    st.success(
        "The selected default mode keeps the same retrieved "
        "evidence and CPU allocation while reducing the "
        "maximum local answer length from 180 to 96 tokens."
    )

    col1, col2, col3, col4 = st.columns(
        4
    )

    col1.metric(
        "Mean latency reduction",
        formatted_reduction(
            latency_reduction
        ),
    )

    col2.metric(
        "Mean CPU-time reduction",
        formatted_reduction(
            cpu_reduction
        ),
    )

    col3.metric(
        "Baseline mean latency",
        (
            f"{float(baseline['mean_latency_ms']) / 1000:.3f} s"
        ),
    )

    col4.metric(
        "Optimized mean latency",
        (
            f"{float(optimized['mean_latency_ms']) / 1000:.3f} s"
        ),
    )

    st.subheader(
        "Baseline vs Output-Limited Profile"
    )

    comparison_table = pd.DataFrame(
        [
            {
                "Metric": "Maximum output tokens",
                "Baseline": 180,
                "Output-limited": 96,
                "Interpretation": (
                    "Only the output-length cap changed."
                ),
            },
            {
                "Metric": "Mean latency (s)",
                "Baseline": round(
                    float(
                        baseline[
                            "mean_latency_ms"
                        ]
                    )
                    / 1000,
                    3,
                ),
                "Output-limited": round(
                    float(
                        optimized[
                            "mean_latency_ms"
                        ]
                    )
                    / 1000,
                    3,
                ),
                "Interpretation": (
                    "Lower is better."
                ),
            },
            {
                "Metric": "Median latency (s)",
                "Baseline": round(
                    float(
                        baseline[
                            "median_latency_ms"
                        ]
                    )
                    / 1000,
                    3,
                ),
                "Output-limited": round(
                    float(
                        optimized[
                            "median_latency_ms"
                        ]
                    )
                    / 1000,
                    3,
                ),
                "Interpretation": (
                    "Typical response time."
                ),
            },
            {
                "Metric": "P95 latency (s)",
                "Baseline": round(
                    float(
                        baseline[
                            "p95_latency_ms"
                        ]
                    )
                    / 1000,
                    3,
                ),
                "Output-limited": round(
                    float(
                        optimized[
                            "p95_latency_ms"
                        ]
                    )
                    / 1000,
                    3,
                ),
                "Interpretation": (
                    "Slow-response behavior."
                ),
            },
            {
                "Metric": "Mean CPU time (s)",
                "Baseline": round(
                    float(
                        baseline[
                            "mean_cpu_time_seconds"
                        ]
                    ),
                    3,
                ),
                "Output-limited": round(
                    float(
                        optimized[
                            "mean_cpu_time_seconds"
                        ]
                    ),
                    3,
                ),
                "Interpretation": (
                    "Resource-use proxy."
                ),
            },
            {
                "Metric": "Peak RSS memory (MB)",
                "Baseline": round(
                    float(
                        baseline[
                            "maximum_peak_rss_mb"
                        ]
                    ),
                    3,
                ),
                "Output-limited": round(
                    float(
                        optimized[
                            "maximum_peak_rss_mb"
                        ]
                    ),
                    3,
                ),
                "Interpretation": (
                    "Memory did not improve materially."
                ),
            },
            {
                "Metric": "In-scope answer rate",
                "Baseline": (
                    f"{baseline['in_scope_answer_rate']}%"
                ),
                "Output-limited": (
                    f"{optimized['in_scope_answer_rate']}%"
                ),
                "Interpretation": (
                    "Measured behavior remained unchanged."
                ),
            },
            {
                "Metric": "Out-of-scope refusal accuracy",
                "Baseline": (
                    f"{baseline['out_of_scope_refusal_accuracy']}%"
                ),
                "Output-limited": (
                    f"{optimized['out_of_scope_refusal_accuracy']}%"
                ),
                "Interpretation": (
                    "Measured behavior remained unchanged."
                ),
            },
        ]
    )

    st.dataframe(
        comparison_table,
        use_container_width=True,
        hide_index=True,
    )

    st.subheader(
        "Latency Comparison"
    )

    latency_chart = pd.DataFrame(
        [
            {
                "Metric": "Mean",
                "Baseline": (
                    float(
                        baseline[
                            "mean_latency_ms"
                        ]
                    )
                    / 1000
                ),
                "Output-limited": (
                    float(
                        optimized[
                            "mean_latency_ms"
                        ]
                    )
                    / 1000
                ),
            },
            {
                "Metric": "Median",
                "Baseline": (
                    float(
                        baseline[
                            "median_latency_ms"
                        ]
                    )
                    / 1000
                ),
                "Output-limited": (
                    float(
                        optimized[
                            "median_latency_ms"
                        ]
                    )
                    / 1000
                ),
            },
            {
                "Metric": "P95",
                "Baseline": (
                    float(
                        baseline[
                            "p95_latency_ms"
                        ]
                    )
                    / 1000
                ),
                "Output-limited": (
                    float(
                        optimized[
                            "p95_latency_ms"
                        ]
                    )
                    / 1000
                ),
            },
        ]
    ).set_index(
        "Metric"
    )

    st.line_chart(
        latency_chart,
        use_container_width=True,
    )

    st.caption(
        "Latency is shown in seconds. Lower values are better."
    )

    st.subheader(
        "CPU-Time Comparison"
    )

    cpu_chart = pd.DataFrame(
        [
            {
                "Profile": "Baseline",
                "CPU time (s)": float(
                    baseline[
                        "mean_cpu_time_seconds"
                    ]
                ),
            },
            {
                "Profile": "Output-limited",
                "CPU time (s)": float(
                    optimized[
                        "mean_cpu_time_seconds"
                    ]
                ),
            },
        ]
    ).set_index(
        "Profile"
    )

    st.line_chart(
        cpu_chart,
        use_container_width=True,
    )

    st.subheader(
        "Interpretation"
    )

    st.markdown(
        f"""
        The local LLM was the dominant response-time bottleneck.
        Reducing only the maximum output length from **180** to
        **96** tokens lowered mean generation latency by
        **{formatted_reduction(latency_reduction)}** and mean
        CPU time by **{formatted_reduction(cpu_reduction)}**.

        The measured in-scope answer rate remained at
        **{optimized['in_scope_answer_rate']}%**, and the
        out-of-scope refusal accuracy remained at
        **{optimized['out_of_scope_refusal_accuracy']}%**.

        Peak RSS memory did not improve materially. The measured
        memory change was approximately
        **{formatted_reduction(memory_change)}**, where a negative
        value means memory increased slightly.
        """
    )

    st.warning(
        "Latency, CPU time, memory, temperature, and token counts "
        "are resource-use proxies. Direct battery-energy "
        "consumption was not measured with an external meter."
    )
