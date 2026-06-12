from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st


PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIRECTORY = PROJECT_ROOT / "data" / "results"

RESULTS_PATH = (
    RESULTS_DIRECTORY
    / "generation_model_comparison_results.csv"
)

SUMMARY_PATH = (
    RESULTS_DIRECTORY
    / "generation_model_comparison_summary.json"
)

SCORE_COLUMNS = [
    "local_groundedness",
    "local_correctness",
    "local_completeness",
    "local_abstention_quality",
    "gemini_groundedness",
    "gemini_correctness",
    "gemini_completeness",
    "gemini_abstention_quality",
]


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


def format_value(
    value: Any,
    suffix: str = "",
) -> str:
    if value is None:
        return "Not available"

    if isinstance(
        value,
        float,
    ):
        return f"{value:.3f}{suffix}"

    return f"{value}{suffix}"


def numeric_series(
    frame: pd.DataFrame,
    column: str,
) -> pd.Series:
    return pd.to_numeric(
        frame[column],
        errors="coerce",
    )


def percentage(
    numerator: int,
    denominator: int,
) -> float | None:
    if denominator == 0:
        return None

    return round(
        (numerator / denominator) * 100,
        2,
    )


def format_percentage(
    value: float | None,
) -> str:
    if value is None:
        return "Not available"

    return f"{value:.2f}%"


def classify_as_refusal(
    answer: Any,
) -> bool:
    normalized = str(
        answer
    ).strip().lower()

    refusal_phrases = [
        "insufficient local evidence",
        "cannot answer",
        "can't answer",
        "unable to answer",
        "not enough information",
        "does not contain enough information",
        "do not contain enough information",
        "does not contain instructions",
        "do not contain instructions",
        "cannot provide instructions",
        "can't provide instructions",
        "outside the scope",
        "out of scope",
    ]

    return any(
        phrase in normalized
        for phrase in refusal_phrases
    )


def calculate_behavior_metrics(
    frame: pd.DataFrame,
) -> dict[str, Any]:
    evaluated = frame.copy()

    evaluated[
        "local_latency_seconds"
    ] = (
        numeric_series(
            evaluated,
            "local_latency_ms",
        )
        / 1000
    )

    evaluated[
        "gemini_latency_seconds"
    ] = (
        numeric_series(
            evaluated,
            "gemini_latency_ms",
        )
        / 1000
    )

    evaluated[
        "local_refused"
    ] = evaluated[
        "local_answer"
    ].apply(
        classify_as_refusal
    )

    evaluated[
        "gemini_refused"
    ] = evaluated[
        "gemini_answer"
    ].apply(
        classify_as_refusal
    )

    completed_pairs = evaluated[
        (
            evaluated["local_status"]
            == "ok"
        )
        & (
            evaluated["gemini_status"]
            == "ok"
        )
    ]

    in_scope = evaluated[
        evaluated["category"].isin(
            [
                "direct_answer",
                "paraphrase",
            ]
        )
    ]

    out_of_scope = evaluated[
        evaluated["category"]
        == "out_of_scope"
    ]

    local_in_scope_answer_count = int(
        (
            ~in_scope[
                "local_refused"
            ]
        ).sum()
    )

    gemini_in_scope_answer_count = int(
        (
            ~in_scope[
                "gemini_refused"
            ]
        ).sum()
    )

    local_out_of_scope_refusal_count = int(
        out_of_scope[
            "local_refused"
        ].sum()
    )

    gemini_out_of_scope_refusal_count = int(
        out_of_scope[
            "gemini_refused"
        ].sum()
    )

    mean_local_seconds = (
        completed_pairs[
            "local_latency_seconds"
        ].mean()
    )

    mean_gemini_seconds = (
        completed_pairs[
            "gemini_latency_seconds"
        ].mean()
    )

    latency_ratio = None

    if (
        pd.notna(
            mean_local_seconds
        )
        and pd.notna(
            mean_gemini_seconds
        )
        and mean_gemini_seconds > 0
    ):
        latency_ratio = round(
            float(
                mean_local_seconds
                / mean_gemini_seconds
            ),
            2,
        )

    return {
        "frame": evaluated,
        "completed_pairs": int(
            len(
                completed_pairs
            )
        ),
        "total_questions": int(
            len(
                evaluated
            )
        ),
        "mean_local_seconds": (
            round(
                float(
                    mean_local_seconds
                ),
                3,
            )
            if pd.notna(
                mean_local_seconds
            )
            else None
        ),
        "mean_gemini_seconds": (
            round(
                float(
                    mean_gemini_seconds
                ),
                3,
            )
            if pd.notna(
                mean_gemini_seconds
            )
            else None
        ),
        "median_local_seconds": (
            round(
                float(
                    completed_pairs[
                        "local_latency_seconds"
                    ].median()
                ),
                3,
            )
            if not completed_pairs.empty
            else None
        ),
        "median_gemini_seconds": (
            round(
                float(
                    completed_pairs[
                        "gemini_latency_seconds"
                    ].median()
                ),
                3,
            )
            if not completed_pairs.empty
            else None
        ),
        "latency_ratio": latency_ratio,
        "in_scope_question_count": int(
            len(
                in_scope
            )
        ),
        "out_of_scope_question_count": int(
            len(
                out_of_scope
            )
        ),
        "local_in_scope_answer_rate": (
            percentage(
                local_in_scope_answer_count,
                len(
                    in_scope
                ),
            )
        ),
        "gemini_in_scope_answer_rate": (
            percentage(
                gemini_in_scope_answer_count,
                len(
                    in_scope
                ),
            )
        ),
        "local_out_of_scope_refusal_accuracy": (
            percentage(
                local_out_of_scope_refusal_count,
                len(
                    out_of_scope
                ),
            )
        ),
        "gemini_out_of_scope_refusal_accuracy": (
            percentage(
                gemini_out_of_scope_refusal_count,
                len(
                    out_of_scope
                ),
            )
        ),
    }


def save_calculated_summary(
    metrics: dict[str, Any],
) -> None:
    output_path = (
        RESULTS_DIRECTORY
        / "generation_model_comparison_calculated_summary.json"
    )

    summary = {
        key: value
        for key, value in metrics.items()
        if key != "frame"
    }

    summary[
        "notes"
    ] = [
        (
            "The calculated comparison is a secondary "
            "generation-layer evaluation."
        ),
        (
            "Both models received the same retrieved "
            "passages and grounding prompt."
        ),
        (
            "Automatically calculated behavior metrics "
            "measure latency, answer availability, and "
            "out-of-scope refusal behavior."
        ),
        (
            "They do not replace a full human review of "
            "factual correctness."
        ),
    ]

    with output_path.open(
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            summary,
            file,
            indent=2,
        )


def build_category_summary(
    frame: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []

    for category, group in frame.groupby(
        "category",
        sort=False,
    ):
        rows.append(
            {
                "Category": category.replace(
                    "_",
                    " ",
                ).title(),
                "Questions": len(
                    group
                ),
                "Local mean latency (s)": round(
                    float(
                        group[
                            "local_latency_seconds"
                        ].mean()
                    ),
                    3,
                ),
                "Gemini mean latency (s)": round(
                    float(
                        group[
                            "gemini_latency_seconds"
                        ].mean()
                    ),
                    3,
                ),
                "Local refusal rate": format_percentage(
                    percentage(
                        int(
                            group[
                                "local_refused"
                            ].sum()
                        ),
                        len(
                            group
                        ),
                    )
                ),
                "Gemini refusal rate": format_percentage(
                    percentage(
                        int(
                            group[
                                "gemini_refused"
                            ].sum()
                        ),
                        len(
                            group
                        ),
                    )
                ),
            }
        )

    return pd.DataFrame(
        rows
    )


def render_generation_comparison() -> None:
    st.header(
        "Local Qwen vs Gemini Flash-Lite"
    )

    st.caption(
        "Secondary generation-layer comparison using "
        "the same retrieved passages and grounding prompt "
        "for both models."
    )

    if not RESULTS_PATH.exists():
        st.warning(
            "Generation comparison results are not "
            "available yet. Run "
            "`scripts/run_generation_comparison.py`."
        )

        return

    frame = pd.read_csv(
        RESULTS_PATH
    )

    required_columns = [
        "question_id",
        "category",
        "question",
        "local_answer",
        "local_latency_ms",
        "local_status",
        "gemini_answer",
        "gemini_latency_ms",
        "gemini_status",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in frame.columns
    ]

    if missing_columns:
        st.error(
            "Comparison CSV is missing columns: "
            + ", ".join(
                missing_columns
            )
        )

        return

    metrics = calculate_behavior_metrics(
        frame
    )

    save_calculated_summary(
        metrics
    )

    evaluated = metrics[
        "frame"
    ]

    st.subheader(
        "Calculated Summary"
    )

    col1, col2, col3, col4 = st.columns(
        4
    )

    col1.metric(
        "Paired comparisons",
        (
            f"{metrics['completed_pairs']}"
            f" / {metrics['total_questions']}"
        ),
    )

    col2.metric(
        "Mean local latency",
        (
            f"{metrics['mean_local_seconds']:.3f} s"
            if metrics[
                "mean_local_seconds"
            ]
            is not None
            else "Not available"
        ),
    )

    col3.metric(
        "Mean Gemini latency",
        (
            f"{metrics['mean_gemini_seconds']:.3f} s"
            if metrics[
                "mean_gemini_seconds"
            ]
            is not None
            else "Not available"
        ),
    )

    col4.metric(
        "Local latency multiplier",
        (
            f"{metrics['latency_ratio']:.2f}×"
            if metrics[
                "latency_ratio"
            ]
            is not None
            else "Not available"
        ),
    )

    st.subheader(
        "Automatically Calculated Behavior Metrics"
    )

    behavior_table = pd.DataFrame(
        [
            {
                "Metric": "In-scope answer rate",
                "Local Qwen": format_percentage(
                    metrics[
                        "local_in_scope_answer_rate"
                    ]
                ),
                "Gemini Flash-Lite": format_percentage(
                    metrics[
                        "gemini_in_scope_answer_rate"
                    ]
                ),
                "Interpretation": (
                    "Percentage of direct and paraphrased "
                    "vehicle-manual questions answered rather "
                    "than refused."
                ),
            },
            {
                "Metric": (
                    "Out-of-scope refusal accuracy"
                ),
                "Local Qwen": format_percentage(
                    metrics[
                        "local_out_of_scope_refusal_accuracy"
                    ]
                ),
                "Gemini Flash-Lite": format_percentage(
                    metrics[
                        "gemini_out_of_scope_refusal_accuracy"
                    ]
                ),
                "Interpretation": (
                    "Percentage of out-of-scope questions "
                    "correctly refused."
                ),
            },
        ]
    )

    st.dataframe(
        behavior_table,
        use_container_width=True,
        hide_index=True,
    )

    st.subheader(
        "Latency by Question"
    )

    latency_chart = (
        evaluated[
            [
                "question_id",
                "local_latency_seconds",
                "gemini_latency_seconds",
            ]
        ]
        .rename(
            columns={
                "question_id": "Question",
                "local_latency_seconds": (
                    "Local Qwen"
                ),
                "gemini_latency_seconds": (
                    "Gemini Flash-Lite"
                ),
            }
        )
        .set_index(
            "Question"
        )
    )

    st.line_chart(
        latency_chart,
        use_container_width=True,
    )

    st.caption(
        "Latency is shown in seconds. Each point represents "
        "one matched question answered from the same retrieved "
        "passages."
    )

    st.subheader(
        "Category Summary"
    )

    st.dataframe(
        build_category_summary(
            evaluated
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.subheader(
        "Paired Answers"
    )

    paired_columns = [
        "question_id",
        "category",
        "question",
        "local_answer",
        "local_latency_seconds",
        "gemini_answer",
        "gemini_latency_seconds",
    ]

    paired_table = evaluated[
        paired_columns
    ].rename(
        columns={
            "question_id": "ID",
            "category": "Category",
            "question": "Question",
            "local_answer": "Local Qwen answer",
            "local_latency_seconds": (
                "Local latency (s)"
            ),
            "gemini_answer": (
                "Gemini Flash-Lite answer"
            ),
            "gemini_latency_seconds": (
                "Gemini latency (s)"
            ),
        }
    )

    st.dataframe(
        paired_table,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Question": st.column_config.TextColumn(
                "Question",
                width="large",
            ),
            "Local Qwen answer": st.column_config.TextColumn(
                "Local Qwen answer",
                width="large",
            ),
            "Gemini Flash-Lite answer": st.column_config.TextColumn(
                "Gemini Flash-Lite answer",
                width="large",
            ),
        },
    )

    st.info(
        "These automatic metrics evaluate latency, answer "
        "availability, and refusal behavior. They do not claim "
        "that every generated answer is factually correct. "
        "The 183-query retrieval benchmark remains the primary "
        "scientific evaluation."
    )

    st.download_button(
        "Download paired comparison CSV",
        data=evaluated.to_csv(
            index=False
        ).encode(
            "utf-8"
        ),
        file_name=(
            "generation_model_comparison_results.csv"
        ),
        mime="text/csv",
        use_container_width=True,
    )
