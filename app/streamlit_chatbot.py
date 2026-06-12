from __future__ import annotations

import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from statistics import mean
from typing import Any

import pandas as pd
import streamlit as st
from fastembed import TextEmbedding
from qdrant_edge import Bm25, Bm25Config, EdgeShard


APP_DIRECTORY = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIRECTORY.parent
RESULTS_DIRECTORY = PROJECT_ROOT / "data" / "results"

# Import the existing working backend rather than duplicating it.
sys.path.insert(0, str(APP_DIRECTORY))

import local_first_assistant as backend  # noqa: E402
from generation_comparison_panel import (  # noqa: E402
    render_generation_comparison,
)
from resource_optimization_panel import (  # noqa: E402
    render_resource_optimization,
)


INDEXING_PATH = RESULTS_DIRECTORY / "indexing_stats.json"
ABLATION_PATH = RESULTS_DIRECTORY / "retrieval_ablation_summary.json"
HYBRID_PATH = RESULTS_DIRECTORY / "hybrid_retrieval_summary.json"
WORKFLOW_PATH = RESULTS_DIRECTORY / "local_first_workflow_summary.json"
LOCAL_LLM_PATH = RESULTS_DIRECTORY / "local_llm_metrics_summary.json"

REPEATED_RUNS_DIRECTORY = (
    RESULTS_DIRECTORY / "hybrid_repeated_runs"
)

DISMISSED_ESCALATIONS_PATH = (
    RESULTS_DIRECTORY / "dismissed_escalations.jsonl"
)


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


def add_message(
    role: str,
    content: str,
    *,
    source: str | None = None,
    passages: list[dict[str, Any]] | None = None,
    metrics: dict[str, Any] | None = None,
) -> None:
    st.session_state.messages.append(
        {
            "role": role,
            "content": content,
            "source": source,
            "passages": passages or [],
            "metrics": metrics or {},
        }
    )


def initialize_session_state() -> None:
    defaults = {
        "messages": [],
        "awaiting_local_decision": None,
        "awaiting_clarification": None,
        "last_sync_summary": None,
    }

    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


@st.cache_resource
def load_local_retrieval_resources() -> tuple[
    TextEmbedding,
    Bm25,
    EdgeShard,
]:
    dense_model = TextEmbedding(
        model_name=backend.LOCAL_MODEL_NAME,
        cache_dir=str(backend.MODELS_DIRECTORY),
        local_files_only=True,
    )

    bm25 = Bm25(
        Bm25Config(language="english")
    )

    shard = EdgeShard.load(
        str(backend.SHARD_DIRECTORY)
    )

    return dense_model, bm25, shard


def local_llm_status() -> tuple[bool, str]:
    try:
        with urllib.request.urlopen(
            "http://127.0.0.1:18080/health",
            timeout=1,
        ) as response:
            return (
                True,
                f"Ready: HTTP {response.status}",
            )

    except Exception as error:
        return False, str(error)


def log_query_outcome(
    *,
    question: str,
    retrieval_latency_ms: float,
    passages: list[dict[str, Any]],
    outcome: str,
    remote_latency_ms: float | str = "",
) -> None:
    backend.append_query_log(
        {
            "timestamp": backend.utc_now(),
            "question": question,
            "retrieval_latency_ms": round(
                retrieval_latency_ms,
                3,
            ),
            "results_returned": len(passages),
            "outcome": outcome,
            "remote_latency_ms": (
                round(remote_latency_ms, 3)
                if isinstance(
                    remote_latency_ms,
                    float,
                )
                else remote_latency_ms
            ),
        }
    )


def queue_unresolved_record(
    *,
    record: dict[str, Any],
    status: str,
    result: dict[str, str],
    retrieval_latency_ms: float,
    remote_latency_ms: float,
    outcome: str,
) -> None:
    record["status"] = status

    if result.get("follow_up_question"):
        record["follow_up_question"] = (
            result["follow_up_question"]
        )

    if result.get("error"):
        record["last_error"] = (
            result["error"][:500]
        )

    backend.append_jsonl(
        backend.ESCALATION_QUEUE_PATH,
        record,
    )

    log_query_outcome(
        question=str(record["question"]),
        retrieval_latency_ms=(
            retrieval_latency_ms
        ),
        passages=list(
            record.get("passages", [])
        ),
        outcome=outcome,
        remote_latency_ms=(
            remote_latency_ms
            if remote_latency_ms
            else ""
        ),
    )


def handle_remote_fallback(
    *,
    record: dict[str, Any],
    retrieval_latency_ms: float,
) -> None:
    status, result, remote_latency_ms = (
        backend.attempt_remote_resolution(
            record
        )
    )

    if status == "resolved":
        log_query_outcome(
            question=str(record["question"]),
            retrieval_latency_ms=(
                retrieval_latency_ms
            ),
            passages=list(
                record.get("passages", [])
            ),
            outcome=(
                "resolved_by_remote_fallback"
            ),
            remote_latency_ms=remote_latency_ms,
        )

        add_message(
            "assistant",
            result.get(
                "answer",
                "Remote fallback completed.",
            ),
            source="Gemini remote fallback",
            metrics={
                "Remote fallback latency": (
                    f"{remote_latency_ms:.2f} ms"
                )
            },
        )

        return

    if status == "needs_clarification":
        follow_up_question = result.get(
            "follow_up_question",
            "Please provide additional details.",
        )

        st.session_state.awaiting_clarification = {
            "record": record,
            "retrieval_latency_ms": (
                retrieval_latency_ms
            ),
            "remote_latency_ms": (
                remote_latency_ms
            ),
            "clarification_question": (
                follow_up_question
            ),
        }

        add_message(
            "assistant",
            follow_up_question,
            source="Gemini clarification request",
            metrics={
                "Remote fallback latency": (
                    f"{remote_latency_ms:.2f} ms"
                )
            },
        )

        return

    outcome_by_status = {
        "unable_to_answer": (
            "queued_for_manual_review"
        ),
        "unavailable": (
            "queued_for_later_escalation"
        ),
    }

    queue_unresolved_record(
        record=record,
        status=status,
        result=result,
        retrieval_latency_ms=(
            retrieval_latency_ms
        ),
        remote_latency_ms=remote_latency_ms,
        outcome=outcome_by_status.get(
            status,
            "queued_for_later_escalation",
        ),
    )

    if status == "unable_to_answer":
        message = (
            "The remote fallback could not answer "
            "this request safely. It has been queued "
            "for manual review."
        )
    else:
        message = (
            "Remote fallback is currently unavailable. "
            "The request has been queued locally for "
            "later synchronization."
        )

    add_message(
        "assistant",
        message,
        source="Local escalation queue",
    )


def process_new_question(
    question: str,
    dense_model: TextEmbedding,
    bm25: Bm25,
    shard: EdgeShard,
) -> None:
    add_message(
        "user",
        question,
    )

    with st.spinner(
        "Searching the local vehicle-manual knowledge base..."
    ):
        passages, retrieval_latency_ms = (
            backend.retrieve(
                shard=shard,
                dense_model=dense_model,
                bm25=bm25,
                question=question,
            )
        )

    try:
        with st.spinner(
            "Generating a grounded answer locally on Raspberry Pi 5..."
        ):
            local_answer, local_generation_ms = (
                backend.call_local_llm(
                    question=question,
                    passages=passages,
                )
            )

        source = "Local Qwen3-0.6B on Raspberry Pi 5"

    except Exception as error:
        local_answer = (
            "Local LLM generation is currently "
            f"unavailable: {error}"
        )

        local_generation_ms = None
        source = "Local LLM unavailable"

    metrics: dict[str, Any] = {
        "Local retrieval latency": (
            f"{retrieval_latency_ms:.2f} ms"
        )
    }

    if local_generation_ms is not None:
        metrics[
            "Local generation latency"
        ] = f"{local_generation_ms:.2f} ms"

    add_message(
        "assistant",
        local_answer,
        source=source,
        passages=passages,
        metrics=metrics,
    )

    st.session_state.awaiting_local_decision = {
        "question": question,
        "passages": passages,
        "retrieval_latency_ms": (
            retrieval_latency_ms
        ),
    }


def process_clarification_reply(
    clarification_answer: str,
) -> None:
    state = (
        st.session_state.awaiting_clarification
    )

    if not state:
        return

    add_message(
        "user",
        clarification_answer,
    )

    record = state["record"]

    (
        status,
        result,
        second_remote_latency_ms,
    ) = backend.attempt_remote_resolution(
        record=record,
        clarification_question=state[
            "clarification_question"
        ],
        clarification_answer=(
            clarification_answer
        ),
    )

    total_remote_latency_ms = (
        float(state["remote_latency_ms"])
        + float(second_remote_latency_ms)
    )

    if status == "resolved":
        log_query_outcome(
            question=str(record["question"]),
            retrieval_latency_ms=float(
                state["retrieval_latency_ms"]
            ),
            passages=list(
                record.get("passages", [])
            ),
            outcome=(
                "resolved_by_remote_fallback"
            ),
            remote_latency_ms=(
                total_remote_latency_ms
            ),
        )

        add_message(
            "assistant",
            result.get(
                "answer",
                "Remote fallback completed.",
            ),
            source=(
                "Gemini remote fallback after clarification"
            ),
            metrics={
                "Total remote latency": (
                    f"{total_remote_latency_ms:.2f} ms"
                )
            },
        )

    else:
        record["clarification_question"] = (
            state["clarification_question"]
        )

        record["clarification_answer"] = (
            clarification_answer
        )

        if status == "needs_clarification":
            outcome = (
                "queued_for_user_clarification"
            )

            message = (
                "The request still needs additional "
                "clarification after one follow-up. "
                "It has been queued for review."
            )

        elif status == "unable_to_answer":
            outcome = (
                "queued_for_manual_review"
            )

            message = (
                "The remote fallback could not answer "
                "this request safely. It has been queued "
                "for manual review."
            )

        else:
            outcome = (
                "queued_for_later_escalation"
            )

            message = (
                "Remote fallback is unavailable. "
                "The request has been queued locally."
            )

        queue_unresolved_record(
            record=record,
            status=status,
            result=result,
            retrieval_latency_ms=float(
                state["retrieval_latency_ms"]
            ),
            remote_latency_ms=(
                total_remote_latency_ms
            ),
            outcome=outcome,
        )

        add_message(
            "assistant",
            message,
            source="Local escalation queue",
        )

    st.session_state.awaiting_clarification = (
        None
    )


def sync_pending_escalations() -> dict[str, int]:
    rows = backend.load_jsonl(
        backend.ESCALATION_QUEUE_PATH
    )

    if not rows:
        add_message(
            "assistant",
            "There are no queued escalations to synchronize.",
            source="Local escalation queue",
        )

        return {
            "processed": 0,
            "resolved": 0,
            "remaining": 0,
        }

    remaining_rows: list[dict[str, Any]] = []
    resolved_count = 0

    for row in rows:
        question = str(
            row.get(
                "question",
                "Unknown queued question",
            )
        )

        if row.get("status") == "unable_to_answer":
            remaining_rows.append(row)

            add_message(
                "assistant",
                (
                    "**Queued request requires manual review**\n\n"
                    f"Original question: {question}\n\n"
                    "The remote fallback previously determined "
                    "that this request could not be answered safely. "
                    "Automatic synchronization will not retry it."
                ),
                source="Local escalation queue",
            )

            continue

        if (
            row.get("status")
            == "needs_clarification"
            and not row.get(
                "clarification_answer"
            )
        ):
            remaining_rows.append(row)

            follow_up_question = row.get(
                "follow_up_question",
                "Additional information is required.",
            )

            add_message(
                "assistant",
                (
                    "**Queued request still needs clarification**\n\n"
                    f"Original question: {question}\n\n"
                    f"Required clarification: {follow_up_question}"
                ),
                source="Local escalation queue",
            )

            continue

        (
            status,
            result,
            remote_latency_ms,
        ) = backend.attempt_remote_resolution(
            record=row,
            clarification_question=row.get(
                "clarification_question"
            ),
            clarification_answer=row.get(
                "clarification_answer"
            ),
        )

        if status == "resolved":
            resolved_count += 1

            add_message(
                "assistant",
                (
                    "**Queued request synchronized successfully**\n\n"
                    f"Original question: {question}\n\n"
                    f"{result.get('answer', 'Remote fallback completed.')}"
                ),
                source="Gemini remote fallback after synchronization",
                metrics={
                    "Remote fallback latency": (
                        f"{remote_latency_ms:.2f} ms"
                    )
                },
            )

            continue

        row["status"] = status

        if result.get("follow_up_question"):
            row["follow_up_question"] = (
                result["follow_up_question"]
            )

        if result.get("error"):
            row["last_error"] = (
                result["error"][:500]
            )

        remaining_rows.append(row)

        if status == "needs_clarification":
            message = (
                "**Queued request still needs clarification**\n\n"
                f"Original question: {question}\n\n"
                "Required clarification: "
                f"{result.get('follow_up_question', 'Additional information is required.')}"
            )

        elif status == "unable_to_answer":
            message = (
                "**Queued request could not be resolved remotely**\n\n"
                f"Original question: {question}\n\n"
                f"{result.get('answer', 'The request remains queued for manual review.')}"
            )

        else:
            message = (
                "**Queued request remains pending**\n\n"
                f"Original question: {question}\n\n"
                "Remote fallback is still unavailable. "
                "The request remains stored locally."
            )

            if result.get("error"):
                message += (
                    "\n\nReason: "
                    f"{result['error']}"
                )

        add_message(
            "assistant",
            message,
            source="Local escalation queue",
            metrics={
                "Remote fallback latency": (
                    f"{remote_latency_ms:.2f} ms"
                )
                if remote_latency_ms
                else "Not available"
            },
        )

    backend.rewrite_jsonl(
        backend.ESCALATION_QUEUE_PATH,
        remaining_rows,
    )

    return {
        "processed": len(rows),
        "resolved": resolved_count,
        "remaining": len(remaining_rows),
    }


def render_chat_messages() -> None:
    for message_index, message in enumerate(
        st.session_state.messages
    ):
        with st.chat_message(
            message["role"]
        ):
            st.markdown(
                message["content"]
            )

            if message.get("source"):
                st.caption(
                    f"Source: {message['source']}"
                )

            metrics = message.get(
                "metrics",
                {},
            )

            if metrics:
                metric_text = " | ".join(
                    f"{key}: {value}"
                    for key, value
                    in metrics.items()
                )

                st.caption(metric_text)

            passages = message.get(
                "passages",
                [],
            )

            if passages:
                with st.expander(
                    "View retrieved local passages"
                ):
                    for rank, passage in enumerate(
                        passages,
                        start=1,
                    ):
                        st.markdown(
                            f"**Rank {rank} · "
                            f"{passage.get('document_id', 'unknown')}**"
                        )

                        st.caption(
                            "Fusion score: "
                            f"{float(passage.get('score', 0)):.6f}"
                        )

                        st.write(
                            str(
                                passage.get(
                                    "text",
                                    "",
                                )
                            )
                        )

                        if rank < len(passages):
                            st.divider()


def load_repeated_hybrid_runs() -> list[
    dict[str, Any]
]:
    if not REPEATED_RUNS_DIRECTORY.exists():
        return []

    return [
        load_json(path)
        for path in sorted(
            REPEATED_RUNS_DIRECTORY.glob(
                "hybrid_summary_run_*.json"
            )
        )
        if path.exists()
    ]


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


def render_results_overview() -> None:
    indexing = load_json(
        INDEXING_PATH
    )

    ablation = load_json(
        ABLATION_PATH
    )

    workflow = load_json(
        WORKFLOW_PATH
    )

    local_llm = load_json(
        LOCAL_LLM_PATH
    )

    repeated_runs = (
        load_repeated_hybrid_runs()
    )

    st.header("Evaluation Results")

    st.subheader("Prototype Overview")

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
            indexing.get(
                "vector_dimension"
            )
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

    st.subheader(
        "Frozen Hybrid Baseline Mean"
    )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Hit@1",
        display_value(
            repeated_mean(
                repeated_runs,
                "annotated_hit_at_1",
            ),
            digits=6,
        ),
    )

    col2.metric(
        "Hit@3",
        display_value(
            repeated_mean(
                repeated_runs,
                "annotated_hit_at_3",
            ),
            digits=6,
        ),
    )

    col3.metric(
        "Hit@5",
        display_value(
            repeated_mean(
                repeated_runs,
                "annotated_hit_at_5",
            ),
            digits=6,
        ),
    )

    col4.metric(
        "Mean latency",
        display_value(
            repeated_mean(
                repeated_runs,
                "mean_retrieval_latency_ms",
            ),
            suffix=" ms",
        ),
    )

    st.subheader("Retrieval Ablation")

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
            }
        )

        visible_columns = [
            "Method",
            "Hit@1",
            "Hit@3",
            "Hit@5",
            "MRR",
            "Mean latency (ms)",
        ]

        st.dataframe(
            table[visible_columns],
            use_container_width=True,
            hide_index=True,
        )

        st.bar_chart(
            table[
                [
                    "Method",
                    "Hit@1",
                    "Hit@3",
                    "Hit@5",
                    "MRR",
                ]
            ].set_index("Method")
        )

        st.bar_chart(
            table[
                [
                    "Method",
                    "Mean latency (ms)",
                ]
            ].set_index("Method")
        )

    st.subheader(
        "Local-First Workflow Evidence"
    )

    outcome_counts = workflow.get(
        "outcome_counts",
        {},
    )

    col1, col2, col3, col4 = st.columns(4)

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
        "Remote fallback responses",
        display_value(
            workflow.get(
                "remote_fallback_response_count",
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

    st.subheader("Local Qwen Generation")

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
        "Refusals",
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

    st.info(
        "Retrieval benchmarks were processed locally "
        "with zero external API calls. Remote fallback "
        "was used only when local assistance was "
        "insufficient."
    )


def archive_and_remove_queued_record(
    row: dict[str, Any],
    reason: str,
) -> bool:
    archived_row = dict(row)

    archived_row["archived_timestamp"] = (
        backend.utc_now()
    )

    archived_row["archive_reason"] = reason

    backend.append_jsonl(
        DISMISSED_ESCALATIONS_PATH,
        archived_row,
    )

    return remove_queued_record(
        str(
            row.get(
                "escalation_id",
                "",
            )
        )
    )


def remove_queued_record(
    escalation_id: str,
) -> bool:
    rows = backend.load_jsonl(
        backend.ESCALATION_QUEUE_PATH
    )

    remaining_rows = [
        row
        for row in rows
        if str(
            row.get(
                "escalation_id",
                "",
            )
        )
        != escalation_id
    ]

    removed = (
        len(remaining_rows) < len(rows)
    )

    if removed:
        backend.rewrite_jsonl(
            backend.ESCALATION_QUEUE_PATH,
            remaining_rows,
        )

    return removed


def render_pending_queue_actions(
    queue_rows: list[dict[str, Any]],
) -> None:
    if not queue_rows:
        return

    with st.sidebar.expander(
        "Queued request actions",
        expanded=True,
    ):
        for index, row in enumerate(
            queue_rows,
            start=1,
        ):
            escalation_id = str(
                row.get(
                    "escalation_id",
                    f"legacy-{index}",
                )
            )

            question = str(
                row.get(
                    "question",
                    "Unknown question",
                )
            )

            status = str(
                row.get(
                    "status",
                    "pending_remote_escalation",
                )
            )

            st.markdown(
                f"**{index}. {question}**"
            )

            st.caption(
                f"Status: `{status}`"
            )

            if status == "needs_clarification":
                follow_up_question = str(
                    row.get(
                        "follow_up_question",
                        "Please provide additional details.",
                    )
                )

                st.caption(
                    "Required clarification: "
                    f"{follow_up_question}"
                )

                if st.button(
                    "Resume clarification",
                    key=(
                        "resume-clarification-"
                        f"{escalation_id}"
                    ),
                    use_container_width=True,
                ):
                    removed = remove_queued_record(
                        escalation_id
                    )

                    if removed:
                        st.session_state.awaiting_local_decision = (
                            None
                        )

                        st.session_state.awaiting_clarification = {
                            "record": row,
                            "retrieval_latency_ms": 0.0,
                            "remote_latency_ms": 0.0,
                            "clarification_question": (
                                follow_up_question
                            ),
                        }

                        add_message(
                            "assistant",
                            (
                                "**Resuming queued clarification**\n\n"
                                f"Original question: {question}\n\n"
                                f"{follow_up_question}"
                            ),
                            source=(
                                "Gemini clarification request"
                            ),
                        )

                    st.rerun()

            elif status == "unable_to_answer":
                st.caption(
                    "Manual review required. "
                    "Automatic synchronization will "
                    "not retry this request."
                )

                if st.button(
                    "Dismiss from active queue",
                    key=(
                        "dismiss-manual-review-"
                        f"{escalation_id}"
                    ),
                    use_container_width=True,
                ):
                    removed = (
                        archive_and_remove_queued_record(
                            row=row,
                            reason=(
                                "Dismissed after manual "
                                "review as out of scope"
                            ),
                        )
                    )

                    if removed:
                        add_message(
                            "assistant",
                            (
                                "**Out-of-scope request dismissed**\n\n"
                                f"Question: {question}\n\n"
                                "The request was removed from the "
                                "active queue and archived for audit."
                            ),
                            source="Local escalation queue",
                        )

                    st.rerun()

            else:
                st.caption(
                    "Retryable when remote fallback "
                    "is available."
                )

            if index < len(queue_rows):
                st.divider()


def render_sidebar() -> None:
    st.sidebar.header("Runtime Status")

    llm_ready, llm_message = (
        local_llm_status()
    )

    if llm_ready:
        st.sidebar.success(
            "Local Qwen server: ready"
        )
    else:
        st.sidebar.error(
            "Local Qwen server: unavailable"
        )

    st.sidebar.caption(
        llm_message
    )

    if os.environ.get(
        "GEMINI_API_KEY",
        "",
    ).strip():
        st.sidebar.success(
            "Gemini fallback: configured"
        )
    else:
        st.sidebar.warning(
            "Gemini fallback: API key missing"
        )

    queue_rows = backend.load_jsonl(
        backend.ESCALATION_QUEUE_PATH
    )

    retryable_count = sum(
        1
        for row in queue_rows
        if row.get("status")
        in {
            "unavailable",
            "pending_remote_escalation",
        }
    )

    clarification_count = sum(
        1
        for row in queue_rows
        if row.get("status")
        == "needs_clarification"
    )

    manual_review_count = sum(
        1
        for row in queue_rows
        if row.get("status")
        == "unable_to_answer"
    )

    st.sidebar.metric(
        "Total queued requests",
        len(queue_rows),
    )

    st.sidebar.caption(
        "Retryable: "
        f"{retryable_count} · "
        "Needs clarification: "
        f"{clarification_count} · "
        "Manual review: "
        f"{manual_review_count}"
    )

    render_pending_queue_actions(
        queue_rows
    )

    if st.sidebar.button(
        "Retry available escalations",
        use_container_width=True,
    ):
        summary = (
            sync_pending_escalations()
        )

        st.session_state.last_sync_summary = (
            summary
        )

        st.rerun()

    if st.session_state.last_sync_summary:
        st.sidebar.info(
            "Sync processed: "
            f"{st.session_state.last_sync_summary['processed']} · "
            "Resolved: "
            f"{st.session_state.last_sync_summary['resolved']} · "
            "Remaining: "
            f"{st.session_state.last_sync_summary['remaining']}"
        )

    if st.sidebar.button(
        "Clear chat",
        use_container_width=True,
    ):
        st.session_state.messages = []
        st.session_state.awaiting_local_decision = (
            None
        )
        st.session_state.awaiting_clarification = (
            None
        )

        st.rerun()

    st.sidebar.caption(
        "Run either this Streamlit app or the CLI "
        "assistant, not both, because Qdrant Edge "
        "holds an embedded WAL lock."
    )


def render_chatbot(
    dense_model: TextEmbedding,
    bm25: Bm25,
    shard: EdgeShard,
) -> None:
    st.header(
        "Vehicle-Manual Support Assistant"
    )

    st.caption(
        "Local retrieval and local Qwen generation "
        "run on Raspberry Pi 5. Gemini is used only "
        "as a remote fallback when required."
    )

    render_chat_messages()

    pending_decision = (
        st.session_state.awaiting_local_decision
    )

    if pending_decision:
        st.info(
            "Did the local answer resolve your question?"
        )

        col1, col2 = st.columns(2)

        if col1.button(
            "Yes — resolved locally",
            use_container_width=True,
        ):
            log_query_outcome(
                question=pending_decision[
                    "question"
                ],
                retrieval_latency_ms=(
                    pending_decision[
                        "retrieval_latency_ms"
                    ]
                ),
                passages=pending_decision[
                    "passages"
                ],
                outcome="resolved_locally",
            )

            add_message(
                "assistant",
                "Marked as resolved locally.",
                source="Local-first workflow",
            )

            st.session_state.awaiting_local_decision = (
                None
            )

            st.rerun()

        if col2.button(
            "No — escalate",
            use_container_width=True,
        ):
            record = (
                backend.build_pending_record(
                    question=pending_decision[
                        "question"
                    ],
                    passages=pending_decision[
                        "passages"
                    ],
                )
            )

            st.session_state.awaiting_local_decision = (
                None
            )

            handle_remote_fallback(
                record=record,
                retrieval_latency_ms=(
                    pending_decision[
                        "retrieval_latency_ms"
                    ]
                ),
            )

            st.rerun()

    placeholder = (
        "Reply to the Gemini clarification..."
        if st.session_state.awaiting_clarification
        else "Ask a vehicle-manual question..."
    )

    prompt = st.chat_input(
        placeholder
    )

    if prompt:
        if st.session_state.awaiting_clarification:
            process_clarification_reply(
                prompt
            )

        else:
            process_new_question(
                question=prompt,
                dense_model=dense_model,
                bm25=bm25,
                shard=shard,
            )

        st.rerun()


def main() -> None:
    st.set_page_config(
        page_title="Local-First Edge RAG",
        layout="wide",
    )

    initialize_session_state()

    st.title(
        "Local-First Edge RAG Assistant"
    )

    st.caption(
        "Raspberry Pi 5 prototype for resilient "
        "vehicle-manual support under intermittent "
        "connectivity"
    )

    render_sidebar()

    (
        chatbot_tab,
        results_tab,
        comparison_tab,
        optimization_tab,
    ) = st.tabs(
        [
            "Chatbot",
            "Results Overview",
            "Generation Comparison",
            "Resource Optimization",
        ]
    )

    try:
        (
            dense_model,
            bm25,
            shard,
        ) = load_local_retrieval_resources()

    except Exception as error:
        st.error(
            "Could not open the local Qdrant Edge "
            f"shard: {error}"
        )

        st.warning(
            "Close any running CLI assistant or "
            "benchmark process before starting "
            "Streamlit."
        )

        st.stop()

    with chatbot_tab:
        render_chatbot(
            dense_model=dense_model,
            bm25=bm25,
            shard=shard,
        )

    with results_tab:
        render_results_overview()

    with comparison_tab:
        render_generation_comparison()

    with optimization_tab:
        render_resource_optimization()


if __name__ == "__main__":
    main()
