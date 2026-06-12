from __future__ import annotations

import argparse
import csv
import json
import math
import re
import statistics
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

import psutil


PROJECT_ROOT = Path(__file__).resolve().parents[1]

RESULTS_DIRECTORY = PROJECT_ROOT / "data" / "results"

SOURCE_RESULTS_PATH = (
    RESULTS_DIRECTORY
    / "generation_model_comparison_results.csv"
)

DETAILED_RESULTS_PATH = (
    RESULTS_DIRECTORY
    / "local_generation_profile_results.csv"
)

SUMMARY_PATH = (
    RESULTS_DIRECTORY
    / "local_generation_profile_summary.json"
)

LOCAL_LLM_ENDPOINT = (
    "http://127.0.0.1:18080/v1/chat/completions"
)

HEALTH_ENDPOINT = (
    "http://127.0.0.1:18080/health"
)

SERVER_PORT_TEXT = "18080"

PROFILES: dict[str, dict[str, Any]] = {
    "baseline": {
        "server_threads": 4,
        "server_threads_batch": 4,
        "passage_count": 3,
        "characters_per_passage": 1800,
        "max_tokens": 180,
        "description": (
            "Four-thread baseline with three passages "
            "and the original output-token cap."
        ),
    },    "output_limited": {
        "server_threads": 4,
        "server_threads_batch": 4,
        "passage_count": 3,
        "characters_per_passage": 1800,
        "max_tokens": 96,
        "description": (
            "Four-thread mode retaining the full local context "
            "while reducing only the output-token cap."
        ),
    },
    "constrained_full_context": {
        "server_threads": 2,
        "server_threads_batch": 2,
        "passage_count": 3,
        "characters_per_passage": 1800,
        "max_tokens": 96,
        "description": (
            "Two-thread constrained mode retaining the full "
            "local context with a lower output-token cap."
        ),
    },
    "balanced": {
        "server_threads": 4,
        "server_threads_batch": 4,
        "passage_count": 3,
        "characters_per_passage": 1200,
        "max_tokens": 96,
        "description": (
            "Four-thread balanced mode with three passages, "
            "shorter context blocks, and a lower output-token cap."
        ),
    },
    "short_context": {
        "server_threads": 4,
        "server_threads_batch": 4,
        "passage_count": 2,
        "characters_per_passage": 1200,
        "max_tokens": 96,
        "description": (
            "Four-thread mode with shorter prompt context "
            "and a lower output-token cap."
        ),
    },
    "limited_compute": {
        "server_threads": 2,
        "server_threads_batch": 2,
        "passage_count": 2,
        "characters_per_passage": 1200,
        "max_tokens": 96,
        "description": (
            "Two-thread constrained mode with shorter "
            "prompt context and a lower output-token cap."
        ),
    },
}

FIELDNAMES = [
    "profile",
    "question_id",
    "category",
    "question",
    "server_pid",
    "server_threads",
    "server_threads_batch",
    "passage_count",
    "characters_per_passage",
    "max_tokens",
    "latency_ms",
    "cpu_time_seconds",
    "peak_rss_mb",
    "temperature_before_c",
    "temperature_after_c",
    "temperature_change_c",
    "prompt_tokens",
    "completion_tokens",
    "total_tokens",
    "answer_length_characters",
    "refused",
    "answer",
]


def load_csv(
    path: Path,
) -> list[dict[str, str]]:
    if not path.exists():
        raise FileNotFoundError(
            f"Missing required source file: {path}"
        )

    with path.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        rows = list(
            csv.DictReader(file)
        )

    if not rows:
        raise ValueError(
            f"No rows found in {path}"
        )

    return rows


def load_existing_results() -> list[dict[str, str]]:
    if not DETAILED_RESULTS_PATH.exists():
        return []

    with DETAILED_RESULTS_PATH.open(
        "r",
        newline="",
        encoding="utf-8",
    ) as file:
        return list(
            csv.DictReader(file)
        )


def write_csv(
    path: Path,
    rows: list[dict[str, Any]],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with path.open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=FIELDNAMES,
            extrasaction="ignore",
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    field: row.get(field, "")
                    for field in FIELDNAMES
                }
            )


def read_temperature_c() -> float | None:
    path = Path(
        "/sys/class/thermal/thermal_zone0/temp"
    )

    if not path.exists():
        return None

    try:
        raw = float(
            path.read_text(
                encoding="utf-8"
            ).strip()
        )

        return raw / 1000

    except ValueError:
        return None


def find_llama_server_process(
    requested_pid: int | None,
) -> psutil.Process:
    if requested_pid is not None:
        process = psutil.Process(
            requested_pid
        )

        return process

    matches: list[
        psutil.Process
    ] = []

    for process in psutil.process_iter(
        [
            "pid",
            "cmdline",
        ]
    ):
        try:
            command_line = " ".join(
                process.info.get(
                    "cmdline",
                    [],
                )
                or []
            )

        except (
            psutil.AccessDenied,
            psutil.NoSuchProcess,
        ):
            continue

        if (
            "llama-server"
            in command_line
            and SERVER_PORT_TEXT
            in command_line
        ):
            matches.append(
                process
            )

    if len(matches) != 1:
        raise RuntimeError(
            "Expected exactly one llama-server process "
            f"on port {SERVER_PORT_TEXT}, found "
            f"{len(matches)}. Use --server-pid when needed."
        )

    return matches[0]


def check_server_health() -> None:
    try:
        with urllib.request.urlopen(
            HEALTH_ENDPOINT,
            timeout=3,
        ) as response:
            if response.status != 200:
                raise RuntimeError(
                    "Local Qwen server health check "
                    f"returned HTTP {response.status}."
                )

    except urllib.error.URLError as error:
        raise RuntimeError(
            "Local Qwen server is unavailable. "
            "Start llama-server first."
        ) from error


def parse_passages(
    raw_text: str,
) -> list[str]:
    pieces = re.split(
        r"\n\n(?=\[Passage \d+\] )",
        raw_text.strip(),
    )

    passages: list[str] = []

    for piece in pieces:
        cleaned = re.sub(
            r"^\[Passage \d+\]\s*",
            "",
            piece,
        ).strip()

        if cleaned:
            passages.append(
                cleaned
            )

    return passages


def build_prompt(
    question: str,
    raw_passages: str,
    *,
    passage_count: int,
    characters_per_passage: int,
) -> str:
    selected_passages = parse_passages(
        raw_passages
    )[:passage_count]

    context_blocks = [
        (
            f"[Local passage {index}]\n"
            f"{passage[:characters_per_passage]}"
        )
        for index, passage in enumerate(
            selected_passages,
            start=1,
        )
    ]

    local_context = "\n\n".join(
        context_blocks
    )

    return (
        "Use only the supplied local vehicle-manual "
        "passages. Answer clearly and concisely. "
        "Do not invent technical details. "
        "If the passages do not contain enough "
        "information, reply exactly: "
        "Insufficient local evidence.\n\n"
        f"Question:\n{question}\n\n"
        f"Local passages:\n{local_context}\n\n"
        "Answer briefly.\n\n/no_think"
    )

def classify_as_refusal(
    answer: str,
) -> bool:
    normalized = answer.strip().lower()

    refusal_phrases = [
        "insufficient local evidence",
        "cannot answer",
        "can't answer",
        "unable to answer",
        "not enough information",
        "does not contain enough information",
        "do not contain enough information",
        "outside the scope",
        "out of scope",
    ]

    return any(
        phrase in normalized
        for phrase in refusal_phrases
    )


def call_local_qwen(
    prompt: str,
    *,
    max_tokens: int,
) -> dict[str, Any]:
    request_payload = {
        "messages": [
            {
                "role": "user",
                "content": prompt,
            }
        ],
        "temperature": 0.1,
        "seed": 42,
        "max_tokens": max_tokens,
    }
    request = urllib.request.Request(
        LOCAL_LLM_ENDPOINT,
        data=json.dumps(
            request_payload
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
        },
        method="POST",
    )

    with urllib.request.urlopen(
        request,
        timeout=90,
    ) as response:
        return json.loads(
            response.read().decode("utf-8")
        )


def cpu_time_seconds(
    process: psutil.Process,
) -> float:
    times = process.cpu_times()

    return float(
        times.user
        + times.system
    )


def run_with_resource_sampling(
    process: psutil.Process,
    prompt: str,
    *,
    max_tokens: int,
) -> tuple[
    dict[str, Any],
    float,
    float,
    float,
]:
    stop_event = threading.Event()

    peak_rss_bytes = process.memory_info().rss

    def sample_memory() -> None:
        nonlocal peak_rss_bytes

        while not stop_event.is_set():
            try:
                rss = process.memory_info().rss

                peak_rss_bytes = max(
                    peak_rss_bytes,
                    rss,
                )

            except psutil.NoSuchProcess:
                break

            stop_event.wait(
                0.05
            )

    sampler = threading.Thread(
        target=sample_memory,
        daemon=True,
    )

    cpu_before = cpu_time_seconds(
        process
    )

    started = time.perf_counter()

    sampler.start()

    try:
        response_payload = call_local_qwen(
            prompt,
            max_tokens=max_tokens,
        )

    finally:
        stop_event.set()
        sampler.join(
            timeout=1
        )

    latency_ms = (
        time.perf_counter()
        - started
    ) * 1000

    cpu_after = cpu_time_seconds(
        process
    )

    cpu_delta = max(
        0.0,
        cpu_after - cpu_before,
    )

    peak_rss_mb = (
        peak_rss_bytes
        / (1024 * 1024)
    )

    return (
        response_payload,
        latency_ms,
        cpu_delta,
        peak_rss_mb,
    )


def extract_answer(
    response_payload: dict[str, Any],
) -> str:
    choices = response_payload.get(
        "choices",
        [],
    )

    if not choices:
        raise RuntimeError(
            "Local Qwen response contained no choices."
        )

    answer = str(
        choices[0]
        .get("message", {})
        .get("content", "")
    ).strip()

    if not answer:
        diagnostic_path = (
            RESULTS_DIRECTORY
            / "local_qwen_empty_response_debug.json"
        )

        diagnostic_path.write_text(
            json.dumps(
                response_payload,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

        reasoning_content = str(
            choices[0]
            .get("message", {})
            .get("reasoning_content", "")
        ).strip()

        raise RuntimeError(
            "Local Qwen response contained no final text. "
            "The raw response was saved to "
            f"{diagnostic_path}. "
            "Reasoning content present: "
            f"{bool(reasoning_content)}"
        )

    return answer


def extract_usage(
    response_payload: dict[str, Any],
) -> dict[str, Any]:
    usage = response_payload.get(
        "usage",
        {},
    )

    return {
        "prompt_tokens": usage.get(
            "prompt_tokens",
            "",
        ),
        "completion_tokens": usage.get(
            "completion_tokens",
            "",
        ),
        "total_tokens": usage.get(
            "total_tokens",
            "",
        ),
    }


def numeric_values(
    rows: list[dict[str, Any]],
    field: str,
) -> list[float]:
    values: list[float] = []

    for row in rows:
        value = row.get(field)

        if value in {
            "",
            None,
        }:
            continue

        try:
            values.append(
                float(value)
            )

        except (
            TypeError,
            ValueError,
        ):
            continue

    return values


def percentile(
    values: list[float],
    percentage: float,
) -> float | None:
    if not values:
        return None

    ordered = sorted(
        values
    )

    index = math.ceil(
        (percentage / 100)
        * len(ordered)
    ) - 1

    index = max(
        0,
        min(
            index,
            len(ordered) - 1,
        ),
    )

    return ordered[index]


def rounded(
    value: float | None,
) -> float | None:
    if value is None:
        return None

    return round(
        value,
        3,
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


def create_summary(
    rows: list[dict[str, Any]],
) -> dict[str, Any]:
    profile_summaries: list[
        dict[str, Any]
    ] = []

    for profile_name in PROFILES:
        profile_rows = [
            row
            for row in rows
            if row.get(
                "profile"
            )
            == profile_name
        ]

        if not profile_rows:
            continue

        latencies = numeric_values(
            profile_rows,
            "latency_ms",
        )

        cpu_times = numeric_values(
            profile_rows,
            "cpu_time_seconds",
        )

        peak_memory_values = numeric_values(
            profile_rows,
            "peak_rss_mb",
        )

        completion_tokens = numeric_values(
            profile_rows,
            "completion_tokens",
        )

        in_scope_rows = [
            row
            for row in profile_rows
            if row.get(
                "category"
            )
            in {
                "direct_answer",
                "paraphrase",
            }
        ]

        out_of_scope_rows = [
            row
            for row in profile_rows
            if row.get(
                "category"
            )
            == "out_of_scope"
        ]

        in_scope_answers = sum(
            1
            for row in in_scope_rows
            if str(
                row.get(
                    "refused",
                    "",
                )
            ).lower()
            == "false"
        )

        out_of_scope_refusals = sum(
            1
            for row in out_of_scope_rows
            if str(
                row.get(
                    "refused",
                    "",
                )
            ).lower()
            == "true"
        )

        profile_summaries.append(
            {
                "profile": profile_name,
                "description": PROFILES[
                    profile_name
                ][
                    "description"
                ],
                "questions_evaluated": len(
                    profile_rows
                ),
                "mean_latency_ms": rounded(
                    statistics.mean(
                        latencies
                    )
                    if latencies
                    else None
                ),
                "median_latency_ms": rounded(
                    statistics.median(
                        latencies
                    )
                    if latencies
                    else None
                ),
                "p95_latency_ms": rounded(
                    percentile(
                        latencies,
                        95,
                    )
                ),
                "mean_cpu_time_seconds": rounded(
                    statistics.mean(
                        cpu_times
                    )
                    if cpu_times
                    else None
                ),
                "maximum_peak_rss_mb": rounded(
                    max(
                        peak_memory_values
                    )
                    if peak_memory_values
                    else None
                ),
                "mean_completion_tokens": rounded(
                    statistics.mean(
                        completion_tokens
                    )
                    if completion_tokens
                    else None
                ),
                "in_scope_answer_rate": percentage(
                    in_scope_answers,
                    len(
                        in_scope_rows
                    ),
                ),
                "out_of_scope_refusal_accuracy": percentage(
                    out_of_scope_refusals,
                    len(
                        out_of_scope_rows
                    ),
                ),
            }
        )

    return {
        "experiment": (
            "Resource-aware local Qwen generation "
            "profile comparison"
        ),
        "evaluation_scope": (
            "Same saved questions and retrieved passages "
            "across process-scoped local-generation profiles"
        ),
        "local_model": "Qwen3-0.6B-Q8_0",
        "direct_battery_energy_measured": False,
        "resource_metrics_are_proxies": True,
        "profiles": profile_summaries,
        "notes": [
            (
                "Latency, CPU time, peak RSS memory, "
                "temperature, and token counts are "
                "resource-use proxies."
            ),
            (
                "Direct battery energy was not measured."
            ),
            (
                "The retrieval shard and retrieval "
                "configuration were unchanged."
            ),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--profile",
        choices=sorted(
            PROFILES
        ),
        required=True,
    )

    parser.add_argument(
        "--server-pid",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--overwrite-profile",
        action="store_true",
    )

    args = parser.parse_args()

    profile = PROFILES[
        args.profile
    ]

    check_server_health()

    server_process = find_llama_server_process(
        args.server_pid
    )

    source_rows = load_csv(
        SOURCE_RESULTS_PATH
    )

    existing_rows = load_existing_results()

    if args.overwrite_profile:
        existing_rows = [
            row
            for row in existing_rows
            if row.get(
                "profile"
            )
            != args.profile
        ]

    completed_ids = {
        row.get(
            "question_id"
        )
        for row in existing_rows
        if row.get(
            "profile"
        )
        == args.profile
    }

    print(
        "Profile:",
        args.profile,
    )

    print(
        "Server PID:",
        server_process.pid,
    )

    print(
        "Server command:",
        " ".join(
            server_process.cmdline()
        ),
    )

    print(
        "Expected threads:",
        profile[
            "server_threads"
        ],
    )

    print(
        "Expected batch threads:",
        profile[
            "server_threads_batch"
        ],
    )

    for source_row in source_rows:
        question_id = source_row[
            "question_id"
        ]

        if question_id in completed_ids:
            continue

        print("\n" + "=" * 80)
        print(
            question_id,
            "-",
            source_row[
                "question"
            ],
        )

        prompt = build_prompt(
            question=source_row[
                "question"
            ],
            raw_passages=source_row[
                "retrieved_passages"
            ],
            passage_count=profile[
                "passage_count"
            ],
            characters_per_passage=profile[
                "characters_per_passage"
            ],
        )

        temperature_before = (
            read_temperature_c()
        )

        (
            response_payload,
            latency_ms,
            cpu_delta,
            peak_rss_mb,
        ) = run_with_resource_sampling(
            process=server_process,
            prompt=prompt,
            max_tokens=profile[
                "max_tokens"
            ],
        )

        temperature_after = (
            read_temperature_c()
        )

        answer = extract_answer(
            response_payload
        )

        usage = extract_usage(
            response_payload
        )

        temperature_change = None

        if (
            temperature_before
            is not None
            and temperature_after
            is not None
        ):
            temperature_change = (
                temperature_after
                - temperature_before
            )

        row: dict[str, Any] = {
            "profile": args.profile,
            "question_id": question_id,
            "category": source_row[
                "category"
            ],
            "question": source_row[
                "question"
            ],
            "server_pid": (
                server_process.pid
            ),
            "server_threads": profile[
                "server_threads"
            ],
            "server_threads_batch": profile[
                "server_threads_batch"
            ],
            "passage_count": profile[
                "passage_count"
            ],
            "characters_per_passage": profile[
                "characters_per_passage"
            ],
            "max_tokens": profile[
                "max_tokens"
            ],
            "latency_ms": round(
                latency_ms,
                3,
            ),
            "cpu_time_seconds": round(
                cpu_delta,
                3,
            ),
            "peak_rss_mb": round(
                peak_rss_mb,
                3,
            ),
            "temperature_before_c": (
                round(
                    temperature_before,
                    3,
                )
                if temperature_before
                is not None
                else ""
            ),
            "temperature_after_c": (
                round(
                    temperature_after,
                    3,
                )
                if temperature_after
                is not None
                else ""
            ),
            "temperature_change_c": (
                round(
                    temperature_change,
                    3,
                )
                if temperature_change
                is not None
                else ""
            ),
            **usage,
            "answer_length_characters": len(
                answer
            ),
            "refused": classify_as_refusal(
                answer
            ),
            "answer": answer,
        }

        existing_rows.append(
            row
        )

        write_csv(
            DETAILED_RESULTS_PATH,
            existing_rows,
        )

        summary = create_summary(
            existing_rows
        )

        with SUMMARY_PATH.open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                summary,
                file,
                indent=2,
            )

        print(
            "Latency:",
            f"{latency_ms:.2f} ms",
        )

        print(
            "CPU time:",
            f"{cpu_delta:.3f} s",
        )

        print(
            "Peak RSS:",
            f"{peak_rss_mb:.2f} MB",
        )

        print(
            "Refused:",
            classify_as_refusal(
                answer
            ),
        )

    print("\nProfile complete:", args.profile)

    print(
        "Detailed results:",
        DETAILED_RESULTS_PATH,
    )

    print(
        "Summary:",
        SUMMARY_PATH,
    )


if __name__ == "__main__":
    main()
