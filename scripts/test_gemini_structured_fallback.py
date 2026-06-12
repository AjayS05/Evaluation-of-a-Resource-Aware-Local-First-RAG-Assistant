from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from typing import Any


MODEL_NAME = os.environ.get(
    "GEMINI_MODEL",
    "gemini-2.5-flash",
)

TIMEOUT_SECONDS = 20


def extract_text(
    response_payload: dict[str, Any],
) -> str:
    candidates = response_payload.get(
        "candidates",
        [],
    )

    if not candidates:
        raise RuntimeError(
            "Gemini response contained no candidates."
        )

    parts = (
        candidates[0]
        .get("content", {})
        .get("parts", [])
    )

    text = "\n".join(
        str(part.get("text", ""))
        for part in parts
        if part.get("text")
    ).strip()

    if not text:
        raise RuntimeError(
            "Gemini response contained no text."
        )

    return text


def call_gemini(
    question: str,
    local_passage: str,
) -> tuple[dict[str, str], float]:
    api_key = os.environ.get(
        "GEMINI_API_KEY",
        "",
    ).strip()

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured."
        )

    endpoint = (
        "https://generativelanguage.googleapis.com/"
        f"v1beta/models/{MODEL_NAME}:generateContent"
    )

    prompt = (
        "You are a remote escalation assistant for "
        "vehicle-manual support. Classify the outcome.\n\n"
        "Use status='resolved' when you can answer clearly.\n"
        "Use status='needs_clarification' when the user "
        "must provide more information.\n"
        "Use status='unable_to_answer' when you cannot "
        "provide a useful answer.\n\n"
        f"Question:\n{question}\n\n"
        f"Local passage:\n{local_passage}"
    )

    request_payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": prompt,
                    }
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.2,
            "responseMimeType": "application/json",
            "responseSchema": {
                "type": "OBJECT",
                "properties": {
                    "status": {
                        "type": "STRING",
                        "enum": [
                            "resolved",
                            "needs_clarification",
                            "unable_to_answer",
                        ],
                    },
                    "answer": {
                        "type": "STRING",
                    },
                    "follow_up_question": {
                        "type": "STRING",
                    },
                },
                "required": [
                    "status",
                    "answer",
                    "follow_up_question",
                ],
            },
        },
    }

    request = urllib.request.Request(
        endpoint,
        data=json.dumps(
            request_payload
        ).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )

    started = time.perf_counter()

    try:
        with urllib.request.urlopen(
            request,
            timeout=TIMEOUT_SECONDS,
        ) as response:
            response_payload = json.loads(
                response.read().decode("utf-8")
            )

    except urllib.error.HTTPError as error:
        error_body = error.read().decode(
            "utf-8",
            errors="replace",
        )

        raise RuntimeError(
            f"Gemini API returned HTTP {error.code}: "
            f"{error_body[:1000]}"
        ) from error

    elapsed_ms = (
        time.perf_counter() - started
    ) * 1000

    result = json.loads(
        extract_text(response_payload)
    )

    return result, elapsed_ms


def run_case(
    label: str,
    question: str,
    local_passage: str,
) -> None:
    print("\n" + "=" * 80)
    print(label)
    print("=" * 80)

    result, elapsed_ms = call_gemini(
        question=question,
        local_passage=local_passage,
    )

    print(
        json.dumps(
            result,
            indent=2,
        )
    )

    print(
        f"\nRemote latency: {elapsed_ms:.2f} ms"
    )


def main() -> None:
    run_case(
        label="CASE 1: RESOLVABLE QUESTION",
        question=(
            "What should I do if water is detected "
            "in the diesel fuel filter?"
        ),
        local_passage=(
            "If water is detected in the water "
            "separator, stop the engine and drain "
            "water from the filter housing. Open the "
            "drain valve until water and contaminants "
            "have been removed."
        ),
    )

    run_case(
        label="CASE 2: CLARIFICATION REQUIRED",
        question=(
            "How do I repair a water pump?"
        ),
        local_passage=(
            "The vehicle manual contains information "
            "about the fuel system and vehicle "
            "maintenance procedures."
        ),
    )


if __name__ == "__main__":
    main()
