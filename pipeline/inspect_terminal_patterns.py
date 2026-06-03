#!/usr/bin/env python3
"""Inspect final-answer and stop patterns in a chat SFT JSONL dataset."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


DEFAULT_DATASET = (
    r"C:\lora_training\OLympiad"
    r"\final_sft_train_benchmark_core_v2_plus_repair_plus_legacy_math_plus_short_math_v1.jsonl"
)

ANSWER_RE = re.compile(r"(?im)^\s*(answer|final answer|conclusion)\s*:")
BOXED_RE = re.compile(r"\\boxed\s*\{")
NUMERIC_HINT_RE = re.compile(r"[-+]?\d|\\frac|\\sqrt|\\pi|\\dfrac|=")
TEXTUAL_HINT_RE = re.compile(
    r"\b(no solution|cannot be determined|true|false|yes|no|choice|option|therefore|because)\b",
    re.IGNORECASE,
)


def read_jsonl(path: Path):
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            yield line_number, row


def assistant_text(row: dict) -> str:
    messages = row.get("messages")
    if isinstance(messages, list):
        for message in reversed(messages):
            if message.get("role") == "assistant":
                return str(message.get("content") or "").strip()
    return str(row.get("assistant") or row.get("solution") or "").strip()


def user_text(row: dict) -> str:
    messages = row.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if message.get("role") == "user":
                return str(message.get("content") or "").strip()
    return str(row.get("problem") or row.get("question") or "").strip()


def final_nonempty_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def after_last_answer(text: str) -> str:
    matches = list(ANSWER_RE.finditer(text))
    if not matches:
        return ""
    start = matches[-1].start()
    tail = text[start:]
    lines = [line for line in tail.splitlines() if line.strip()]
    return "\n".join(lines[1:]).strip()


def classify_answer_line(line: str) -> str:
    low = line.lower()
    if "\\boxed" in line:
        return "boxed"
    if low.startswith(("answer:", "final answer:")):
        payload = line.split(":", 1)[1].strip()
        if NUMERIC_HINT_RE.search(payload):
            return "answer_numeric_unboxed"
        if TEXTUAL_HINT_RE.search(payload) or payload:
            return "answer_textual_unboxed"
        return "answer_empty"
    if low.startswith("conclusion:"):
        return "conclusion"
    if NUMERIC_HINT_RE.search(line):
        return "implicit_numeric"
    return "implicit_textual"


def sample(samples: dict[str, list[dict]], key: str, item: dict, limit: int) -> None:
    bucket = samples.setdefault(key, [])
    if len(bucket) < limit:
        bucket.append(item)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--sample-limit", type=int, default=6)
    args = parser.parse_args()

    path = Path(args.dataset)
    counters = Counter()
    final_types = Counter()
    sources = Counter()
    source_final_types = Counter()
    samples: dict[str, list[dict]] = {}

    for line_number, row in read_jsonl(path):
        text = assistant_text(row)
        user = user_text(row)
        final_line = final_nonempty_line(text)
        has_boxed = bool(BOXED_RE.search(text))
        has_answer = bool(ANSWER_RE.search(text))
        has_terminal_answer = bool(ANSWER_RE.match(final_line))
        trailing_after_answer = after_last_answer(text)
        final_type = classify_answer_line(final_line)

        counters["records"] += 1
        counters["has_boxed_anywhere"] += int(has_boxed)
        counters["has_answer_marker_anywhere"] += int(has_answer)
        counters["final_line_is_answer_marker"] += int(has_terminal_answer)
        counters["has_trailing_after_last_answer_marker"] += int(bool(trailing_after_answer))
        counters["final_line_contains_boxed"] += int("\\boxed" in final_line)
        counters["final_line_starts_answer_and_contains_boxed"] += int(
            has_terminal_answer and "\\boxed" in final_line
        )
        counters["final_line_contains_boxed_without_answer_marker"] += int(
            "\\boxed" in final_line and not has_terminal_answer
        )
        counters["multi_answer_markers"] += int(len(list(ANSWER_RE.finditer(text))) > 1)
        final_types[final_type] += 1
        sources[str(row.get("source") or "unknown")] += 1
        source_final_types[(str(row.get("source") or "unknown"), final_type)] += 1

        item = {
            "line": line_number,
            "source": row.get("source") or "unknown",
            "user": user[:240],
            "final_line": final_line[:240],
            "tail_after_last_answer": trailing_after_answer[:360],
        }
        if not has_answer:
            sample(samples, "no_answer_marker", item, args.sample_limit)
        if has_answer and not has_terminal_answer:
            sample(samples, "answer_marker_not_final_line", item, args.sample_limit)
        if final_type in {"answer_textual_unboxed", "implicit_textual", "conclusion"}:
            sample(samples, final_type, item, args.sample_limit)
        if has_answer and trailing_after_answer:
            sample(samples, "trailing_after_answer", item, args.sample_limit)
        if "asy" in text.lower() or "## key" in text.lower():
            sample(samples, "artifact_like_tail", item, args.sample_limit)

    total = counters["records"] or 1
    print(f"dataset={path}")
    print(f"records={counters['records']}")
    for key in [
        "has_boxed_anywhere",
        "final_line_contains_boxed",
        "final_line_starts_answer_and_contains_boxed",
        "final_line_contains_boxed_without_answer_marker",
        "has_answer_marker_anywhere",
        "final_line_is_answer_marker",
        "has_trailing_after_last_answer_marker",
        "multi_answer_markers",
    ]:
        print(f"{key}={counters[key]} ({counters[key] / total:.2%})")
    print("\nfinal_line_types:")
    for key, value in final_types.most_common():
        print(f"  {key}: {value} ({value / total:.2%})")
    print("\nsource_counts_top20:")
    for key, value in sources.most_common(20):
        print(f"  {key}: {value}")
    print("\nsource_final_line_types_top40:")
    for (source, final_type), value in source_final_types.most_common(40):
        print(f"  {source} | {final_type}: {value}")
    print("\nsamples:")
    print(json.dumps(samples, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
