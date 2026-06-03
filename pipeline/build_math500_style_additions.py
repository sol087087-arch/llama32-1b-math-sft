#!/usr/bin/env python3
"""Build a small MATH500-style addition slice without using MATH500 examples."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from normalize_terminal_answers import normalize_row


CURRENT = (
    r"C:\lora_training\OLympiad"
    r"\final_sft_train_benchmark_core_v2_plus_repair_plus_legacy_math_plus_short_math_v1.jsonl"
)
CANDIDATE = (
    r"C:\lora_training\OLympiad"
    r"\final_sft_train_benchmark_core_v2_plus_repair_plus_legacy_math_plus_short_math_v2_50k_candidate.jsonl"
)
OUTPUT = r"C:\lora_training\math_professor_sft\data\generated\math500_style_terminal_additions_v1.jsonl"

MATH500_SUBJECT_COUNTS = {
    "algebra": 124 + 97,
    "prealgebra": 82,
    "number_theory": 62,
    "precalculus": 56,
    "geometry": 41,
    "counting_statistics": 38,
}

PREFERRED_SOURCES = {
    "math_problems_100k_short_filtered_v2",
    "math_rag_competitive_compact_filtered_v2",
    "hf_olympiad_new_hard_seasoning_v2",
}


def read_jsonl(path: Path):
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError:
                continue


def user_text(row: dict) -> str:
    messages = row.get("messages") or []
    if isinstance(messages, list):
        for message in messages:
            if message.get("role") == "user":
                return str(message.get("content") or "")
    return str(row.get("problem") or row.get("question") or "")


def qhash(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", text.lower()).strip().encode("utf-8")).hexdigest()


def topic(row: dict) -> str:
    raw = str(row.get("topic") or row.get("_original_subject") or "").lower()
    mapping = {
        "counting & probability": "counting_statistics",
        "counting_probability": "counting_statistics",
        "intermediate algebra": "algebra",
    }
    return mapping.get(raw, raw)


def source(row: dict) -> str:
    return str(row.get("source") or row.get("_source") or "")


def current_hashes(path: Path) -> set[str]:
    hashes = set()
    for _, row in read_jsonl(path):
        existing = row.get("_qhash")
        hashes.add(str(existing) if existing else qhash(user_text(row)))
    return hashes


def quotas(target: int) -> dict[str, int]:
    total = sum(MATH500_SUBJECT_COUNTS.values())
    base = {key: int(target * value / total) for key, value in MATH500_SUBJECT_COUNTS.items()}
    while sum(base.values()) < target:
        key = max(MATH500_SUBJECT_COUNTS, key=lambda item: MATH500_SUBJECT_COUNTS[item] / total - base[item] / target)
        base[key] += 1
    return base


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", default=CURRENT)
    parser.add_argument("--candidate", default=CANDIDATE)
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--target", type=int, default=4000)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    review_output = output.with_suffix(".review.jsonl")
    if output.exists() and not args.overwrite:
        raise SystemExit(f"Output exists: {output}. Use --overwrite.")
    if review_output.exists() and not args.overwrite:
        raise SystemExit(f"Review output exists: {review_output}. Use --overwrite.")

    blocked = current_hashes(Path(args.current))
    target_by_topic = quotas(args.target)
    selected_by_topic = Counter()
    stats = Counter()
    output.parent.mkdir(parents=True, exist_ok=True)

    with output.open("w", encoding="utf-8") as out, review_output.open("w", encoding="utf-8") as review:
        for line_number, row in read_jsonl(Path(args.candidate)):
            if sum(selected_by_topic.values()) >= args.target:
                break
            stats["seen"] += 1
            src = source(row)
            top = topic(row)
            if src not in PREFERRED_SOURCES:
                stats["skip_source"] += 1
                continue
            if top not in target_by_topic or selected_by_topic[top] >= target_by_topic[top]:
                stats["skip_topic_or_quota"] += 1
                continue
            uid = row.get("unique_id") or row.get("_unique_id")
            if isinstance(uid, str) and uid.startswith("test/"):
                stats["skip_test_unique_id"] += 1
                continue
            key = str(row.get("_qhash") or qhash(user_text(row)))
            if key in blocked:
                stats["skip_duplicate"] += 1
                continue

            normalized, reason = normalize_row(row)
            stats[reason] += 1
            if normalized is None:
                review.write(json.dumps({"line": line_number, "reason": reason, "row": row}, ensure_ascii=False) + "\n")
                continue
            normalized["source"] = f"{src}:math500_style_addition_v1"
            normalized["topic"] = top
            normalized["_qhash"] = key
            out.write(json.dumps(normalized, ensure_ascii=False) + "\n")
            selected_by_topic[top] += 1
            blocked.add(key)
            stats["written"] += 1

    report = output.with_suffix(".report.txt")
    lines = [
        f"current={args.current}",
        f"candidate={args.candidate}",
        f"output={output}",
        f"review_output={review_output}",
        f"target={args.target}",
        "",
        "quotas:",
        *[f"  {key}: {value}" for key, value in target_by_topic.items()],
        "",
        "selected_by_topic:",
        *[f"  {key}: {value}" for key, value in selected_by_topic.items()],
        "",
        "stats:",
        *[f"  {key}: {value}" for key, value in stats.most_common()],
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
