#!/usr/bin/env python3
"""
Build a targeted, non-destructive queue of additional math examples.

The queue is intended for compact OpenRouter rewriting into Llama-style
instruction data. It blocks questions already present in prior train/val files,
previous candidate queues, and previous OpenRouter outputs.
"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(r"C:\lora_training\math_professor_sft")
OLYMPIAD = Path(r"C:\lora_training\OLympiad")

MATH_RAW = OLYMPIAD / "_raw" / "math_dataset.jsonl"

DEFAULT_BLOCK_FILES = [
    OLYMPIAD / "final_sft_train.jsonl",
    OLYMPIAD / "final_sft_val.jsonl",
    OLYMPIAD / "final_sft_train_instruct_clean_v1.jsonl",
    OLYMPIAD / "final_sft_val_instruct_clean_v1.jsonl",
    OLYMPIAD / "final_sft_train_math_strict_v2.jsonl",
    OLYMPIAD / "final_sft_val_math_strict_v2.jsonl",
    PROJECT / "data" / "intermediate" / "new_math_core_candidates_8k.jsonl",
    PROJECT / "data" / "intermediate" / "new_math_core_regen_queue_7393_keylimit.jsonl",
    PROJECT / "data" / "generated" / "openrouter_new_math_core_recovered_547.jsonl",
    PROJECT / "data" / "generated" / "openrouter_regen_7393_v2.jsonl",
    PROJECT / "data" / "generated" / "openrouter_regen_7393_v2_post_audit_clean.jsonl",
]

SUBJECT_MAP = {
    "Algebra": "algebra",
    "Intermediate Algebra": "precalculus",
    "Prealgebra": "prealgebra",
    "Number Theory": "number_theory",
    "Geometry": "geometry",
    "Precalculus": "precalculus",
    "Counting & Probability": "counting_statistics",
}

TARGET_WEIGHTS = {
    "geometry": 1.00,
    "counting_statistics": 1.00,
    "precalculus": 0.95,
    "prealgebra": 0.85,
    "number_theory": 0.70,
    "algebra": 0.35,
}


def normalize_problem(text: str) -> str:
    text = text.lower()
    text = re.sub(r"solve the following (?:olympiad )?problem:?", "", text)
    text = re.sub(r"give a full solution with clear reasoning\.?", "", text)
    text = re.sub(r"work through the (?:following )?problem carefully\.?", "", text)
    text = re.sub(r"problem:\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def problem_hash(text: str) -> str:
    return hashlib.md5(normalize_problem(text)[:600].encode("utf-8")).hexdigest()


def load_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError:
                continue


def first_message(record: dict, role: str) -> str:
    for message in record.get("messages", []):
        if message.get("role") == role:
            return str(message.get("content", "")).strip()
    return ""


def get_problem(record: dict) -> str:
    return (
        first_message(record, "user")
        or str(record.get("problem") or record.get("question") or record.get("prompt") or "").strip()
    )


def get_solution(record: dict) -> str:
    return (
        first_message(record, "assistant")
        or str(record.get("solution") or record.get("answer") or record.get("ground_truth") or record.get("final_answer") or "").strip()
    )


def is_usable(problem: str, solution: str) -> bool:
    if len(problem.split()) < 5 or len(solution.split()) < 8:
        return False
    if len(problem.split()) > 220 or len(solution.split()) > 420:
        return False
    lowered = solution.lower()
    bad_markers = ["as an ai", "i cannot", "i can't", "insufficient information"]
    noisy_markers = ["[asy]", "[/asy]", "begin{asy}", "```"]
    return not any(marker in lowered for marker in bad_markers + noisy_markers)


def load_blocked_hashes(paths: list[Path]) -> set[str]:
    blocked = set()
    for path in paths:
        for _, record in load_jsonl(path) or []:
            qhash = record.get("_qhash")
            if not qhash:
                problem = get_problem(record)
                qhash = problem_hash(problem) if problem else ""
            if qhash:
                blocked.add(qhash)
    return blocked


def collect_math_raw(blocked: set[str]) -> tuple[list[dict], Counter]:
    records = []
    skipped = Counter()
    for line_number, record in load_jsonl(MATH_RAW) or []:
        problem = get_problem(record)
        solution = get_solution(record)
        subject = str(record.get("subject") or "")
        topic = SUBJECT_MAP.get(subject, subject.lower().replace(" ", "_"))
        qhash = problem_hash(problem) if problem else ""

        if not qhash or qhash in blocked:
            skipped["duplicate"] += 1
            continue
        if not is_usable(problem, solution):
            skipped["unusable"] += 1
            continue

        records.append(
            {
                "problem": problem,
                "solution": solution,
                "source": "math_raw_targeted_v1",
                "source_path": str(MATH_RAW),
                "source_line": line_number,
                "_qhash": qhash,
                "topic": topic,
                "level": record.get("level", ""),
                "unique_id": record.get("unique_id", ""),
                "_original_subject": subject,
            }
        )
    return records, skipped


def weighted_select(records: list[dict], target: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    by_topic = defaultdict(list)
    for record in records:
        by_topic[record.get("topic") or "unknown"].append(record)

    for topic_records in by_topic.values():
        rng.shuffle(topic_records)

    selected = []
    seen = set()
    topic_order = sorted(
        by_topic,
        key=lambda topic: TARGET_WEIGHTS.get(topic, 0.5),
        reverse=True,
    )

    while len(selected) < target:
        progressed = False
        for topic in topic_order:
            if len(selected) >= target:
                break
            weight = TARGET_WEIGHTS.get(topic, 0.5)
            take_now = max(1, round(weight * 3))
            for _ in range(take_now):
                if not by_topic[topic] or len(selected) >= target:
                    break
                record = by_topic[topic].pop()
                if record["_qhash"] in seen:
                    continue
                selected.append(record)
                seen.add(record["_qhash"])
                progressed = True
        if not progressed:
            break

    rng.shuffle(selected)
    return selected


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument(
        "--output",
        default=str(PROJECT / "data" / "intermediate" / "targeted_math_core_queue_v1_3000.jsonl"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    report = output.with_name(output.stem + "_report.txt")
    if output.exists() and not args.overwrite:
        raise SystemExit(f"Output exists: {output}. Use a new filename or --overwrite.")

    output.parent.mkdir(parents=True, exist_ok=True)

    blocked = load_blocked_hashes(DEFAULT_BLOCK_FILES)
    pool, skipped = collect_math_raw(blocked)
    selected = weighted_select(pool, args.target, args.seed)

    with output.open("w", encoding="utf-8") as handle:
        for record in selected:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    topic_counts = Counter(record.get("topic") or "unknown" for record in selected)
    subject_counts = Counter(record.get("_original_subject") or "unknown" for record in selected)

    lines = [
        f"output={output}",
        f"records={len(selected)}",
        f"target={args.target}",
        f"blocked_hashes={len(blocked)}",
        f"pool_after_blocking={len(pool)}",
        f"skipped={dict(skipped)}",
        "",
        "topic_counts:",
    ]
    lines.extend(f"  {topic}: {count}" for topic, count in topic_counts.most_common())
    lines.append("")
    lines.append("original_subject_counts:")
    lines.extend(f"  {subject}: {count}" for subject, count in subject_counts.most_common())
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print("\n".join(lines))


if __name__ == "__main__":
    main()
