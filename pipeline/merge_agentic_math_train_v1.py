#!/usr/bin/env python3
"""Merge current strict base with verified OpenRouter math additions.

Non-destructive: writes a new train file and report, never edits old datasets.
"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

BASE_TRAIN = Path(r"C:\lora_training\OLympiad\final_sft_train_math_strict_v2.jsonl")
BASE_VAL = Path(r"C:\lora_training\OLympiad\final_sft_val_math_strict_v2.jsonl")

ADDITION_FILES = [
    Path(r"C:\lora_training\math_professor_sft\data\generated\openrouter_regen_7393_v2_post_audit_clean.jsonl"),
    Path(r"C:\lora_training\math_professor_sft\data\generated\openrouter_new_math_core_recovered_547.jsonl"),
    Path(r"C:\lora_training\math_professor_sft\data\generated\openrouter_targeted_v1_full_2549.agentic_clean.jsonl"),
    Path(r"C:\lora_training\math_professor_sft\data\generated\openrouter_targeted_v1_repair_k3_264.agentic_selected.jsonl"),
]

DEFAULT_OUTPUT = Path(r"C:\lora_training\OLympiad\final_sft_train_math_strict_v2_plus_openrouter_agentic_v1.jsonl")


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


def normalize_problem(text: str) -> str:
    text = text.lower()
    text = re.sub(r"solve the following (?:olympiad )?problem:?", "", text)
    text = re.sub(r"give a full solution with clear reasoning\.?", "", text)
    text = re.sub(r"work through the (?:following )?problem carefully\.?", "", text)
    text = re.sub(r"problem:\s*", "", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def problem_hash(record: dict) -> str:
    qhash = str(record.get("_qhash") or "").strip()
    if qhash:
        return qhash
    problem = first_message(record, "user") or str(record.get("problem") or record.get("question") or "").strip()
    return hashlib.md5(normalize_problem(problem)[:600].encode("utf-8")).hexdigest() if problem else ""


def is_messages_record(record: dict) -> bool:
    user = first_message(record, "user")
    assistant = first_message(record, "assistant")
    return bool(user and assistant)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--seed", type=int, default=20260520)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    report = output.with_name(output.stem + "_report.txt")
    if output.exists() and not args.overwrite:
        raise SystemExit(f"Output exists: {output}. Use a new filename or --overwrite.")

    seen = set()
    merged = []
    counts = Counter()
    skipped = Counter()

    for name, path in [("base_v2", BASE_TRAIN)] + [(path.stem, path) for path in ADDITION_FILES]:
        before = len(merged)
        for _, record in load_jsonl(path) or []:
            if not is_messages_record(record):
                skipped[f"{name}:bad_messages"] += 1
                continue
            qhash = problem_hash(record)
            if not qhash:
                skipped[f"{name}:missing_hash"] += 1
                continue
            if qhash in seen:
                skipped[f"{name}:duplicate"] += 1
                continue
            seen.add(qhash)
            merged.append(record)
        counts[name] = len(merged) - before

    random.Random(args.seed).shuffle(merged)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for record in merged:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    topic_counts = Counter(str(record.get("topic") or "unknown") for record in merged)
    source_counts = Counter(str(record.get("source") or "unknown") for record in merged)

    lines = [
        f"output={output}",
        f"records={len(merged)}",
        f"val_recommended={BASE_VAL}",
        "",
        "included_counts:",
    ]
    lines.extend(f"  {name}: {count}" for name, count in counts.items())
    lines.append("")
    lines.append("skipped_counts:")
    lines.extend(f"  {name}: {count}" for name, count in skipped.items())
    lines.append("")
    lines.append("topic_counts_top20:")
    lines.extend(f"  {topic}: {count}" for topic, count in topic_counts.most_common(20))
    lines.append("")
    lines.append("source_counts_top20:")
    lines.extend(f"  {source}: {count}" for source, count in source_counts.most_common(20))
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
