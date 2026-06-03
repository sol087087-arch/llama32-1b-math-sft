#!/usr/bin/env python3
"""
Build a new math-core candidate file without duplicating current SFT questions.

The output is an input queue for OpenRouter rewriting: each record contains a
problem, an existing human/curated solution, source metadata, and a stable hash.
No existing train/val files are modified.
"""

import argparse
import hashlib
import json
import random
import re
from pathlib import Path

ROOT = Path(r"C:\lora_training\OLympiad")

DEFAULT_BASE_FILES = [
    ROOT / "final_sft_train_instruct_clean_v1.jsonl",
    ROOT / "final_sft_val_instruct_clean_v1.jsonl",
    ROOT / "final_sft_train.jsonl",
    ROOT / "final_sft_val.jsonl",
]

DEFAULT_SOURCES = [
    (Path(r"C:\lora_training\OLympiad\_raw\math_dataset.jsonl"), "math_raw", 7000),
    (Path(r"C:\lora_training\math\olympiad_dataset.jsonl"), "olympiad_local", 650),
    (Path(r"C:\lora_training\math\aops_dataset_fixed.jsonl"), "aops_fixed", 350),
]


def normalize_problem(text: str) -> str:
    text = text.lower()
    text = re.sub(r"solve the following (?:olympiad )?problem:?", "", text)
    text = re.sub(r"give a full solution with clear reasoning\.?", "", text)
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
    if len(problem.split()) < 4 or len(solution.split()) < 8:
        return False
    low = solution.lower()
    bad = ["i can't", "i cannot", "as an ai", "insufficient information", "no solution"]
    return not any(marker in low for marker in bad)


def load_base_hashes(paths: list[Path]) -> set[str]:
    hashes = set()
    for path in paths:
        for _, record in load_jsonl(path) or []:
            problem = get_problem(record)
            if problem:
                hashes.add(problem_hash(problem))
    return hashes


def collect_source(path: Path, source_name: str, limit: int, blocked_hashes: set[str], seen_hashes: set[str]) -> list[dict]:
    records = []
    for line_number, record in load_jsonl(path) or []:
        problem = get_problem(record)
        solution = get_solution(record)
        if not is_usable(problem, solution):
            continue
        qhash = problem_hash(problem)
        if qhash in blocked_hashes or qhash in seen_hashes:
            continue
        seen_hashes.add(qhash)
        records.append({
            "problem": problem,
            "solution": solution,
            "source": source_name,
            "source_path": str(path),
            "source_line": line_number,
            "_qhash": qhash,
            "topic": record.get("subject") or record.get("topic") or "",
            "level": record.get("level", ""),
            "unique_id": record.get("unique_id", ""),
        })
        if len(records) >= limit:
            break
    return records


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(ROOT / "new_math_core_candidates_8k.jsonl"))
    parser.add_argument("--target", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise SystemExit(f"Output exists: {output}. Use a new filename or --overwrite.")

    random.seed(args.seed)
    blocked = load_base_hashes(DEFAULT_BASE_FILES)
    seen = set()
    all_records = []
    stats = []

    for path, source_name, source_limit in DEFAULT_SOURCES:
        remaining = max(args.target - len(all_records), 0)
        if remaining <= 0:
            break
        limit = min(source_limit, remaining)
        records = collect_source(path, source_name, limit, blocked, seen)
        all_records.extend(records)
        stats.append((source_name, len(records), str(path)))

    random.shuffle(all_records)
    all_records = all_records[:args.target]

    with output.open("w", encoding="utf-8") as handle:
        for record in all_records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"base_unique_hashes={len(blocked)}")
    print(f"output={output}")
    print(f"records={len(all_records)}")
    for source_name, count, path in stats:
        print(f"{source_name}: {count} <- {path}")


if __name__ == "__main__":
    main()
