#!/usr/bin/env python3
"""
Build a non-destructive benchmark-aligned math SFT queue.

This queue uses only train splits with known answers:
- GSM8K train
- SVAMP train

It is intended for cheap teacher rewriting into strict Llama instruction data:
compact steps plus a terminal `Answer: \\boxed{...}` line.
"""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from datasets import load_dataset


PROJECT = Path(r"C:\lora_training\math_professor_sft")
OLYMPIAD = Path(r"C:\lora_training\OLympiad")

DEFAULT_BLOCK_FILES = [
    OLYMPIAD / "final_sft_train_math_strict_v2.jsonl",
    OLYMPIAD / "final_sft_val_math_strict_v2.jsonl",
    OLYMPIAD / "final_sft_train_math_strict_v2_plus_openrouter_agentic_v1.jsonl",
    PROJECT / "data" / "intermediate" / "benchmark_aligned_core_v2_queue_8k.jsonl",
    PROJECT / "data" / "generated" / "openrouter_benchmark_core_v2_smoke_24.jsonl",
    PROJECT / "data" / "generated" / "openrouter_benchmark_core_v2_full.jsonl",
]


def normalize_problem(text: str) -> str:
    text = str(text or "").lower()
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def problem_hash(text: str) -> str:
    return hashlib.md5(normalize_problem(text).encode("utf-8")).hexdigest()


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


def load_blocked_hashes(paths: list[Path]) -> set[str]:
    blocked = set()
    for path in paths:
        for _, record in load_jsonl(path) or []:
            problem = get_problem(record)
            if problem:
                blocked.add(problem_hash(problem))
            qhash = record.get("_qhash")
            if qhash:
                blocked.add(str(qhash))
    return blocked


def extract_gsm8k_answer(answer: str) -> str:
    match = re.search(r"####\s*([^\n]+)", answer)
    if not match:
        return ""
    return match.group(1).strip().replace(",", "")


def clean_gsm8k_solution(answer: str) -> str:
    return re.sub(r"<<[^<>]+>>", "", answer).strip()


def collect_gsm8k(blocked: set[str]) -> list[dict]:
    rows = load_dataset("gsm8k", "main")["train"]
    records = []
    for index, row in enumerate(rows):
        problem = str(row["question"]).strip()
        expected = extract_gsm8k_answer(row["answer"])
        qhash = problem_hash(problem)
        if not problem or not expected or qhash in blocked:
            continue
        records.append(
            {
                "problem": problem,
                "solution": clean_gsm8k_solution(row["answer"]),
                "expected_answer": expected,
                "source": "gsm8k_train",
                "source_id": f"gsm8k_train_{index}",
                "_qhash": qhash,
                "topic": "grade_school_math",
                "level": "word_problem",
            }
        )
    return records


def collect_svamp(blocked: set[str]) -> list[dict]:
    rows = load_dataset("ChilleD/SVAMP")["train"]
    records = []
    for index, row in enumerate(rows):
        problem = str(row.get("question_concat") or f"{row['Body']} {row['Question']}").strip()
        expected = str(row["Answer"]).strip().replace(",", "")
        qhash = problem_hash(problem)
        if not problem or not expected or qhash in blocked:
            continue
        equation = str(row.get("Equation") or "").strip()
        solution = f"Use the equation {equation} to compute the requested quantity. #### {expected}"
        records.append(
            {
                "problem": problem,
                "solution": solution,
                "expected_answer": expected,
                "source": "svamp_train",
                "source_id": str(row.get("ID") or f"svamp_train_{index}"),
                "_qhash": qhash,
                "topic": "grade_school_math",
                "level": str(row.get("Type") or "word_problem"),
            }
        )
    return records


def write_jsonl(path: Path, records: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=8000)
    parser.add_argument(
        "--output",
        default=str(PROJECT / "data" / "intermediate" / "benchmark_aligned_core_v2_queue_8k.jsonl"),
    )
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise SystemExit(f"Output exists: {output}. Use a new filename or --overwrite.")

    blocked = load_blocked_hashes(DEFAULT_BLOCK_FILES)
    records = collect_gsm8k(blocked) + collect_svamp(blocked)
    records = records[: args.target]

    write_jsonl(output, records)
    counts = Counter(record["source"] for record in records)
    report = output.with_name(output.stem + "_report.txt")
    report.write_text(
        "\n".join(
            [
                f"output={output}",
                f"records={len(records)}",
                f"target={args.target}",
                f"blocked_hashes={len(blocked)}",
                f"sources={dict(counts)}",
                "policy=train_splits_only; no GSM8K/SVAMP test contamination",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
