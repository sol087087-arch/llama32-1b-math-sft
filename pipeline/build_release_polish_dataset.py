#!/usr/bin/env python3
"""Build a small release-polish SFT set for the champion adapter.

The goal is not to change the model's math coverage. It is to reinforce
release-critical behavior: use relevant numbers, put a clean boxed answer on
the final line, and stop after the answer. The trainer marks the assistant
turn's closing <|eot_id|> as trainable, so short examples are deliberately
repeated to make the stop token the next-token winner after boxed answers.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
from pathlib import Path


PROJECT = Path(r"C:\lora_training\math_professor_sft")
DEFAULT_REPAIR = PROJECT / "data" / "generated" / "synthetic_svamp_repair_v1_3000.jsonl"
DEFAULT_OPENROUTER_REPAIR = (
    PROJECT / "data" / "generated" / "openrouter_targeted_v1_repair_k3_264.agentic_selected.jsonl"
)
DEFAULT_OUTPUT = PROJECT / "data" / "generated" / "release_polish_sft_v1.jsonl"

SYSTEM_MATH = """You are a precise mathematical reasoner.
Use only relevant numbers.
Give 1-3 short steps and stop immediately after the final answer.
Final line must be exactly `Answer: \\boxed{...}`."""

SYSTEM_GENERAL = """You are a concise assistant.
Answer directly in one short paragraph.
Do not invent calculations when the user is not asking for math."""


def qhash(text: str) -> str:
    clean = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.md5(clean.encode("utf-8")).hexdigest()


def boxed(value: str | int) -> str:
    return f"Answer: \\boxed{{{value}}}"


def record(system: str, user: str, assistant: str, source: str, idx: int) -> dict:
    return {
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant.strip()},
        ],
        "source": source,
        "topic": "release_polish",
        "level": "behavior_repair",
        "source_id": f"{source}_{idx:05d}",
        "_qhash": qhash(user),
    }


def read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and isinstance(row.get("messages"), list):
                rows.append(row)
    return rows


def normalize_math_row(row: dict, source: str, idx: int) -> dict | None:
    messages = row.get("messages")
    if not isinstance(messages, list) or len(messages) < 2:
        return None

    user = next((m.get("content", "") for m in messages if m.get("role") == "user"), "").strip()
    assistant = next((m.get("content", "") for m in messages if m.get("role") == "assistant"), "").strip()
    if not user or not assistant:
        return None

    if "Answer:" not in assistant:
        expected = str(row.get("expected_answer", "")).strip()
        if not expected:
            return None
        assistant = assistant.rstrip() + "\n" + boxed(expected)

    assistant = re.sub(r"\n{3,}", "\n\n", assistant).strip()
    return record(SYSTEM_MATH, user, assistant, source, idx)


def deterministic_stop_cases() -> list[dict]:
    cases: list[tuple[str, str, str]] = [
        (
            "Maya has 12 stickers. She gives 5 away and buys 9 more. How many stickers does she have now?",
            "Step 1: After giving 5 away, Maya has 12 - 5 = 7 stickers.\nStep 2: After buying 9 more, she has 7 + 9 = 16 stickers.\n"
            + boxed(16),
            "basic_stop",
        ),
        (
            "A bus has 36 seats, but only 18 passengers are on it. At the next stop, 7 passengers get off and 4 get on. The route is 12 miles long. How many passengers are on the bus now?",
            "Step 1: The seats and route length are irrelevant; start with 18 passengers.\nStep 2: The new count is 18 - 7 + 4 = 15.\n"
            + boxed(15),
            "irrelevant_numbers",
        ),
        (
            "Four baskets contain 6 apples each. If 5 apples are removed from the total, how many apples remain?",
            "Step 1: The baskets contain 4 * 6 = 24 apples total.\nStep 2: After removing 5 apples, 24 - 5 = 19 apples remain.\n"
            + boxed(19),
            "per_unit_total",
        ),
        (
            "Solve and put only the final value in \\boxed{}: If 3x + 7 = 28, what is x?",
            "Step 1: Subtract 7 from both sides: 3x = 21.\nStep 2: Divide by 3: x = 7.\n"
            + boxed(7),
            "boxed_instruction",
        ),
        (
            "A notebook costs $4. Lina buys 3 notebooks. What is the total cost? Answer briefly and stop after the answer.",
            "Step 1: The total cost is 3 * 4 = 12 dollars.\n" + boxed(12),
            "brief_stop",
        ),
    ]
    return [record(SYSTEM_MATH, user, answer, f"release_polish_{tag}", i + 1) for i, (user, answer, tag) in enumerate(cases)]


def stop_token_drill_cases() -> list[dict]:
    cases: list[tuple[str, str, str]] = [
        ("Compute 8 + 7. Return only the boxed answer.", boxed(15), "answer_only_add"),
        ("Compute 21 - 6. Return only the boxed answer.", boxed(15), "answer_only_sub"),
        ("Compute 4 * 6. Return only the boxed answer.", boxed(24), "answer_only_mul"),
        ("Compute 45 / 9. Return only the boxed answer.", boxed(5), "answer_only_div"),
        ("What is 3x if x = 7? Return only the boxed answer.", boxed(21), "answer_only_var"),
        ("If a rectangle has sides 5 and 9, what is its area? Return only the boxed answer.", boxed(45), "answer_only_area"),
        ("A child has 10 marbles and gets 3 more. Return only the boxed answer.", boxed(13), "answer_only_word"),
        ("Solve 2x = 18. Return only the boxed answer.", boxed(9), "answer_only_eq"),
        ("What is the final answer format?", r"Answer: \boxed{\text{final value}}", "format_only"),
        ("When the final boxed answer is written, what should you do next?", r"Answer: \boxed{\text{stop}}", "stop_instruction"),
    ]
    return [record(SYSTEM_MATH, user, answer, f"release_polish_stop_drill_{tag}", i + 1) for i, (user, answer, tag) in enumerate(cases)]


def deterministic_general_cases() -> list[dict]:
    cases = [
        (
            "In one sentence, explain what this model is useful for.",
            "This model is useful as a small math-SFT base for concise step-by-step arithmetic and boxed final answers.",
        ),
        (
            "Write a short release note for a math-SFT checkpoint.",
            "This checkpoint improves small-model math behavior while remaining an experimental base for further LoRA, DPO, or task-specific tuning.",
        ),
        (
            "What should someone check before trusting a benchmark score?",
            "They should check the prompt, harness, answer extractor, retries, sampling settings, and whether the score measures plain weights or an assisted evaluation setup.",
        ),
    ]
    return [record(SYSTEM_GENERAL, user, answer, "release_polish_general", i + 1) for i, (user, answer) in enumerate(cases)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repair", default=str(DEFAULT_REPAIR))
    parser.add_argument("--openrouter-repair", default=str(DEFAULT_OPENROUTER_REPAIR))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--target", type=int, default=1400)
    parser.add_argument("--stop-repeats", type=int, default=90)
    parser.add_argument("--drill-repeats", type=int, default=70)
    parser.add_argument("--general-repeats", type=int, default=45)
    parser.add_argument("--repair-quota", type=int, default=260)
    parser.add_argument("--openrouter-quota", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20260602)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise SystemExit(f"Output exists: {output}. Use --overwrite or choose a new path.")

    rng = random.Random(args.seed)
    rows = deterministic_stop_cases() * args.stop_repeats
    rows.extend(stop_token_drill_cases() * args.drill_repeats)
    rows.extend(deterministic_general_cases() * args.general_repeats)

    repair_rows = [
        normalize_math_row(row, "release_polish_svamp_repair", i + 1)
        for i, row in enumerate(read_jsonl(Path(args.repair)))
    ]
    repair_rows = [row for row in repair_rows if row]
    rng.shuffle(repair_rows)
    rows.extend(repair_rows[: max(0, min(args.repair_quota, args.target - len(rows)))])

    openrouter_rows = [
        normalize_math_row(row, "release_polish_openrouter_repair", i + 1)
        for i, row in enumerate(read_jsonl(Path(args.openrouter_repair)))
    ]
    openrouter_rows = [row for row in openrouter_rows if row]
    rng.shuffle(openrouter_rows)
    rows.extend(openrouter_rows[: min(args.openrouter_quota, len(openrouter_rows))])

    weighted_prefixes = (
        "release_polish_basic_stop",
        "release_polish_irrelevant_numbers",
        "release_polish_per_unit_total",
        "release_polish_boxed_instruction",
        "release_polish_brief_stop",
        "release_polish_stop_drill",
        "release_polish_general",
    )
    deduped: list[dict] = []
    seen: set[str] = set()
    for row in rows:
        if row["source"].startswith(weighted_prefixes):
            deduped.append(row)
            continue
        key = row["_qhash"]
        if key in seen:
            continue
        seen.add(key)
        deduped.append(row)

    rng.shuffle(deduped)
    final = deduped[: args.target]
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in final:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    report = output.with_suffix(".report.txt")
    counts: dict[str, int] = {}
    for row in final:
        counts[row["source"]] = counts.get(row["source"], 0) + 1
    report.write_text(
        "\n".join(
            [
                f"output={output}",
                f"records={len(final)}",
                f"seed={args.seed}",
                "policy=small release-polish SFT; deterministic stop cases plus existing repair data",
                "",
                "source_counts:",
                *[f"  {key}: {value}" for key, value in sorted(counts.items())],
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
