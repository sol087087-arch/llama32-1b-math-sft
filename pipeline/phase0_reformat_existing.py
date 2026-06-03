#!/usr/bin/env python3
"""
phase0_reformat_existing.py

Converts khan_hard_cot_dataset.jsonl (3,300 examples with CoT)
into SFT-ready messages format for Llama 1B.

Distribution:
  ~65% — pure neutral instruct (no intro, direct Step 1/Step 2/Answer)
  ~35% — mild tutoring style (varied openers, light warmth, no constant flourishes)

Output: sft_phase0_3k.jsonl
"""

import json
import re
import random
import hashlib
from pathlib import Path

INPUT_PATH  = Path(r"C:\lora_training\output\khan_hard_cot_dataset.jsonl")
OUTPUT_PATH = Path(r"C:\lora_training\OLympiad\sft_phase0_3k.jsonl")

random.seed(42)

# ── Varied openers for tutoring style (rotated, never the same every time) ──
TUTORING_OPENERS = [
    "Let's solve this step by step.",
    "Here's one way to approach it.",
    "We can work through this systematically.",
    "Let's work through this carefully.",
    "Here's how to tackle this.",
    "We'll break this into clear steps.",
    "Let's set up the problem.",
    "Here's the reasoning:",
]

# Style instruction variants (used in system for ~35% of examples)
STYLE_INSTRUCTIONS = [
    "Explain like a patient tutor.",
    "Give a concise, structured explanation.",
    "Respond in structured academic style.",
    "Act as a teacher and explain the intuition.",
    "Walk through this step by step, as if teaching.",
]


def load_jsonl(path: Path) -> list[dict]:
    records = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return records


def extract_solution_plan(cot: str) -> list[str]:
    """Extract numbered steps from Solution Plan section."""
    # Look for Solution Plan section
    plan_match = re.search(
        r"(?:Solution Plan|solution plan)\s*\n(.*?)(?:\n(?:Full Solution|full solution|##|\*\*Full|\Z))",
        cot, re.DOTALL | re.IGNORECASE
    )
    if plan_match:
        plan_text = plan_match.group(1)
        steps = re.findall(r"^\s*\d+\.\s+(.+)", plan_text, re.MULTILINE)
        if steps:
            return steps
    # Fallback: grab any numbered list from anywhere
    steps = re.findall(r"^\s*\d+\.\s+(.+)", cot, re.MULTILINE)
    if len(steps) > 8:
        _FALLBACK_TRUNCATIONS.append(len(steps))
    return steps[:8] if steps else []


# Track how often fallback truncation fires
_FALLBACK_TRUNCATIONS: list[int] = []


def extract_answer(cot: str, original_answer: str) -> str:
    """Extract final answer — prefer \boxed{}, fallback to original_answer."""
    boxed = re.findall(r"\\boxed\{[^}]+\}", cot)
    if boxed:
        return boxed[-1]
    return original_answer.strip()


def build_neutral_response(steps: list[str], answer: str) -> str:
    """Pure neutral format: Step 1: ... Answer: ..."""
    if not steps:
        return f"Answer: {answer}"
    lines = [f"Step {i+1}: {s.strip()}" for i, s in enumerate(steps)]
    lines.append(f"Answer: {answer}")
    return "\n".join(lines)


def build_tutoring_response(steps: list[str], answer: str) -> str:
    """Tutoring style with varied opener, same underlying structure."""
    opener = random.choice(TUTORING_OPENERS)
    if not steps:
        return f"{opener}\n\nAnswer: {answer}"
    lines = [opener, ""]
    for i, s in enumerate(steps):
        lines.append(f"Step {i+1}: {s.strip()}")
    lines.append(f"\nAnswer: {answer}")
    return "\n".join(lines)


def convert_record(record: dict, idx: int) -> dict | None:
    problem = record.get("problem", "").strip()
    original_answer = record.get("original_answer", "").strip()
    cot = record.get("cot", "").strip()
    topic = record.get("topic", "")
    subtopic = record.get("subtopic", "")

    if not problem or not cot:
        return None

    steps = extract_solution_plan(cot)
    answer = extract_answer(cot, original_answer)

    # 65% neutral, 35% tutoring style (random, not tied to index position)
    use_tutoring = random.random() < 0.35
    use_style_system = use_tutoring and random.random() < 0.20  # ~20% of tutoring get system prompt

    if use_tutoring:
        assistant_text = build_tutoring_response(steps, answer)
    else:
        assistant_text = build_neutral_response(steps, answer)

    messages = []
    if use_style_system:
        style = STYLE_INSTRUCTIONS[idx % len(STYLE_INSTRUCTIONS)]
        messages.append({"role": "system", "content": style})

    messages.append({"role": "user", "content": problem})
    messages.append({"role": "assistant", "content": assistant_text})

    return {
        "messages": messages,
        "topic": topic,
        "subtopic": subtopic,
        "source": "khan_cot",
        "style": "tutoring" if use_tutoring else "neutral",
        "_hash": hashlib.md5(problem.encode()).hexdigest(),
    }


def main():
    print(f"Loading: {INPUT_PATH}")
    records = load_jsonl(INPUT_PATH)
    print(f"Loaded {len(records)} records")

    seen_hashes = set()
    output = []
    skipped = 0

    for idx, record in enumerate(records):
        result = convert_record(record, idx)
        if result is None:
            skipped += 1
            continue

        h = result["_hash"]
        if h in seen_hashes:
            skipped += 1
            continue
        seen_hashes.add(h)
        output.append(result)

    random.shuffle(output)

    # Style distribution report
    neutral_count = sum(1 for r in output if r["style"] == "neutral")
    tutoring_count = sum(1 for r in output if r["style"] == "tutoring")
    print(f"\nDistribution:")
    print(f"  Neutral:  {neutral_count} ({neutral_count/len(output)*100:.1f}%)")
    print(f"  Tutoring: {tutoring_count} ({tutoring_count/len(output)*100:.1f}%)")
    print(f"  Skipped:  {skipped}")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for record in output:
            # Remove internal _hash before writing
            out = {k: v for k, v in record.items() if k != "_hash"}
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    # Report fallback truncations
    if _FALLBACK_TRUNCATIONS:
        print(f"\n  [WARN] Fallback step truncation fired {len(_FALLBACK_TRUNCATIONS)} times")
        print(f"         Original step counts: {sorted(_FALLBACK_TRUNCATIONS, reverse=True)[:10]}...")
    else:
        print(f"\n  [OK] No fallback truncations.")

    print(f"\nSaved {len(output)} records -> {OUTPUT_PATH}")
    print("\nSample (first record):")
    if output:
        sample = output[0]
        for m in sample["messages"]:
            print(f"  [{m['role']}]: {m['content'][:120]}...")


if __name__ == "__main__":
    main()
