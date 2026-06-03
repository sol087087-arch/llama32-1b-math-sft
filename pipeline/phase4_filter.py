#!/usr/bin/env python3
"""
phase4_filter.py — Quality filter and deduplication for generated solutions.

Filters applied (in order):
  1. Minimum solution length (rejects empty / too short)
  2. Answer presence (must contain Answer: or \\boxed{ or Therefore or QED)
  3. Step structure validation (at least 2 steps for direct/cot types)
  4. Max word count guard (rejects verbose solutions that would overflow 1B context)
  5. No refusal / hallucination markers
  6. Deduplication by problem prefix hash

After filtering: samples up to TARGET_SIZE.

Input:  solutions_10k.jsonl
Output: sft_phase1_7k.jsonl
"""

import json
import re
import random
import hashlib
from pathlib import Path
from collections import defaultdict

random.seed(42)

INPUT_PATH  = Path(r"C:\lora_training\OLympiad\solutions_10k.jsonl")
OUTPUT_PATH = Path(r"C:\lora_training\OLympiad\sft_phase1_7k.jsonl")

TARGET_SIZE  = None      # no cap — keep everything that passes quality filters
MAX_WORDS    = 280       # assistant response word cap (keeps context < 512 tokens)
MIN_CHARS    = 40        # minimum assistant response length

# Markers that indicate a bad / refused response
BAD_MARKERS = [
    "i cannot",
    "i can't",
    "i'm sorry",
    "i apologize",
    "as an ai",
    "i don't have access",
    "cannot provide",
    "this problem is too",       # "this problem is too complex/hard"
    "this problem is beyond",     # "this problem is beyond my ability"
    "this problem cannot",        # "this problem cannot be solved"
]


def load_jsonl(path: Path) -> list[dict]:
    records = []
    if not path.exists():
        print(f"  [WARN] Not found: {path}")
        return records
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    return records


def get_assistant_text(record: dict) -> str | None:
    for m in record.get("messages", []):
        if m.get("role") == "assistant":
            return m.get("content", "").strip()
    return None


def get_user_text(record: dict) -> str | None:
    for m in record.get("messages", []):
        if m.get("role") == "user":
            return m.get("content", "").strip()
    return None


def problem_hash(text: str) -> str:
    """Hash by bag-of-numbers + last 100 chars — avoids false dupes on
    paraphrased problems that start identically ('Find the value of...')."""
    numbers = sorted(re.findall(r"-?\d+\.?\d*", text))
    sig = "|".join(numbers) + "||" + text[-100:]
    return hashlib.md5(sig.encode("utf-8")).hexdigest()


def has_answer_marker(text: str) -> bool:
    low = text.lower()
    return (
        "answer:" in low
        or r"\boxed{" in text
        or "therefore" in low
        or "thus," in low
        or "qed" in low.replace(" ", "")
        or "∎" in text
    )


def has_step_structure(text: str, sol_type: str) -> bool:
    if sol_type in ("direct", "cot"):
        # Must have at least 2 numbered steps or "Step N:"
        steps = re.findall(r"(?:Step\s*\d+[:.]|^\d+\.)", text, re.MULTILINE | re.IGNORECASE)
        return len(steps) >= 2
    if sol_type == "proof":
        return len(text.strip()) > 80
    if sol_type == "multi":
        return "Method" in text or "Approach" in text or "Way" in text
    if sol_type == "selfcorrect":
        return any(w in text.lower() for w in ["wait", "correction", "mistake", "error", "actually"])
    return True


def is_bad_response(text: str) -> bool:
    low = text.lower()
    return any(marker in low for marker in BAD_MARKERS)


def filter_record(record: dict, seen_hashes: set) -> tuple[bool, str]:
    """Returns (keep, reason_if_rejected)."""
    assistant = get_assistant_text(record)
    user      = get_user_text(record)
    sol_type  = record.get("sol_type", "direct")

    if not assistant or not user:
        return False, "missing_content"

    if len(assistant) < MIN_CHARS:
        return False, "too_short"

    word_count = len(assistant.split())
    if word_count > MAX_WORDS:
        return False, f"too_verbose_{word_count}w"

    if is_bad_response(assistant):
        return False, "refusal_or_bad"

    if not has_answer_marker(assistant):
        return False, "no_answer"

    if not has_step_structure(assistant, sol_type):
        return False, f"no_steps_{sol_type}"

    h = problem_hash(user)
    if h in seen_hashes:
        return False, "duplicate"
    seen_hashes.add(h)

    return True, "ok"


def main():
    print("=" * 60)
    print("Phase 4: Filter + Dedup")
    print("=" * 60)

    records = load_jsonl(INPUT_PATH)
    print(f"Input: {len(records):,} records")

    seen_hashes: set[str] = set()
    kept = []
    reject_reasons: dict[str, int] = defaultdict(int)

    for record in records:
        keep, reason = filter_record(record, seen_hashes)
        if keep:
            kept.append(record)
        else:
            reject_reasons[reason] += 1

    print(f"\nKept:     {len(kept):,}")
    print(f"Rejected: {sum(reject_reasons.values()):,}")
    for reason, count in sorted(reject_reasons.items(), key=lambda x: -x[1]):
        print(f"  {reason:30s}: {count:,}")

    # Solution type distribution in kept
    type_dist: dict[str, int] = defaultdict(int)
    for r in kept:
        type_dist[r.get("sol_type", "unknown")] += 1
    print(f"\nSolution type distribution:")
    for t, c in sorted(type_dist.items()):
        print(f"  {t:15s}: {c:,}")

    # Stratified sampling if TARGET_SIZE is set (preserves sol_type distribution)
    if TARGET_SIZE and len(kept) > TARGET_SIZE:
        by_type: dict[str, list] = defaultdict(list)
        for r in kept:
            by_type[r.get("sol_type", "unknown")].append(r)
        sampled = []
        for t, items in by_type.items():
            n = max(1, round(len(items) / len(kept) * TARGET_SIZE))
            random.shuffle(items)
            sampled.extend(items[:n])
        random.shuffle(sampled)
        kept = sampled[:TARGET_SIZE]
        print(f"\n  Stratified sample: {len(kept):,} (target={TARGET_SIZE})")

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for record in kept:
            out = {k: v for k, v in record.items() if not k.startswith("_")}
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(kept):,} records -> {OUTPUT_PATH}")
    print("\nNext: python phase5_final_merge.py")


if __name__ == "__main__":
    main()
