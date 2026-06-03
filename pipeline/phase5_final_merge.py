#!/usr/bin/env python3
"""
phase5_final_merge.py — Merge all SFT sources, produce train/val split.

Sources:
  1. sft_phase0_3k.jsonl        — khan CoT reformatted (3,300 examples)
  2. sft_phase1_7k.jsonl        — synthetic paraphrase+solution (7,000 examples)
  3. diverse_11k_llama.jsonl    — existing olympiad-style (top 2k filtered)

Holdout strategy (IMPORTANT):
  Val set is NOT a random 10% of train.
  Val is sampled from DIFFERENT distribution:
    - From complete/cot_with_answer_clean.jsonl (different wording style)
    - OR from hf_olympiad_new.jsonl (different source entirely)
  This gives a real estimate of generalization, not optimistic in-distribution score.

Output:
  final_sft_train.jsonl   (~10k examples)
  final_sft_val.jsonl     (~500 held-out, distribution-shifted)
"""

import json
import re
import random
import hashlib
from pathlib import Path
from collections import defaultdict

random.seed(42)

# ── Paths ──────────────────────────────────────────────────────────────────
PHASE0     = Path(r"C:\lora_training\OLympiad\sft_phase0_3k.jsonl")
PHASE1     = Path(r"C:\lora_training\OLympiad\sft_phase1_7k.jsonl")
DIVERSE    = Path(r"C:\lora_training\OLympiad\diverse_11k_llama.jsonl")
PROF_DLG   = Path(r"C:\lora_training\professor_dialogues\professor_dialogues_llama.jsonl")
HOLDOUT_A  = Path(r"C:\lora_training\OLympiad\complete\cot_with_answer_clean.jsonl")
HOLDOUT_B  = Path(r"C:\lora_training\olympiad_new\hf_olympiad_new.jsonl")

TRAIN_OUT  = Path(r"C:\lora_training\OLympiad\final_sft_train.jsonl")
VAL_OUT    = Path(r"C:\lora_training\OLympiad\final_sft_val.jsonl")

TARGET_TRAIN = None   # no cap — keep all quality-filtered examples
TARGET_VAL   = 500

MAX_WORDS_TRAIN = 280   # assistant response cap (same as filter)
MAX_WORDS_VAL   = 400   # val can be slightly longer (we're evaluating, not training)

CHATML_SYSTEM = "You are a mathematical olympiad solver. Given a problem, produce a complete and rigorous solution.\nRules:\n- Be mathematically correct and justify every nontrivial step.\n- Do not include failed attempts or self-corrections.\n- Use precise mathematical language.\n- End with a clearly stated final answer. For numeric answers, use \\boxed{}."


# ── Helpers ────────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> list[dict]:
    records = []
    if not path.exists():
        print(f"  [SKIP] Not found: {path.name}")
        return records
    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    records.append(json.loads(line))
                except Exception:
                    pass
    print(f"  Loaded {len(records):,}  <- {path.name}")
    return records


def problem_hash(text: str) -> str:
    return hashlib.md5(text[:120].encode("utf-8")).hexdigest()


CYRILLIC_RE = re.compile(r"[Ѐ-ӿ]")

def is_russian(text: str) -> bool:
    """True if text has significant Cyrillic content (>5% of alpha chars)."""
    alpha = [c for c in text if c.isalpha()]
    if not alpha:
        return False
    cyrillic = sum(1 for c in alpha if "Ѐ" <= c <= "ӿ")
    return cyrillic / len(alpha) > 0.05


def get_user(record: dict) -> str:
    """Extract user message from messages list or ChatML/Llama3 text field."""
    if "messages" in record:
        for m in record["messages"]:
            if m.get("role") == "user":
                return m.get("content", "").strip()
    text = record.get("text", "")
    # Llama 3 native format
    m = re.search(r"<\|start_header_id\|>user<\|end_header_id\|>\s*(.*?)<\|eot_id\|>", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    # ChatML format (diverse_11k_llama)
    m = re.search(r"<\|im_start\|>user\n(.*?)<\|im_end\|>", text, re.DOTALL)
    return m.group(1).strip() if m else ""


def get_assistant(record: dict) -> str:
    if "messages" in record:
        for m in record["messages"]:
            if m.get("role") == "assistant":
                return m.get("content", "").strip()
    text = record.get("text", "")
    # Llama 3 native format
    m = re.search(r"<\|start_header_id\|>assistant<\|end_header_id\|>\s*(.*?)<\|eot_id\|>", text, re.DOTALL)
    if m:
        return m.group(1).strip()
    # ChatML format
    m = re.search(r"<\|im_start\|>assistant\n(.*?)<\|im_end\|>", text, re.DOTALL)
    return m.group(1).strip() if m else ""


def to_messages(record: dict) -> dict | None:
    """Normalize any record to {messages: [...]} format."""
    if "messages" in record:
        user = get_user(record)
        asst = get_assistant(record)
        if not user or not asst:
            return None
        msgs = [m for m in record["messages"] if m.get("role") in ("system", "user", "assistant")]
        return {
            "messages": msgs,
            "topic":    record.get("topic", ""),
            "subtopic": record.get("subtopic", ""),
            "source":   record.get("source", ""),
            "sol_type": record.get("sol_type", ""),
        }

    # Llama 3 / ChatML text field formats
    user = get_user(record)
    asst = get_assistant(record)
    if not user or not asst:
        return None
    # Detect source format
    text = record.get("text", "")
    src = "prof_dialogues" if "<|start_header_id|>" in text else "diverse_llama"
    return {
        "messages": [
            {"role": "user",      "content": user},
            {"role": "assistant", "content": asst},
        ],
        "source": src,
    }


def word_count_ok(record: dict, max_words: int) -> bool:
    asst = get_assistant(record)
    return len(asst.split()) <= max_words


def load_and_normalize(path: Path, max_words: int, limit: int | None = None,
                       filter_russian: bool = False) -> list[dict]:
    raw = load_jsonl(path)
    normalized = []
    skipped_ru = 0
    for r in raw:
        n = to_messages(r)
        if not n:
            continue
        if not word_count_ok(n, max_words):
            continue
        if filter_russian:
            u = get_user(n)
            a = get_assistant(n)
            if is_russian(u) or is_russian(a):
                skipped_ru += 1
                continue
        normalized.append(n)
        if limit and len(normalized) >= limit * 3:
            break
    if skipped_ru:
        print(f"    (filtered {skipped_ru} Russian-language records)")
    return normalized


# ── Build train set ────────────────────────────────────────────────────────

def build_train(seen_hashes: set) -> list[dict]:
    print("\nBuilding TRAIN set...")

    sources = []
    # Source 1: phase0 (3k)
    p0 = load_and_normalize(PHASE0, MAX_WORDS_TRAIN)
    sources.append(("phase0", p0))

    # Source 2: phase1 (7k+)
    p1 = load_and_normalize(PHASE1, MAX_WORDS_TRAIN)
    sources.append(("phase1", p1))

    # Source 3: diverse_11k (top 2k after filter)
    diverse = load_and_normalize(DIVERSE, MAX_WORDS_TRAIN, limit=2000)
    random.shuffle(diverse)
    diverse = diverse[:2000]
    sources.append(("diverse", diverse))

    # Source 4: professor dialogues (~2.7k, English-only, stylistic layer)
    prof = load_and_normalize(PROF_DLG, max_words=400, filter_russian=True)
    random.shuffle(prof)
    sources.append(("prof_dialogues", prof))

    train = []
    for src_name, records in sources:
        added = 0
        for record in records:
            user = get_user(record)
            h = problem_hash(user)
            if h in seen_hashes:
                continue
            seen_hashes.add(h)
            record["source"] = record.get("source") or src_name
            train.append(record)
            added += 1
        print(f"  {src_name:12s}: added {added:,}")

    random.shuffle(train)

    if TARGET_TRAIN and len(train) > TARGET_TRAIN:
        train = train[:TARGET_TRAIN]

    return train


# ── Build distribution-shifted val set ────────────────────────────────────

def build_val(seen_hashes: set) -> list[dict]:
    print("\nBuilding VAL set (distribution-shifted)...")

    val_candidates = []

    # Holdout A: cot_with_answer_clean — different wording style
    ha = load_and_normalize(HOLDOUT_A, MAX_WORDS_VAL)
    random.shuffle(ha)
    val_candidates.extend(ha[:1000])
    print(f"  holdout_A candidates: {min(len(ha), 1000)}")

    # Holdout B: hf_olympiad_new — different source entirely
    hb = load_and_normalize(HOLDOUT_B, MAX_WORDS_VAL)
    random.shuffle(hb)
    val_candidates.extend(hb[:500])
    print(f"  holdout_B candidates: {min(len(hb), 500)}")

    random.shuffle(val_candidates)

    val = []
    val_hashes: set[str] = set()
    for record in val_candidates:
        user = get_user(record)
        if not user:
            continue
        h = problem_hash(user)
        if h in seen_hashes or h in val_hashes:
            continue  # already in train or duplicated val
        val_hashes.add(h)
        val.append(record)
        if len(val) >= TARGET_VAL:
            break

    print(f"  Val size: {len(val):,} (target: {TARGET_VAL})")
    return val


# ── Stats ─────────────────────────────────────────────────────────────────

def print_stats(records: list[dict], label: str):
    print(f"\n{label} stats ({len(records):,} records):")
    sol_types: dict[str, int] = defaultdict(int)
    word_counts = []
    for r in records:
        sol_types[r.get("sol_type", "unknown")] += 1
        asst = get_assistant(r)
        word_counts.append(len(asst.split()))
    for t, c in sorted(sol_types.items()):
        print(f"  sol_type={t:15s}: {c:,}")
    if word_counts:
        avg = sum(word_counts) / len(word_counts)
        print(f"  avg words/response: {avg:.0f}  (max: {max(word_counts)}, min: {min(word_counts)})")


# ── Main ──────────────────────────────────────────────────────────────────

def main():
    print("=" * 60)
    print("Phase 5: Final Merge + Train/Val Split")
    print("=" * 60)

    seen_hashes: set[str] = set()
    train = build_train(seen_hashes)
    val   = build_val(seen_hashes)

    # Write train
    with open(TRAIN_OUT, "w", encoding="utf-8") as f:
        for r in train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Write val
    with open(VAL_OUT, "w", encoding="utf-8") as f:
        for r in val:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print_stats(train, "TRAIN")
    print_stats(val, "VAL")

    print(f"\n{'='*60}")
    print(f"final_sft_train.jsonl: {len(train):,} examples -> {TRAIN_OUT}")
    print(f"final_sft_val.jsonl:   {len(val):,} examples  -> {VAL_OUT}")
    print("\nNOTE: Val is distribution-shifted (different wording/source from train).")
    print("      This gives a real generalization estimate, not optimistic in-dist score.")
    print("\nNext step: plug final_sft_train.jsonl into training script.")
    print("  Suggested baseline evals: GSM8K (8-shot), SVAMP")


if __name__ == "__main__":
    main()
