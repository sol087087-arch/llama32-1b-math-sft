#!/usr/bin/env python3
"""
phase1_sample_curriculum.py

Stratified sampling from Khan Academy curriculum files.
Uses Khan as a curriculum engine — controls distribution by skill and difficulty,
does NOT copy problems verbatim (they go through Phase 2 paraphrase next).

Input:  C:\lora_training\output\khan-math-{topic}.jsonl  (5 topics)
Output: C:\lora_training\OLympiad\seeds_10k.jsonl

Skips linear_algebra — too advanced for 1B generalization target.

Sampling strategy:
- ~300–500 problems per subtopic
- Filters trivial (answer length < 5 chars, or problem < 30 chars)
- Deduplicates by problem prefix hash
- Target: ~10k seeds total, balanced across topics
"""

import json
import random
import hashlib
from pathlib import Path
from collections import defaultdict

random.seed(42)

KHAN_DIR = Path(r"C:\lora_training\output")
OUTPUT_PATH = Path(r"C:\lora_training\OLympiad\seeds_10k.jsonl")

TOPIC_FILES = {
    "algebra":              KHAN_DIR / "khan-math-algebra.jsonl",
    "calculus":             KHAN_DIR / "khan-math-calculus.jsonl",
    "geometry":             KHAN_DIR / "khan-math-geometry.jsonl",
    "number_theory":        KHAN_DIR / "khan-math-number_theory.jsonl",
    "counting_statistics":  KHAN_DIR / "khan-math-counting_and_statistics.jsonl",
    # linear_algebra skipped — too advanced for 1B
}

TARGET_TOTAL = 10_000
SAMPLES_PER_SUBTOPIC = 400   # target per subtopic; adjusted if subtopic is small
MIN_PROBLEM_LEN = 30
MIN_ANSWER_LEN = 2


def problem_hash(text: str) -> str:
    return hashlib.md5(text[:120].encode("utf-8")).hexdigest()


def extract_user_message(record: dict) -> str | None:
    for m in record.get("messages", []):
        if m.get("role") == "user":
            return m.get("content", "").strip()
    return None


def extract_answer(record: dict) -> str | None:
    for m in record.get("messages", []):
        if m.get("role") == "assistant":
            return m.get("content", "").strip()
    return None


def is_trivial(problem: str, answer: str) -> bool:
    if len(problem) < MIN_PROBLEM_LEN:
        return True
    if len(answer) < MIN_ANSWER_LEN:
        return True
    # Skip if answer is just a number with no math involved
    if answer.lstrip("-").replace(".", "").isdigit() and len(problem) < 60:
        return True
    return False


def sample_topic(path: Path, topic: str) -> list[dict]:
    """Stream-sample one topic file with stratification by subtopic."""
    print(f"\n  Loading {path.name} ...")

    # First pass: collect subtopics and count
    subtopic_buckets: dict[str, list[dict]] = defaultdict(list)
    seen_hashes: set[str] = set()
    skipped_trivial = 0
    skipped_dup = 0
    total_read = 0

    with open(path, encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            total_read += 1
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue

            problem = extract_user_message(record)
            answer  = extract_answer(record)
            subtopic = record.get("subtopic", "unknown")

            if not problem or not answer:
                continue
            if is_trivial(problem, answer):
                skipped_trivial += 1
                continue

            h = problem_hash(problem)
            if h in seen_hashes:
                skipped_dup += 1
                continue
            seen_hashes.add(h)

            subtopic_buckets[subtopic].append({
                "problem": problem,
                "answer": answer,
                "topic": topic,
                "subtopic": subtopic,
                "_hash": h,
            })

    print(f"    Read {total_read:,} | Subtopics: {len(subtopic_buckets)} | "
          f"Trivial: {skipped_trivial} | Dups: {skipped_dup}")

    # Stratified sampling: cap each subtopic at SAMPLES_PER_SUBTOPIC
    sampled = []
    for subtopic, records in sorted(subtopic_buckets.items()):
        n = min(SAMPLES_PER_SUBTOPIC, len(records))
        chosen = random.sample(records, n)
        sampled.extend(chosen)
        print(f"    {subtopic:40s}: {len(records):>6,} -> sampled {n}")

    return sampled


def main():
    print("=" * 60)
    print("Phase 1: Skill-conditioned curriculum sampling")
    print("=" * 60)

    all_samples = []
    seen_global = set()

    for topic, path in TOPIC_FILES.items():
        if not path.exists():
            print(f"\n  [SKIP] Not found: {path}")
            continue
        samples = sample_topic(path, topic)
        # Global dedup across topics
        for s in samples:
            if s["_hash"] not in seen_global:
                seen_global.add(s["_hash"])
                all_samples.append(s)

    random.shuffle(all_samples)

    # If over target, trim proportionally
    if len(all_samples) > TARGET_TOTAL:
        all_samples = all_samples[:TARGET_TOTAL]

    print(f"\n{'='*60}")
    print(f"Total seeds: {len(all_samples):,}")

    # Topic distribution report
    topic_counts: dict[str, int] = defaultdict(int)
    for s in all_samples:
        topic_counts[s["topic"]] += 1
    for topic, count in sorted(topic_counts.items()):
        print(f"  {topic:30s}: {count:,}")

    # Write output
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for record in all_samples:
            out = {k: v for k, v in record.items() if k != "_hash"}
            f.write(json.dumps(out, ensure_ascii=False) + "\n")

    print(f"\nSaved -> {OUTPUT_PATH}")
    print("\nNext: python phase2_paraphrase.py submit")


if __name__ == "__main__":
    main()
