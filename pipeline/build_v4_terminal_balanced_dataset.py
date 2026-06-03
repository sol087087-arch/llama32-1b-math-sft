#!/usr/bin/env python3
"""Build a slightly larger terminal-balanced SFT dataset.

Policy:
- preserve the current sweet-spot dataset instead of throwing review rows away;
- normalize terminal answer discipline wherever deterministic;
- salvage ambiguous rows conservatively by preserving the original solution and
  appending a terminal Answer/Conclusion line when possible;
- add a small MATH500-style, non-duplicate hard-math slice.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

from normalize_terminal_answers import compact_latex_line, find_boxed_commands, normalize_row


CURRENT = (
    r"C:\lora_training\OLympiad"
    r"\final_sft_train_benchmark_core_v2_plus_repair_plus_legacy_math_plus_short_math_v1.jsonl"
)
ADDITIONS = r"C:\lora_training\math_professor_sft\data\generated\math500_style_terminal_additions_v1.jsonl"
OUTPUT = r"C:\lora_training\math_professor_sft\data\generated\v4_terminal_balanced_train.jsonl"

PROOF_HINT_RE = re.compile(r"\b(prove|proof|as desired|done by induction|we are done|proof ends)\b", re.I)
ANSWER_LINE_RE = re.compile(r"(?im)^\s*(answer|final answer)\s*:\s*(?P<value>.+?)\s*$")
TEXTUAL_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 ,.'()/-]{0,80}$")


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


def get_assistant_message(row: dict) -> dict | None:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if message.get("role") == "assistant":
            return message
    return None


def user_text(row: dict) -> str:
    messages = row.get("messages") or []
    if isinstance(messages, list):
        for message in messages:
            if message.get("role") == "user":
                return str(message.get("content") or "")
    return str(row.get("problem") or row.get("question") or "")


def qhash(text: str) -> str:
    return hashlib.md5(re.sub(r"\s+", " ", text.lower()).strip().encode("utf-8")).hexdigest()


def boxed_text(value: str) -> str:
    value = value.strip()
    if value.startswith("$") and value.endswith("$") and value.count("$") == 2:
        value = value[1:-1].strip()
    if value.startswith(r"\(") and value.endswith(r"\)"):
        value = value[2:-2].strip()
    if TEXTUAL_TOKEN_RE.match(value) and not any(ch in value for ch in "\\{}_^=$"):
        value = rf"\text{{{value}}}"
    return rf"\boxed{{{value}}}"


def salvage_row(row: dict) -> tuple[dict | None, str]:
    message = get_assistant_message(row)
    if message is None:
        return None, "salvage_no_assistant"
    text = str(message.get("content") or "").strip()
    if not text:
        return None, "salvage_empty_assistant"

    terminal = None
    boxes = find_boxed_commands(text)
    if boxes:
        terminal = f"Answer: {compact_latex_line(boxes[-1])}"
    else:
        answers = list(ANSWER_LINE_RE.finditer(text))
        if answers:
            value = answers[-1].group("value").strip()
            if len(value) <= 180:
                terminal = f"Answer: {boxed_text(value)}"
        elif PROOF_HINT_RE.search(text[-800:]):
            terminal = "Conclusion: proof complete."

    if terminal is None:
        new_row = json.loads(json.dumps(row, ensure_ascii=False))
        new_row["source"] = f"{row.get('source') or 'unknown'}:v4_preserved_unsalvaged"
        return new_row, "preserved_unsalvaged"

    new_row = json.loads(json.dumps(row, ensure_ascii=False))
    new_message = get_assistant_message(new_row)
    assert new_message is not None
    content = str(new_message.get("content") or "").rstrip()
    if not content.endswith(terminal):
        content = content + "\n\n" + terminal
    new_message["content"] = content
    new_row["source"] = f"{row.get('source') or 'unknown'}:v4_salvaged"
    return new_row, "salvaged_terminal_added"


def final_assistant_line(row: dict) -> str:
    message = get_assistant_message(row)
    if message is None:
        return ""
    lines = [line.strip() for line in str(message.get("content") or "").splitlines() if line.strip()]
    return lines[-1] if lines else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", default=CURRENT)
    parser.add_argument("--additions", default=ADDITIONS)
    parser.add_argument("--output", default=OUTPUT)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise SystemExit(f"Output exists: {output}. Use --overwrite.")
    output.parent.mkdir(parents=True, exist_ok=True)

    seen_hashes: set[str] = set()
    stats = Counter()
    source_counts = Counter()
    topic_counts = Counter()
    final_counts = Counter()

    with output.open("w", encoding="utf-8") as out:
        for _, row in read_jsonl(Path(args.current)):
            key = str(row.get("_qhash") or qhash(user_text(row)))
            if key in seen_hashes:
                stats["skip_duplicate_current"] += 1
                continue
            normalized, reason = normalize_row(row)
            if normalized is None:
                normalized, reason = salvage_row(row)
            if normalized is None:
                stats[reason] += 1
                continue
            normalized["_qhash"] = key
            out.write(json.dumps(normalized, ensure_ascii=False) + "\n")
            seen_hashes.add(key)
            stats[reason] += 1
            stats["written_current"] += 1
            source_counts[str(normalized.get("source") or "unknown")] += 1
            topic_counts[str(normalized.get("topic") or "unknown")] += 1
            final = final_assistant_line(normalized)
            final_counts["final_answer_boxed"] += int(final.lower().startswith("answer:") and "\\boxed" in final)
            final_counts["final_conclusion"] += int(final.lower().startswith("conclusion:"))
            final_counts["final_other"] += int(not final.lower().startswith(("answer:", "conclusion:")))

        for _, row in read_jsonl(Path(args.additions)):
            key = str(row.get("_qhash") or qhash(user_text(row)))
            if key in seen_hashes:
                stats["skip_duplicate_addition"] += 1
                continue
            out.write(json.dumps(row, ensure_ascii=False) + "\n")
            seen_hashes.add(key)
            stats["written_additions"] += 1
            source_counts[str(row.get("source") or "unknown")] += 1
            topic_counts[str(row.get("topic") or "unknown")] += 1
            final = final_assistant_line(row)
            final_counts["final_answer_boxed"] += int(final.lower().startswith("answer:") and "\\boxed" in final)
            final_counts["final_conclusion"] += int(final.lower().startswith("conclusion:"))
            final_counts["final_other"] += int(not final.lower().startswith(("answer:", "conclusion:")))

    total = sum(final_counts.values()) or 1
    report = output.with_suffix(".report.txt")
    lines = [
        f"current={args.current}",
        f"additions={args.additions}",
        f"output={output}",
        f"records={total}",
        f"boxed_terminal_ratio={final_counts['final_answer_boxed'] / total:.4f}",
        f"terminal_marker_ratio={(final_counts['final_answer_boxed'] + final_counts['final_conclusion']) / total:.4f}",
        "",
        "final_counts:",
        *[f"  {key}: {value}" for key, value in final_counts.items()],
        "",
        "stats:",
        *[f"  {key}: {value}" for key, value in stats.most_common()],
        "",
        "topic_counts:",
        *[f"  {key}: {value}" for key, value in topic_counts.most_common()],
        "",
        "source_counts_top30:",
        *[f"  {key}: {value}" for key, value in source_counts.most_common(30)],
    ]
    report.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
