#!/usr/bin/env python3
"""Audit dataset improvement opportunities for the math-SFT sweet spot."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def read_jsonl(path: Path):
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def source(row: dict) -> str:
    if "row" in row and isinstance(row["row"], dict):
        return source(row["row"])
    return str(row.get("source") or row.get("_source") or "unknown")


def topic(row: dict) -> str:
    if "row" in row and isinstance(row["row"], dict):
        return topic(row["row"])
    return str(row.get("topic") or row.get("_original_subject") or "unknown")


def subtopic(row: dict) -> str:
    if "row" in row and isinstance(row["row"], dict):
        return subtopic(row["row"])
    return str(row.get("subtopic") or row.get("level") or row.get("difficulty") or "unknown")


def assistant_text(row: dict) -> str:
    if "row" in row and isinstance(row["row"], dict):
        return assistant_text(row["row"])
    messages = row.get("messages") or []
    if isinstance(messages, list):
        for message in reversed(messages):
            if message.get("role") == "assistant":
                return str(message.get("content") or "")
    return str(row.get("solution") or row.get("assistant") or "")


def summarize(path: Path, label: str) -> dict:
    sources = Counter()
    topics = Counter()
    subtopics = Counter()
    lengths = []
    for row in read_jsonl(path):
        sources[source(row)] += 1
        topics[topic(row)] += 1
        subtopics[(topic(row), subtopic(row))] += 1
        lengths.append(len(assistant_text(row).split()))
    lengths.sort()
    total = len(lengths)
    pct = lambda q: lengths[int((total - 1) * q)] if total else 0
    return {
        "label": label,
        "path": str(path),
        "records": total,
        "assistant_words_p50": pct(0.50),
        "assistant_words_p90": pct(0.90),
        "assistant_words_p99": pct(0.99),
        "sources_top20": sources.most_common(20),
        "topics": topics.most_common(),
        "topic_subtopic_top30": [((a, b), c) for (a, b), c in subtopics.most_common(30)],
    }


def markdown_section(summary: dict) -> list[str]:
    lines = [
        f"## {summary['label']}",
        "",
        f"- Path: `{summary['path']}`",
        f"- Records: `{summary['records']:,}`",
        f"- Assistant length p50/p90/p99 words: `{summary['assistant_words_p50']}` / `{summary['assistant_words_p90']}` / `{summary['assistant_words_p99']}`",
        "",
        "### Top Sources",
        "",
        "| Source | Count |",
        "|---|---:|",
    ]
    lines.extend(f"| `{key}` | {value:,} |" for key, value in summary["sources_top20"])
    lines.extend(["", "### Topics", "", "| Topic | Count |", "|---|---:|"])
    lines.extend(f"| `{key}` | {value:,} |" for key, value in summary["topics"])
    lines.extend(["", "### Topic/Subtopic Top 30", "", "| Topic | Subtopic | Count |", "|---|---|---:|"])
    for (topic_name, subtopic_name), value in summary["topic_subtopic_top30"]:
        lines.append(f"| `{topic_name}` | `{subtopic_name}` | {value:,} |")
    lines.append("")
    return lines


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", required=True)
    parser.add_argument("--normalized", required=True)
    parser.add_argument("--review", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    summaries = [
        summarize(Path(args.current), "Current Sweet-Spot Dataset"),
        summarize(Path(args.normalized), "Deterministically Normalized Rows"),
        summarize(Path(args.review), "Rows Requiring Review/API"),
        summarize(Path(args.candidate), "50k Candidate Pool"),
    ]

    lines = [
        "# Dataset Improvement Audit",
        "",
        "This report compares the current sweet-spot dataset, the deterministic terminal-normalized subset, the review/API queue, and the larger 50k candidate pool.",
        "",
        "Main use: decide what to clean, what to exclude, and what MATH500-style material to add without blindly increasing dataset size.",
        "",
    ]
    for summary in summaries:
        lines.extend(markdown_section(summary))
    Path(args.output).write_text("\n".join(lines), encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
