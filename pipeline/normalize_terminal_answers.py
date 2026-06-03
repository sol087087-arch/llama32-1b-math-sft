#!/usr/bin/env python3
"""Normalize terminal answer lines in chat SFT JSONL files.

This is intentionally conservative. It handles easy, high-confidence cases
deterministically and writes ambiguous rows to a review queue instead of
guessing.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path


BOXED_RE = re.compile(r"\\boxed\s*\{(?P<value>[^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
ANSWER_LINE_RE = re.compile(r"(?im)^\s*(answer|final answer)\s*:\s*(?P<value>.+?)\s*$")
CONCLUSION_LINE_RE = re.compile(r"(?im)^\s*conclusion\s*:\s*(?P<value>.+?)\s*$")
SHORT_LATEX_RE = re.compile(r"^\$[^$]{1,220}\$$|^\\\([^)]{1,220}\\\)$")
TEXTUAL_TOKEN_RE = re.compile(r"^[A-Za-z][A-Za-z0-9 ,.'()/-]{0,80}$")
ARTIFACT_TAIL_RE = re.compile(r"(\[/asy\]|\\end\{(?:array|align\*?|itemize|cases)\}|##\s*Key|Video Solution)", re.I)
PROOF_HINT_RE = re.compile(r"\b(prove|proof|show that|as desired|done by induction|therefore|hence)\b", re.I)


def load_jsonl(path: Path):
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                yield line_number, None
                continue
            yield line_number, row


def get_assistant_message(row: dict) -> dict | None:
    messages = row.get("messages")
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if message.get("role") == "assistant":
            return message
    return None


def strip_outer_math(value: str) -> str:
    value = value.strip()
    if value.startswith("$") and value.endswith("$") and value.count("$") == 2:
        return value[1:-1].strip()
    if value.startswith(r"\(") and value.endswith(r"\)"):
        return value[2:-2].strip()
    return value


def find_boxed_commands(text: str) -> list[str]:
    commands: list[str] = []
    start = 0
    marker = r"\boxed{"
    while True:
        idx = text.find(marker, start)
        if idx < 0:
            break
        pos = idx + len(marker)
        depth = 1
        while pos < len(text) and depth:
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            commands.append(text[idx:pos])
            start = pos
        else:
            start = idx + len(marker)
    return commands


def compact_latex_line(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


def boxed(value: str) -> str:
    value = strip_outer_math(value)
    if TEXTUAL_TOKEN_RE.match(value) and not any(ch in value for ch in "\\{}_^=$"):
        value = rf"\text{{{value}}}"
    return rf"Answer: \boxed{{{value}}}"


def final_nonempty_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def normalize_short_answer(text: str) -> tuple[str | None, str]:
    clean = text.strip()
    if "\n" in clean:
        return None, "not_single_line"
    boxes = find_boxed_commands(clean)
    if boxes:
        final_box = compact_latex_line(boxes[-1])
        if len(clean) <= 240:
            return f"Answer: {final_box}", "short_boxed"
        return clean.rstrip() + "\n\n" + f"Answer: {final_box}", "long_single_line_boxed_terminal_added"
    if len(clean) > 240:
        return None, "single_line_too_long"
    if SHORT_LATEX_RE.match(clean) or TEXTUAL_TOKEN_RE.match(clean):
        return boxed(clean), "short_answer_boxed"
    return None, "short_answer_ambiguous"


def normalize_solution(text: str) -> tuple[str | None, str]:
    clean = text.strip()
    if ARTIFACT_TAIL_RE.search(final_nonempty_line(clean)):
        return None, "artifact_tail"

    answer_matches = list(ANSWER_LINE_RE.finditer(clean))
    if answer_matches:
        match = answer_matches[-1]
        value = match.group("value").strip()
        value_boxes = find_boxed_commands(value)
        if value_boxes:
            normalized_line = f"Answer: {compact_latex_line(value_boxes[-1])}"
        elif len(value) <= 220:
            normalized_line = boxed(value)
        else:
            return None, "answer_value_too_long"
        return clean[: match.start()].rstrip() + "\n\n" + normalized_line, "answer_line_normalized"

    conclusion_matches = list(CONCLUSION_LINE_RE.finditer(clean))
    if conclusion_matches:
        match = conclusion_matches[-1]
        value = match.group("value").strip()
        if len(value) <= 300:
            return clean[: match.start()].rstrip() + "\n\n" + f"Conclusion: {value}", "conclusion_terminal"
        return None, "conclusion_too_long"

    last_line = final_nonempty_line(clean)
    line_boxes = find_boxed_commands(last_line)
    if line_boxes:
        return clean[: clean.rfind(last_line)].rstrip() + "\n\n" + f"Answer: {compact_latex_line(line_boxes[-1])}", "boxed_final_line_normalized"

    if len(clean.splitlines()) <= 2 and (SHORT_LATEX_RE.match(last_line) or TEXTUAL_TOKEN_RE.match(last_line)):
        return boxed(last_line), "short_multiline_answer_boxed"

    if PROOF_HINT_RE.search(clean[-500:]):
        return clean + "\n\nConclusion: proof complete.", "proof_conclusion_added"

    return None, "ambiguous_solution"


def normalize_row(row: dict) -> tuple[dict | None, str]:
    message = get_assistant_message(row)
    if message is None:
        return None, "no_assistant_message"
    text = str(message.get("content") or "").strip()
    if not text:
        return None, "empty_assistant"
    if "\n" not in text:
        normalized, reason = normalize_short_answer(text)
    else:
        normalized, reason = normalize_solution(text)
    if normalized is None:
        return None, reason
    new_row = json.loads(json.dumps(row, ensure_ascii=False))
    new_message = get_assistant_message(new_row)
    assert new_message is not None
    new_message["content"] = normalized.strip()
    return new_row, reason


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--review-output", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    review_path = Path(args.review_output) if args.review_output else output_path.with_suffix(".review.jsonl")
    if output_path.exists() and not args.overwrite:
        raise SystemExit(f"Output exists: {output_path}. Use --overwrite.")
    if review_path.exists() and not args.overwrite:
        raise SystemExit(f"Review output exists: {review_path}. Use --overwrite.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    review_path.parent.mkdir(parents=True, exist_ok=True)
    stats = Counter()
    with output_path.open("w", encoding="utf-8") as out, review_path.open("w", encoding="utf-8") as review:
        for line_number, row in load_jsonl(input_path):
            if args.limit and stats["seen"] >= args.limit:
                break
            stats["seen"] += 1
            if row is None:
                stats["json_decode_error"] += 1
                continue
            normalized, reason = normalize_row(row)
            stats[reason] += 1
            if normalized is None:
                review.write(json.dumps({"line": line_number, "reason": reason, "row": row}, ensure_ascii=False) + "\n")
                continue
            out.write(json.dumps(normalized, ensure_ascii=False) + "\n")
            stats["written"] += 1

    report_path = output_path.with_suffix(".report.txt")
    lines = [
        f"input={input_path}",
        f"output={output_path}",
        f"review_output={review_path}",
        "",
        "stats:",
        *[f"  {key}: {value}" for key, value in stats.most_common()],
    ]
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
