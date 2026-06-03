#!/usr/bin/env python3
"""Build a protocol-focused SFT dataset for full/base-model probes."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path


PROJECT = Path(r"C:\lora_training\math_professor_sft")
DEFAULT_V4 = PROJECT / "data" / "generated" / "v4_terminal_balanced_train.jsonl"
DEFAULT_STOP = PROJECT / "data" / "generated" / "release_polish_stop_token_v2.jsonl"
DEFAULT_OUTPUT = PROJECT / "data" / "generated" / "protocol_sft_v1.jsonl"

MATH_PROTOCOL_SYSTEM = """You solve math problems.
Give only the reasoning needed to reach the answer.
Use at most 3 short steps unless the user explicitly asks for a proof.
End with exactly one final line: Answer: \\boxed{...}
The assistant message must end immediately after that line.
Never write a second answer, diagram code, notes, checks, or any explanation after the final line."""

GENERAL_PROTOCOL_SYSTEM = """You are a concise assistant.
Answer directly in one short paragraph.
Do not use a boxed answer unless the user asks for a math answer."""


def qhash(text: str) -> str:
    clean = re.sub(r"\s+", " ", text.lower()).strip()
    return hashlib.md5(clean.encode("utf-8")).hexdigest()


def read_jsonl(path: Path):
    if not path.exists():
        return
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and isinstance(row.get("messages"), list):
                yield row


def rewrite_system(row: dict, system: str) -> dict | None:
    messages = []
    user_text = ""
    has_assistant = False
    for message in row.get("messages") or []:
        role = message.get("role")
        content = str(message.get("content") or "").strip()
        if not content:
            continue
        if role == "system":
            continue
        if role == "user":
            user_text = content
        if role == "assistant":
            has_assistant = True
        if role in {"user", "assistant"}:
            messages.append({"role": role, "content": content})
    if not user_text or not has_assistant:
        return None
    new_row = {
        "messages": [{"role": "system", "content": system}, *messages],
        "source": row.get("source") or "unknown",
        "topic": row.get("topic") or "unknown",
        "level": row.get("level") or "unknown",
        "_qhash": row.get("_qhash") or qhash(user_text),
    }
    for key in ("source_id", "unique_id"):
        if key in row:
            new_row[key] = row[key]
    return new_row


def assistant_text(row: dict) -> str:
    for message in reversed(row.get("messages") or []):
        if message.get("role") == "assistant":
            return str(message.get("content") or "")
    return ""


def final_line(text: str) -> str:
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    return lines[-1] if lines else ""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--v4", default=str(DEFAULT_V4))
    parser.add_argument("--stop", default=str(DEFAULT_STOP))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--v4-limit", type=int, default=None)
    parser.add_argument("--stop-repeat", type=int, default=2)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists() and not args.overwrite:
        raise SystemExit(f"Output exists: {output}. Use --overwrite.")
    output.parent.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    seen: set[str] = set()

    for idx, row in enumerate(read_jsonl(Path(args.v4)) or []):
        if args.v4_limit and idx >= args.v4_limit:
            break
        new_row = rewrite_system(row, MATH_PROTOCOL_SYSTEM)
        if not new_row:
            continue
        key = str(new_row["_qhash"])
        if key in seen:
            continue
        seen.add(key)
        rows.append(new_row)

    stop_rows = []
    for row in read_jsonl(Path(args.stop)) or []:
        source = str(row.get("source") or "")
        system = GENERAL_PROTOCOL_SYSTEM if source == "release_polish_general" else MATH_PROTOCOL_SYSTEM
        new_row = rewrite_system(row, system)
        if new_row:
            stop_rows.append(new_row)
    for _ in range(max(args.stop_repeat, 0)):
        rows.extend(stop_rows)

    stats = {
        "records": len(rows),
        "boxed_any": 0,
        "answer_boxed_final": 0,
        "general": 0,
    }
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            text = assistant_text(row)
            line = final_line(text)
            stats["boxed_any"] += int(r"\boxed" in text)
            stats["answer_boxed_final"] += int(line.lower().startswith("answer:") and r"\boxed" in line)
            stats["general"] += int(str(row.get("source") or "") == "release_polish_general")
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    total = max(stats["records"], 1)
    report = output.with_suffix(".report.txt")
    report.write_text(
        "\n".join(
            [
                f"output={output}",
                f"records={stats['records']}",
                f"boxed_any={stats['boxed_any']} ({stats['boxed_any'] / total:.2%})",
                f"answer_boxed_final={stats['answer_boxed_final']} ({stats['answer_boxed_final'] / total:.2%})",
                f"general={stats['general']} ({stats['general'] / total:.2%})",
                f"math_like={stats['records'] - stats['general']} ({(stats['records'] - stats['general']) / total:.2%})",
                f"v4={args.v4}",
                f"stop={args.stop}",
                f"stop_repeat={args.stop_repeat}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(report.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
