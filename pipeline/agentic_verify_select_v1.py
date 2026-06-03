#!/usr/bin/env python3
"""
Verifier-backed selector for generated math SFT examples.

This is a non-destructive layer inspired by verifier-backed committee search:
keep all raw generations, mark locally checkable failures, build a repair queue,
and select the shortest answer that passes answer/format checks when multiple
proposals exist for the same problem.
"""

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path


BOXED_RE = re.compile(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}")
STEP_RE = re.compile(r"(?:^|\n)\s*Step\s*\d+\s*:", re.IGNORECASE)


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


def assistant_text(record: dict) -> str:
    return first_message(record, "assistant") or str(record.get("assistant") or "").strip()


def user_text(record: dict) -> str:
    return first_message(record, "user") or str(record.get("problem") or "").strip()


def normalize_answer(text: str) -> str:
    text = str(text or "").strip()
    subscript_map = str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")
    text = text.translate(subscript_map)
    text = text.replace("\\(", "").replace("\\)", "")
    text = text.replace("$", "")
    text = text.replace(",", "")
    text = text.replace("\\%", "%")
    text = text.replace("\\!", "")
    text = text.replace("^\\circ", "").replace("^\\circ", "")
    text = text.replace("\\pi", "pi")
    text = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", text)
    text = re.sub(r"\\sqrt\s*([A-Za-z0-9]+)", r"sqrt(\1)", text)
    text = re.sub(r"\\(?:dfrac|tfrac)\s+([A-Za-z0-9]+)\s*([A-Za-z0-9]+)", r"(\1)/(\2)", text)
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\\(?:boxed|mathrm)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\b(?:square|feet|foot|inches|inch|degrees|degree)\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\band\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\\[a-zA-Z]+", "", text)
    text = text.replace("_", "")
    text = re.sub(r"\s+", "", text.lower())
    text = text.rstrip(".")
    return text


def extract_answer(text: str) -> str:
    if not text:
        return ""
    boxed = BOXED_RE.findall(text)
    if boxed:
        return boxed[-1].strip()
    lines = [line.strip() for line in text.strip().splitlines() if line.strip()]
    for line in reversed(lines):
        lowered = line.lower()
        if lowered.startswith("answer:"):
            answer = line.split(":", 1)[1].strip()
            if "=" in answer:
                answer = answer.rsplit("=", 1)[1].strip()
            return answer
        if lowered.startswith("therefore:"):
            answer = line.split(":", 1)[1].strip()
            if "=" in answer:
                answer = answer.rsplit("=", 1)[1].strip()
            return answer
    return ""


def answers_match(expected: str, actual: str) -> bool:
    expected_norm = normalize_answer(expected)
    actual_norm = normalize_answer(actual)
    if not expected_norm or not actual_norm:
        return False
    if expected_norm == actual_norm:
        return True
    if actual_norm.endswith(expected_norm) or expected_norm.endswith(actual_norm):
        return True
    if actual_norm in {expected_norm + "%", expected_norm + "_6", expected_norm + "6"}:
        return True
    if expected_norm in {actual_norm + "%", actual_norm + "_6", actual_norm + "6"}:
        return True
    return False


def read_source_record(path: str, line_number: int) -> dict:
    source_path = Path(path)
    if not source_path.exists() or not line_number:
        return {}
    for current_line, record in load_jsonl(source_path) or []:
        if current_line == line_number:
            return record
        if current_line > line_number:
            break
    return {}


def source_expected_answer(source_record: dict, generated: dict) -> str:
    direct = source_record.get("answer") or source_record.get("final_answer") or source_record.get("ground_truth")
    if direct not in (None, ""):
        return str(direct).strip()
    solution = (
        first_message(source_record, "assistant")
        or str(source_record.get("solution") or generated.get("human_solution") or "").strip()
    )
    return extract_answer(solution)


def verify_record(record: dict, source_cache: dict[tuple[str, int], dict]) -> tuple[list[str], dict]:
    text = assistant_text(record)
    flags = []
    word_count = len(text.split())
    step_count = len(STEP_RE.findall(text))

    if "[needs_review]" in text.lower():
        flags.append("needs_review")
    if word_count < 25:
        flags.append("too_short")
    if word_count > 240:
        flags.append("too_long")
    if step_count < 2:
        flags.append("too_few_steps")
    if step_count > 6:
        flags.append("too_many_steps")
    if not extract_answer(text):
        flags.append("missing_answer")
    if any(marker in text.lower() for marker in ["as an ai", "i cannot", "i can't"]):
        flags.append("bad_marker")
    if any(marker in text.lower() for marker in ["[asy]", "[/asy]", "```"]):
        flags.append("noisy_markup")

    source_key = (str(record.get("_source_path") or ""), int(record.get("_source_line") or 0))
    if source_key not in source_cache:
        source_cache[source_key] = read_source_record(*source_key)
    expected = source_expected_answer(source_cache[source_key], record)
    actual = extract_answer(text)
    if expected and actual and not answers_match(expected, actual):
        flags.append("answer_mismatch")

    meta = {
        "_verify_flags": flags,
        "_verify_word_count": word_count,
        "_verify_step_count": step_count,
        "_expected_answer": expected,
        "_actual_answer": actual,
    }
    return flags, meta


def write_jsonl(path: Path, records: list[dict]):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def build_repair_item(record: dict, meta: dict) -> dict:
    return {
        "problem": user_text(record),
        "solution": str(record.get("human_solution") or "").strip() or assistant_text(record),
        "source": "agentic_repair_from_targeted_v1",
        "source_path": record.get("_source_path", ""),
        "source_line": record.get("_source_line", ""),
        "_qhash": record.get("_qhash", ""),
        "topic": record.get("topic", ""),
        "level": record.get("level", ""),
        "_previous_assistant": assistant_text(record),
        "_verify_flags": meta["_verify_flags"],
        "_expected_answer": meta["_expected_answer"],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--clean-output", required=True)
    parser.add_argument("--flagged-output", required=True)
    parser.add_argument("--repair-queue-output", required=True)
    parser.add_argument("--selected-output", default="")
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    input_path = Path(args.input)
    clean_output = Path(args.clean_output)
    flagged_output = Path(args.flagged_output)
    repair_output = Path(args.repair_queue_output)
    selected_output = Path(args.selected_output) if args.selected_output else None
    report_path = Path(args.report)

    source_cache = {}
    clean = []
    flagged = []
    repair_items = []
    by_qhash = defaultdict(list)
    flag_counts = Counter()

    for _, record in load_jsonl(input_path) or []:
        flags, meta = verify_record(record, source_cache)
        enriched = dict(record)
        enriched.update(meta)
        by_qhash[record.get("_qhash", "")].append(enriched)
        if flags:
            flagged.append(enriched)
            repair_items.append(build_repair_item(enriched, meta))
            flag_counts.update(flags)
        else:
            clean.append(enriched)

    selected = []
    if selected_output:
        for qhash, candidates in by_qhash.items():
            passing = [candidate for candidate in candidates if not candidate.get("_verify_flags")]
            if not passing:
                continue
            selected.append(min(passing, key=lambda item: item.get("_verify_word_count", 9999)))

    write_jsonl(clean_output, clean)
    write_jsonl(flagged_output, flagged)
    write_jsonl(repair_output, repair_items)
    if selected_output:
        write_jsonl(selected_output, selected)

    report_lines = [
        f"input={input_path}",
        f"total={len(clean) + len(flagged)}",
        f"clean={len(clean)}",
        f"flagged={len(flagged)}",
        f"repair_queue={len(repair_items)}",
        f"unique_qhashes={len(by_qhash)}",
    ]
    if selected_output:
        report_lines.append(f"selected={len(selected)}")
    report_lines.append("")
    report_lines.append("flag_counts:")
    report_lines.extend(f"  {flag}: {count}" for flag, count in flag_counts.most_common())
    report_lines.append("")
    report_lines.append("interpretation:")
    report_lines.append("  clean = locally sound by format + answer check when expected answer is available")
    report_lines.append("  flagged = kept for inspection/repair, never deleted")
    report_path.write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    print("\n".join(report_lines))


if __name__ == "__main__":
    main()
