#!/usr/bin/env python3
"""
OpenRouter strict boxed-answer teacher pipeline v2.

Design goals:
- preserve every raw generation and every failed record;
- generate compact instruction answers for a small 1B model;
- require a terminal `Answer: \\boxed{...}` line;
- compare the boxed answer to a known expected answer before accepting.
"""

import argparse
import hashlib
import json
import os
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests
from urllib3.exceptions import InsecureRequestWarning


URL = "https://openrouter.ai/api/v1/chat/completions"
DEFAULT_MODELS = [
    "qwen/qwen3-235b-a22b-2507",
    "deepseek/deepseek-chat-v3.1",
]

SYSTEM_PROMPTS = [
    (
        "metamath_compact",
        """Convert the given math problem and reference solution into a compact instruction-tuning answer for a small 1B model.

Rules:
- Start directly with `Step 1:`.
- Use exactly 2-5 numbered lines: `Step 1:`, `Step 2:`, etc.
- Each step must contain a real calculation or inference, not a vague plan.
- Preserve the reference final answer.
- Silently verify arithmetic before writing the answer.
- Final line must be exactly: `Answer: \\boxed{FINAL}` where FINAL is the expected answer.
- Keep the whole response under 130 words.
- No markdown headings, no tables, no social opener, no restating the problem.
- If the reference and expected answer conflict, output only `[NEEDS_REVIEW]`.""",
    ),
    (
        "orca_feedback_compact",
        """Rewrite the solution as if a verifier will check every step and the final answer.

Rules:
- Start with `Step 1:` and use 2-5 concise numbered steps.
- Explain the minimal chain of reasoning needed to reach the answer.
- Include the important arithmetic explicitly.
- Do not add extra methods, commentary, or examples.
- The final line must be exactly: `Answer: \\boxed{FINAL}` using the expected answer.
- Keep under 140 words.
- No `Let's`, no praise, no persona, no markdown heading.
- If anything is inconsistent, output only `[NEEDS_REVIEW]`.""",
    ),
    (
        "benchmark_terminal",
        """Prepare a benchmark-aligned math SFT answer.

Rules:
- Use 2-4 numbered steps, and every step must start exactly with `Step N:`.
- Each step must be short and checkable.
- Use the reference solution only as evidence; correct small wording issues if needed.
- End with one terminal line: `Answer: \\boxed{FINAL}`.
- Nothing may appear after the boxed answer line.
- Keep under 120 words.
- Do not restate the problem.
- No social opener.
- If the expected answer cannot be justified, output only `[NEEDS_REVIEW]`.""",
    ),
]

BOXED_LINE_RE = re.compile(r"(?:^|\n)Answer:\s*\\boxed\{([^{}]+)\}\s*$")
STEP_RE = re.compile(r"(?:^|\n)\s*Step\s*\d+\s*:", re.IGNORECASE)
BAD_MARKERS = ["as an ai", "i cannot", "i can't", "good question", "let's", "```", "[asy]"]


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


def normalize_answer(text: str) -> str:
    text = str(text or "").strip()
    text = text.replace(",", "").replace("$", "")
    text = text.replace("\\%", "%").replace("\\!", "")
    text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\s+", "", text.lower())
    text = text.rstrip(".")
    return text


def valid_assistant(text: str, expected: str) -> tuple[bool, list[str], str]:
    stripped = str(text or "").strip()
    flags = []
    if not stripped or "[needs_review]" in stripped.lower():
        flags.append("needs_review")
    if any(marker in stripped.lower() for marker in BAD_MARKERS):
        flags.append("bad_marker")
    if len(stripped.split()) > 170:
        flags.append("too_long")
    step_count = len(STEP_RE.findall(stripped))
    if step_count < 2:
        flags.append("too_few_steps")
    if step_count > 5:
        flags.append("too_many_steps")
    match = BOXED_LINE_RE.search(stripped)
    actual = match.group(1).strip() if match else ""
    if not match:
        flags.append("missing_terminal_boxed")
    if actual and normalize_answer(actual) != normalize_answer(expected):
        flags.append("answer_mismatch")
    return not flags, flags, actual


def load_done_hashes(paths: list[Path]) -> set[str]:
    done = set()
    for path in paths:
        for _, record in load_jsonl(path) or []:
            qhash = record.get("_qhash")
            if qhash:
                done.add(str(qhash))
    return done


def prompt_for(index: int) -> tuple[str, str]:
    return SYSTEM_PROMPTS[index % len(SYSTEM_PROMPTS)]


def call_one(item: dict, api_key: str, model: str, prompt: tuple[str, str], max_tokens: int, verify_ssl: bool):
    prompt_name, system_prompt = prompt
    expected = str(item["expected_answer"]).strip()
    payload = {
        "model": model,
        "temperature": 0.05,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt.replace("FINAL", expected)},
            {
                "role": "user",
                "content": (
                    f"Problem:\n{item['problem']}\n\n"
                    f"Reference solution:\n{item['solution']}\n\n"
                    f"Expected final answer:\n{expected}\n\n"
                    "Return only the assistant answer."
                ),
            },
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "math-instruct-boxed-teacher-v2",
    }
    for attempt in range(5):
        try:
            response = requests.post(URL, headers=headers, json=payload, timeout=120, verify=verify_ssl)
            if response.status_code == 429:
                time.sleep(12 * (attempt + 1))
                continue
            data = response.json()
            if "choices" not in data:
                return None, failure(item, "bad_response", model, prompt_name, str(data)[:1200], response.status_code)
            assistant = data["choices"][0]["message"].get("content", "").strip()
            ok, flags, actual = valid_assistant(assistant, expected)
            common = {
                "_qhash": item["_qhash"],
                "_source": item.get("source", ""),
                "_source_id": item.get("source_id", ""),
                "_openrouter_model": model,
                "_prompt_variant": prompt_name,
                "_expected_answer": expected,
                "_actual_answer": actual,
                "_raw_assistant_sha1": hashlib.sha1(assistant.encode("utf-8")).hexdigest(),
            }
            if not ok:
                failed = dict(common)
                failed.update(
                    {
                        "reason": "invalid_assistant",
                        "flags": flags,
                        "problem": item.get("problem", ""),
                        "reference_solution": item.get("solution", ""),
                        "assistant": assistant,
                    }
                )
                return None, failed
            record = dict(common)
            record.update(
                {
                    "messages": [
                        {"role": "user", "content": item["problem"]},
                        {"role": "assistant", "content": assistant},
                    ],
                    "source": f"benchmark_aligned_boxed_v2:{item.get('source', '')}",
                    "sol_type": "direct_boxed",
                    "topic": item.get("topic", ""),
                    "level": item.get("level", ""),
                }
            )
            return record, None
        except Exception as exc:
            if attempt == 4:
                return None, failure(item, "exception", model, prompt_name, repr(exc), 0)
            time.sleep(4 * (attempt + 1))
    return None, failure(item, "unknown", model, prompt_name, "", 0)


def failure(item: dict, reason: str, model: str, prompt_name: str, detail: str, status_code: int):
    return {
        "_qhash": item.get("_qhash", ""),
        "reason": reason,
        "status_code": status_code,
        "detail": detail,
        "problem": item.get("problem", ""),
        "reference_solution": item.get("solution", ""),
        "_expected_answer": item.get("expected_answer", ""),
        "_source": item.get("source", ""),
        "_source_id": item.get("source_id", ""),
        "_openrouter_model": model,
        "_prompt_variant": prompt_name,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--failed", required=True)
    parser.add_argument("--key", default=os.environ.get("OPENROUTER_API_KEY"))
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--insecure-skip-verify", action="store_true")
    args = parser.parse_args()

    if not args.key:
        raise SystemExit("Missing OpenRouter key. Pass --key or set OPENROUTER_API_KEY.")

    input_path = Path(args.input)
    output_path = Path(args.output)
    failed_path = Path(args.failed)
    progress_path = output_path.with_suffix(".progress.json")
    models = [model.strip() for model in args.models.split(",") if model.strip()]
    verify_ssl = not args.insecure_skip_verify
    if not verify_ssl:
        requests.packages.urllib3.disable_warnings(category=InsecureRequestWarning)

    done_hashes = load_done_hashes([output_path, failed_path])
    items = []
    for _, record in load_jsonl(input_path) or []:
        if record.get("_qhash") in done_hashes:
            continue
        items.append(record)
        if args.limit and len(items) >= args.limit:
            break

    print(f"input={input_path}", flush=True)
    print(f"output={output_path}", flush=True)
    print(f"failed={failed_path}", flush=True)
    print(f"done_hashes={len(done_hashes)} todo={len(items)} workers={args.workers}", flush=True)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    failed_path.parent.mkdir(parents=True, exist_ok=True)

    saved = failed = completed = 0
    started = time.time()
    with output_path.open("a", encoding="utf-8") as out, failed_path.open("a", encoding="utf-8") as fail_out:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for index, item in enumerate(items):
                model = models[index % len(models)]
                prompt = prompt_for(index)
                futures[pool.submit(call_one, item, args.key, model, prompt, args.max_tokens, verify_ssl)] = item
            for future in as_completed(futures):
                record, error = future.result()
                completed += 1
                if record:
                    out.write(json.dumps(record, ensure_ascii=False) + "\n")
                    out.flush()
                    saved += 1
                else:
                    fail_out.write(json.dumps(error, ensure_ascii=False) + "\n")
                    fail_out.flush()
                    failed += 1
                if completed % 25 == 0 or completed == len(items):
                    elapsed = max(time.time() - started, 0.001)
                    rate = completed / elapsed
                    status = {
                        "completed": completed,
                        "saved": saved,
                        "failed": failed,
                        "total": len(items),
                        "rate_per_min": round(rate * 60, 2),
                        "eta_minutes": round(((len(items) - completed) / rate) / 60, 1) if rate else None,
                    }
                    progress_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
                    print(status, flush=True)
    print(f"Done. saved={saved} failed={failed}", flush=True)


if __name__ == "__main__":
    main()
