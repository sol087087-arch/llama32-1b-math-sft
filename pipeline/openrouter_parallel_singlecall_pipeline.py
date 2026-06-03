#!/usr/bin/env python3
"""
Parallel single-call OpenRouter rewrite pipeline.

Each API call handles exactly one math problem+human solution pair. This avoids
multi-item prompt instability while still running many cheap requests in
parallel. Existing output/checkpoint files are append-only and resumable.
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

PROMPT_VARIANTS = [
    (
        "compact_steps",
        """You convert existing math solutions into short instruction-tuning answers for a small 1B math model.

Rewrite the human solution in this style:
Step 1: ...
Step 2: ...
...
Answer: ...

Rules:
- Follow the original solution's logic and final answer.
- Silently verify each algebraic step; if a copied step is invalid but the result is fixable, write the corrected short reasoning.
- Use 2-5 concise steps.
- Every reasoning line must be numbered exactly as "Step 1:", "Step 2:", etc.
- Keep the whole answer under 160 words unless the problem is genuinely a proof.
- Keep math notation in LaTeX.
- Do not use tables, markdown headings, or long textbook derivations.
- Do not restate the problem.
- No social opener, no praise, no persona.
- If the original solution is wrong or incomplete, start with [NEEDS_REVIEW].""",
    ),
    (
        "reasoning_why",
        """You format math solutions for a small 1B reasoning model.

Rewrite the human solution into a clear, compact assistant answer.
Explain why key steps follow, but keep it short.

Rules:
- Start directly with Step 1.
- Silently verify each algebraic step; if a copied step is invalid but the result is fixable, write the corrected short reasoning.
- Use 2-5 steps.
- Every reasoning line must be numbered exactly as "Step 1:", "Step 2:", etc.
- End with Answer: ...
- Keep the whole answer under 180 words.
- Preserve the original final answer unless clearly wrong.
- Do not use tables, markdown headings, or long textbook derivations.
- Do not restate the problem.
- No greetings, no "Good question", no persona.
- If suspicious or incomplete, start with [NEEDS_REVIEW].""",
    ),
    (
        "proof_compact",
        """You convert math proofs into compact SFT answers.

Rewrite the human solution as a rigorous but short proof.

Rules:
- Use "We want to show:" when useful.
- Silently verify each inference; do not copy a hand-wavy proof gap.
- Use 3-6 numbered steps.
- Number proof steps exactly as "Step 1:", "Step 2:", etc.
- End with Therefore: ... or Answer: ...
- Keep the whole answer under 220 words.
- Keep LaTeX.
- Do not use tables, markdown headings, or long textbook derivations.
- If the proof needs long casework or a diagram, start with [NEEDS_REVIEW].
- No social opener, no persona.
- If suspicious or incomplete, start with [NEEDS_REVIEW].""",
    ),
    (
        "benchmark_direct",
        """You prepare benchmark-style math instruction data.

Rewrite the human solution as a direct, clean assistant response.

Rules:
- Use 2-5 steps.
- Silently verify each algebraic step; if a copied step is invalid but the result is fixable, write the corrected short reasoning.
- Every reasoning line must be numbered exactly as "Step 1:", "Step 2:", etc.
- End with Answer: ...
- Keep the whole answer under 150 words.
- Preserve the original method and final answer.
- Do not use tables, markdown headings, or long textbook derivations.
- Do not restate the problem.
- No "Let's", no praise, no personality.
- If suspicious or incomplete, start with [NEEDS_REVIEW].""",
    ),
]

COMPUTATION_PROMPT_VARIANTS = [variant for variant in PROMPT_VARIANTS if variant[0] != "proof_compact"]


def choose_variant(index: int, item: dict) -> tuple[str, str]:
    problem = str(item.get("problem", "")).lower()
    proof_markers = ["prove", "show that", "demonstrate", "establish that"]
    variants = PROMPT_VARIANTS if any(marker in problem for marker in proof_markers) else COMPUTATION_PROMPT_VARIANTS
    return variants[index % len(variants)]

BAD_MARKERS = [
    "i can't",
    "i cannot",
    "i'm sorry",
    "as an ai",
    "cannot provide",
]


def load_jsonl(path: Path):
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line_number, line in enumerate(handle, 1):
            line = line.strip()
            if not line:
                continue
            try:
                yield line_number, json.loads(line)
            except json.JSONDecodeError:
                continue


def stable_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def load_done_hashes(paths: list[Path]) -> set[str]:
    done = set()
    for path in paths:
        if not path.exists():
            continue
        for _, record in load_jsonl(path):
            qhash = record.get("_qhash")
            if qhash:
                done.add(qhash)
    return done


def valid_assistant(text: str) -> bool:
    stripped = (text or "").strip()
    if len(stripped) < 30 or len(stripped.split()) > 280:
        return False
    low = stripped.lower()
    if "[needs_review]" in low:
        return False
    if any(marker in low for marker in BAD_MARKERS):
        return False
    has_answer = (
        "answer:" in low
        or "therefore:" in low
        or "final answer" in low
        or "\\boxed{" in stripped
        or "\\blacksquare" in stripped
    )
    step_count = len(re.findall(r"(?:^|\n)\s*Step\s*\d+:", stripped, re.IGNORECASE))
    has_reasoning = 2 <= step_count <= 7
    return has_answer and has_reasoning


def call_one(item: dict, api_key: str, model: str, variant: tuple[str, str], max_tokens: int, verify_ssl: bool):
    variant_name, system_prompt = variant
    payload = {
        "model": model,
        "temperature": 0.1,
        "max_tokens": max_tokens,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": (
                    "Problem:\n"
                    f"{item['problem']}\n\n"
                    "Human solution:\n"
                    f"{item['solution']}\n\n"
                    "Return only the rewritten assistant answer. Do not wrap it in JSON."
                ),
            },
        ],
    }
    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
        "HTTP-Referer": "http://localhost",
        "X-Title": "math-instruct-singlecall-rewrite",
    }

    for attempt in range(5):
        try:
            response = requests.post(URL, headers=headers, json=payload, timeout=120, verify=verify_ssl)
            if response.status_code == 429:
                time.sleep(15 * (attempt + 1))
                continue
            data = response.json()
            if "choices" not in data:
                return None, {
                    "_qhash": item["_qhash"],
                    "reason": "bad_response",
                    "status_code": response.status_code,
                    "detail": str(data)[:1000],
                    "model": model,
                    "variant": variant_name,
                }
            assistant = data["choices"][0]["message"].get("content", "").strip()
            if not valid_assistant(assistant):
                return None, {
                    "_qhash": item["_qhash"],
                    "reason": "invalid_assistant",
                    "problem": item.get("problem", ""),
                    "human_solution": item.get("solution", ""),
                    "assistant": assistant,
                    "assistant_preview": assistant[:1000],
                    "source": item.get("source", ""),
                    "topic": item.get("topic", ""),
                    "level": item.get("level", ""),
                    "source_path": item.get("source_path", ""),
                    "source_line": item.get("source_line", ""),
                    "model": model,
                    "variant": variant_name,
                }
            record = {
                "messages": [
                    {"role": "user", "content": item["problem"]},
                    {"role": "assistant", "content": assistant},
                ],
                "source": f"new_math_core_openrouter:{item.get('source', '')}",
                "sol_type": "proof" if variant_name == "proof_compact" else "direct",
                "topic": item.get("topic", ""),
                "level": item.get("level", ""),
                "_qhash": item["_qhash"],
                "_source_path": item.get("source_path", ""),
                "_source_line": item.get("source_line", ""),
                "_openrouter_model": model,
                "_prompt_variant": variant_name,
            }
            return record, None
        except Exception as exc:
            if attempt == 4:
                return None, {
                    "_qhash": item["_qhash"],
                    "reason": "exception",
                    "detail": repr(exc),
                    "model": model,
                    "variant": variant_name,
                }
            time.sleep(5)
    return None, {"_qhash": item["_qhash"], "reason": "unknown"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--failed", required=True)
    parser.add_argument("--key", default=os.environ.get("OPENROUTER_API_KEY"))
    parser.add_argument("--models", default=",".join(DEFAULT_MODELS))
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=1000)
    parser.add_argument("--insecure-skip-verify", action="store_true")
    args = parser.parse_args()

    if not args.key:
        raise SystemExit("Missing OpenRouter key. Pass --key or set OPENROUTER_API_KEY.")

    input_path = Path(args.input)
    output_path = Path(args.output)
    failed_path = Path(args.failed)
    progress_path = output_path.with_suffix(".progress.json")
    verify_ssl = not args.insecure_skip_verify
    if not verify_ssl:
        requests.packages.urllib3.disable_warnings(category=InsecureRequestWarning)

    models = [model.strip() for model in args.models.split(",") if model.strip()]
    done_hashes = load_done_hashes([output_path, failed_path])
    items = []
    for _, record in load_jsonl(input_path):
        if record.get("_qhash") in done_hashes:
            continue
        items.append(record)
        if args.limit is not None and len(items) >= args.limit:
            break

    print(f"input={input_path}", flush=True)
    print(f"output={output_path}", flush=True)
    print(f"failed={failed_path}", flush=True)
    print(f"done_hashes={len(done_hashes)} todo={len(items)} workers={args.workers}", flush=True)

    saved = failed = completed = 0
    start = time.time()
    with output_path.open("a", encoding="utf-8") as out, failed_path.open("a", encoding="utf-8") as fail_out:
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            for index, item in enumerate(items):
                model = models[index % len(models)]
                variant = choose_variant(index, item)
                futures[pool.submit(call_one, item, args.key, model, variant, args.max_tokens, verify_ssl)] = item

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
                    elapsed = max(time.time() - start, 0.001)
                    rate = completed / elapsed
                    remaining = len(items) - completed
                    eta_seconds = remaining / rate if rate else 0
                    status = {
                        "completed": completed,
                        "saved": saved,
                        "failed": failed,
                        "total": len(items),
                        "rate_per_min": round(rate * 60, 2),
                        "eta_minutes": round(eta_seconds / 60, 1),
                    }
                    progress_path.write_text(json.dumps(status, ensure_ascii=False, indent=2), encoding="utf-8")
                    print(status, flush=True)

    print(f"Done. saved={saved} failed={failed}", flush=True)


if __name__ == "__main__":
    main()
