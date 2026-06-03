#!/usr/bin/env python3
"""
phase2_paraphrase.py — Paraphrase seed problems via Anthropic Batch API.

Workflow (safe to restart at any step):
  python phase2_paraphrase.py submit    # submit batch, saves batch_id
  python phase2_paraphrase.py status    # check batch status
  python phase2_paraphrase.py collect   # download results

Input:  seeds_10k.jsonl  (from phase1_sample_curriculum.py)
Output: paraphrased_10k.jsonl

Each problem is paraphrased: numbers/wording changed, math structure preserved.
Problems are NOT used verbatim in the final dataset.
"""

import json
import os
import sys
import hashlib
import urllib.request
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
INPUT_PATH    = Path(r"C:\lora_training\OLympiad\seeds_10k.jsonl")
OUTPUT_PATH   = Path(r"C:\lora_training\OLympiad\paraphrased_10k.jsonl")
FAILED_PATH   = Path(r"C:\lora_training\OLympiad\paraphrase_failed.jsonl")
BATCH_ID_FILE = Path(r"C:\lora_training\OLympiad\paraphrase_batch_id.txt")
REQUESTS_FILE = Path(r"C:\lora_training\OLympiad\paraphrase_requests.jsonl")

# ── Config ─────────────────────────────────────────────────────────────────
API_KEY    = os.environ.get("ANTHROPIC_API_KEY")
MODEL      = "claude-haiku-4-5-20251001"   # cheapest capable model for paraphrase
MAX_TOKENS = 512

PARAPHRASE_SYSTEM = """Rewrite the math problem given by the user.

Rules:
- Change numbers, variable names, and real-world context (wording, scenario)
- Preserve the exact mathematical structure and solution complexity
- Keep the same problem TYPE (e.g. quadratic, integral, counting problem)
- Output ONLY the rewritten problem — no explanation, no solution, no preamble
- Use LaTeX for math notation (same as the original)"""

# ── Helpers ────────────────────────────────────────────────────────────────

def load_jsonl(path: Path) -> list[dict]:
    records = []
    if not path.exists():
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


def problem_hash(text: str) -> str:
    return hashlib.md5(text.encode("utf-8")).hexdigest()


def load_done_hashes() -> set[str]:
    done = set()
    for record in load_jsonl(OUTPUT_PATH):
        h = record.get("_seed_hash")
        if h:
            done.add(h)
    return done


def api_request(method: str, path: str, body=None) -> dict:
    url = f"https://api.anthropic.com{path}"
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url, data=data,
        headers={
            "Content-Type": "application/json",
            "x-api-key": API_KEY,
            "anthropic-version": "2023-06-01",
            "anthropic-beta": "message-batches-2024-09-24",
        },
        method=method,
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())


# ── Submit ─────────────────────────────────────────────────────────────────

def submit():
    seeds = load_jsonl(INPUT_PATH)
    if not seeds:
        print(f"ERROR: {INPUT_PATH} not found or empty. Run phase1 first.")
        return

    print(f"Loaded {len(seeds):,} seeds")
    done = load_done_hashes()
    print(f"Already paraphrased: {len(done)}")

    requests = []
    meta = {}

    for seed in seeds:
        problem = seed.get("problem", "").strip()
        if not problem:
            continue
        h = problem_hash(problem)
        if h in done:
            continue

        custom_id = h
        requests.append({
            "custom_id": custom_id,
            "params": {
                "model": MODEL,
                "max_tokens": MAX_TOKENS,
                "system": PARAPHRASE_SYSTEM,
                "messages": [{"role": "user", "content": problem}],
            },
        })
        meta[custom_id] = {
            "custom_id": custom_id,
            "seed_hash": h,
            "original_problem": problem,
            "topic": seed.get("topic", ""),
            "subtopic": seed.get("subtopic", ""),
            "original_answer": seed.get("answer", ""),
        }

    print(f"New requests to submit: {len(requests)}")
    if not requests:
        print("Nothing to submit — all done.")
        return

    REQUESTS_FILE.write_text(
        "\n".join(json.dumps(meta[cid], ensure_ascii=False) for cid in meta),
        encoding="utf-8",
    )

    print("Submitting batch...")
    resp = api_request("POST", "/v1/messages/batches", {"requests": requests})
    batch_id = resp["id"]
    BATCH_ID_FILE.write_text(batch_id, encoding="utf-8")
    print(f"Batch ID: {batch_id}  (saved to {BATCH_ID_FILE})")
    print(f"Status: {resp['processing_status']}")
    print(f"Counts: {resp.get('request_counts', {})}")
    print("\nNext: python phase2_paraphrase.py status")


# ── Status ─────────────────────────────────────────────────────────────────

def status():
    if not BATCH_ID_FILE.exists():
        print("No batch_id found. Run 'submit' first.")
        return
    batch_id = BATCH_ID_FILE.read_text().strip()
    resp = api_request("GET", f"/v1/messages/batches/{batch_id}")
    print(f"Batch ID: {batch_id}")
    print(f"Status:   {resp['processing_status']}")
    print(f"Counts:   {resp.get('request_counts', {})}")
    if resp["processing_status"] == "ended":
        print("\nReady! Run: python phase2_paraphrase.py collect")


# ── Collect ────────────────────────────────────────────────────────────────

def collect():
    if not BATCH_ID_FILE.exists():
        print("No batch_id. Run 'submit' first.")
        return

    batch_id = BATCH_ID_FILE.read_text().strip()
    resp = api_request("GET", f"/v1/messages/batches/{batch_id}")
    if resp["processing_status"] != "ended":
        print(f"Not ready. Status: {resp['processing_status']}")
        return

    meta = {}
    for record in load_jsonl(REQUESTS_FILE):
        meta[record["custom_id"]] = record

    results_url = resp.get("results_url")
    print(f"Downloading results...")
    req = urllib.request.Request(
        results_url,
        headers={
            "x-api-key": API_KEY,
            "anthropic-version": "2023-06-01",
            "anthropic-beta": "message-batches-2024-09-24",
        },
    )
    with urllib.request.urlopen(req, timeout=300) as r:
        raw = r.read().decode("utf-8")

    results = [json.loads(l) for l in raw.splitlines() if l.strip()]
    print(f"Got {len(results)} results")

    ok = failed = 0
    out_f    = open(OUTPUT_PATH, "a", encoding="utf-8")
    failed_f = open(FAILED_PATH, "a", encoding="utf-8")

    for result in results:
        cid  = result.get("custom_id")
        info = meta.get(cid, {})
        res  = result.get("result", {})
        text = None

        if res.get("type") == "succeeded":
            blocks = res.get("message", {}).get("content", [])
            text = next((b.get("text") for b in blocks if b.get("type") == "text"), None)

        # TODO: add smoke-check that paraphrase preserved math structure
        # e.g. verify numeric tokens are same scale, length within ±50% of original
        # catches cases where Haiku simplifies "find roots of x²-5x+6" -> "what adds to 5?"
        if text and len(text.strip()) > 15:
            record = {
                "paraphrased_problem": text.strip(),
                "original_problem":    info.get("original_problem", ""),
                "original_answer":     info.get("original_answer", ""),
                "topic":               info.get("topic", ""),
                "subtopic":            info.get("subtopic", ""),
                "_seed_hash":          cid,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            ok += 1
        else:
            failed_f.write(json.dumps({"_seed_hash": cid, "error": str(res)}, ensure_ascii=False) + "\n")
            failed += 1

    out_f.close()
    failed_f.close()
    print(f"\nDone: {ok} succeeded, {failed} failed")
    print(f"Output -> {OUTPUT_PATH}")
    print("\nNext: python phase3_generate_solutions.py submit")


# ── Entry ──────────────────────────────────────────────────────────────────

def main():
    if not API_KEY:
        raise SystemExit("Missing ANTHROPIC_API_KEY environment variable.")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "submit":
        submit()
    elif cmd == "status":
        status()
    elif cmd == "collect":
        collect()
    else:
        print("Usage:")
        print("  python phase2_paraphrase.py submit")
        print("  python phase2_paraphrase.py status")
        print("  python phase2_paraphrase.py collect")


if __name__ == "__main__":
    main()
