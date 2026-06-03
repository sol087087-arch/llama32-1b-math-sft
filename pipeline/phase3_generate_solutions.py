#!/usr/bin/env python3
"""
phase3_generate_solutions.py — Generate compact solutions via Anthropic Batch API.

Target dataset composition (per user spec, 10k total):
  40% — direct instruct (school/basic university math, clean Step 1/Step 2/Answer)
  25% — CoT on medium problems (explicit reasoning chain)
  15% — proof/theorem style (simple proofs, rigorous but short)
  10% — multiple solutions (show 2 approaches briefly)
  10% — self-correction (model catches and fixes an error in-line)

Each paraphrased problem gets assigned a solution_type based on topic + index.

Workflow:
  python phase3_generate_solutions.py submit
  python phase3_generate_solutions.py status
  python phase3_generate_solutions.py collect

Input:  paraphrased_10k.jsonl
Output: solutions_10k.jsonl
"""

import json
import os
import sys
import hashlib
import urllib.request
from pathlib import Path

# ── Paths ──────────────────────────────────────────────────────────────────
INPUT_PATH    = Path(r"C:\lora_training\OLympiad\paraphrased_10k.jsonl")
OUTPUT_PATH   = Path(r"C:\lora_training\OLympiad\solutions_10k.jsonl")
FAILED_PATH   = Path(r"C:\lora_training\OLympiad\solutions_failed.jsonl")
BATCH_ID_FILE = Path(r"C:\lora_training\OLympiad\solutions_batch_id.txt")
REQUESTS_FILE = Path(r"C:\lora_training\OLympiad\solutions_requests.jsonl")

# ── Config ─────────────────────────────────────────────────────────────────
API_KEY    = os.environ.get("ANTHROPIC_API_KEY")
MODEL      = "claude-sonnet-4-6"
MAX_TOKENS = 600   # keep solutions compact; 1B target context < 512 tokens total

# ── Solution type prompts ──────────────────────────────────────────────────

# 40% — direct instruct (neutral, Step 1/Step 2/Answer format)
SYSTEM_DIRECT = """Solve the math problem concisely.

Format your answer as numbered steps followed by the final answer:
Step 1: [first step]
Step 2: [second step]
...
Answer: [final answer, use \\boxed{} for numeric/algebraic results]

Rules:
- Use 2–6 steps maximum
- Each step is one clear action (no compound steps)
- No preamble, no "Good question", no social phrases
- No derivations — state results directly if standard
- LaTeX for all math"""

# 25% — CoT on medium problems (explicit reasoning, slightly more explanation)
SYSTEM_COT = """Solve the math problem using explicit chain-of-thought reasoning.

Format:
Step 1: [Identify what we need / set up notation]
Step 2–N: [Key reasoning steps, each explaining WHY not just WHAT]
Answer: [final answer in \\boxed{}]

Rules:
- 3–7 steps
- Each step explains the reasoning, not just the algebra
- Compact — no redundancy, no verbal padding
- No opener phrases or conversational filler"""

# 15% — proof/theorem style
SYSTEM_PROOF = """Provide a clean, rigorous proof or derivation.

Format:
We want to show: [restate goal]
Step 1: [first logical step]
Step 2–N: [subsequent steps]
Therefore: [conclusion / QED]

Rules:
- Use mathematical language (Let, Suppose, Without loss of generality, Therefore)
- 3–6 steps, rigorous but not overly formal
- LaTeX for all math notation
- No fluff, no "this is interesting because..."
- End with a clear conclusion"""

# 10% — multiple solutions (two brief approaches)
SYSTEM_MULTI = """Solve the math problem using TWO different approaches.

Format:
Method 1 — [name of approach]:
Step 1: ...
Answer: \\boxed{...}

Method 2 — [name of approach]:
Step 1: ...
Answer: \\boxed{...}

Rules:
- Each method: 2–4 steps max
- Methods should be genuinely different (e.g. algebraic vs geometric)
- Same final answer, shown via different paths
- No filler phrases"""

# 10% — self-correction (model makes an error then corrects it)
SYSTEM_SELFCORRECT = """Solve the math problem. Show ONE plausible initial mistake, then catch and correct it.

Format:
Initial approach: [brief attempt that leads to a common error]
Wait — [identify the error specifically]
Correction:
Step 1: [restart or fix from error point]
Step 2–N: [continue correctly]
Answer: \\boxed{correct answer}

Rules:
- The error must be a real, plausible mistake (wrong sign, wrong formula application, arithmetic error)
- The correction must be fully worked out
- Total length: 5–9 steps including the error and fix
- No sycophantic phrases"""

# Map: solution type -> (system_prompt, user_prefix, weight_threshold)
# Assigned by (index % 20):
#   0-7  (40%) -> direct
#   8-12 (25%) -> cot
#   13-15 (15%) -> proof
#   16-17 (10%) -> multi
#   18-19 (10%) -> selfcorrect

SOLUTION_TYPES = {
    "direct":      SYSTEM_DIRECT,
    "cot":         SYSTEM_COT,
    "proof":       SYSTEM_PROOF,
    "multi":       SYSTEM_MULTI,
    "selfcorrect": SYSTEM_SELFCORRECT,
}

def assign_type(idx: int) -> str:
    r = idx % 20
    if r < 8:    return "direct"
    if r < 13:   return "cot"
    if r < 16:   return "proof"
    if r < 18:   return "multi"
    return "selfcorrect"


# ── Style variants for mild tutoring tone (rotated, ~30% of direct+cot) ──
TUTORING_USER_PREFIXES = [
    "",  # no prefix (most common)
    "",  # no prefix
    "",  # no prefix
    "Explain like a patient tutor. ",
    "Give a concise explanation. ",
    "Respond in structured academic style. ",
    "Walk through this step by step, as if teaching. ",
]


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
    for r in load_jsonl(OUTPUT_PATH):
        h = r.get("_req_hash")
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
    paraphrased = load_jsonl(INPUT_PATH)
    if not paraphrased:
        print(f"ERROR: {INPUT_PATH} not found. Run phase2 first.")
        return

    print(f"Loaded {len(paraphrased):,} paraphrased problems")
    done = load_done_hashes()
    print(f"Already solved: {len(done)}")

    requests = []
    meta = {}
    type_counts = {t: 0 for t in SOLUTION_TYPES}

    for idx, record in enumerate(paraphrased):
        problem = record.get("paraphrased_problem", "").strip()
        if not problem:
            continue

        sol_type = assign_type(idx)

        # Apply style prefix for direct/cot (varies openings, ~30%)
        user_content = problem
        if sol_type in ("direct", "cot"):
            prefix = TUTORING_USER_PREFIXES[idx % len(TUTORING_USER_PREFIXES)]
            if prefix:
                user_content = prefix + problem

        req_hash = problem_hash(f"{idx}:{sol_type}:{problem}")
        if req_hash in done:
            continue
        if req_hash in meta:   # dedup within this batch
            continue

        requests.append({
            "custom_id": req_hash,
            "params": {
                "model": MODEL,
                "max_tokens": MAX_TOKENS,
                "system": SOLUTION_TYPES[sol_type],
                "messages": [{"role": "user", "content": user_content}],
            },
        })
        meta[req_hash] = {
            "custom_id":       req_hash,
            "problem":         problem,
            "original_answer": record.get("original_answer", ""),
            "topic":           record.get("topic", ""),
            "subtopic":        record.get("subtopic", ""),
            "sol_type":        sol_type,
            "seed_hash":       record.get("_seed_hash", ""),
            "had_prefix":      user_content != problem,
        }
        type_counts[sol_type] += 1

    print(f"\nNew requests: {sum(requests.__len__() for _ in [1])}")
    for t, c in type_counts.items():
        print(f"  {t:15s}: {c:,}")

    if not requests:
        print("Nothing to submit.")
        return

    REQUESTS_FILE.write_text(
        "\n".join(json.dumps(meta[r["custom_id"]], ensure_ascii=False) for r in requests),
        encoding="utf-8",
    )

    print("\nSubmitting batch...")
    resp = api_request("POST", "/v1/messages/batches", {"requests": requests})
    batch_id = resp["id"]
    BATCH_ID_FILE.write_text(batch_id, encoding="utf-8")
    print(f"Batch ID: {batch_id}")
    print(f"Status: {resp['processing_status']}")
    print(f"Counts: {resp.get('request_counts', {})}")
    print("\nNext: python phase3_generate_solutions.py status")


# ── Status ─────────────────────────────────────────────────────────────────

def status():
    if not BATCH_ID_FILE.exists():
        print("No batch_id. Run 'submit' first.")
        return
    batch_id = BATCH_ID_FILE.read_text().strip()
    resp = api_request("GET", f"/v1/messages/batches/{batch_id}")
    print(f"Batch ID: {batch_id}")
    print(f"Status:   {resp['processing_status']}")
    print(f"Counts:   {resp.get('request_counts', {})}")
    if resp["processing_status"] == "ended":
        print("\nReady! Run: python phase3_generate_solutions.py collect")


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
    print("Downloading results...")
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
        cid   = result.get("custom_id")
        info  = meta.get(cid, {})
        res   = result.get("result", {})
        sol   = None

        if res.get("type") == "succeeded":
            blocks = res.get("message", {}).get("content", [])
            sol = next((b.get("text") for b in blocks if b.get("type") == "text"), None)

        if sol and len(sol.strip()) > 20:
            # Build messages list
            messages = [
                {"role": "user",      "content": info.get("problem", "")},
                {"role": "assistant", "content": sol.strip()},
            ]
            record = {
                "messages":        messages,
                "topic":           info.get("topic", ""),
                "subtopic":        info.get("subtopic", ""),
                "sol_type":        info.get("sol_type", ""),
                "source":          "khan_synthetic",
                "_req_hash":       cid,
            }
            out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
            ok += 1
        else:
            failed_f.write(json.dumps({"_req_hash": cid, "error": str(res)}, ensure_ascii=False) + "\n")
            failed += 1

    out_f.close()
    failed_f.close()
    print(f"\nDone: {ok} succeeded, {failed} failed")
    print(f"Output -> {OUTPUT_PATH}")
    print("\nNext: python phase4_filter.py")


# ── Entry ──────────────────────────────────────────────────────────────────

def main():
    if not API_KEY:
        raise SystemExit("Missing ANTHROPIC_API_KEY environment variable.")
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"
    if cmd == "submit":   submit()
    elif cmd == "status": status()
    elif cmd == "collect": collect()
    else:
        print("Usage:")
        print("  python phase3_generate_solutions.py submit")
        print("  python phase3_generate_solutions.py status")
        print("  python phase3_generate_solutions.py collect")


if __name__ == "__main__":
    main()
