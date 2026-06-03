#!/usr/bin/env python3
"""Merge compact benchmark core with targeted repair additions.
Non-destructive: writes a new dataset and report, never edits old files.
"""
import argparse, hashlib, json, random, re
from collections import Counter
from pathlib import Path

INPUTS = [
    ("benchmark_core_v2_7936", Path(r"C:\lora_training\OLympiad\final_sft_train_benchmark_core_v2_7936.jsonl")),
    ("targeted_v1_full_selected_2433", Path(r"C:\lora_training\math_professor_sft\data\generated\openrouter_targeted_v1_full_2549.agentic_selected.jsonl")),
    ("targeted_v1_repair_selected_52", Path(r"C:\lora_training\math_professor_sft\data\generated\openrouter_targeted_v1_repair_k3_264.agentic_selected.jsonl")),
    ("synthetic_svamp_repair_v1_3000", Path(r"C:\lora_training\math_professor_sft\data\generated\synthetic_svamp_repair_v1_3000.jsonl")),
]
DEFAULT_OUTPUT = Path(r"C:\lora_training\OLympiad\final_sft_train_benchmark_core_v2_plus_repair_v1.jsonl")

def load_jsonl(path):
    if not path.exists(): return
    with path.open(encoding="utf-8", errors="replace") as f:
        for line_no,line in enumerate(f,1):
            line=line.strip()
            if not line: continue
            try: yield line_no,json.loads(line)
            except json.JSONDecodeError: continue

def msg(record, role):
    for m in record.get("messages",[]):
        if m.get("role")==role:
            return str(m.get("content","")).strip()
    return ""

def norm_problem(text):
    text=str(text or "").lower()
    text=re.sub(r"problem:\s*", "", text)
    text=re.sub(r"\s+", " ", text).strip()
    return text[:700]

def phash(record):
    qh=str(record.get("_qhash") or "").strip()
    if qh: return qh
    p=msg(record,"user") or record.get("problem") or record.get("question") or ""
    return hashlib.md5(norm_problem(p).encode("utf-8")).hexdigest() if p else ""

def usable(record):
    return bool(isinstance(record.get("messages"),list) and msg(record,"user") and msg(record,"assistant"))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--output",default=str(DEFAULT_OUTPUT)); ap.add_argument("--seed",type=int,default=20260521); ap.add_argument("--overwrite",action="store_true"); args=ap.parse_args()
    out=Path(args.output); report=out.with_name(out.stem+"_report.txt")
    if out.exists() and not args.overwrite: raise SystemExit(f"Output exists: {out}. Use a new filename or --overwrite.")
    rows=[]; seen=set(); included=Counter(); skipped=Counter()
    for name,path in INPUTS:
        before=len(rows)
        for _,r in load_jsonl(path) or []:
            if not usable(r): skipped[f"{name}:bad_messages"]+=1; continue
            h=phash(r)
            if not h: skipped[f"{name}:no_hash"]+=1; continue
            if h in seen: skipped[f"{name}:duplicate"]+=1; continue
            seen.add(h); rows.append(r)
        included[name]=len(rows)-before
    random.Random(args.seed).shuffle(rows)
    out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    sources=Counter(str(r.get("source") or "unknown") for r in rows)
    topics=Counter(str(r.get("topic") or "unknown") for r in rows)
    patterns=Counter(str(r.get("pattern") or "") for r in rows if r.get("pattern"))
    boxed=sum("\\boxed" in msg(r,"assistant") for r in rows)
    lines=[f"output={out}",f"records={len(rows)}",f"seed={args.seed}",f"boxed_assistant={boxed}","policy=non-destructive merge; old files untouched","","included_counts:"]
    lines += [f"  {k}: {v}" for k,v in included.items()]
    lines += ["","skipped_counts:"] + [f"  {k}: {v}" for k,v in skipped.items()]
    lines += ["","source_counts_top20:"] + [f"  {k}: {v}" for k,v in sources.most_common(20)]
    lines += ["","topic_counts_top20:"] + [f"  {k}: {v}" for k,v in topics.most_common(20)]
    lines += ["","repair_pattern_counts:"] + [f"  {k}: {v}" for k,v in patterns.most_common()]
    report.write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("\n".join(lines))
if __name__=="__main__": main()
