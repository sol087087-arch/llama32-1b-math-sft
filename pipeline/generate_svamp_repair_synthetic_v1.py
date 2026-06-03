#!/usr/bin/env python3
"""Generate deterministic SVAMP-style repair examples for Llama 1B math SFT.
Non-destructive. No API calls.
"""
import argparse, hashlib, json, random, re
from collections import Counter
from pathlib import Path

PROJECT = Path(r"C:\lora_training\math_professor_sft")
DEFAULT_OUTPUT = PROJECT / "data" / "generated" / "synthetic_svamp_repair_v1_3000.jsonl"
NAMES = "Maya Leo Nora Evan Sofia Owen Ava Liam Iris Noah Mina Caleb Rosa Ben Tara Jonah".split()
ITEMS = ["stickers","marbles","pencils","shells","cards","coins","erasers","buttons","beads","toy cars","postcards","notebooks"]
PLACES = ["school fair","park","classroom","library","market","museum","summer camp","club room"]
CONTAINERS = ["boxes","bags","baskets","trays","jars","packs","shelves","crates"]
SYSTEM = """You are a precise mathematical reasoner.
Use only the numbers needed for the question.
Give 1-3 short steps and stop immediately after the final answer.
Final line must be exactly `Answer: \\boxed{...}`."""

def qhash(text):
    return hashlib.md5(re.sub(r"\s+"," ",text.lower()).strip().encode("utf-8")).hexdigest()

def boxed(v):
    return f"Answer: \\boxed{{{v}}}"

def rec(problem, assistant, answer, pattern, index):
    return {"messages":[{"role":"system","content":SYSTEM},{"role":"user","content":problem},{"role":"assistant","content":assistant}],"source":"synthetic_svamp_repair_v1","topic":"grade_school_math","level":"svamp_repair","sol_type":"short_boxed_repair","pattern":pattern,"expected_answer":str(answer),"_qhash":qhash(problem),"source_id":f"synthetic_svamp_repair_v1_{index:05d}"}

def singular(word):
    return word[:-1] if word.endswith("s") else word

def difference(rng,i):
    item=rng.choice(ITEMS); small=rng.randint(8,78); diff=rng.randint(3,49); large=small+diff; irr=rng.randint(12,120)
    p=f"At the {rng.choice(PLACES)}, {small} {item} were on the blue table and {large} {item} were on the red table. {irr} people visited the booth. How many more {item} were on the red table than on the blue table?"
    a=f"Step 1: Only the two {item} counts are needed: {large} and {small}.\nStep 2: The difference is {large} - {small} = {diff}.\n{boxed(diff)}"
    return rec(p,a,diff,"how_many_more_irrelevant",i)

def left_after(rng,i):
    name=rng.choice(NAMES); item=rng.choice(ITEMS); start=rng.randint(35,180); lost=rng.randint(5,start-10); irr=rng.randint(10,99); left=start-lost
    p=f"{name} had {start} {item}. During cleanup, {lost} {item} were lost. A box nearby had {irr} other {item}, but those were not part of {name}'s collection. How many {item} did {name} have left?"
    a=f"Step 1: The nearby box is irrelevant; start with {start} {item}.\nStep 2: After losing {lost}, the number left is {start} - {lost} = {left}.\n{boxed(left)}"
    return rec(p,a,left,"left_after_irrelevant",i)

def disappeared(rng,i):
    name=rng.choice(NAMES); item=rng.choice(ITEMS); x=rng.randint(4,40); y=rng.randint(4,40); start=x+y; left=rng.randint(1,start-1); gone=start-left
    p=f"{name} had {x} red {item} and {y} blue {item}. After a windy day, only {left} {item} were left. How many {item} disappeared?"
    a=f"Step 1: {name} started with {x} + {y} = {start} {item}.\nStep 2: The disappeared amount is {start} - {left} = {gone}.\n{boxed(gone)}"
    return rec(p,a,gone,"disappeared_total_minus_left",i)

def spent(rng,i):
    name=rng.choice(NAMES); start=rng.randint(50,240); left=rng.randint(5,start-20); known=rng.randint(3,start-left-1); unknown=start-left-known
    p=f"{name} had {start} dollars. After buying a book and a game, {name} had {left} dollars left. The game cost {known} dollars. How much did the book cost?"
    a=f"Step 1: Total spent was {start} - {left} = {start-left} dollars.\nStep 2: The book cost {start-left} - {known} = {unknown} dollars.\n{boxed(unknown)}"
    return rec(p,a,unknown,"spent_unknown_part",i)

def per_unit(rng,i):
    name=rng.choice(NAMES); item=rng.choice(ITEMS); c=rng.choice(CONTAINERS); per=rng.randint(3,24); groups=rng.randint(4,35); total=per*groups; irr=rng.randint(20,300)
    p=f"{name} packed {total} {item} equally into {groups} {c}. There were {irr} extra tags on the table. How many {item} were in each {singular(c)}?"
    a=f"Step 1: Use the total {item} and the number of {c}: {total} and {groups}.\nStep 2: Each {singular(c)} has {total} / {groups} = {per} {item}.\n{boxed(per)}"
    return rec(p,a,per,"per_unit_not_total",i)

def total_rows(rng,i):
    name=rng.choice(NAMES); item=rng.choice(ITEMS); rows=rng.randint(3,30); per=rng.randint(4,45); total=rows*per; other=rng.randint(3,80)
    p=f"{name} arranged {per} {item} in each of {rows} rows. A friend arranged {other} different {item} elsewhere. How many {item} did {name} arrange?"
    a=f"Step 1: Use {name}'s rows only: {rows} rows with {per} {item} each.\nStep 2: The total is {rows} * {per} = {total}.\n{boxed(total)}"
    return rec(p,a,total,"total_from_rows_ignore_other",i)

def compare_loss(rng,i):
    n1,n2=rng.sample(NAMES,2); item=rng.choice(ITEMS); more=rng.randint(3,40); d0=rng.randint(25,80); e=d0+more; lost=rng.randint(1,d0-1); diff=e-(d0-lost)
    p=f"{n1} had {more} more {item} than {n2}. Then {n2} lost {lost} {item}. If {n1} had {e} {item}, how many more {item} did {n1} have than {n2} then?"
    a=f"Step 1: {n2} started with {e} - {more} = {d0} {item}.\nStep 2: After losing {lost}, {n2} had {d0} - {lost} = {d0-lost}.\nStep 3: The difference then was {e} - {d0-lost} = {diff}.\n{boxed(diff)}"
    return rec(p,a,diff,"compare_after_loss",i)

def family_total(rng,i):
    name=rng.choice(NAMES); item=rng.choice(ITEMS); part=rng.randint(10,90); extra=rng.randint(5,90); final=part+extra; other=rng.randint(10,120)
    p=f"{name} and a parent collected {part} pounds of {item} together. On the way home, the parent found {extra} more pounds. Another family collected {other} pounds. How many pounds did {name}'s family have then?"
    a=f"Step 1: Ignore the other family; {name}'s family had {part} pounds first.\nStep 2: Add the newly found amount: {part} + {extra} = {final}.\n{boxed(final)}"
    return rec(p,a,final,"family_total_ignore_other",i)

GENERATORS=[difference,left_after,disappeared,spent,per_unit,total_rows,compare_loss,family_total]

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--output",default=str(DEFAULT_OUTPUT)); ap.add_argument("--target",type=int,default=3000); ap.add_argument("--seed",type=int,default=20260521); ap.add_argument("--overwrite",action="store_true"); args=ap.parse_args()
    out=Path(args.output); report=out.with_name(out.stem+"_report.txt")
    if out.exists() and not args.overwrite: raise SystemExit(f"Output exists: {out}. Use a new filename or --overwrite.")
    rng=random.Random(args.seed); rows=[]; seen=set(); attempts=0
    while len(rows)<args.target and attempts<args.target*30:
        attempts+=1; g=GENERATORS[len(rows)%len(GENERATORS)]; r=g(rng,len(rows)+1)
        if r["_qhash"] in seen: continue
        seen.add(r["_qhash"]); rows.append(r)
    rng.shuffle(rows); out.parent.mkdir(parents=True,exist_ok=True)
    with out.open("w",encoding="utf-8") as f:
        for r in rows: f.write(json.dumps(r,ensure_ascii=False)+"\n")
    counts=Counter(r["pattern"] for r in rows)
    lines=[f"output={out}",f"records={len(rows)}",f"target={args.target}",f"seed={args.seed}","policy=deterministic exact arithmetic; no API; no old dataset overwrite","","pattern_counts:"]+[f"  {k}: {v}" for k,v in counts.most_common()]
    report.write_text("\n".join(lines)+"\n",encoding="utf-8"); print("\n".join(lines))
if __name__=="__main__": main()
