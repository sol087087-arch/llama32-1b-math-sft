#!/usr/bin/env python3
"""SVAMP and MATH-500 base-vs-SFT eval.

This complements GSM8K:
- SVAMP: exact numeric answer match.
- MATH-500: normalized answer string match against the dataset answer field.

The runner uses identical prompts/decoding for base and LoRA SFT.
"""

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def extract_boxed(text: str) -> str:
    boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text or "")
    return boxed[-1].strip() if boxed else ""


def extract_numeric(text: str) -> str:
    text = str(text or "")
    boxed = extract_boxed(text)
    if boxed:
        text = boxed
    patterns = [
        r"(?:answer is|answer:|therefore,?)\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)",
        r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)",
    ]
    for pattern in patterns:
        found = re.findall(pattern, text, flags=re.IGNORECASE)
        if found:
            return found[-1].replace(",", "")
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else ""


def normalize_expr(text: str) -> str:
    text = str(text or "").strip()
    text = text.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    text = text.replace("\\(", "").replace("\\)", "")
    text = text.replace("$", "").replace(",", "")
    text = text.replace("\\!", "").replace("\\%", "%")
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    text = text.replace("\\left", "").replace("\\right", "")
    text = text.replace("\\pi", "pi")
    text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", text)
    text = re.sub(r"\\boxed\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\[a-zA-Z]+", "", text)
    text = re.sub(r"\s+", "", text.lower()).rstrip(".")
    return text


def answers_match(benchmark: str, gold: str, pred_text: str) -> tuple[bool, str]:
    if benchmark == "svamp":
        pred = extract_numeric(pred_text)
        gold_norm = normalize_expr(gold)
        pred_norm = normalize_expr(pred)
        return gold_norm == pred_norm, pred
    pred = extract_boxed(pred_text) or extract_numeric(pred_text)
    gold_norm = normalize_expr(gold)
    pred_norm = normalize_expr(pred)
    ok = bool(gold_norm and pred_norm and (gold_norm == pred_norm or pred_norm.endswith(gold_norm)))
    return ok, pred


def load_benchmark(name: str, limit: int | None):
    if name == "svamp":
        ds = load_dataset("ChilleD/SVAMP")
        rows = list(ds["test"])
        items = [
            {
                "question": f"{row['Body']} {row['Question']}",
                "answer": str(row["Answer"]),
                "meta": {"type": row.get("Type", ""), "id": row.get("ID", "")},
            }
            for row in rows
        ]
    elif name == "math500":
        ds = load_dataset("HuggingFaceH4/MATH-500")
        rows = list(ds["test"])
        items = [
            {
                "question": row["problem"],
                "answer": row["answer"],
                "meta": {"subject": row.get("subject", ""), "level": row.get("level", ""), "unique_id": row.get("unique_id", "")},
            }
            for row in rows
        ]
    else:
        raise ValueError(f"Unknown benchmark: {name}")
    return items[:limit] if limit else items


def build_prompt(benchmark: str, question: str) -> str:
    if benchmark == "svamp":
        return (
            "Solve the math word problem. Show concise reasoning and give the final numeric answer.\n\n"
            f"Question: {question}\n"
            "Answer:"
        )
    return (
        "Solve the following MATH problem. Show concise reasoning and put the final answer in \\boxed{}.\n\n"
        f"Problem: {question}\n"
        "Solution:"
    )


def load_model(base_model: str, adapter: str | None):
    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or tokenizer.convert_ids_to_tokens(128004)
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        local_files_only=True,
    )
    if adapter:
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate_one(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()


def run_model(model_name: str, benchmark: str, base_model: str, adapter: str | None, items: list[dict], out_path: Path, max_new_tokens: int):
    model, tokenizer = load_model(base_model, adapter)
    correct = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for index, item in enumerate(items, 1):
            completion = generate_one(model, tokenizer, build_prompt(benchmark, item["question"]), max_new_tokens)
            ok, pred = answers_match(benchmark, item["answer"], completion)
            correct += int(ok)
            record = {
                "index": index,
                "model": model_name,
                "benchmark": benchmark,
                "question": item["question"],
                "gold": item["answer"],
                "pred": pred,
                "correct": ok,
                "completion": completion,
                "meta": item["meta"],
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"{benchmark}:{model_name} {index}/{len(items)} correct={correct} acc={correct/index:.3f}", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return correct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["svamp", "math500"], required=True)
    parser.add_argument("--base-model", default=r"C:\models\Llama-3.2-1B")
    parser.add_argument("--adapter", default=r"C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260520_135844\final")
    parser.add_argument("--output-dir", default=r"C:\lora_training\math_professor_sft\eval_results")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    items = load_benchmark(args.benchmark, args.limit)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir)
    base_out = output_dir / f"{args.benchmark}_base_{stamp}.jsonl"
    sft_out = output_dir / f"{args.benchmark}_sft_{stamp}.jsonl"
    summary_out = output_dir / f"{args.benchmark}_base_vs_sft_{stamp}.json"

    base_correct = run_model("base", args.benchmark, args.base_model, None, items, base_out, args.max_new_tokens)
    sft_correct = run_model("sft", args.benchmark, args.base_model, args.adapter, items, sft_out, args.max_new_tokens)
    total = len(items)
    summary = {
        "benchmark": args.benchmark,
        "limit": total,
        "scoring": "exact numeric" if args.benchmark == "svamp" else "normalized exact final answer",
        "base_correct": base_correct,
        "base_accuracy": base_correct / total if total else 0,
        "sft_correct": sft_correct,
        "sft_accuracy": sft_correct / total if total else 0,
        "base_output": str(base_out),
        "sft_output": str(sft_out),
    }
    summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
