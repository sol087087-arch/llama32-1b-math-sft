#!/usr/bin/env python3
"""Deterministic base-vs-LoRA math eval for local Llama 3.2 1B."""

import argparse
import json
import os
import re
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_SYSTEM_PROMPT = """You are a precise mathematical reasoner.
Solve the user's problem with concise, structured reasoning.
Show the essential steps, justify nontrivial moves, and end with a clear final answer.
For numeric or symbolic answers, use \\boxed{} when appropriate."""

LLAMA32_DEFAULT_DATE = "26 Jul 2024"
LLAMA32_KNOWLEDGE_DATE = "December 2023"


def load_jsonl(path: Path, limit: int | None = None) -> list[dict]:
    records = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            if not line.strip():
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(record, dict) and isinstance(record.get("messages"), list):
                records.append(record)
                if limit and len(records) >= limit:
                    break
    return records


def first_message(record: dict, role: str) -> str:
    for message in record.get("messages", []):
        if message.get("role") == role:
            return str(message.get("content", "")).strip()
    return ""


def build_prompt(user: str) -> str:
    system_content = (
        f"Cutting Knowledge Date: {LLAMA32_KNOWLEDGE_DATE}\n"
        f"Today Date: {LLAMA32_DEFAULT_DATE}\n\n"
        f"{DEFAULT_SYSTEM_PROMPT}"
    )
    return (
        "<|begin_of_text|>"
        "<|start_header_id|>system<|end_header_id|>\n\n"
        f"{system_content}<|eot_id|>"
        "<|start_header_id|>user<|end_header_id|>\n\n"
        f"{user}<|eot_id|>"
        "<|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def extract_answer(text: str) -> str:
    if not text:
    return ""


def truncate_after_final_answer(text: str) -> str:
    if not text:
        return ""
    boxed_match = re.search(r"(.*?\\boxed\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\})", text, flags=re.DOTALL)
    if boxed_match:
        return boxed_match.group(1).strip()
    answer_match = re.search(r"(.*?(?:^|\n)\s*(?:Answer|Therefore)\s*:[^\n]+)", text, flags=re.IGNORECASE | re.DOTALL)
    if answer_match:
        return answer_match.group(1).strip()
    return text
    boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if boxed:
        return boxed[-1].strip()
    lines = [line.strip() for line in text.splitlines() if line.strip()]
    for line in reversed(lines):
        lowered = line.lower()
        if lowered.startswith("answer:"):
            ans = line.split(":", 1)[1].strip()
            return ans.rsplit("=", 1)[-1].strip() if "=" in ans else ans
        if lowered.startswith("therefore:"):
            ans = line.split(":", 1)[1].strip()
            return ans.rsplit("=", 1)[-1].strip() if "=" in ans else ans
    # Last resort: short final number/expression at the end.
    tail = text.strip().splitlines()[-1] if text.strip().splitlines() else text.strip()
    match = re.search(r"(-?\d+(?:\.\d+)?(?:/\d+)?%?|\\frac\{[^{}]+\}\{[^{}]+\}|\\sqrt\{[^{}]+\}|[A-Za-z0-9_]+)$", tail.strip().rstrip("."))
    return match.group(1) if match else ""


def normalize_answer(text: str) -> str:
    text = str(text or "").strip()
    text = text.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789"))
    text = text.replace("\\(", "").replace("\\)", "").replace("$", "").replace(",", "")
    text = text.replace("\\!", "").replace("\\%", "%")
    text = text.replace("^\\circ", "").replace("\\pi", "pi")
    text = text.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    text = re.sub(r"\\text\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", text)
    text = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", text)
    text = re.sub(r"\\(?:boxed|mathrm)\{([^{}]*)\}", r"\1", text)
    text = re.sub(r"\b(?:square|feet|foot|inches|inch|degrees|degree)\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\band\b", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\\[a-zA-Z]+", "", text)
    text = re.sub(r"\s+", "", text.lower()).rstrip(".")
    return text


def answers_match(gold: str, pred: str) -> bool:
    gold_norm = normalize_answer(gold)
    pred_norm = normalize_answer(pred)
    if not gold_norm or not pred_norm:
        return False
    return (
        gold_norm == pred_norm
        or pred_norm.endswith(gold_norm)
        or gold_norm.endswith(pred_norm)
    )


def load_model(base_model: str, adapter: str | None):
    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or "<|finetune_right_pad_id|>"
    tokenizer.eos_token = "<|eot_id|>"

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
        temperature=None,
        top_p=None,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.convert_tokens_to_ids("<|eot_id|>"),
    )
    new_tokens = output[0, inputs["input_ids"].shape[1]:]
    return tokenizer.decode(new_tokens, skip_special_tokens=False).split("<|eot_id|>")[0].strip()


def run_eval(name: str, base_model: str, adapter: str | None, records: list[dict], out_path: Path, max_new_tokens: int):
    model, tokenizer = load_model(base_model, adapter)
    rows = []
    correct = 0
    for index, record in enumerate(records, 1):
        user = first_message(record, "user")
        gold_solution = first_message(record, "assistant")
        gold = extract_answer(gold_solution)
        pred_text = truncate_after_final_answer(generate_one(model, tokenizer, build_prompt(user), max_new_tokens))
        pred = extract_answer(pred_text)
        ok = answers_match(gold, pred)
        correct += int(ok)
        rows.append({
            "index": index,
            "model": name,
            "question": user,
            "gold_answer": gold,
            "pred_answer": pred,
            "correct": ok,
            "prediction": pred_text,
        })
        print(f"{name} {index}/{len(records)} correct={correct} acc={correct/index:.3f}", flush=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return correct, len(records)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=r"C:\models\Llama-3.2-1B")
    parser.add_argument("--adapter", default=r"C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260520_135844\final")
    parser.add_argument("--eval-file", default=r"C:\lora_training\OLympiad\final_sft_val_math_strict_v2.jsonl")
    parser.add_argument("--output-dir", default=r"C:\lora_training\math_professor_sft\eval_results")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    args = parser.parse_args()

    records = load_jsonl(Path(args.eval_file), args.limit)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    base_out = output_dir / f"base_eval_{stamp}.jsonl"
    sft_out = output_dir / f"sft_eval_{stamp}.jsonl"
    summary_out = output_dir / f"base_vs_sft_summary_{stamp}.json"

    base_correct, total = run_eval("base", args.base_model, None, records, base_out, args.max_new_tokens)
    sft_correct, _ = run_eval("sft", args.base_model, args.adapter, records, sft_out, args.max_new_tokens)

    summary = {
        "eval_file": args.eval_file,
        "limit": args.limit,
        "total": total,
        "base_correct": base_correct,
        "base_accuracy": base_correct / total if total else 0,
        "sft_correct": sft_correct,
        "sft_accuracy": sft_correct / total if total else 0,
        "base_output": str(base_out),
        "sft_output": str(sft_out),
    }
    summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
