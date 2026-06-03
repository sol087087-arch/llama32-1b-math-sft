#!/usr/bin/env python3
"""GSM8K paper-style exact-answer eval for base vs LoRA SFT.

Uses the cached Hugging Face `gsm8k/main` test split and GSM8K's official
`#### answer` convention. The prompt is 8-shot chain-of-thought, using the
first 8 training examples as demonstrations, which matches the common GSM8K
paper-style setup used by math-SFT work.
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

from eval_base_cache import cache_key, cache_paths, file_sha256, load_jsonl_count, restore_cached_output, save_cached_output


def extract_gsm8k_gold(answer: str) -> str:
    match = re.search(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", answer)
    return match.group(1).replace(",", "") if match else ""


def extract_prediction(text: str) -> str:
    # Prefer GSM8K-style explicit answer if the model learned/emits it.
    match = re.findall(r"####\s*([-+]?\d[\d,]*(?:\.\d+)?)", text)
    if match:
        return match[-1].replace(",", "")

    # Then common final-answer phrases.
    patterns = [
        r"(?:the answer is|answer is|answer:|therefore,?)\s*\$?\s*([-+]?\d[\d,]*(?:\.\d+)?)",
        r"\\boxed\{([-+]?\d[\d,]*(?:\.\d+)?)\}",
    ]
    lowered = text.lower()
    for pattern in patterns:
        found = re.findall(pattern, lowered, flags=re.IGNORECASE)
        if found:
            return found[-1].replace(",", "")

    # Last numeric value is the standard fallback used by many simple GSM8K scorers.
    nums = re.findall(r"[-+]?\d[\d,]*(?:\.\d+)?", text)
    return nums[-1].replace(",", "") if nums else ""


def normalize_number(text: str) -> str:
    text = str(text or "").strip().replace(",", "")
    if text.endswith(".0"):
        text = text[:-2]
    return text


def build_fewshot_prompt(train_rows, question: str) -> str:
    chunks = []
    for row in train_rows:
        chunks.append(f"Q: {row['question']}\nA: {row['answer']}")
    chunks.append(f"Q: {question}\nA: Let's think step by step.")
    return "\n\n".join(chunks)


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
    stop_strings = ["\nQ:"]
    output = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    completion = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    # Stop at the next demonstration if the model starts one.
    completion = re.split(r"\n\s*Q:", completion, maxsplit=1)[0].strip()
    # If the model emits an explicit GSM8K final answer and then keeps rambling,
    # score the first final answer segment. This mirrors using #### as a terminal
    # answer marker rather than rewarding/punishing post-answer loops.
    match = re.search(r"(.*?####\s*[-+]?\d[\d,]*(?:\.\d+)?)", completion, flags=re.DOTALL)
    if match:
        completion = match.group(1).strip()
    return completion


def run_one_model(name: str, base_model: str, adapter: str | None, train_rows, test_rows, out_path: Path, max_new_tokens: int):
    model, tokenizer = load_model(base_model, adapter)
    correct = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for index, row in enumerate(test_rows, 1):
            prompt = build_fewshot_prompt(train_rows, row["question"])
            completion = generate_one(model, tokenizer, prompt, max_new_tokens)
            gold = extract_gsm8k_gold(row["answer"])
            pred = extract_prediction(completion)
            ok = normalize_number(gold) == normalize_number(pred)
            correct += int(ok)
            record = {
                "index": index,
                "model": name,
                "question": row["question"],
                "gold": gold,
                "pred": pred,
                "correct": ok,
                "completion": completion,
            }
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"{name} {index}/{len(test_rows)} correct={correct} acc={correct/index:.3f}", flush=True)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return correct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=r"C:\models\Llama-3.2-1B")
    parser.add_argument("--adapter", default=r"C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260520_135844\final")
    parser.add_argument("--output-dir", default=r"C:\lora_training\math_professor_sft\eval_results")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--fewshot", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--base-cache-dir", default=None)
    parser.add_argument("--refresh-base-cache", action="store_true")
    args = parser.parse_args()

    ds = load_dataset("gsm8k", "main")
    train_rows = [ds["train"][i] for i in range(args.fewshot)]
    test_rows = [ds["test"][i] for i in range(min(args.limit, len(ds["test"])))]

    output_dir = Path(args.output_dir)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base_out = output_dir / f"gsm8k_8shot_base_{stamp}.jsonl"
    sft_out = output_dir / f"gsm8k_8shot_sft_{stamp}.jsonl"
    summary_out = output_dir / f"gsm8k_8shot_base_vs_sft_{stamp}.json"
    total = len(test_rows)

    base_cache_payload = {
        "family": "gsm8k_8shot_base",
        "benchmark": "gsm8k",
        "base_model": args.base_model,
        "limit": total,
        "fewshot": args.fewshot,
        "max_new_tokens": args.max_new_tokens,
        "prompt": "8-shot chain-of-thought; first n GSM8K train examples",
        "script_sha256": file_sha256(__file__),
    }
    base_cache_key = cache_key(base_cache_payload)
    cache_dir = Path(args.base_cache_dir) if args.base_cache_dir else output_dir / "base_cache"
    cache_out, cache_meta = cache_paths(cache_dir, "gsm8k_8shot", base_cache_key)
    base_cache_hit = cache_out.exists() and not args.refresh_base_cache
    if base_cache_hit:
        restore_cached_output(cache_out, base_out)
        base_correct = load_jsonl_count(base_out)
        print(f"Reused cached base output: {cache_out}", flush=True)
    else:
        base_correct = run_one_model("base", args.base_model, None, train_rows, test_rows, base_out, args.max_new_tokens)
        save_cached_output(base_out, cache_out, cache_meta, base_cache_payload)

    sft_correct = run_one_model("sft", args.base_model, args.adapter, train_rows, test_rows, sft_out, args.max_new_tokens)

    summary = {
        "benchmark": "GSM8K test",
        "prompt": "8-shot chain-of-thought; first 8 GSM8K train examples; answer exact match via #### numeric answer",
        "limit": total,
        "base_correct": base_correct,
        "base_accuracy": base_correct / total if total else 0,
        "sft_correct": sft_correct,
        "sft_accuracy": sft_correct / total if total else 0,
        "base_output": str(base_out),
        "sft_output": str(sft_out),
        "base_cache_key": base_cache_key,
        "base_cache_hit": base_cache_hit,
        "base_cache_output": str(cache_out),
    }
    summary_out.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
