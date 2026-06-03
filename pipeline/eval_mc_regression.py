#!/usr/bin/env python3
"""Multiple-choice regression eval: MMLU, ARC-Challenge, HellaSwag.

Scores each option by conditional log-likelihood under identical prompts for
the base model and the LoRA SFT model. Reports both raw and length-normalized
accuracy; normalized accuracy is the default headline for HellaSwag-style
continuation tasks.
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from eval_base_cache import cache_key, cache_paths, file_sha256, load_mc_jsonl_counts, restore_cached_output, save_cached_output


def load_items(benchmark: str, limit: int | None):
    if benchmark == "mmlu":
        ds = load_dataset("cais/mmlu", "all")["validation"]
        items = [
            {
                "prompt": f"Question: {row['question']}\nAnswer:",
                "choices": [f" {choice}" for choice in row["choices"]],
                "labels": ["A", "B", "C", "D"],
                "gold": int(row["answer"]),
                "meta": {"subject": row["subject"]},
            }
            for row in ds
        ]
    elif benchmark == "arc_challenge":
        ds = load_dataset("allenai/ai2_arc", "ARC-Challenge")["validation"]
        items = []
        for row in ds:
            labels = list(row["choices"]["label"])
            texts = list(row["choices"]["text"])
            gold = labels.index(row["answerKey"]) if row["answerKey"] in labels else -1
            if gold < 0:
                continue
            items.append(
                {
                    "prompt": f"Question: {row['question']}\nAnswer:",
                    "choices": [f" {text}" for text in texts],
                    "labels": labels,
                    "gold": gold,
                    "meta": {"id": row["id"]},
                }
            )
    elif benchmark == "hellaswag":
        ds = load_dataset("Rowan/hellaswag")["validation"]
        items = [
            {
                "prompt": row["ctx"],
                "choices": [f" {ending}" for ending in row["endings"]],
                "labels": ["A", "B", "C", "D"],
                "gold": int(row["label"]),
                "meta": {"activity_label": row["activity_label"], "source_id": row["source_id"]},
            }
            for row in ds
        ]
    else:
        raise ValueError(f"Unknown benchmark: {benchmark}")
    return items[:limit] if limit else items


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
def score_choice(model, tokenizer, prompt: str, choice: str) -> tuple[float, float, int]:
    prompt_ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
    choice_ids = tokenizer(choice, add_special_tokens=False, return_tensors="pt")["input_ids"].to(model.device)
    input_ids = torch.cat([prompt_ids, choice_ids], dim=1)
    logits = model(input_ids=input_ids).logits
    log_probs = torch.log_softmax(logits[:, :-1, :], dim=-1)
    target_ids = input_ids[:, 1:]
    token_log_probs = log_probs.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
    start = prompt_ids.shape[1] - 1
    choice_log_probs = token_log_probs[:, start:]
    raw = float(choice_log_probs.sum().item())
    length = int(choice_ids.shape[1])
    norm = raw / max(length, 1)
    return raw, norm, length


def run_model(name: str, benchmark: str, base_model: str, adapter: str | None, items: list[dict], out_path: Path):
    model, tokenizer = load_model(base_model, adapter)
    raw_correct = 0
    norm_correct = 0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for index, item in enumerate(items, 1):
            scores = [score_choice(model, tokenizer, item["prompt"], choice) for choice in item["choices"]]
            raw_scores = [score[0] for score in scores]
            norm_scores = [score[1] for score in scores]
            raw_pred = max(range(len(raw_scores)), key=lambda i: raw_scores[i])
            norm_pred = max(range(len(norm_scores)), key=lambda i: norm_scores[i])
            raw_ok = raw_pred == item["gold"]
            norm_ok = norm_pred == item["gold"]
            raw_correct += int(raw_ok)
            norm_correct += int(norm_ok)
            row = {
                "index": index,
                "model": name,
                "benchmark": benchmark,
                "prompt": item["prompt"],
                "choices": item["choices"],
                "labels": item["labels"],
                "gold": item["gold"],
                "raw_pred": raw_pred,
                "norm_pred": norm_pred,
                "raw_correct": raw_ok,
                "norm_correct": norm_ok,
                "scores": [
                    {"raw": scores[i][0], "norm": scores[i][1], "tokens": scores[i][2]}
                    for i in range(len(scores))
                ],
                "meta": item["meta"],
            }
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
            print(
                f"{benchmark}:{name} {index}/{len(items)} "
                f"raw_acc={raw_correct/index:.3f} norm_acc={norm_correct/index:.3f}",
                flush=True,
            )
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return raw_correct, norm_correct


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark", choices=["mmlu", "arc_challenge", "hellaswag"], required=True)
    parser.add_argument("--base-model", default=r"C:\models\Llama-3.2-1B")
    parser.add_argument("--adapter", default=r"C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260520_135844\final")
    parser.add_argument("--output-dir", default=r"C:\lora_training\math_professor_sft\eval_results")
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--base-cache-dir", default=None)
    parser.add_argument("--refresh-base-cache", action="store_true")
    args = parser.parse_args()

    items = load_items(args.benchmark, args.limit)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.output_dir)
    base_out = output_dir / f"{args.benchmark}_mc_base_{stamp}.jsonl"
    sft_out = output_dir / f"{args.benchmark}_mc_sft_{stamp}.jsonl"
    summary_out = output_dir / f"{args.benchmark}_mc_base_vs_sft_{stamp}.json"
    total = len(items)

    base_cache_payload = {
        "family": "mc_regression_base",
        "benchmark": args.benchmark,
        "base_model": args.base_model,
        "limit": total,
        "scoring": "conditional log-likelihood over answer choices; raw and length-normalized",
        "script_sha256": file_sha256(__file__),
    }
    base_cache_key = cache_key(base_cache_payload)
    cache_dir = Path(args.base_cache_dir) if args.base_cache_dir else output_dir / "base_cache"
    cache_out, cache_meta = cache_paths(cache_dir, f"{args.benchmark}_mc", base_cache_key)
    base_cache_hit = cache_out.exists() and not args.refresh_base_cache
    if base_cache_hit:
        restore_cached_output(cache_out, base_out)
        base_raw, base_norm = load_mc_jsonl_counts(base_out)
        print(f"Reused cached base output: {cache_out}", flush=True)
    else:
        base_raw, base_norm = run_model("base", args.benchmark, args.base_model, None, items, base_out)
        save_cached_output(base_out, cache_out, cache_meta, base_cache_payload)

    sft_raw, sft_norm = run_model("sft", args.benchmark, args.base_model, args.adapter, items, sft_out)

    summary = {
        "benchmark": args.benchmark,
        "limit": total,
        "scoring": "conditional log-likelihood over answer choices; raw and length-normalized",
        "base_raw_correct": base_raw,
        "base_raw_accuracy": base_raw / total if total else 0,
        "base_norm_correct": base_norm,
        "base_norm_accuracy": base_norm / total if total else 0,
        "sft_raw_correct": sft_raw,
        "sft_raw_accuracy": sft_raw / total if total else 0,
        "sft_norm_correct": sft_norm,
        "sft_norm_accuracy": sft_norm / total if total else 0,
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
