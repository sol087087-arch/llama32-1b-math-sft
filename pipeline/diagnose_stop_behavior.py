#!/usr/bin/env python3
"""Diagnose whether stop failures come from data tails or model priors."""

from __future__ import annotations

import argparse
import gc
import json
import os
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

from qualitative_smoke_eval import build_prompt


DEFAULT_BASE = r"C:\models\Llama-3.2-1B"
DEFAULT_V1 = (
    r"C:\lora_training\OLympiad"
    r"\final_sft_train_benchmark_core_v2_plus_repair_plus_legacy_math_plus_short_math_v1.jsonl"
)
DEFAULT_V4 = r"C:\lora_training\math_professor_sft\data\generated\v4_terminal_balanced_train.jsonl"
DEFAULT_CHAMPION = (
    r"C:\lora_training\math_professor_sft\runs"
    r"\llama32_1b_math_sft_20260521_103239\checkpoint-3937"
)
DEFAULT_V4_PROBE = (
    r"C:\lora_training\math_professor_sft\runs"
    r"\llama32_1b_math_sft_v4_probe_from_3937_20260603\checkpoint-75"
)


BAD_TAIL_TERMS = ("[asy]", "CLIIIK", "ilmektedir", "自治", "akedirs", "edReader")


def read_jsonl(path: Path):
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def assistant_text(row: dict) -> str:
    for message in reversed(row.get("messages") or []):
        if message.get("role") == "assistant":
            return str(message.get("content") or "")
    return ""


def last_boxed_end(text: str) -> int:
    marker = r"\boxed{"
    start = 0
    last = -1
    while True:
        idx = text.find(marker, start)
        if idx < 0:
            break
        pos = idx + len(marker)
        depth = 1
        while pos < len(text) and depth:
            if text[pos] == "{":
                depth += 1
            elif text[pos] == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            last = pos
            start = pos
        else:
            start = idx + len(marker)
    return last


def dataset_tail_stats(name: str, path: Path) -> dict:
    stats = {
        "dataset": name,
        "rows": 0,
        "has_boxed": 0,
        "tail_after_last_boxed": 0,
        "long_tail_after_boxed": 0,
        "asy_tail_after_boxed": 0,
        "answer_tail_after_boxed": 0,
        "bad_term_tail_after_boxed": 0,
    }
    for row in read_jsonl(path):
        text = assistant_text(row)
        stats["rows"] += 1
        end = last_boxed_end(text)
        if end < 0:
            continue
        stats["has_boxed"] += 1
        tail = text[end:].strip()
        if not tail:
            continue
        stats["tail_after_last_boxed"] += 1
        stats["long_tail_after_boxed"] += int(len(tail) > 80)
        stats["asy_tail_after_boxed"] += int("[asy]" in tail)
        stats["answer_tail_after_boxed"] += int("Answer:" in tail)
        stats["bad_term_tail_after_boxed"] += int(any(term in tail for term in BAD_TAIL_TERMS))
    return stats


def rank_of(probs: torch.Tensor, token_id: int) -> int:
    return int((probs > probs[token_id]).sum().item() + 1)


def stop_token_probe(base_model: str, adapters: list[tuple[str, str | None]], top_k: int) -> list[dict]:
    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    prompt = (
        build_prompt(
            "Maya has 12 stickers. She gives 5 to her friend and buys 9 more. "
            "How many stickers does she have now?"
        )
        + "Step 1: 12 - 5 = 7.\n"
        + "Step 2: 7 + 9 = 16.\n"
        + r"Answer: \boxed{16}"
    )
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    end_text_id = tokenizer.convert_tokens_to_ids("<|end_of_text|>")

    rows = []
    for name, adapter in adapters:
        model = AutoModelForCausalLM.from_pretrained(
            base_model,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto",
            local_files_only=True,
        )
        if adapter:
            model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
        model.eval()
        with torch.inference_mode():
            probs = torch.softmax(model(input_ids.to(model.device)).logits[0, -1].float(), dim=-1)
        values, indices = torch.topk(probs, top_k)
        rows.append(
            {
                "candidate": name,
                "p_eot_id": float(probs[eot_id]),
                "rank_eot_id": rank_of(probs, eot_id),
                "p_end_of_text": float(probs[end_text_id]),
                "rank_end_of_text": rank_of(probs, end_text_id),
                "top_tokens": [
                    {"token_id": int(idx), "text": tokenizer.decode([int(idx)]), "p": float(value)}
                    for value, idx in zip(values, indices)
                ],
            }
        )
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=DEFAULT_BASE)
    parser.add_argument("--v1-dataset", default=DEFAULT_V1)
    parser.add_argument("--v4-dataset", default=DEFAULT_V4)
    parser.add_argument("--champion", default=DEFAULT_CHAMPION)
    parser.add_argument("--v4-probe", default=DEFAULT_V4_PROBE)
    parser.add_argument(
        "--adapter",
        action="append",
        default=None,
        help="Extra adapter probe in name=path format. May be passed multiple times.",
    )
    parser.add_argument("--top-k", type=int, default=12)
    args = parser.parse_args()

    dataset_stats = [
        dataset_tail_stats("v1", Path(args.v1_dataset)),
        dataset_tail_stats("v4", Path(args.v4_dataset)),
    ]
    adapters: list[tuple[str, str | None]] = [("base", None)]
    if args.adapter:
        for item in args.adapter:
            if "=" not in item:
                raise ValueError(f"--adapter must use name=path format: {item}")
            name, path = item.split("=", 1)
            adapters.append((name, path))
    else:
        adapters.extend([("champion-3937", args.champion), ("v4-probe-75", args.v4_probe)])
    stop_rows = stop_token_probe(args.base_model, adapters, args.top_k)
    print(json.dumps({"dataset_tail_stats": dataset_stats, "stop_token_probe": stop_rows}, indent=2))


if __name__ == "__main__":
    main()
