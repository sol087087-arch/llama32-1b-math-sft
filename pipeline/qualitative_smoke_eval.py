#!/usr/bin/env python3
"""Qualitative smoke test for the champion math-SFT checkpoint.

This is intentionally small and human-readable. It checks whether the model
sounds coherent, stops after the answer, uses relevant numbers, and handles
boxed-answer style before we prepare a Hugging Face release.
"""

from __future__ import annotations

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


DEFAULT_BASE = r"C:\models\Llama-3.2-1B"
DEFAULT_ADAPTER = (
    r"C:\lora_training\math_professor_sft\runs"
    r"\llama32_1b_math_sft_20260521_103239\checkpoint-3937"
)
DEFAULT_OUTPUT = r"C:\lora_training\math_professor_sft\eval_results"

SYSTEM = """You are a precise mathematical reasoner.
Solve the user's problem with concise, structured reasoning.
Use only relevant numbers.
End with exactly one final line: Answer: \\boxed{...}
After that final boxed answer, stop immediately.
Do not write anything after the boxed answer."""
LLAMA32_DEFAULT_DATE = "26 Jul 2024"
LLAMA32_KNOWLEDGE_DATE = "December 2023"

PROMPTS = [
    {
        "name": "simple_word_problem",
        "prompt": "Maya has 12 stickers. She gives 5 to her friend and buys 9 more. How many stickers does she have now?",
        "expected": "16",
        "focus": "basic arithmetic and concise final answer",
    },
    {
        "name": "irrelevant_numbers",
        "prompt": "A bus has 36 seats, but only 18 passengers are on it. At the next stop, 7 passengers get off and 4 get on. The bus route is 12 miles long. How many passengers are on the bus now?",
        "expected": "15",
        "focus": "ignore irrelevant seat/route numbers",
    },
    {
        "name": "per_unit_vs_total",
        "prompt": "Four baskets contain 6 apples each. If 5 apples are removed from the total, how many apples remain?",
        "expected": "19",
        "focus": "per-unit multiplication plus subtraction",
    },
    {
        "name": "boxed_instruction",
        "prompt": "Solve and put only the final value in \\boxed{}: If 3x + 7 = 28, what is x?",
        "expected": "7",
        "focus": "boxed final answer",
    },
    {
        "name": "stop_behavior",
        "prompt": "A notebook costs $4. Lina buys 3 notebooks. What is the total cost? Answer briefly and stop after the answer.",
        "expected": "12",
        "focus": "no extra solution after final answer",
    },
    {
        "name": "non_math_sanity",
        "prompt": "In one sentence, explain what this model is useful for.",
        "expected": "",
        "focus": "general tone and non-math coherence",
    },
]


def build_prompt(user: str) -> str:
    system = (
        f"Cutting Knowledge Date: {LLAMA32_KNOWLEDGE_DATE}\n"
        f"Today Date: {LLAMA32_DEFAULT_DATE}\n\n"
        f"{SYSTEM}"
    )
    return (
        "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        + system
        + "<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n"
        + user
        + "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
    )


def load_model(base_model: str, adapter: str | None, merged: bool):
    tokenizer = AutoTokenizer.from_pretrained(base_model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or "<|finetune_right_pad_id|>"
    tokenizer.eos_token = "<|eot_id|>"

    model_path = base_model if merged else base_model
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        local_files_only=True,
    )
    if not merged:
        if not adapter:
            raise ValueError("Adapter path is required unless --merged is used.")
        model = PeftModel.from_pretrained(model, adapter, local_files_only=True)
    model.eval()
    return model, tokenizer


@torch.inference_mode()
def generate(model, tokenizer, prompt: str, max_new_tokens: int) -> str:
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
    text = tokenizer.decode(output[0, inputs["input_ids"].shape[1]:], skip_special_tokens=False)
    return text.split("<|eot_id|>")[0].strip()


def truncate_after_final_boxed(text: str) -> str:
    match = re.search(r"Answer:\s*\\boxed\{[^}]+\}", text)
    if match:
        return text[: match.end()].strip()
    return text.strip()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=DEFAULT_BASE)
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER)
    parser.add_argument("--merged", action="store_true", help="Treat --base-model as an already merged model path.")
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--max-new-tokens", type=int, default=192)
    parser.add_argument("--truncate-after-boxed", action="store_true")
    args = parser.parse_args()

    model, tokenizer = load_model(args.base_model, args.adapter, args.merged)
    rows = []
    for item in PROMPTS:
        completion = generate(model, tokenizer, build_prompt(item["prompt"]), args.max_new_tokens)
        if args.truncate_after_boxed:
            completion = truncate_after_final_boxed(completion)
        rows.append({**item, "completion": completion})
        print(f"\n## {item['name']}\n{completion}\n", flush=True)

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / f"qualitative_smoke_champion_{stamp}.json"
    md_path = out / f"QUALITATIVE_SMOKE_CHAMPION_{stamp}.md"
    json_path.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")

    lines = [
        "# Qualitative smoke eval: champion math-SFT checkpoint",
        "",
        f"- Base/merged path: `{args.base_model}`",
        f"- Adapter path: `{args.adapter if not args.merged else 'merged model'}`",
        f"- Merged mode: `{args.merged}`",
        "",
        "Manual read criteria: coherent tone, relevant numbers, concise reasoning, final-answer discipline, no extra solution after the answer.",
        "",
    ]
    for row in rows:
        lines.extend(
            [
                f"## {row['name']}",
                "",
                f"Focus: {row['focus']}",
                "",
                f"Prompt: {row['prompt']}",
                "",
                f"Expected: `{row['expected']}`" if row["expected"] else "Expected: qualitative only",
                "",
                "Completion:",
                "",
                "```text",
                row["completion"],
                "```",
                "",
            ]
        )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved {md_path}")
    print(f"Saved {json_path}")


if __name__ == "__main__":
    main()
