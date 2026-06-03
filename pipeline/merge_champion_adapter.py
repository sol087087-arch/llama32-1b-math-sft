#!/usr/bin/env python3
"""Merge the selected SFT adapter into the local base model for HF staging."""

from __future__ import annotations

import argparse
import os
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
DEFAULT_OUTPUT = r"C:\lora_training\math_professor_sft\hf\merged-champion"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=DEFAULT_BASE)
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER)
    parser.add_argument("--output-dir", default=DEFAULT_OUTPUT)
    parser.add_argument("--dtype", choices=["auto", "float16", "bfloat16", "float32"], default="auto")
    args = parser.parse_args()

    base_path = Path(args.base_model)
    adapter_path = Path(args.adapter)
    output_dir = Path(args.output_dir)
    if not base_path.exists():
        raise FileNotFoundError(f"Base model not found: {base_path}")
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter not found: {adapter_path}")

    dtype = {
        "auto": torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[args.dtype]

    tokenizer = AutoTokenizer.from_pretrained(str(base_path), local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        str(base_path),
        torch_dtype=dtype,
        device_map="auto",
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(model, str(adapter_path), local_files_only=True)
    merged = model.merge_and_unload()

    output_dir.mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(str(output_dir), safe_serialization=True, max_shard_size="4GB")
    tokenizer.save_pretrained(str(output_dir))
    print(f"Merged model saved to {output_dir}")


if __name__ == "__main__":
    main()
