#!/usr/bin/env python3
"""
Train a LoRA adapter for Llama-3.2-1B on math instruct JSONL.

This script is built for the local base model at C:\\models\\Llama-3.2-1B,
whose tokenizer has no chat_template. It formats examples with the Llama-3.2
Instruct non-tool chat template manually and masks loss to assistant tokens only.
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
import unsloth  # noqa: F401 - must be imported before transformers for patching
from unsloth import FastLanguageModel, is_bfloat16_supported
from datasets import Dataset
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments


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
            line = line.strip()
            if not line:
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


def normalize_messages(messages: list[dict]) -> list[dict]:
    clean = []
    for message in messages:
        role = message.get("role")
        content = message.get("content", "")
        if role in {"system", "user", "assistant"} and str(content).strip():
            clean.append({"role": role, "content": str(content).strip()})

    if not any(message["role"] == "system" for message in clean):
        clean.insert(0, {"role": "system", "content": DEFAULT_SYSTEM_PROMPT})
    return clean


def split_system_message(messages: list[dict]) -> tuple[str, list[dict]]:
    if messages and messages[0]["role"] == "system":
        return messages[0]["content"].strip(), messages[1:]
    return "", messages


def build_llama32_instruct_segments(messages: list[dict]) -> list[tuple[str, bool]]:
    system_message, conversation = split_system_message(messages)
    segments: list[tuple[str, bool]] = [("<|begin_of_text|>", False)]

    system_content = (
        f"Cutting Knowledge Date: {LLAMA32_KNOWLEDGE_DATE}\n"
        f"Today Date: {LLAMA32_DEFAULT_DATE}\n\n"
        f"{system_message}"
    ).strip()
    segments.append(("<|start_header_id|>system<|end_header_id|>\n\n", False))
    segments.append((system_content, False))
    segments.append(("<|eot_id|>", False))

    for message in conversation:
        role = message["role"]
        content = message["content"]
        segments.append((f"<|start_header_id|>{role}<|end_header_id|>\n\n", False))
        segments.append((content, role == "assistant"))
        segments.append(("<|eot_id|>", role == "assistant"))
    return segments


def tokenize_with_assistant_mask(messages: list[dict], tokenizer, max_seq_length: int) -> dict:
    input_ids: list[int] = []
    labels: list[int] = []

    for text, trainable in build_llama32_instruct_segments(messages):
        token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        input_ids.extend(token_ids)
        labels.extend(token_ids if trainable else [-100] * len(token_ids))

    if len(input_ids) > max_seq_length:
        input_ids = input_ids[:max_seq_length]
        labels = labels[:max_seq_length]

    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=r"C:\models\Llama-3.2-1B")
    parser.add_argument("--dataset", default=r"C:\lora_training\OLympiad\final_sft_train_math_strict_v2_plus_openrouter_agentic_v1.jsonl")
    parser.add_argument("--output-root", default=r"C:\lora_training\math_professor_sft\runs")
    parser.add_argument("--resume-from", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")

    records = load_jsonl(dataset_path, args.limit)
    messages = [normalize_messages(record["messages"]) for record in records]
    if not messages:
        raise ValueError("No usable messages found in dataset.")

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = Path(args.resume_from).parent if args.resume_from else Path(args.output_root) / f"llama32_1b_math_sft_{timestamp}"
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Base model: {args.base_model}")
    print(f"Dataset:    {dataset_path}")
    print(f"Examples:   {len(messages):,}")
    print(f"Output:     {output_dir}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base_model,
        max_seq_length=args.max_seq_length,
        dtype=None,
        load_in_4bit=args.load_in_4bit,
        local_files_only=True,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.eos_token = "<|eot_id|>"

    tokenized = [
        tokenize_with_assistant_mask(example_messages, tokenizer, args.max_seq_length)
        for example_messages in messages
    ]

    trainable_counts = [sum(1 for token in item["labels"] if token != -100) for item in tokenized]
    lengths = [len(item["input_ids"]) for item in tokenized]
    if min(trainable_counts) <= 0:
        raise RuntimeError("At least one example has zero assistant trainable tokens.")

    print("Token stats:")
    print(f"  median length: {np.median(lengths):.0f}")
    print(f"  p90 length:    {np.percentile(lengths, 90):.0f}")
    print(f"  p99 length:    {np.percentile(lengths, 99):.0f}")
    print(f"  max length:    {max(lengths)}")
    print(f"  min assistant train tokens: {min(trainable_counts)}")

    if args.dry_run:
        print("Dry run passed. No training started.")
        return

    model = FastLanguageModel.get_peft_model(
        model,
        r=args.lora_r,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_alpha=args.lora_alpha,
        lora_dropout=0.05,
        bias="none",
        use_gradient_checkpointing="unsloth",
        random_state=42,
        use_rslora=False,
        loftq_config=None,
    )

    dataset = Dataset.from_list(tokenized)
    bf16_ok = is_bfloat16_supported()

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.03,
        logging_steps=10,
        save_steps=250,
        save_total_limit=3,
        optim="adamw_8bit",
        weight_decay=0.01,
        lr_scheduler_type="cosine",
        max_grad_norm=1.0,
        bf16=bf16_ok,
        fp16=not bf16_ok,
        report_to="none",
        remove_unused_columns=False,
        seed=42,
        dataloader_num_workers=0,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            padding=True,
            return_tensors="pt",
        ),
    )

    print("Starting training...")
    trainer.train(resume_from_checkpoint=args.resume_from if args.resume_from else None)

    final_dir = output_dir / "final"
    print(f"Saving final adapter to {final_dir}")
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))


if __name__ == "__main__":
    main()
