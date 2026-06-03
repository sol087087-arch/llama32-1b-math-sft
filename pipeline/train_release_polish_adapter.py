#!/usr/bin/env python3
"""Safely continue training the champion adapter on release-polish examples.

Unlike the main training script, this always writes to a fresh run directory.
It never resumes into or overwrites the champion checkpoint directory.
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import numpy as np
import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, DataCollatorForSeq2Seq, Trainer, TrainingArguments


DEFAULT_BASE = r"C:\models\Llama-3.2-1B"
DEFAULT_ADAPTER = (
    r"C:\lora_training\math_professor_sft\runs"
    r"\llama32_1b_math_sft_20260521_103239\checkpoint-3937"
)
DEFAULT_DATASET = r"C:\lora_training\math_professor_sft\data\generated\release_polish_sft_v1.jsonl"
DEFAULT_OUTPUT_ROOT = r"C:\lora_training\math_professor_sft\runs"
LLAMA32_DEFAULT_DATE = "26 Jul 2024"
LLAMA32_KNOWLEDGE_DATE = "December 2023"


class StopWeightedTrainer(Trainer):
    def __init__(self, *args, eot_token_id: int | None = None, eot_loss_weight: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.eot_token_id = eot_token_id
        self.eot_loss_weight = eot_loss_weight

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        if labels is None or self.eot_token_id is None or self.eot_loss_weight <= 1.0:
            loss = outputs.get("loss")
            return (loss, outputs) if return_outputs else loss

        shift_logits = logits[..., :-1, :].contiguous().float()
        shift_labels = labels[..., 1:].contiguous()
        loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
        token_loss = loss_fct(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
        token_loss = token_loss.view_as(shift_labels)
        mask = shift_labels.ne(-100)
        weights = torch.ones_like(token_loss)
        weights = torch.where(shift_labels.eq(self.eot_token_id), weights * self.eot_loss_weight, weights)
        loss = (token_loss * weights * mask).sum() / (weights * mask).sum().clamp_min(1.0)
        return (loss, outputs) if return_outputs else loss


def load_jsonl(path: Path, limit: int | None) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8", errors="replace") as handle:
        for line in handle:
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(row, dict) and isinstance(row.get("messages"), list):
                rows.append(row)
                if limit and len(rows) >= limit:
                    break
    return rows


def split_system_message(messages: list[dict]) -> tuple[str, list[dict]]:
    clean = [
        {"role": str(m.get("role")), "content": str(m.get("content", "")).strip()}
        for m in messages
        if m.get("role") in {"system", "user", "assistant"} and str(m.get("content", "")).strip()
    ]
    if clean and clean[0]["role"] == "system":
        return clean[0]["content"], clean[1:]
    return "", clean


def build_llama32_instruct_segments(messages: list[dict]) -> list[tuple[str, bool]]:
    system_message, conversation = split_system_message(messages)
    system_content = (
        f"Cutting Knowledge Date: {LLAMA32_KNOWLEDGE_DATE}\n"
        f"Today Date: {LLAMA32_DEFAULT_DATE}\n\n"
        f"{system_message}"
    ).strip()
    segments: list[tuple[str, bool]] = [
        ("<|begin_of_text|>", False),
        ("<|start_header_id|>system<|end_header_id|>\n\n", False),
        (system_content, False),
        ("<|eot_id|>", False),
    ]
    for message in conversation:
        role = message["role"]
        segments.append((f"<|start_header_id|>{role}<|end_header_id|>\n\n", False))
        segments.append((message["content"], role == "assistant"))
        segments.append(("<|eot_id|>", role == "assistant"))
    return segments


def tokenize_with_assistant_mask(messages: list[dict], tokenizer, max_seq_length: int) -> dict:
    input_ids: list[int] = []
    labels: list[int] = []
    for text, trainable in build_llama32_instruct_segments(messages):
        token_ids = tokenizer(text, add_special_tokens=False)["input_ids"]
        input_ids.extend(token_ids)
        labels.extend(token_ids if trainable else [-100] * len(token_ids))
    return {
        "input_ids": input_ids[:max_seq_length],
        "attention_mask": [1] * min(len(input_ids), max_seq_length),
        "labels": labels[:max_seq_length],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-model", default=DEFAULT_BASE)
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER)
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--output-root", default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-seq-length", type=int, default=2048)
    parser.add_argument("--epochs", type=float, default=0.45)
    parser.add_argument("--lr", type=float, default=5e-6)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=8)
    parser.add_argument("--save-steps", type=int, default=50)
    parser.add_argument("--save-total-limit", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=-1)
    parser.add_argument("--eot-loss-weight", type=float, default=1.0)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    dataset_path = Path(args.dataset)
    adapter_path = Path(args.adapter)
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset not found: {dataset_path}")
    if not adapter_path.exists():
        raise FileNotFoundError(f"Adapter not found: {adapter_path}")

    rows = load_jsonl(dataset_path, args.limit)
    if not rows:
        raise ValueError("No usable rows found.")

    run_name = args.run_name or f"llama32_1b_math_sft_release_polish_{datetime.now():%Y%m%d_%H%M%S}"
    output_dir = Path(args.output_root) / run_name
    if output_dir.exists() and not args.dry_run:
        raise FileExistsError(f"Refusing to reuse output directory: {output_dir}")

    print(f"Base model: {args.base_model}")
    print(f"Adapter:    {adapter_path}")
    print(f"Dataset:    {dataset_path}")
    print(f"Examples:   {len(rows):,}")
    print(f"Output:     {output_dir}")

    tokenizer = AutoTokenizer.from_pretrained(args.base_model, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token or "<|finetune_right_pad_id|>"
    tokenizer.eos_token = "<|eot_id|>"

    tokenized = [
        tokenize_with_assistant_mask(row["messages"], tokenizer, args.max_seq_length)
        for row in rows
    ]
    trainable_counts = [sum(1 for token in item["labels"] if token != -100) for item in tokenized]
    lengths = [len(item["input_ids"]) for item in tokenized]
    if min(trainable_counts) <= 0:
        raise RuntimeError("At least one example has zero assistant trainable tokens.")
    print("Token stats:")
    print(f"  median length: {np.median(lengths):.0f}")
    print(f"  p90 length:    {np.percentile(lengths, 90):.0f}")
    print(f"  max length:    {max(lengths)}")
    print(f"  min assistant train tokens: {min(trainable_counts)}")

    if args.dry_run:
        print("Dry run passed. No training started.")
        return

    output_dir.mkdir(parents=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        local_files_only=True,
    )
    model = PeftModel.from_pretrained(model, str(adapter_path), is_trainable=True, local_files_only=True)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(output_dir),
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=0.05,
        logging_steps=5,
        save_steps=args.save_steps,
        save_total_limit=args.save_total_limit,
        optim="adamw_torch",
        weight_decay=0.0,
        lr_scheduler_type="cosine",
        max_grad_norm=0.5,
        bf16=torch.cuda.is_available(),
        fp16=False,
        report_to="none",
        remove_unused_columns=False,
        seed=42,
        dataloader_num_workers=0,
    )

    trainer = StopWeightedTrainer(
        model=model,
        args=training_args,
        train_dataset=Dataset.from_list(tokenized),
        data_collator=DataCollatorForSeq2Seq(
            tokenizer=tokenizer,
            model=model,
            padding=True,
            return_tensors="pt",
        ),
        eot_token_id=tokenizer.convert_tokens_to_ids("<|eot_id|>"),
        eot_loss_weight=args.eot_loss_weight,
    )
    trainer.train()

    final_dir = output_dir / "final"
    print(f"Saving release-polish adapter to {final_dir}")
    model.save_pretrained(str(final_dir))
    tokenizer.save_pretrained(str(final_dir))


if __name__ == "__main__":
    main()
