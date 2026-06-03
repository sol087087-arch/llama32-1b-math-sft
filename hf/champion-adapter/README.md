---
base_model: meta-llama/Llama-3.2-1B
library_name: peft
pipeline_tag: text-generation
tags:
  - lora
  - math-reasoning
  - llama-3.2
  - small-language-models
  - synthetic-data
license: other
---

# Llama 3.2 1B Math Reasoning LoRA

This is a draft model card for the selected champion adapter from the
`math_professor_sft` project.

The adapter was selected from a series of small-model math SFT experiments on
Llama 3.2 1B. The goal was not to create a "math professor" persona, but to
teach a compact model better habits:

- use relevant numbers;
- keep reasoning short and checkable;
- stop after the final answer;
- improve arithmetic and word-problem behavior;
- avoid excessive general-capability regression.

## Selected Adapter

Recommended upload:

```text
v1 checkpoint-3937
```

Local source path:

```text
C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260521_103239\checkpoint-3937
```

This checkpoint was selected because it gave the best overall math/holdout
balance among the full-evaluated `short_math_v1` checkpoints.

## Main Result

The main research result is not that the adapter "solves math." It does not.

The result is that, under ordinary LoRA/SFT training settings, dataset
composition dominated the outcome. A curated mid-size dataset produced the best
overall balance, while a larger math-heavy dataset shifted the model toward
hard/boxed math benchmarks and increased forgetting pressure.

## Evaluation

Scores below are paired SFT-minus-base comparisons from local eval runs with raw
outputs preserved.

| Benchmark | Base | Adapter | Delta |
|---|---:|---:|---:|
| GSM8K test | 0.053 | 0.117 | +0.063 |
| SVAMP old | 0.177 | 0.353 | +0.177 |
| SVAMP boxed | 0.193 | 0.173 | -0.020 |
| MATH500 old | 0.038 | 0.052 | +0.014 |
| Holdout | 0.011 | 0.067 | +0.056 |
| MMLU norm | 0.315 | 0.315 | +0.000 |
| ARC-Challenge norm | 0.375 | 0.345 | -0.030 |
| HellaSwag norm | 0.500 | 0.495 | -0.005 |

## Important Evaluation Note

A benchmark score is not a pure measurement of weights. It is a measurement of
weights inside an evaluation system.

Prompt templates, chat templates, few-shot examples, decoding settings, stop
conditions, answer extraction, normalization, benchmark exposure, and
harness-specific post-processing can all move the final number.

For that reason, these numbers should be read as strict local audits, not as
directly comparable leaderboard claims.

## Dataset Summary

The training data was synthetic and curated. Khan-style math was treated as a
curriculum source, not as raw memorization material. Local MATH/olympiad-style
examples were used as harder seeds. Teacher models rewrote, solved, and repaired
examples through generation and verification passes.

The current GitHub project documents a 21,361-example recommended training mix,
but the selected champion comes from the `short_math_v1` checkpoint family.

## Limitations

- This is a LoRA adapter, not a standalone model.
- It is still a 1B-scale model and remains weak on hard math.
- It can regress on general benchmarks, especially ARC-style choices.
- It is sensitive to prompt format and answer extraction.
- It should not be represented as SOTA.
- It should not be directly compared to vendor/lab numbers unless the harness,
  prompt templates, decoding settings, and scoring rules are aligned.

## Recommended Use

Use this adapter for research and demonstration of small-model math SFT trade-offs.
It is most useful as an auditable example of dataset-driven behavior change.

## Not Included

This release should not include:

- intermediate checkpoints;
- optimizer or scheduler state;
- training logs;
- raw API generations;
- large JSONL datasets;
- unrelated eval artifacts.

Those artifacts remain local or documented through the GitHub evidence trail.
