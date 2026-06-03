---
base_model: meta-llama/Llama-3.2-1B
library_name: transformers
pipeline_tag: text-generation
tags:
  - sft
  - math-reasoning
  - llama-3.2
  - small-language-models
  - curated-data
license: other
---

# Llama 3.2 1B Math-SFT Base

This is a draft model card for a proposed merged Hugging Face release from the
`math_professor_sft` project.

The intended release is a merged math-SFT checkpoint built from a small
Llama 3.2 1B base and the selected champion SFT adapter. It is meant to be a
stronger math-oriented starting point than the raw base: still small, but already
trained toward concise reasoning, relevant-number use, and boxed final answers.

Compared with the raw base, this checkpoint has already been pushed toward
basic mathematical habits:

- use relevant numbers;
- keep reasoning short and checkable;
- stop after the final answer;
- use boxed final answers when appropriate;
- improve arithmetic and word-problem behavior;
- avoid excessive general-capability regression.

It can be used as a math-SFT base for further work: more targeted LoRA training,
DPO/preference optimization, tone/style adapters, or domain-specific math data.

Headline result: the selected run reached up to `+21.0 pp` on SVAMP old in the
100-sample checkpoint mini-eval, and `checkpoint-3937` confirmed a `+17.7 pp`
gain on the larger 300-sample full eval.

## Selected Source Checkpoint

Recommended source checkpoint:

```text
v1 checkpoint-3937
```

Local source path:

```text
C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260521_103239\checkpoint-3937
```

This checkpoint should be merged into the base model before upload if the release
is intended to be easy for Hugging Face users to load as a standalone model.

It was selected because it gave the best overall math/holdout balance among the
full-evaluated `short_math_v1` checkpoints.

## Main Result

This checkpoint produced clear gains over the raw base under our local paired
evaluation:

- SVAMP old mini-eval: `0.170 -> 0.380` (`+21.0 pp`, N=100)
- GSM8K: `0.053 -> 0.117` (`+6.3 pp`)
- SVAMP old full eval: `0.177 -> 0.353` (`+17.7 pp`, N=300)
- MATH500 old: `0.038 -> 0.052` (`+1.4 pp`)
- held-out internal math set: `0.011 -> 0.067` (`+5.6 pp`)
- MMLU stayed flat: `0.315 -> 0.315`

The broader research result is that, under ordinary SFT training settings,
dataset composition dominated the outcome. A curated mid-size dataset produced
the best overall balance, while a larger math-heavy dataset shifted the model
toward hard/boxed math benchmarks and increased forgetting pressure.

## Evaluation

Scores below are paired SFT-minus-base comparisons from local eval runs with raw
outputs preserved.

| Benchmark | Base | Adapter | Delta |
|---|---:|---:|---:|
| SVAMP old mini-eval, N=100 | 0.170 | 0.380 | +0.210 |
| GSM8K test | 0.053 | 0.117 | +0.063 |
| SVAMP old full eval, N=300 | 0.177 | 0.353 | +0.177 |
| SVAMP boxed | 0.193 | 0.173 | -0.020 |
| MATH500 old | 0.038 | 0.052 | +0.014 |
| Holdout | 0.011 | 0.067 | +0.056 |
| MMLU norm | 0.315 | 0.315 | +0.000 |
| ARC-Challenge norm | 0.375 | 0.345 | -0.030 |
| HellaSwag norm | 0.500 | 0.495 | -0.005 |

## Important Evaluation Note

These scores were measured as plain base-vs-SFT weight comparisons in the same
local harness. We did not use tools, retries, self-consistency, hidden
post-processing, or a special runtime wrapper to improve the adapter output.

A benchmark score is still not a pure measurement of weights in the abstract. It
is a measurement of weights inside an evaluation system.

Prompt templates, chat templates, few-shot examples, decoding settings, stop
conditions, answer extraction, normalization, benchmark exposure, and
harness-specific post-processing can all move the final number.

For that reason, these numbers should be read as strict local audits of this
checkpoint against its raw base, not as directly comparable leaderboard claims.

## Dataset Summary

The training data was not "just synthetic math." The core math distribution was
human-derived and curated: the dominant share of the working mix came from
Khan-style mathematics with existing human solutions, reformatted into the chat
SFT format instead of copied as a raw corpus. Local MATH/olympiad-style examples
were used as harder seeds. Teacher/OpenRouter passes were used mainly for
rewriting, answer-format normalization, targeted repair, and small amounts of
diversifying non-core chatter, not as the main source of mathematical substance.

The current GitHub project documents a 21,361-example recommended training mix,
but the selected champion comes from the `short_math_v1` checkpoint family.

## Intended Positioning

This is best described as a **math-SFT base checkpoint**:

- stronger than the raw small Llama base on the tested math settings;
- already adapted to concise reasoning and boxed-answer conventions;
- still small, limited, and not competitive with large reasoning models;
- suitable as a starting point for further math LoRA, DPO, or tone/style tuning.

## Limitations

- It is still a 1B-scale model and remains weak on hard math.
- It can regress on general benchmarks, especially ARC-style choices.
- It is sensitive to prompt format and answer extraction.
- It should not be represented as SOTA.
- It should not be directly compared to vendor/lab numbers unless the harness,
  prompt templates, decoding settings, and scoring rules are aligned.

## Recommended Use

Use this model as a compact math-SFT starting point. It is most useful for
research, demonstrations, and further post-training experiments where the user
wants a small base that already has some mathematical answer discipline.

## Not Included

This release should not include:

- intermediate checkpoints;
- optimizer or scheduler state;
- training logs;
- raw API generations;
- large JSONL datasets;
- unrelated eval artifacts.

Those artifacts remain local or documented through the GitHub evidence trail.
