# Hugging Face Release Plan

This project should not publish every checkpoint. The release should be small,
auditable, and honest about what was selected and why.

## Recommended HF Model Repo

Publish one primary adapter:

```text
v1 checkpoint-3937
```

Local source:

```text
C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260521_103239\checkpoint-3937
```

Reason:

- best GSM8K and internal holdout among the full-evaluated v1 checkpoints;
- strong SVAMP old result;
- tolerable general-regression profile;
- selected from paired base-vs-adapter evals with raw outputs preserved.

## Optional Secondary Upload

Keep `checkpoint-3750` as a balanced fallback, but do not publish it as the
main model.

Possible options:

- publish it later as a separate branch/revision named `balanced-3750`;
- publish it as a second HF repo only if the model card clearly explains the
  preservation trade-off.

Do not publish it as the default artifact.

## Do Not Upload

- all intermediate checkpoints;
- optimizer/scheduler states;
- `runs/` as a whole;
- logs;
- raw API generations;
- large JSONL datasets;
- `eval_results.7z`;
- `v3 final 50k` as a general replacement.

`v3 final 50k` is a hard/boxed-math specialist. It improves MATH500 and boxed
SVAMP, but weakens word-problem behavior and has stronger general-regression
pressure.

## Release Story

The model should not be marketed as SOTA or as "solving math." The honest story
is:

> This adapter is a compact math-reasoning LoRA selected under strict local
> evaluation. The experiment shows that, for a 1B model under ordinary SFT/LoRA
> settings, dataset composition dominated the outcome. A curated mid-size
> dataset produced the best overall balance, while larger math-heavy mixtures
> shifted the model toward hard/boxed benchmarks and increased forgetting
> pressure.

## Evaluation Disclaimer

Include this idea prominently:

> A benchmark score is not a pure measurement of weights. It is a measurement
> of weights inside an evaluation system. Prompt templates, decoding settings,
> stop conditions, answer extraction, normalization, benchmark exposure, and
> harness-specific post-processing can all move the number.

Our scores should be presented as strict local audits, not directly comparable
leaderboard claims.

## Suggested HF Repo Contents

```text
README.md                  # model card
adapter_config.json
adapter_model.safetensors
tokenizer note if needed
LICENSE / license note if allowed
```

Do not include training JSONL files unless their licensing and provenance are
fully reviewed.

## Before Upload

1. Confirm the base model license and adapter redistribution terms.
2. Confirm the exact adapter path is `checkpoint-3937`.
3. Run a secret scan in the staging folder.
4. Verify the adapter loads locally with the documented base model.
5. Upload only the selected adapter files, not the entire training run.
