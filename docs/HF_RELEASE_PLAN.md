# Hugging Face Release Plan

This project should not publish every checkpoint. The release should be small,
auditable, and honest about what was selected and why.

## Recommended HF Model Repo

Publish one primary SFT-trained model artifact:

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

## Adapter vs Merged Release

The local checkpoint is a PEFT/LoRA adapter trained with an SFT objective. That
means there are two reasonable HF release shapes:

| Release shape | Pros | Cons |
|---|---|---|
| PEFT adapter | Small upload, easy to audit, preserves exact training artifact | Users must load the base model and adapter together |
| Merged model | Easier for users, behaves like a standalone model | Larger upload, stronger license/storage implications, must verify merge output |

Recommended sequence:

1. Run qualitative smoke eval on `checkpoint-3937`.
2. If outputs are clean, export a merged copy locally.
3. Smoke-test the merged copy against the same prompts.
4. Upload either the adapter-only artifact or the merged artifact, depending on
   licensing and practical storage constraints.

Do not upload both until the first release is stable and documented.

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

> This is a compact math-reasoning SFT adapter selected under strict local
> evaluation. The experiment shows that, for a 1B model under ordinary SFT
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
adapter_config.json        # adapter-only release
adapter_model.safetensors  # adapter-only release
model.safetensors shards   # merged release, if chosen
tokenizer files if needed
LICENSE / license note if allowed
```

Do not include training JSONL files unless their licensing and provenance are
fully reviewed.

## Before Upload

1. Confirm the base model license and adapter redistribution terms.
2. Confirm the exact adapter path is `checkpoint-3937`.
3. Run qualitative smoke eval on the adapter.
4. If releasing merged weights, merge and smoke-test the merged export.
5. Run a secret scan in the staging folder.
6. Upload only the selected artifact, not the entire training run.

## Local Commands

Smoke-test the selected adapter:

```powershell
python pipeline\qualitative_smoke_eval.py
```

Export a merged model for HF staging:

```powershell
python pipeline\merge_champion_adapter.py
```

Smoke-test the merged model:

```powershell
python pipeline\qualitative_smoke_eval.py --merged --base-model C:\lora_training\math_professor_sft\hf\merged-champion
```
