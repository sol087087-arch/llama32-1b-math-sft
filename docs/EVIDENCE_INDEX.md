# Evidence Index

This file points from the public narrative back to the reports and raw-output
summaries that support it.

## Main Narrative Sources

| Claim | Evidence |
|---|---|
| The best result did not come from the largest dataset. | [`eval_results/SWEET_SPOT_SUMMARY_20260524.md`](../eval_results/SWEET_SPOT_SUMMARY_20260524.md) |
| `short_math_v1` around 31k examples is the best current general math-reasoning dataset. | [`eval_results/SWEET_SPOT_SUMMARY_20260524.md`](../eval_results/SWEET_SPOT_SUMMARY_20260524.md) |
| `v1 checkpoint-3937` is the current main champion. | [`eval_results/FULL_EVAL_SHORT_MATH_V1_CHECKPOINTS_20260523_200847.md`](../eval_results/FULL_EVAL_SHORT_MATH_V1_CHECKPOINTS_20260523_200847.md) |
| `v1 checkpoint-3750` is the balanced fallback. | [`eval_results/FULL_EVAL_SHORT_MATH_V1_CHECKPOINTS_20260523_200847.md`](../eval_results/FULL_EVAL_SHORT_MATH_V1_CHECKPOINTS_20260523_200847.md) |
| `v3 final 50k` behaves like a hard/boxed specialist. | [`eval_results/EVAL_SHORT_MATH_V3_50K_20260522_224705.md`](../eval_results/EVAL_SHORT_MATH_V3_50K_20260522_224705.md) |
| General-regression pressure is small but real. | [`POSTMORTEM_EVAL_REGRESSIONS_2026-05-20.md`](POSTMORTEM_EVAL_REGRESSIONS_2026-05-20.md) and [`eval_results/SWEET_SPOT_SUMMARY_20260524.md`](../eval_results/SWEET_SPOT_SUMMARY_20260524.md) |
| Generative base evals drift more than MCQ likelihood evals. | [`eval_results/SWEET_SPOT_SUMMARY_20260524.md`](../eval_results/SWEET_SPOT_SUMMARY_20260524.md) |
| The harness now supports base-output caching. | [`HARNESS_COMPLETION_NOTES_2026-06-02.md`](HARNESS_COMPLETION_NOTES_2026-06-02.md) |

## Dataset Lineage

| Topic | Evidence |
|---|---|
| Current 21,361-example recommended training mix | [`DATASET_LINEAGE.md`](DATASET_LINEAGE.md) |
| Research sources reflected in the pipeline | [`RESEARCH_NOTES.md`](RESEARCH_NOTES.md) |
| Training-loss comparison across dataset families | [`reports/TRAINING_LOSS_COMPARISON_20260521.md`](../reports/TRAINING_LOSS_COMPARISON_20260521.md) and [`reports/training_loss_summary_20260521.json`](../reports/training_loss_summary_20260521.json) |

## Key Score Tables

### Main champion comparison

Source: [`eval_results/FULL_EVAL_SHORT_MATH_V1_CHECKPOINTS_20260523_200847.md`](../eval_results/FULL_EVAL_SHORT_MATH_V1_CHECKPOINTS_20260523_200847.md)

| Adapter | Benchmark | N | Base | SFT | Delta |
|---|---|---:|---:|---:|---:|
| checkpoint-3750 | GSM8K test | 300 | 0.053 | 0.107 | +0.053 |
| checkpoint-3750 | SVAMP old | 300 | 0.177 | 0.337 | +0.160 |
| checkpoint-3750 | SVAMP boxed | 300 | 0.193 | 0.213 | +0.020 |
| checkpoint-3750 | MATH500 old | 500 | 0.038 | 0.044 | +0.006 |
| checkpoint-3750 | holdout | 267 | 0.011 | 0.056 | +0.045 |
| checkpoint-3750 | MMLU norm | 200 | 0.315 | 0.315 | +0.000 |
| checkpoint-3750 | ARC norm | 200 | 0.375 | 0.335 | -0.040 |
| checkpoint-3750 | HellaSwag norm | 200 | 0.500 | 0.500 | +0.000 |
| checkpoint-3937 | GSM8K test | 300 | 0.053 | 0.117 | +0.063 |
| checkpoint-3937 | SVAMP old | 300 | 0.177 | 0.353 | +0.177 |
| checkpoint-3937 | SVAMP boxed | 300 | 0.193 | 0.173 | -0.020 |
| checkpoint-3937 | MATH500 old | 500 | 0.038 | 0.052 | +0.014 |
| checkpoint-3937 | holdout | 267 | 0.011 | 0.067 | +0.056 |
| checkpoint-3937 | MMLU norm | 200 | 0.315 | 0.315 | +0.000 |
| checkpoint-3937 | ARC norm | 200 | 0.375 | 0.345 | -0.030 |
| checkpoint-3937 | HellaSwag norm | 200 | 0.500 | 0.495 | -0.005 |

### Larger dataset trade-off

Source: [`eval_results/SWEET_SPOT_SUMMARY_20260524.md`](../eval_results/SWEET_SPOT_SUMMARY_20260524.md)

| Candidate | GSM8K delta | SVAMP old delta | SVAMP boxed delta | MATH500 delta | Holdout delta | ARC delta | HellaSwag delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| v1 checkpoint-3937 | +0.063 | +0.177 | -0.020 | +0.014 | +0.056 | -0.030 | -0.005 |
| v3 final 50k | +0.023 | +0.137 | +0.087 | +0.042 | +0.026 | -0.040 | -0.020 |

## Raw Output Policy

Every serious score should have:

- a summary JSON or report;
- a base raw-output JSONL;
- an adapter raw-output JSONL;
- the adapter path;
- benchmark name and sample size.

Many raw outputs are large and should remain local or archived outside Git. The
public repo should contain enough metadata to make the experiment auditable
without turning Git into an artifact store.
