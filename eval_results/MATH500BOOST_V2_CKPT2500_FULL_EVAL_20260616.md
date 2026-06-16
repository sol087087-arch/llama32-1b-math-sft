# Math500boost v2 checkpoint-2500 evaluation

Date: 2026-06-16

Model under test:
`runs/llama32_1b_full_sft_math500boost_v2_lr1e5_1epoch_20260615/checkpoint-2500`

This is a standalone/full SFT checkpoint trained from the raw Llama 3.2 1B base, not a LoRA adapter.

## Headline

The run is a clear math-instruction improvement with a measurable general-capability trade-off.

The checkpoint improves strongly on GSM8K, SVAMP, and the internal holdout. MATH500 improves only slightly. MMLU stays flat, while ARC-Challenge regresses materially and HellaSwag regresses mildly.

## Math and Holdout Results

| Benchmark | Limit | Raw base | New SFT | Delta |
|---|---:|---:|---:|---:|
| GSM8K 8-shot | 300 | 16/300 = 5.33% | 48/300 = 16.00% | +10.67 pp |
| SVAMP old terminal prompt | 300 | 53/300 = 17.67% | 134/300 = 44.67% | +27.00 pp |
| SVAMP boxed terminal prompt | 300 | 58/300 = 19.33% | 156/300 = 52.00% | +32.67 pp |
| MATH500 old terminal prompt | 500 | 25/500 = 5.00% | 32/500 = 6.40% | +1.40 pp |
| Internal holdout | 267 | 1/267 = 0.37% | 16/267 = 5.99% | +5.62 pp |

## General-Knowledge Regression Check

These are length-normalized multiple-choice likelihood scores.

| Benchmark | Limit | Raw base | New SFT | Delta |
|---|---:|---:|---:|---:|
| MMLU | 200 | 63/200 = 31.50% | 63/200 = 31.50% | +0.00 pp |
| ARC-Challenge | 200 | 75/200 = 37.50% | 55/200 = 27.50% | -10.00 pp |
| HellaSwag | 200 | 100/200 = 50.00% | 94/200 = 47.00% | -3.00 pp |

## Interpretation

This is a useful portfolio result because it is honest and diagnostic:

- A small raw Llama 3.2 1B base can be moved substantially on word-problem math through targeted SFT.
- The strongest gains are on GSM8K/SVAMP-style arithmetic reasoning and answer-format compliance.
- MATH500 remains hard; adding MATH500-style data helped only modestly, which suggests the bottleneck is not just final-answer formatting but deeper symbolic/competition-math capability.
- MMLU did not regress in this 200-example local slice.
- ARC-Challenge and HellaSwag show the cost of narrow math SFT on a very small base model.

The practical conclusion is that dataset composition matters more than small hyperparameter changes in this range. The best next iteration should add general reasoning ballast and broader non-math instruction examples while preserving boxed-answer discipline.

## Evaluation Notes

These are local, strict bare-weight evaluations. They should not be compared directly to vendor leaderboard numbers unless prompt format, decoding, harness, few-shot setup, answer extraction, and scoring are matched exactly.

The general-knowledge eval used cached Arrow files directly because the installed `datasets` version could not load the cached MMLU metadata through the normal loader.

## Raw Result Locations

- Math smoke and checkpoint sweep: `eval_results/math500boost_v2_checkpoint_smoke/`
- Full math/holdout eval outputs: `eval_results/math500boost_v2_ckpt2500_full_eval_20260616_095258/` and `eval_results/math500boost_v2_ckpt2500_full_eval_20260616_105153/`
- General eval summary: `eval_results/math500boost_v2_ckpt2500_general_eval_20260616_160230/GENERAL_EVAL_SUMMARY.md`
