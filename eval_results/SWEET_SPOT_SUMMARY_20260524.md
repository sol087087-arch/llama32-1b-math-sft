# Sweet Spot Summary: Short Math LoRA Experiments

Date: 2026-05-24  
Scope: Llama-3.2-1B math SFT / LoRA runs comparing dataset size, dataset composition, and checkpoint timing.

## Executive Summary

The best result did not come from the largest dataset and did not cleanly come from the final checkpoint.

Main findings:

1. Dataset `short_math_v1` at roughly 31k examples is the current best general math-reasoning dataset.
2. Expanding to `short_math_v3_50k_clean` shifted the model toward harder boxed/math-style behavior, but weakened word-problem behavior and general robustness.
3. `v1 checkpoint-3937` is the current main champion for math + holdout.
4. `v1 checkpoint-3750` is the safer/balanced checkpoint if HellaSwag neutrality is prioritized over maximum math score.
5. `v3 final` is not a replacement for `v1`; it is a hard/boxed-math specialist.
6. The strongest dependency is dataset composition, not merely checkpoint timing.

## Main Full-Eval Comparison

Scores are paired against the base model in each eval run. Base scores changed slightly between runs, so deltas should be read within each row/run. The latest checkpoint full-eval base was: GSM8K 0.053, SVAMP old 0.177, SVAMP boxed 0.193, MATH500 0.038, holdout 0.011, MMLU 0.315, ARC 0.375, HellaSwag 0.500.

| Candidate | GSM8K | SVAMP Old | SVAMP Boxed | MATH500 | Holdout | MMLU | ARC | HellaSwag | Interpretation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Base | 0.053 | 0.177 | 0.193 | 0.038 | 0.011 | 0.315 | 0.375 | 0.500 | Current paired base reference |
| v1 checkpoint-3750 | 0.107 | 0.337 | 0.213 | 0.044 | 0.056 | 0.315 | 0.335 | 0.500 | Balanced; best HellaSwag preservation |
| v1 checkpoint-3937 | 0.117 | 0.353 | 0.173 | 0.052 | 0.067 | 0.315 | 0.345 | 0.495 | Main champion; best GSM8K/holdout among v1 checkpoints |
| v1 final old eval | 0.093 | 0.367 | 0.190 | 0.064 | 0.041 | 0.310 | 0.345 | 0.500 | Strong SVAMP old; older paired base run |
| v3 final 50k | 0.077 | 0.313 | 0.280 | 0.080 | 0.037 | 0.315 | 0.335 | 0.480 | Hard/boxed specialist; worse general robustness |

## Deltas vs Paired Base

| Candidate | GSM8K Delta | SVAMP Old Delta | SVAMP Boxed Delta | MATH500 Delta | Holdout Delta | MMLU Delta | ARC Delta | HellaSwag Delta |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 checkpoint-3750 | +0.053 | +0.160 | +0.020 | +0.006 | +0.045 | +0.000 | -0.040 | +0.000 |
| v1 checkpoint-3937 | +0.063 | +0.177 | -0.020 | +0.014 | +0.056 | +0.000 | -0.030 | -0.005 |
| v1 final old eval | +0.027 | +0.177 | +0.007 | +0.018 | +0.015 | -0.010 | -0.030 | +0.000 |
| v3 final 50k | +0.023 | +0.137 | +0.087 | +0.042 | +0.026 | +0.000 | -0.040 | -0.020 |

## Checkpoint Behavior Within v1

The v1 checkpoint ablation shows that the final checkpoint is not automatically the best checkpoint.

| v1 Checkpoint | GSM8K 100 | SVAMP Old 100 | SVAMP Boxed 100 | MATH500 100 | Readout |
|---|---:|---:|---:|---:|---|
| checkpoint-3500 | 0.040 | 0.320 | 0.200 | 0.050 | Earlier, weaker overall |
| checkpoint-3750 | 0.070 | 0.340 | 0.180 | 0.050 | Best mini GSM8K; balanced candidate |
| checkpoint-3937 | 0.060 | 0.380 | 0.180 | 0.060 | Strongest mini SVAMP old/MATH500 |
| final | 0.060 | 0.380 | 0.180 | 0.060 | Same as 3937 on mini-eval |

Full eval confirmed:

| v1 Checkpoint | GSM8K 300 | SVAMP Old 300 | SVAMP Boxed 300 | MATH500 500 | Holdout 267 | MMLU | ARC | HellaSwag |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| checkpoint-3750 | 0.107 | 0.337 | 0.213 | 0.044 | 0.056 | 0.315 | 0.335 | 0.500 |
| checkpoint-3937 | 0.117 | 0.353 | 0.173 | 0.052 | 0.067 | 0.315 | 0.345 | 0.495 |

Conclusion: `checkpoint-3937` is better for math and holdout; `checkpoint-3750` is slightly safer if preserving HellaSwag exactly is the priority.

## Dataset Size and Composition Dependency

Observed dependency:

```text
v1 ~31k examples
  -> strong GSM8K / SVAMP old / holdout
  -> moderate MATH500
  -> acceptable general regression

v3 50k examples
  -> better boxed / MATH500
  -> weaker GSM8K / SVAMP old / holdout
  -> stronger ARC/HellaSwag regression
```

Interpretation:

- More examples did not monotonically improve the model.
- The 50k dataset likely added useful hard/boxed math pressure, but also diluted the word-problem reasoning style that made v1 strong.
- For a raw 1B base model, the sweet spot appears to be a curated mid-size set, around 30k-40k, not a maximally expanded dataset.
- The next dataset should not be `v1 + everything`; it should be `v1 core + selected hard/boxed examples`.

## Current Champion Decision

| Role | Selected Adapter | Reason |
|---|---|---|
| Main champion | `C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260521_103239\checkpoint-3937` | Best GSM8K and holdout among full-evaluated v1 checkpoints; strong SVAMP old; tolerable general regression |
| Balanced fallback | `C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260521_103239\checkpoint-3750` | Slightly weaker math, but preserves HellaSwag at base level |
| Hard/boxed specialist | `C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260522_204306\final` | Best MATH500 and SVAMP boxed, but worse general/word-problem behavior |

## How Many Times Did We Run The Base?

Found on disk in `eval_results`:

| Scope | Base eval jobs |
|---|---:|
| Original v1 final full eval | 8 |
| v3 final full eval | 8 |
| v3 checkpoint mini-eval | 16 |
| v1 checkpoint mini-eval | 16 |
| v1 checkpoint full eval | 16 |
| Sweet-spot comparison subtotal | 64 |
| All summary JSON files with base outputs currently found in eval_results | 112 |
| Unique base raw output files currently found in eval_results | 112 |

Important note: the eval scripts rerun the base for every adapter and benchmark. This is reproducible but wasteful. Future harness work should cache base outputs per benchmark/sample/config and reuse them when only the adapter changes.

## Practical Next Steps

1. Treat `v1 checkpoint-3937` as the current main champion.
2. Keep `v1 checkpoint-3750` as a balanced fallback.
3. Do not continue training v3 as-is.
4. Build `v4_balanced` as a curated dataset, not a larger dataset:
   - start from v1 core;
   - add only selected v3-style hard/boxed examples;
   - avoid skeleton reasoning, MC contamination, asy/code artifacts, long traces, and duplicate templates.
5. Add base-output caching to the harness to stop rerunning the base dozens of times.
6. Preserve this result as a portfolio finding: the optimum was found by controlled dataset/checkpoint ablation, not by blindly increasing data size.

## Source Reports

- `C:\lora_training\math_professor_sft\eval_results\NIGHTLY_SHORT_MATH_V1_REPORT_20260521_103406.md`
- `C:\lora_training\math_professor_sft\eval_results\EVAL_SHORT_MATH_V3_50K_20260522_224705.md`
- `C:\lora_training\math_professor_sft\eval_results\CHECKPOINT_MINIEVAL_SHORT_MATH_V3_20260523_015524_FIXED.md`
- `C:\lora_training\math_professor_sft\eval_results\CHECKPOINT_MINIEVAL_SHORT_MATH_V1_20260523_161403.md`
- `C:\lora_training\math_professor_sft\eval_results\FULL_EVAL_SHORT_MATH_V1_CHECKPOINTS_20260523_200847.md`



## Base-Run Stability Audit

We checked all summary JSON files in `eval_results` and grouped base scores by benchmark, limit, prompt mode, and scoring mode.

Result: base behavior is stable for MCQ likelihood evals, but not fully stable for generative math evals.

| Eval family | Same-config base spread | Interpretation |
|---|---:|---|
| ARC-Challenge norm 200 | 0.000 | Stable |
| HellaSwag norm 200 | 0.000 | Stable |
| MMLU norm 200 | 0.005 | Tiny shift, likely sample/config/version edge |
| GSM8K 300 | 0.013 | Non-trivial generative drift |
| GSM8K 100 | 0.040 | Large on small sample; old runs 0.08, later runs 0.04 |
| SVAMP old 300 | 0.013 | Non-trivial generative drift |
| SVAMP boxed 300 | 0.010 | Non-trivial generative drift |
| MATH500 500 | 0.008 | Small but real drift |
| Holdout 267 | 0.015 | Non-trivial generative drift |

Raw-output comparison confirmed that this is not merely an answer-extractor issue: for identical questions, the base model produced different completions across old vs newer runs. Example audit counts:

| Pair | Same questions | Same completion | Different correctness labels |
|---|---:|---:|---:|
| GSM8K 300 old vs new | 300/300 | 129/300 | 10 |
| SVAMP old 300 old vs new | 300/300 | 171/300 | 18 |
| MATH500 500 old vs new | 500/500 | 250/500 | 12 |

Interpretation:

- This is not temperature sampling in the usual sense: generation used `do_sample=False`.
- The likely causes are eval-stack drift and/or backend nondeterminism: Transformers/model generation behavior, local model/tokenizer state, CUDA kernels, or script/config changes between runs.
- MCQ log-likelihood evals are much more stable because they do not generate long continuations.
- For conclusions, trust paired base-vs-SFT deltas from the same run more than absolute scores across different days.

Harness requirement added by this finding:

1. Cache base outputs by `(benchmark, sample_ids, prompt_template_hash, generation_config, model_hash, eval_script_hash)`.
2. Reuse cached base outputs when only the adapter changes.
3. Store raw base completions and extractor traces forever.
4. Add a base-stability gate: if a fresh base rerun differs from cached base by more than a small threshold, block model comparison and audit the eval stack.
