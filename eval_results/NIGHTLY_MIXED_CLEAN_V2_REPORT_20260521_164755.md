# Nightly eval report: mixed clean v2

- Run dir: C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260521_164626
- Adapter: C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260521_164626\final
- Dataset: C:\lora_training\OLympiad\final_sft_train_mixed_clean_v2_42k.jsonl
- Log: C:\lora_training\math_professor_sft\logs\nightly_mixed_clean_v2_eval_20260521_164755.log

## Scores

| Benchmark | N | Base | SFT | Delta |
|---|---:|---:|---:|---:|
| GSM8K test | 300 | 0.067 | 0.077 | +0.010 |
| svamp old | 300 | 0.190 | 0.317 | +0.127 |
| svamp boxed | 300 | 0.183 | 0.240 | +0.057 |
| math500 old | 500 | 0.046 | 0.062 | +0.016 |
| legacy_clean_holdout_no_current_train_overlap | 267 | 0.026 | 0.060 | +0.034 |
| mmlu norm | 200 | 0.320 | 0.305 | -0.015 |
| arc_challenge norm | 200 | 0.375 | 0.340 | -0.035 |
| hellaswag norm | 200 | 0.500 | 0.495 | -0.005 |

## Raw outputs

- GSM8K test: summary C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_vs_sft_20260521_181303.json
  - base raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_20260521_181303.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_sft_20260521_181303.jsonl
- svamp old: summary C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_vs_sft_20260521_185943.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_20260521_185943.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_sft_20260521_185943.jsonl
- svamp boxed: summary C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_vs_sft_20260521_192338.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_20260521_192338.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_sft_20260521_192338.jsonl
- math500 old: summary C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_vs_sft_20260521_194632.json
  - base raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_20260521_194632.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_sft_20260521_194632.jsonl
- legacy_clean_holdout_no_current_train_overlap: summary C:\lora_training\math_professor_sft\eval_results\legacy_clean_holdout_base_vs_sft_20260521_211237.json
  - base raw C:\lora_training\math_professor_sft\eval_results\legacy_clean_holdout_base_20260521_211237.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\legacy_clean_holdout_sft_20260521_211237.jsonl
- mmlu norm: summary C:\lora_training\math_professor_sft\eval_results\mmlu_mc_base_vs_sft_20260521_221545.json
  - base raw C:\lora_training\math_professor_sft\eval_results\mmlu_mc_base_20260521_221545.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\mmlu_mc_sft_20260521_221545.jsonl
- arc_challenge norm: summary C:\lora_training\math_professor_sft\eval_results\arc_challenge_mc_base_vs_sft_20260521_221629.json
  - base raw C:\lora_training\math_professor_sft\eval_results\arc_challenge_mc_base_20260521_221629.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\arc_challenge_mc_sft_20260521_221629.jsonl
- hellaswag norm: summary C:\lora_training\math_professor_sft\eval_results\hellaswag_mc_base_vs_sft_20260521_221712.json
  - base raw C:\lora_training\math_professor_sft\eval_results\hellaswag_mc_base_20260521_221712.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\hellaswag_mc_sft_20260521_221712.jsonl

## First-pass analysis
- Improved materially: 3 benchmark(s).
- Flat/noisy: 4 benchmark(s).
- Regressed materially: 1 benchmark(s).
- Regressions to inspect first: arc_challenge norm (-0.035)
- Gains to trust first: svamp old (+0.127), svamp boxed (+0.057), legacy_clean_holdout_no_current_train_overlap (+0.034)

## Notes
- This is an independent base-model SFT run, not continuation from a previous LoRA.
- Raw outputs are preserved for every evaluator.