# Nightly eval report: short math v1

- Run dir: C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260521_103239
- Adapter: C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260521_103239\final
- Dataset: C:\lora_training\OLympiad\final_sft_train_benchmark_core_v2_plus_repair_plus_legacy_math_plus_short_math_v1.jsonl
- Log: C:\lora_training\math_professor_sft\logs\nightly_short_math_v1_eval_20260521_103406.log

## Scores

| Benchmark | N | Base | SFT | Delta |
|---|---:|---:|---:|---:|
| GSM8K test | 300 | 0.067 | 0.093 | +0.027 |
| svamp old | 300 | 0.190 | 0.367 | +0.177 |
| svamp boxed | 300 | 0.183 | 0.190 | +0.007 |
| math500 old | 500 | 0.046 | 0.064 | +0.018 |
| legacy_clean_holdout_no_current_train_overlap | 267 | 0.026 | 0.041 | +0.015 |
| mmlu norm | 200 | 0.320 | 0.310 | -0.010 |
| arc_challenge norm | 200 | 0.375 | 0.345 | -0.030 |
| hellaswag norm | 200 | 0.500 | 0.500 | +0.000 |

## Raw outputs

- GSM8K test: summary C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_vs_sft_20260521_113914.json
  - base raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_20260521_113914.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_sft_20260521_113914.jsonl
- svamp old: summary C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_vs_sft_20260521_122322.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_20260521_122322.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_sft_20260521_122322.jsonl
- svamp boxed: summary C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_vs_sft_20260521_124539.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_20260521_124539.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_sft_20260521_124539.jsonl
- math500 old: summary C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_vs_sft_20260521_130832.json
  - base raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_20260521_130832.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_sft_20260521_130832.jsonl
- legacy_clean_holdout_no_current_train_overlap: summary C:\lora_training\math_professor_sft\eval_results\legacy_clean_holdout_base_vs_sft_20260521_143012.json
  - base raw C:\lora_training\math_professor_sft\eval_results\legacy_clean_holdout_base_20260521_143012.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\legacy_clean_holdout_sft_20260521_143012.jsonl
- mmlu norm: summary C:\lora_training\math_professor_sft\eval_results\mmlu_mc_base_vs_sft_20260521_152909.json
  - base raw C:\lora_training\math_professor_sft\eval_results\mmlu_mc_base_20260521_152909.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\mmlu_mc_sft_20260521_152909.jsonl
- arc_challenge norm: summary C:\lora_training\math_professor_sft\eval_results\arc_challenge_mc_base_vs_sft_20260521_152951.json
  - base raw C:\lora_training\math_professor_sft\eval_results\arc_challenge_mc_base_20260521_152951.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\arc_challenge_mc_sft_20260521_152951.jsonl
- hellaswag norm: summary C:\lora_training\math_professor_sft\eval_results\hellaswag_mc_base_vs_sft_20260521_153036.json
  - base raw C:\lora_training\math_professor_sft\eval_results\hellaswag_mc_base_20260521_153036.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\hellaswag_mc_sft_20260521_153036.jsonl

## First-pass analysis
- Improved materially: 2 benchmark(s).
- Flat/noisy: 5 benchmark(s).
- Regressed materially: 1 benchmark(s).
- Regressions to inspect first: arc_challenge norm (-0.030)
- Gains to trust first: GSM8K test (+0.027), svamp old (+0.177)

## Notes
- This is an independent base-model SFT run, not continuation from a previous LoRA.
- Raw outputs are preserved for every evaluator.