# Nightly eval report: legacy math v1

- Run dir: C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260521_022912
- Adapter: C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260521_022912\final
- Dataset: C:\lora_training\OLympiad\final_sft_train_benchmark_core_v2_plus_repair_plus_legacy_math_v1.jsonl
- Log: C:\lora_training\math_professor_sft\logs\nightly_legacy_math_v1_eval_20260521_023716.log

## Scores

| Benchmark | N | Base | SFT | Delta |
|---|---:|---:|---:|---:|
| GSM8K test | 300 | 0.067 | 0.090 | +0.023 |
| svamp old | 300 | 0.190 | 0.300 | +0.110 |
| svamp boxed | 300 | 0.183 | 0.203 | +0.020 |
| math500 old | 500 | 0.046 | 0.044 | -0.002 |
| legacy_clean_holdout_no_current_train_overlap | 267 | 0.026 | 0.067 | +0.041 |
| mmlu norm | 200 | 0.320 | 0.345 | +0.025 |
| arc_challenge norm | 200 | 0.375 | 0.370 | -0.005 |
| hellaswag norm | 200 | 0.500 | 0.500 | +0.000 |

## Raw outputs

- GSM8K test: summary C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_vs_sft_20260521_031224.json
  - base raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_20260521_031224.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_sft_20260521_031224.jsonl
- svamp old: summary C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_vs_sft_20260521_035506.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_20260521_035506.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_sft_20260521_035506.jsonl
- svamp boxed: summary C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_vs_sft_20260521_042323.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_20260521_042323.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_sft_20260521_042323.jsonl
- math500 old: summary C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_vs_sft_20260521_044304.json
  - base raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_20260521_044304.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_sft_20260521_044304.jsonl
- legacy_clean_holdout_no_current_train_overlap: summary C:\lora_training\math_professor_sft\eval_results\legacy_clean_holdout_base_vs_sft_20260521_060030.json
  - base raw C:\lora_training\math_professor_sft\eval_results\legacy_clean_holdout_base_20260521_060030.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\legacy_clean_holdout_sft_20260521_060030.jsonl
- mmlu norm: summary C:\lora_training\math_professor_sft\eval_results\mmlu_mc_base_vs_sft_20260521_065429.json
  - base raw C:\lora_training\math_professor_sft\eval_results\mmlu_mc_base_20260521_065429.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\mmlu_mc_sft_20260521_065429.jsonl
- arc_challenge norm: summary C:\lora_training\math_professor_sft\eval_results\arc_challenge_mc_base_vs_sft_20260521_065511.json
  - base raw C:\lora_training\math_professor_sft\eval_results\arc_challenge_mc_base_20260521_065511.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\arc_challenge_mc_sft_20260521_065511.jsonl
- hellaswag norm: summary C:\lora_training\math_professor_sft\eval_results\hellaswag_mc_base_vs_sft_20260521_065554.json
  - base raw C:\lora_training\math_professor_sft\eval_results\hellaswag_mc_base_20260521_065554.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\hellaswag_mc_sft_20260521_065554.jsonl

## First-pass analysis
- Improved materially: 5 benchmark(s).
- Flat/noisy: 3 benchmark(s).
- Regressed materially: 0 benchmark(s).
- Gains to trust first: GSM8K test (+0.023), svamp old (+0.110), svamp boxed (+0.020), legacy_clean_holdout_no_current_train_overlap (+0.041), mmlu norm (+0.025)

## Notes
- This run evaluates base and SFT in the same scripts and preserves raw generations / scored completions.
- Clean legacy holdout has exact prompt overlap with current train removed.