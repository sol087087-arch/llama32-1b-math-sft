# Full eval: short_math_v1 checkpoints

- Run dir: C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260521_103239
- Log: C:\lora_training\math_professor_sft\logs\short_math_v1_checkpoint_full_eval_20260523_200847.log

## Scores

| Adapter | Benchmark | N | Base | SFT | Delta |
|---|---|---:|---:|---:|---:|
| checkpoint-3750 | GSM8K test | 300 | 0.053 | 0.107 | +0.053 |
| checkpoint-3750 | svamp old | 300 | 0.177 | 0.337 | +0.160 |
| checkpoint-3750 | svamp boxed | 300 | 0.193 | 0.213 | +0.020 |
| checkpoint-3750 | math500 old | 500 | 0.038 | 0.044 | +0.006 |
| checkpoint-3750 | legacy_clean_holdout_no_current_train_overlap | 267 | 0.011 | 0.056 | +0.045 |
| checkpoint-3750 | mmlu norm | 200 | 0.315 | 0.315 | +0.000 |
| checkpoint-3750 | arc_challenge norm | 200 | 0.375 | 0.335 | -0.040 |
| checkpoint-3750 | hellaswag norm | 200 | 0.500 | 0.500 | +0.000 |
| checkpoint-3937 | GSM8K test | 300 | 0.053 | 0.117 | +0.063 |
| checkpoint-3937 | svamp old | 300 | 0.177 | 0.353 | +0.177 |
| checkpoint-3937 | svamp boxed | 300 | 0.193 | 0.173 | -0.020 |
| checkpoint-3937 | math500 old | 500 | 0.038 | 0.052 | +0.014 |
| checkpoint-3937 | legacy_clean_holdout_no_current_train_overlap | 267 | 0.011 | 0.067 | +0.056 |
| checkpoint-3937 | mmlu norm | 200 | 0.315 | 0.315 | +0.000 |
| checkpoint-3937 | arc_challenge norm | 200 | 0.375 | 0.345 | -0.030 |
| checkpoint-3937 | hellaswag norm | 200 | 0.500 | 0.495 | -0.005 |

## Raw outputs

- checkpoint-3750 / GSM8K test: summary C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_vs_sft_20260523_200851.json
  - base raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_20260523_200851.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_sft_20260523_200851.jsonl
- checkpoint-3750 / svamp old: summary C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_vs_sft_20260523_204552.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_20260523_204552.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_sft_20260523_204552.jsonl
- checkpoint-3750 / svamp boxed: summary C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_vs_sft_20260523_210440.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_20260523_210440.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_sft_20260523_210440.jsonl
- checkpoint-3750 / math500 old: summary C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_vs_sft_20260523_212359.json
  - base raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_20260523_212359.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_sft_20260523_212359.jsonl
- checkpoint-3750 / legacy_clean_holdout_no_current_train_overlap: summary C:\lora_training\math_professor_sft\eval_results\legacy_clean_holdout_base_vs_sft_20260523_223339.json
  - base raw C:\lora_training\math_professor_sft\eval_results\legacy_clean_holdout_base_20260523_223339.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\legacy_clean_holdout_sft_20260523_223339.jsonl
- checkpoint-3750 / mmlu norm: summary C:\lora_training\math_professor_sft\eval_results\mmlu_mc_base_vs_sft_20260523_232155.json
  - base raw C:\lora_training\math_professor_sft\eval_results\mmlu_mc_base_20260523_232155.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\mmlu_mc_sft_20260523_232155.jsonl
- checkpoint-3750 / arc_challenge norm: summary C:\lora_training\math_professor_sft\eval_results\arc_challenge_mc_base_vs_sft_20260523_232228.json
  - base raw C:\lora_training\math_professor_sft\eval_results\arc_challenge_mc_base_20260523_232228.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\arc_challenge_mc_sft_20260523_232228.jsonl
- checkpoint-3750 / hellaswag norm: summary C:\lora_training\math_professor_sft\eval_results\hellaswag_mc_base_vs_sft_20260523_232300.json
  - base raw C:\lora_training\math_professor_sft\eval_results\hellaswag_mc_base_20260523_232300.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\hellaswag_mc_sft_20260523_232300.jsonl
- checkpoint-3937 / GSM8K test: summary C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_vs_sft_20260523_232333.json
  - base raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_20260523_232333.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_sft_20260523_232333.jsonl
- checkpoint-3937 / svamp old: summary C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_vs_sft_20260524_000012.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_20260524_000012.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_sft_20260524_000012.jsonl
- checkpoint-3937 / svamp boxed: summary C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_vs_sft_20260524_001835.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_20260524_001835.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_sft_20260524_001835.jsonl
- checkpoint-3937 / math500 old: summary C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_vs_sft_20260524_003642.json
  - base raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_20260524_003642.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_sft_20260524_003642.jsonl
- checkpoint-3937 / legacy_clean_holdout_no_current_train_overlap: summary C:\lora_training\math_professor_sft\eval_results\legacy_clean_holdout_base_vs_sft_20260524_013850.json
  - base raw C:\lora_training\math_professor_sft\eval_results\legacy_clean_holdout_base_20260524_013850.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\legacy_clean_holdout_sft_20260524_013850.jsonl
- checkpoint-3937 / mmlu norm: summary C:\lora_training\math_professor_sft\eval_results\mmlu_mc_base_vs_sft_20260524_022421.json
  - base raw C:\lora_training\math_professor_sft\eval_results\mmlu_mc_base_20260524_022421.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\mmlu_mc_sft_20260524_022421.jsonl
- checkpoint-3937 / arc_challenge norm: summary C:\lora_training\math_professor_sft\eval_results\arc_challenge_mc_base_vs_sft_20260524_022453.json
  - base raw C:\lora_training\math_professor_sft\eval_results\arc_challenge_mc_base_20260524_022453.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\arc_challenge_mc_sft_20260524_022453.jsonl
- checkpoint-3937 / hellaswag norm: summary C:\lora_training\math_professor_sft\eval_results\hellaswag_mc_base_vs_sft_20260524_022524.json
  - base raw C:\lora_training\math_professor_sft\eval_results\hellaswag_mc_base_20260524_022524.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\hellaswag_mc_sft_20260524_022524.jsonl
