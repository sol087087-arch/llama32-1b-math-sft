# Checkpoint mini-eval: short_math_v1_31k

- Run dir: C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260521_103239
- Log: C:\lora_training\math_professor_sft\logs\short_math_v1_checkpoint_minieval_20260523_161403.log

## Scores

| Adapter | Benchmark | N | Base | SFT | Delta |
|---|---|---:|---:|---:|---:|
| checkpoint-3500 | GSM8K test | 100 | 0.040 | 0.040 | +0.000 |
| checkpoint-3500 | svamp old | 100 | 0.170 | 0.320 | +0.150 |
| checkpoint-3500 | svamp boxed | 100 | 0.220 | 0.200 | -0.020 |
| checkpoint-3500 | math500 old | 100 | 0.020 | 0.050 | +0.030 |
| checkpoint-3750 | GSM8K test | 100 | 0.040 | 0.070 | +0.030 |
| checkpoint-3750 | svamp old | 100 | 0.170 | 0.340 | +0.170 |
| checkpoint-3750 | svamp boxed | 100 | 0.220 | 0.180 | -0.040 |
| checkpoint-3750 | math500 old | 100 | 0.020 | 0.050 | +0.030 |
| checkpoint-3937 | GSM8K test | 100 | 0.040 | 0.060 | +0.020 |
| checkpoint-3937 | svamp old | 100 | 0.170 | 0.380 | +0.210 |
| checkpoint-3937 | svamp boxed | 100 | 0.220 | 0.180 | -0.040 |
| checkpoint-3937 | math500 old | 100 | 0.020 | 0.060 | +0.040 |
| final | GSM8K test | 100 | 0.040 | 0.060 | +0.020 |
| final | svamp old | 100 | 0.170 | 0.380 | +0.210 |
| final | svamp boxed | 100 | 0.220 | 0.180 | -0.040 |
| final | math500 old | 100 | 0.020 | 0.060 | +0.040 |

## Raw outputs

- checkpoint-3500 / GSM8K test: summary C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_vs_sft_20260523_161413.json
  - base raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_20260523_161413.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_sft_20260523_161413.jsonl
- checkpoint-3500 / svamp old: summary C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_vs_sft_20260523_162751.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_20260523_162751.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_sft_20260523_162751.jsonl
- checkpoint-3500 / svamp boxed: summary C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_vs_sft_20260523_163442.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_20260523_163442.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_sft_20260523_163442.jsonl
- checkpoint-3500 / math500 old: summary C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_vs_sft_20260523_164144.json
  - base raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_20260523_164144.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_sft_20260523_164144.jsonl
- checkpoint-3750 / GSM8K test: summary C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_vs_sft_20260523_165416.json
  - base raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_20260523_165416.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_sft_20260523_165416.jsonl
- checkpoint-3750 / svamp old: summary C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_vs_sft_20260523_170543.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_20260523_170543.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_sft_20260523_170543.jsonl
- checkpoint-3750 / svamp boxed: summary C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_vs_sft_20260523_171132.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_20260523_171132.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_sft_20260523_171132.jsonl
- checkpoint-3750 / math500 old: summary C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_vs_sft_20260523_171722.json
  - base raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_20260523_171722.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_sft_20260523_171722.jsonl
- checkpoint-3937 / GSM8K test: summary C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_vs_sft_20260523_173015.json
  - base raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_20260523_173015.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_sft_20260523_173015.jsonl
- checkpoint-3937 / svamp old: summary C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_vs_sft_20260523_174142.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_20260523_174142.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_sft_20260523_174142.jsonl
- checkpoint-3937 / svamp boxed: summary C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_vs_sft_20260523_174743.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_20260523_174743.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_sft_20260523_174743.jsonl
- checkpoint-3937 / math500 old: summary C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_vs_sft_20260523_175340.json
  - base raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_20260523_175340.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_sft_20260523_175340.jsonl
- final / GSM8K test: summary C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_vs_sft_20260523_180557.json
  - base raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_20260523_180557.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_sft_20260523_180557.jsonl
- final / svamp old: summary C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_vs_sft_20260523_181720.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_20260523_181720.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_sft_20260523_181720.jsonl
- final / svamp boxed: summary C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_vs_sft_20260523_182321.json
  - base raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_20260523_182321.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_sft_20260523_182321.jsonl
- final / math500 old: summary C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_vs_sft_20260523_182918.json
  - base raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_20260523_182918.jsonl
  - sft raw C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_sft_20260523_182918.jsonl
