# Checkpoint mini-eval: short_math_v3_50k

- Run dir: `C:\lora_training\math_professor_sft\runs\llama32_1b_math_sft_20260522_204306`
- Log: `C:\lora_training\math_professor_sft\logs\short_math_v3_checkpoint_minieval_20260523_015524.log`

## Scores

| Adapter | Benchmark | N | Base | SFT | Delta |
|---|---|---:|---:|---:|---:|
| checkpoint-5750 | GSM8K test | 100 | 0.040 | 0.030 | -0.010 |
| checkpoint-5750 | svamp old | 100 | 0.170 | 0.300 | +0.130 |
| checkpoint-5750 | svamp boxed | 100 | 0.220 | 0.280 | +0.060 |
| checkpoint-5750 | math500 old | 100 | 0.020 | 0.100 | +0.080 |
| checkpoint-6000 | GSM8K test | 100 | 0.040 | 0.060 | +0.020 |
| checkpoint-6000 | svamp old | 100 | 0.170 | 0.290 | +0.120 |
| checkpoint-6000 | svamp boxed | 100 | 0.220 | 0.280 | +0.060 |
| checkpoint-6000 | math500 old | 100 | 0.020 | 0.090 | +0.070 |
| checkpoint-6250 | GSM8K test | 100 | 0.040 | 0.050 | +0.010 |
| checkpoint-6250 | svamp old | 100 | 0.170 | 0.340 | +0.170 |
| checkpoint-6250 | svamp boxed | 100 | 0.220 | 0.270 | +0.050 |
| checkpoint-6250 | math500 old | 100 | 0.020 | 0.100 | +0.080 |
| final | GSM8K test | 100 | 0.040 | 0.050 | +0.010 |
| final | svamp old | 100 | 0.170 | 0.340 | +0.170 |
| final | svamp boxed | 100 | 0.220 | 0.270 | +0.050 |
| final | math500 old | 100 | 0.020 | 0.100 | +0.080 |

## Raw outputs

- checkpoint-5750 / GSM8K test: summary `C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_vs_sft_20260523_015527.json`
  - base raw `C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_20260523_015527.jsonl`
  - sft raw `C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_sft_20260523_015527.jsonl`
- checkpoint-5750 / svamp old: summary `C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_vs_sft_20260523_020727.json`
  - base raw `C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_20260523_020727.jsonl`
  - sft raw `C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_sft_20260523_020727.jsonl`
- checkpoint-5750 / svamp boxed: summary `C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_vs_sft_20260523_021359.json`
  - base raw `C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_20260523_021359.jsonl`
  - sft raw `C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_sft_20260523_021359.jsonl`
- checkpoint-5750 / math500 old: summary `C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_vs_sft_20260523_021841.json`
  - base raw `C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_20260523_021841.jsonl`
  - sft raw `C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_sft_20260523_021841.jsonl`
- checkpoint-6000 / GSM8K test: summary `C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_vs_sft_20260523_023148.json`
  - base raw `C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_20260523_023148.jsonl`
  - sft raw `C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_sft_20260523_023148.jsonl`
- checkpoint-6000 / svamp old: summary `C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_vs_sft_20260523_024341.json`
  - base raw `C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_20260523_024341.jsonl`
  - sft raw `C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_sft_20260523_024341.jsonl`
- checkpoint-6000 / svamp boxed: summary `C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_vs_sft_20260523_025001.json`
  - base raw `C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_20260523_025001.jsonl`
  - sft raw `C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_sft_20260523_025001.jsonl`
- checkpoint-6000 / math500 old: summary `C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_vs_sft_20260523_025447.json`
  - base raw `C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_20260523_025447.jsonl`
  - sft raw `C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_sft_20260523_025447.jsonl`
- checkpoint-6250 / GSM8K test: summary `C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_vs_sft_20260523_030737.json`
  - base raw `C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_20260523_030737.jsonl`
  - sft raw `C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_sft_20260523_030737.jsonl`
- checkpoint-6250 / svamp old: summary `C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_vs_sft_20260523_031937.json`
  - base raw `C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_20260523_031937.jsonl`
  - sft raw `C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_sft_20260523_031937.jsonl`
- checkpoint-6250 / svamp boxed: summary `C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_vs_sft_20260523_032601.json`
  - base raw `C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_20260523_032601.jsonl`
  - sft raw `C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_sft_20260523_032601.jsonl`
- checkpoint-6250 / math500 old: summary `C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_vs_sft_20260523_033057.json`
  - base raw `C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_20260523_033057.jsonl`
  - sft raw `C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_sft_20260523_033057.jsonl`
- final / GSM8K test: summary `C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_vs_sft_20260523_034346.json`
  - base raw `C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_20260523_034346.jsonl`
  - sft raw `C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_sft_20260523_034346.jsonl`
- final / svamp old: summary `C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_vs_sft_20260523_035536.json`
  - base raw `C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_20260523_035536.jsonl`
  - sft raw `C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_sft_20260523_035536.jsonl`
- final / svamp boxed: summary `C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_vs_sft_20260523_040159.json`
  - base raw `C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_20260523_040159.jsonl`
  - sft raw `C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_sft_20260523_040159.jsonl`
- final / math500 old: summary `C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_vs_sft_20260523_040651.json`
  - base raw `C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_base_20260523_040651.jsonl`
  - sft raw `C:\lora_training\math_professor_sft\eval_results\math500_old_terminal_sft_20260523_040651.jsonl`

## First-pass conclusion
- `checkpoint-5750` is not better overall: it loses GSM8K on the 100-sample mini-eval.
- `checkpoint-6250` and `final` tie on this mini-eval across all four probes.
- `checkpoint-6000` is the best GSM8K mini point, but weaker than `6250/final` on SVAMP old and MATH500.
- No checkpoint clearly dominates the current `final`.