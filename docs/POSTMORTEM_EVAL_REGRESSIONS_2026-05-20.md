# Postmortem: Math SFT Dataset / Eval Regressions

Date: 2026-05-20
Project: Llama 3.2 1B math/instruction SFT

This file records what went wrong, what improved, what regressed, and what we should do next. It is intentionally blunt: the goal is to avoid repeating the same mistakes.

## Executive summary

We trained a compact benchmark-aligned math SFT adapter on 7,936 generated examples. The adapter improved GSM8K-style behavior, but exposed weaknesses on instruction transfer, SVAMP-style word problems, and some general multiple-choice benchmarks.

The biggest lesson: we should not blindly add more math. For a 1B pretrained model, dataset quality, prompt format, terminal-answer discipline, and targeted repair data matter more than raw example count.

## Main artifacts

### Compact core dataset

- Train dataset: `C:\lora_training\OLympiad\final_sft_train_benchmark_core_v2_7936.jsonl`
- Raw generated source: `C:\lora_training\math_professor_sft\data\generated\openrouter_benchmark_core_v2_full_8k.jsonl`
- Failed/rejected raw source: `C:\lora_training\math_professor_sft\data\generated\openrouter_benchmark_core_v2_full_8k.failed.jsonl`
- Queue/seeds: `C:\lora_training\math_professor_sft\data\intermediate\benchmark_aligned_core_v2_queue_8k.jsonl`
- Accepted examples: 7,936 / 8,000
- Rejected examples: 64 / 8,000
- Teacher mix: approximately 50/50 Qwen3 235B and DeepSeek V3.x through OpenRouter
- Format: all accepted examples use final `Answer: \boxed{...}` style

### Trained adapter

- Run directory: `C:\lora_training\math_professor_sft\runs\benchmark_core_v2_7936_2ep_20260520_174133`
- Final adapter: `C:\lora_training\math_professor_sft\runs\benchmark_core_v2_7936_2ep_20260520_174133\llama32_1b_math_sft_20260520_174143\final`
- Training examples: 7,936
- Epochs: 2
- Runtime: about 27m30s
- Final train loss: 0.5352

## Evaluation results observed

Important: several early eval numbers were affected by imperfect prompting/extraction. Raw outputs were saved and must be preserved.

### Math / reasoning

| Benchmark | Base | SFT | Notes |
|---|---:|---:|---|
| GSM8K 8-shot, 100 sample | 8/100 | 19/100 | Real improvement. SFT better follows arithmetic decomposition on several multi-step problems. |
| SVAMP old eval | 15/100 | 11/100 | Early result looked like regression, but eval prompt/extractor were flawed. |
| SVAMP old + terminal truncation | 15/100 | 17/100 | After truncating at terminal answer, SFT is slightly better than base. |
| SVAMP boxed + terminal truncation | 21/100 | 14/100 | Real weakness: SFT handles forced boxed prompt worse than base. |
| MATH-500, 100 sample | 3/100 | 4/100 | Tiny improvement; model still mostly too weak for this benchmark. |
| Internal holdout/callout | 0/100 | 3/100 | Very hard/heterogeneous; scorer and gold extraction may be weak. Treat exact value cautiously. |

### General capability regression checks

| Benchmark | Base | SFT | Notes |
|---|---:|---:|---|
| MMLU mini/sample | 29 raw / 31 norm | 28 raw / 29 norm | Small drop. |
| ARC-Challenge | 38 raw / 44 norm | 36 raw / 38 norm | Noticeable small regression; SFT nudges choices toward generic/common answers. |
| HellaSwag | 45 raw / 51 norm | 44 raw / 50 norm | Small drop, mostly soft logprob shifts. |

## What went wrong

### 1. We over-trusted heuristic filters

Some rejected examples were actually correct. Manual inspection found false positives among simple DeepSeek-generated benchmark-direct examples.

Examples of false rejections:

- Ted/Sally age problem: mathematically correct, clean solution.
- Meerkats pair-duty counting: mathematically correct.
- Exponential equation: mathematically correct.
- Regular polygon interior-angle problem: mathematically correct.

Conclusion: heuristic rejection should never be treated as ground truth. Rejected data must always be saved, sampled, and manually audited.

### 2. Earlier generation allowed answers to be too long or clipped

Some teacher outputs were cut or preview-truncated, making quality assessment unreliable. The generator prompt and max token limits were not always aligned with the desired answer length.

Lesson: prompt must explicitly constrain answer length and terminal format, and the API call must allocate enough output tokens to avoid truncating correct reasoning.

### 3. Dataset taught boxed format, but not robust instruction transfer

The accepted core dataset consistently used `Answer: \boxed{...}`, and the SFT model learned boxed behavior in many contexts.

However, when eval prompt forced a new boxed instruction, SFT often degraded. It generated boxed answers, but the reasoning became worse: it introduced unnecessary variables, misread the question, or used irrelevant numbers.

Conclusion: format compliance is not the same as mathematical robustness.

### 4. SVAMP revealed “extra-operation after correct intermediate” failures

Manual paired analysis showed a repeated failure pattern:

- Model computes the right intermediate value.
- Then it performs one more irrelevant operation.
- Final answer becomes wrong.

Examples:

- Computes `165 / 5 = 33`, then divides again and outputs `6`.
- Computes `15 + 18 = 33`, then subtracts from another irrelevant number and outputs `-64`.
- Computes total instead of “per basket”.
- Uses all numbers in the prompt instead of only relevant numbers.

This is probably a training-data and prompt-distribution issue: the model learned to keep doing step rituals instead of stopping when the answer is found.

### 5. Raw prompt eval is not ideal for chat/instruct LoRA

The LoRA was trained in chat/instruct style, but some eval scripts used raw plain prompts. This makes results noisier and may underestimate instruct behavior.

We need both eval modes:

- raw benchmark-compatible prompt
- chat-template prompt matching the training format

Both raw outputs must be saved.

### 6. General capability regression is small but real

MMLU, ARC-Challenge, and HellaSwag showed small drops. This is expected after math-heavy SFT on a tiny pretrained model, but it means future training should include an instruction-preservation/general-reasoning slice.

Do not keep increasing pure math without regression checks.

## What improved

### GSM8K-style arithmetic improved

The compact benchmark core improved GSM8K 8-shot from 8/100 to 19/100 on the sampled eval. Manual comparison showed real wins on some multiplication and multi-step arithmetic problems.

### Terminal-answer discipline partially improved

On GSM8K-style prompts, the SFT often followed demonstrated final-answer format such as `####`. On math-formatted prompts, it often produced `\boxed{}`.

The model is learning output conventions, but the conventions must be paired with better reasoning and stop behavior.

### We preserved raw outputs

Raw generations and eval outputs were saved. This is critical and must remain a hard rule.

## Files with eval outputs

Examples of saved outputs/summaries:

- `C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_vs_sft_20260520_181736.json`
- `C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_base_20260520_181736.jsonl`
- `C:\lora_training\math_professor_sft\eval_results\gsm8k_8shot_sft_20260520_181736.jsonl`
- `C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_vs_sft_20260520_215334.json`
- `C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_base_20260520_215334.jsonl`
- `C:\lora_training\math_professor_sft\eval_results\svamp_old_terminal_sft_20260520_215334.jsonl`
- `C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_vs_sft_20260520_220659.json`
- `C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_base_20260520_220659.jsonl`
- `C:\lora_training\math_professor_sft\eval_results\svamp_boxed_terminal_sft_20260520_220659.jsonl`
- `C:\lora_training\math_professor_sft\eval_results\math500_base_vs_sft_20260520_184559.json`
- `C:\lora_training\math_professor_sft\eval_results\mmlu_mc_base_vs_sft_20260520_190135.json`
- `C:\lora_training\math_professor_sft\eval_results\arc_challenge_mc_base_vs_sft_20260520_190217.json`
- `C:\lora_training\math_professor_sft\eval_results\hellaswag_mc_base_vs_sft_20260520_190259.json`
- `C:\lora_training\math_professor_sft\eval_results\holdout_base_vs_sft_20260520_212825.json`

## Research-aligned lessons

These points match the direction suggested by Orca-Math, TinyGSM, and efficient-reasoning work:

1. Small models benefit from high-quality targeted data more than from blind volume.
2. Synthetic math data should be generated with verification or critique loops when possible.
3. Concise reasoning is important; long CoT can teach overthinking and step rituals.
4. Feedback/repair examples are valuable, but should be separated from plain SFT unless we explicitly build DPO/preference training.
5. Evaluation must inspect final-answer extraction and raw completions, not only summary accuracy.

Useful references:

- Orca-Math: `https://huggingface.co/papers/2402.14830`
- TinyGSM: `https://arxiv.org/abs/2312.09241`
- Stop Overthinking survey: `https://arxiv.org/abs/2503.16419`

## Recommended next fix

Do not generate another broad 8k immediately.

Generate a targeted repair dataset of about 2k-4k examples with strict preservation of raw outputs. Focus on:

- irrelevant-number word problems
- “how many more” comparisons
- “left after / disappeared / spent” problems
- per-unit vs total questions
- single-operation stop discipline
- final line exactly `Answer: \boxed{...}`
- short reasoning, usually 1-3 steps for easy tasks and 3-5 steps for harder tasks

Teacher prompt should explicitly say:

- use only relevant numbers
- do not introduce variables unless necessary
- stop immediately after the boxed answer
- no second solution after final answer
- no extra arithmetic after the answer is found
- if the problem is simple, solve in one or two steps

## Recommended eval fixes

Add/keep separate eval modes:

1. benchmark-native raw prompt
2. chat-template prompt matching training
3. boxed final-answer prompt
4. terminal truncation scorer
5. raw completion preservation for every run

Never report only one scalar score without preserving the corresponding raw jsonl.

## Hard rules going forward

- Never delete or overwrite old datasets.
- Never discard rejected examples without saving them.
- Never put API keys in README, logs, git, or generated reports.
- Every generation run must save: queue, raw outputs, accepted file, failed/rejected file, config/prompt metadata.
- Every eval run must save: raw base outputs, raw SFT outputs, summary json, exact adapter path, exact dataset/sample size.
- Before training a new adapter, manually inspect random examples from both accepted and rejected data.
- Before claiming regression or improvement, inspect paired base/SFT outputs on the same examples.

## Raw output links

These are the important raw artifacts to inspect before trusting any score. Links are relative to this `docs` directory.

### Generation raw data

- [OpenRouter benchmark core v2 raw full 8k](../data/generated/openrouter_benchmark_core_v2_full_8k.jsonl)
- [OpenRouter benchmark core v2 failed/rejected](../data/generated/openrouter_benchmark_core_v2_full_8k.failed.jsonl)
- [Benchmark-aligned core v2 queue/seeds](../data/intermediate/benchmark_aligned_core_v2_queue_8k.jsonl)
- [Training dataset: benchmark core v2 accepted 7,936](../../OLympiad/final_sft_train_benchmark_core_v2_7936.jsonl)

### GSM8K eval raw outputs

- [GSM8K 8-shot summary](../eval_results/gsm8k_8shot_base_vs_sft_20260520_181736.json)
- [GSM8K 8-shot base raw outputs](../eval_results/gsm8k_8shot_base_20260520_181736.jsonl)
- [GSM8K 8-shot SFT raw outputs](../eval_results/gsm8k_8shot_sft_20260520_181736.jsonl)

### SVAMP eval raw outputs

- [SVAMP old terminal summary](../eval_results/svamp_old_terminal_base_vs_sft_20260520_215334.json)
- [SVAMP old terminal base raw outputs](../eval_results/svamp_old_terminal_base_20260520_215334.jsonl)
- [SVAMP old terminal SFT raw outputs](../eval_results/svamp_old_terminal_sft_20260520_215334.jsonl)
- [SVAMP boxed terminal summary](../eval_results/svamp_boxed_terminal_base_vs_sft_20260520_220659.json)
- [SVAMP boxed terminal base raw outputs](../eval_results/svamp_boxed_terminal_base_20260520_220659.jsonl)
- [SVAMP boxed terminal SFT raw outputs](../eval_results/svamp_boxed_terminal_sft_20260520_220659.jsonl)
- [Original SVAMP early summary, before terminal-scorer fix](../eval_results/svamp_base_vs_sft_20260520_183323.json)

### MATH-500 and internal holdout raw outputs

- [MATH-500 summary](../eval_results/math500_base_vs_sft_20260520_184559.json)
- [Internal holdout/callout summary](../eval_results/holdout_base_vs_sft_20260520_212825.json)

### General regression eval summaries

- [MMLU sample summary](../eval_results/mmlu_mc_base_vs_sft_20260520_190135.json)
- [ARC-Challenge summary](../eval_results/arc_challenge_mc_base_vs_sft_20260520_190217.json)
- [HellaSwag summary](../eval_results/hellaswag_mc_base_vs_sft_20260520_190259.json)

### Manual paired inspection samples

- Manual math paired samples were written to: `C:\tmp\math_pair_samples.txt`
- Manual multiple-choice paired samples were written to: `C:\tmp\mc_pair_samples.txt`

## Raw-output preservation checklist

Before any future cleanup or GitHub packaging, verify these exist and are backed up:

- raw teacher generations
- failed/rejected generations
- accepted training jsonl
- eval summary json files
- base raw eval jsonl files
- SFT raw eval jsonl files
- exact adapter path metadata
- exact prompt/config metadata
