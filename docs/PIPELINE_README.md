# Math Reasoning SFT Pipeline for Llama 3.2 1B

Synthetic and curated math-instruction pipeline for training a small, mostly raw **Llama 3.2 1B** model into a compact mathematical reasoner.

The goal is not a "math professor persona." The goal is a clean instruction model that can:

- decompose multi-step math problems,
- give short, checkable reasoning,
- generalize across school math, word problems, algebra, number theory, geometry, counting, and selected olympiad-style tasks,
- avoid memorizing canonical problem statements,
- preserve basic instruction-following behavior.

## Current Status

Current recommended training file:

```text
C:\lora_training\OLympiad\final_sft_train_math_strict_v2_plus_openrouter_agentic_v1.jsonl
```

Current size: **21,361 SFT examples**.

Recommended validation file:

```text
C:\lora_training\OLympiad\final_sft_val_math_strict_v2.jsonl
```

Training script:

```powershell
python pipeline\train_llama32_1b_math_sft.py
```

The active LoRA run is written under:

```text
C:\lora_training\math_professor_sft\runs\
```

Large local datasets, logs, generated API outputs, and checkpoints are intentionally ignored by Git.

## Core Design

Khan Academy is treated as a **curriculum engine**, not as raw SFT data:

```text
curriculum seeds
  -> paraphrase / de-canonicalize
  -> teacher solution generation
  -> local filtering + dedup
  -> agentic verifier / repair loop
  -> compact Llama chat SFT
```

For the small 1B target, the preferred answer style is deliberately low-overhead:

```text
Step 1: ...
Step 2: ...
Step 3: ...
Answer: ...
```

Most generated answers are kept to **2-5 concise steps**. Long textbook derivations, social openers, persona flourishes, and repetitive "good question" patterns are avoided.

## Pipeline

### Original Khan / Claude pipeline

| Phase | Script | Purpose |
|---|---|---|
| 0 | `pipeline/phase0_reformat_existing.py` | Reformat existing Khan CoT into Llama messages |
| 1 | `pipeline/phase1_sample_curriculum.py` | Stratified sampling from Khan curriculum files |
| 2 | `pipeline/phase2_paraphrase.py` | Anthropic Batch paraphrase / de-canonicalization |
| 3 | `pipeline/phase3_generate_solutions.py` | Anthropic Batch compact solution generation |
| 4 | `pipeline/phase4_filter.py` | Length, format, answer, and dedup filtering |
| 5 | `pipeline/phase5_final_merge.py` | Merge train/validation splits |

### OpenRouter / agentic extension

| Script | Purpose |
|---|---|
| `pipeline/prepare_new_math_core.py` | Build a non-duplicate queue from local MATH/olympiad sources |
| `pipeline/prepare_targeted_math_core_v1.py` | Build targeted extra examples for underrepresented topics |
| `pipeline/openrouter_parallel_singlecall_pipeline.py` | Rewrite one problem per API call through cheap strong models |
| `pipeline/agentic_verify_select_v1.py` | Verify answer/format locally, keep clean, flag repair candidates |
| `pipeline/merge_agentic_math_train_v1.py` | Merge strict base + verified OpenRouter additions |
| `pipeline/train_llama32_1b_math_sft.py` | Train LoRA on local Llama 3.2 1B |

## Agentic Verification Loop

The newer part of the pipeline follows a simple verifier-backed loop:

```text
generate one compact proposal
  -> local verifier
  -> clean examples go to train
  -> flagged examples go to repair queue
  -> regenerate k=3 repair proposals
  -> select shortest locally passing candidate
```

Flagged examples are **never destroyed**. They are preserved as review/repair data.

Local verification checks:

- `Step N:` structure,
- compact length,
- final answer extraction,
- agreement with source answer when available,
- noisy markup such as code blocks or Asymptote artifacts.

## Dataset Lineage

Current merged train set:

| Component | Count |
|---|---:|
| strict v2 base | 11,688 |
| OpenRouter regen clean | 6,641 |
| recovered first-pass examples | 547 |
| targeted agentic clean | 2,433 |
| selected repair examples | 52 |
| **Total** | **21,361** |

Details are in `docs/DATASET_LINEAGE.md`.

## Research Notes Used

The pipeline is informed by:

- **Agentic Systems as Boosting Weak Reasoning Models** (`arXiv:2605.14163`, 2026-05-13)
- **MetaMath: Bootstrap Your Own Mathematical Questions for Large Language Models** (`arXiv:2309.12284`)
- **Rejection Sampling Fine-Tuning** (`arXiv:2308.01825`)
- **WizardMath** (`arXiv:2308.09583`)
- **DeepSeekMath** (`arXiv:2402.03300`)
- **Scaling Latent Reasoning via Looped Transformers** from the local archive: `C:\lora_training\archive\Scaling Latent Reasoning via Looped.txt`

See `docs/RESEARCH_NOTES.md` for how these ideas map into this project.

## Training

Dry run:

```powershell
python pipeline\train_llama32_1b_math_sft.py --dry-run --limit 8
```

Full run:

```powershell
python pipeline\train_llama32_1b_math_sft.py
```

Current defaults:

- base model: `C:\models\Llama-3.2-1B`
- max sequence length: `2048`
- LoRA rank: `32`
- LoRA alpha: `64`
- learning rate: `1.5e-5`
- batch size: `1`
- gradient accumulation: `8`
- epochs: `1`

## Secrets and GitHub Safety

API keys must be provided through environment variables:

```powershell
$env:ANTHROPIC_API_KEY="..."
$env:OPENROUTER_API_KEY="..."
```

Never commit real keys. Use `.env.example` as a template.

Before pushing, run:

```powershell
rg -n --hidden -P "sk-(?:or-v1|ant-api03)-[A-Za-z0-9_-]{20,}|(?:ANTHROPIC|OPENROUTER)_API_KEY\s*=\s*['\"][^'\"]{12,}" .
git status --short --ignored
```

Checklist: `docs/GITHUB_CHECKLIST.md`.

## Evaluation Targets

Primary:

- GSM8K
- SVAMP
- ASDiv
- MAWPS
- MATH-500

Custom validation uses distribution-shifted examples rather than a naive random split, to reduce overly optimistic in-distribution scores.
