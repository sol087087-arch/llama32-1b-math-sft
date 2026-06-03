# Dataset lineage

This repo stores pipeline code and manifests. Large generated datasets, raw corpora, API responses, and LoRA checkpoints are intentionally not committed.

## Current training dataset

Recommended train file:

```text
C:\lora_training\OLympiad\final_sft_train_math_strict_v2_plus_openrouter_agentic_v1.jsonl
```

Recommended validation file:

```text
C:\lora_training\OLympiad\final_sft_val_math_strict_v2.jsonl
```

Current merged training size: **21,361 examples**.

## Included sources

| Component | Count | Notes |
|---|---:|---|
| `final_sft_train_math_strict_v2` | 11,688 | Main verified baseline from Khan-style human-solution math + curated sources |
| `openrouter_regen_7393_v2_post_audit_clean` | 6,641 | Rewritten MATH/local examples after post-audit |
| `openrouter_new_math_core_recovered_547` | 547 | Salvaged/recovered valid examples from the first OpenRouter pass |
| `openrouter_targeted_v1_full_2549.agentic_clean` | 2,433 | Targeted underrepresented topics, verifier-clean |
| `openrouter_targeted_v1_repair_k3_264.agentic_selected` | 52 | Best selected repair candidates from flagged examples |

## Non-destructive policy

- Raw generations are kept locally.
- Flagged examples are not deleted; they are written to repair queues.
- Final training files are created as new versioned files.
- GitHub should contain code, docs, and small manifests only.

## Local artifacts intentionally excluded from Git

- `data/generated/*`
- `data/intermediate/*`
- `logs/*`
- `runs/*`
- `unsloth_compiled_cache/*`
- model checkpoints and `.safetensors`
