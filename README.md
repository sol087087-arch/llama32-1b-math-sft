# Math Reasoning SFT for a 1B Model

This project is a small-model math reasoning experiment built around one
question:

> Can a mostly raw Llama 3.2 1B model become meaningfully better at math without
> collapsing its general reasoning behavior?

The short answer from the experiments so far is: yes, but only up to a point.
The best result did not come from the largest dataset. It came from a curated
mid-size dataset, careful answer formatting, raw-output preservation, and a
lot of uncomfortable eval debugging.

The selected champion checkpoint improved the raw base on several math evals:
SVAMP old reached `0.170 -> 0.380` (`+21.0 pp`) in the 100-sample checkpoint
mini-eval and `0.177 -> 0.353` (`+17.7 pp`) in the larger 300-sample full eval.
GSM8K improved `0.053 -> 0.117`, MATH500 old improved `0.038 -> 0.052`, and an
internal held-out math set improved `0.011 -> 0.067`, while MMLU stayed flat at
`0.315`.

## What This Repository Is

This is not a model release and not a dataset dump. It is the training and
evaluation pipeline used to build and audit compact math SFT adapters for
Llama 3.2 1B. The training objective is supervised fine-tuning; the saved local
artifact is a PEFT/LoRA adapter unless it is explicitly merged into the base
model for release.

The project contains:

- dataset preparation scripts;
- synthetic data generation and repair pipelines;
- local verification filters;
- SFT training scripts;
- benchmark eval scripts;
- reports documenting what improved, what regressed, and what went wrong.

Large generated datasets, raw API outputs, logs, and checkpoints are intentionally
kept out of Git. The repo is meant to preserve the method and the evidence trail,
not every local artifact.

## Why This Exists

Small models are easy to overfit and easy to fool yourself with.

Early in the project, some numbers looked promising until raw generations showed
that the eval harness was partly measuring formatting and extraction artifacts.
That changed the shape of the work. The project became less about chasing a
leaderboard number and more about building a disciplined loop:

```text
curriculum seeds
  -> paraphrase / de-canonicalize
  -> teacher solution generation
  -> local filtering + dedup
  -> verifier / repair loop
  -> compact SFT
  -> paired base-vs-adapter eval
  -> raw-output audit
```

The core rule became simple:

> No accuracy claim without the raw model outputs that produced it.

## Data Sources and Lineage

The training data is not "just synthetic math." The core math distribution is
human-derived and curated: the dominant share of the working mix came from
Khan-style mathematics with existing human solutions, reformatted into the chat
SFT format instead of copied as a raw corpus. Local MATH/olympiad-style examples
are used as harder seeds. Teacher/OpenRouter passes were used mainly for
rewriting, answer-format normalization, targeted repair, and small amounts of
diversifying non-core chatter, not as the main source of mathematical substance.

Current recommended training mix:

| Component | Count | Role |
|---|---:|---|
| strict v2 base | 11,688 | Verified baseline from Khan-style human-solution math and curated sources |
| OpenRouter regen clean | 6,641 | Rewritten local/MATH examples after audit |
| recovered first-pass examples | 547 | Salvaged valid examples from an earlier OpenRouter pass |
| targeted agentic clean | 2,433 | Underrepresented topics, verifier-clean |
| selected repair examples | 52 | Best repair candidates from flagged examples |
| **Total** | **21,361** | Current recommended training file |

See [DATASET_LINEAGE.md](docs/DATASET_LINEAGE.md) for the current manifest.

A private Hugging Face reproducibility archive was also prepared for the large
JSONL files that should not live in GitHub. See
[HF_DATASET_RELEASE.md](docs/HF_DATASET_RELEASE.md).

## Research Ideas Reflected Here

The pipeline was shaped by a practical reading of:

- Agentic Systems as Boosting Weak Reasoning Models;
- MetaMath;
- Rejection Sampling Fine-Tuning;
- WizardMath;
- DeepSeekMath;
- local notes on looped/refinement-style reasoning.

The translation into this project is deliberately modest: for a 1B model, short
and checkable reasoning is preferred over long chain-of-thought. Most accepted
answers are kept to a few steps and a clear final answer.

See [RESEARCH_NOTES.md](docs/RESEARCH_NOTES.md).

## What Happened

The first compact benchmark-aligned dataset had about 7,936 accepted examples.
It improved GSM8K-style arithmetic, but exposed several weaknesses:

- the model sometimes kept doing extra arithmetic after reaching the answer;
- boxed-answer formatting did not automatically mean robust math;
- SVAMP-style word problems revealed irrelevant-number failures;
- MMLU, ARC-Challenge, and HellaSwag showed small but real general-regression
  signals.

That led to targeted repair data, shorter answer discipline, stricter filtering,
and larger dataset variants.

The important discovery was that more data was not monotonically better.

## Main Result: The Trade-Off

The clearest comparison is between the `short_math_v1` checkpoint family and the
larger `short_math_v3_50k_clean` run.

| Candidate | GSM8K | SVAMP Old | SVAMP Boxed | MATH500 | Holdout | MMLU | ARC | HellaSwag | Readout |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Base | 0.053 | 0.177 | 0.193 | 0.038 | 0.011 | 0.315 | 0.375 | 0.500 | Paired base reference |
| v1 checkpoint-3750 | 0.107 | 0.337 | 0.213 | 0.044 | 0.056 | 0.315 | 0.335 | 0.500 | Balanced fallback |
| v1 checkpoint-3937 | 0.117 | 0.353 | 0.173 | 0.052 | 0.067 | 0.315 | 0.345 | 0.495 | Main champion |
| v3 final 50k | 0.077 | 0.313 | 0.280 | 0.080 | 0.037 | 0.315 | 0.335 | 0.480 | Hard/boxed specialist |

Interpretation:

- `short_math_v1` around 31k examples gives the best general math-reasoning
  balance.
- `v1 checkpoint-3937` is the current main champion for GSM8K, SVAMP old, and
  internal holdout.
- `v1 checkpoint-3750` is the safer fallback if preserving HellaSwag exactly is
  more important than maximum math gain.
- `v3 final 50k` is better on MATH500 and boxed-style prompts, but it weakens
  word-problem behavior and general robustness.

The lesson is not "train on more math." The lesson is "curate the pressure."

See [SWEET_SPOT_SUMMARY_20260524.md](eval_results/SWEET_SPOT_SUMMARY_20260524.md)
and [FULL_EVAL_SHORT_MATH_V1_CHECKPOINTS_20260523_200847.md](eval_results/FULL_EVAL_SHORT_MATH_V1_CHECKPOINTS_20260523_200847.md).

## Visual Summary

![Dataset size vs benchmark deltas](docs/figures/dataset_size_vs_benchmarks.svg)

![Math gain vs general retention](docs/figures/math_vs_general_tradeoff.svg)

More figures are available in [VISUAL_SUMMARY.md](docs/VISUAL_SUMMARY.md), including
the benchmark heatmap and current dataset-composition chart.

## What Regressed

There is real forgetting pressure.

For the current main champion, `v1 checkpoint-3937`:

| Benchmark | Base | Adapter | Delta |
|---|---:|---:|---:|
| MMLU norm | 0.315 | 0.315 | +0.000 |
| ARC-Challenge norm | 0.375 | 0.345 | -0.030 |
| HellaSwag norm | 0.500 | 0.495 | -0.005 |

For the larger 50k variant, HellaSwag drops more:

| Benchmark | Delta |
|---|---:|
| ARC-Challenge norm | -0.040 |
| HellaSwag norm | -0.020 |

This is small, but it matters. The model is only 1B parameters, and math-heavy
SFT can change its general-choice preferences even when math improves.

## Eval Lessons

The eval harness itself became part of the research.

Base runs were repeated many times across adapters and benchmarks. Later audits
showed that generative math evals can drift across runs even with deterministic
decoding. MCQ likelihood evals were much more stable.

Observed same-config base spread:

| Eval family | Spread |
|---|---:|
| ARC-Challenge norm 200 | 0.000 |
| HellaSwag norm 200 | 0.000 |
| MMLU norm 200 | 0.005 |
| GSM8K 300 | 0.013 |
| GSM8K 100 | 0.040 |
| SVAMP old 300 | 0.013 |
| MATH500 500 | 0.008 |

The repo now includes base-output caching helpers so adapter sweeps can reuse
paired base evidence instead of rerunning the base model unnecessarily.

See [HARNESS_COMPLETION_NOTES_2026-06-02.md](docs/HARNESS_COMPLETION_NOTES_2026-06-02.md).

## Current Recommendation

The current best public story is:

1. Treat `v1 checkpoint-3937` as the main champion.
2. Keep `v1 checkpoint-3750` as the balanced fallback.
3. Do not continue `v3 50k` as-is.
4. Build the next dataset as `v4_balanced`: start from the v1 core and add only
   selected hard/boxed examples.
5. Keep general-regression evals in the loop from the beginning.

The project is valuable because the result is not only a better adapter. The
result is a map of where a tiny model improves, where it forgets, and how easy
it is to fool yourself without raw outputs.

## Repository Map

| Path | Purpose |
|---|---|
| `pipeline/` | Data prep, generation, verification, training, and eval scripts |
| `docs/` | Dataset lineage, research notes, postmortems, GitHub checklist |
| `reports/` | Training-loss summaries and charts |
| `eval_results/` | Small summary reports and selected eval metadata |
| `data/`, `runs/`, `logs/` | Local generated artifacts, intentionally excluded from Git |

Technical training and command notes from the working project README are kept in
[PIPELINE_README.md](docs/PIPELINE_README.md).

## Reproducibility Notes

This repository does not include model weights, API outputs, or large JSONL
datasets. To reproduce the full pipeline, you need local access to:

- the base Llama 3.2 1B model;
- the generated/curated training JSONL files;
- cached benchmark datasets;
- GPU hardware capable of loading and evaluating the model;
- API keys for generation steps that use external teacher models.

All public claims should point back to raw eval outputs or summary files listed
in [EVIDENCE_INDEX.md](docs/EVIDENCE_INDEX.md).

The intended Hugging Face release is documented in
[HF_RELEASE_PLAN.md](docs/HF_RELEASE_PLAN.md), with a draft champion model card
in [hf/champion-adapter/README.md](hf/champion-adapter/README.md). Before upload,
the selected SFT adapter should be smoke-tested qualitatively and may be merged
into the base model if licensing/storage constraints allow it.
