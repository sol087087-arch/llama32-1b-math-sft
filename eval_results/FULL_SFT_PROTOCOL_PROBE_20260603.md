# Full SFT Protocol Probe

Date: 2026-06-03

## Goal

Test the user's hypothesis that adapter-only SFT was not enough, and that a
true full-model SFT pass from the raw base can move stop-token behavior.

Base model:

```text
C:\models\Llama-3.2-1B
```

Protocol dataset:

```text
data/generated/protocol_sft_v1.jsonl
```

Dataset stats:

- rows: `37,635`
- final `Answer: \boxed{...}`: `98.00%`
- math-like rows: `99.30%`
- general sanity rows: `0.70%`

## Runs

Smoke-test run:

```text
runs/llama32_1b_math_full_sft_protocol_probe_20260603
```

- `50` full-SFT steps
- verified full-model training fits on the RTX 4070 Ti SUPER
- too undertrained for useful behavior

Main short probe:

```text
runs/llama32_1b_math_full_sft_protocol_500step_20260603
```

- `500` full-SFT steps
- `max_seq_length=1024`
- `lr=1e-5`
- optimizer: `adafactor`
- gradient checkpointing enabled
- checkpoint saves every `100` steps

Saved checkpoints:

```text
checkpoint-100
checkpoint-200
checkpoint-300
checkpoint-400
checkpoint-500
final
```

## Qualitative Smoke Result

The 500-step full-SFT final model answered the five math smoke prompts correctly
and stopped cleanly after the boxed answer:

| Prompt | Result |
|---|---|
| simple word problem | `Answer: \boxed{16}` |
| irrelevant numbers | `Answer: \boxed{15}` |
| per-unit vs total | `Answer: \boxed{19}` |
| boxed instruction | `Answer: \boxed{7}` |
| stop behavior | `Answer: \boxed{12}` |

The non-math sanity prompt still over-boxes the answer. This needs more general
sanity data or a separate release prompt policy.

## Stop Diagnostic

Diagnostic prompt appends:

```text
Answer: \boxed{16}
```

Then it reads the next-token probabilities.

| Candidate | `p(<|eot_id|>)` | rank |
|---|---:|---:|
| LoRA champion checkpoint-3937 | `~0.00225` | `4` |
| LoRA hard-sync final | `~0.00253` | `1`, but tied with byte tokens |
| full-SFT 500-step final | `0.80169` | `1` |

This is the first run where `<|eot_id|>` becomes a decisive next-token winner
after a completed boxed answer.

## Readout

The stop problem was not solved by adapter-only LoRA, even with weighted
stop-token loss. Full-model SFT from the raw base changes the behavior
qualitatively: the model now strongly chooses `<|eot_id|>` after the final boxed
math answer.

Next gates before any release:

1. run the same smoke on checkpoints `100`, `200`, `300`, `400`, `500`;
2. add or rebalance general sanity examples to prevent boxed non-math replies;
3. run GSM8K/SVAMP/MATH500 mini-evals;
4. only then decide whether to continue to a longer full-SFT run.
