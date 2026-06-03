# V4 Probe Smoke Summary

Date: 2026-06-03

## Setup

- Starting adapter: `runs/llama32_1b_math_sft_20260521_103239/checkpoint-3937`
- Dataset: `data/generated/v4_terminal_balanced_train.jsonl`
- Probe output: `runs/llama32_1b_math_sft_v4_probe_from_3937_20260603`
- Training steps: `200`
- Save interval: `25`
- Learning rate: `3e-6`
- Effective batch: `8`
- Smoke eval: `pipeline/qualitative_smoke_eval.py`
- No `--truncate-after-boxed`; this tests raw weight behavior.

Saved probe checkpoints:

```text
checkpoint-25
checkpoint-50
checkpoint-75
checkpoint-100
checkpoint-125
checkpoint-150
checkpoint-175
checkpoint-200
final
```

## Smoke Grid

| Candidate | Math Smoke Correct | Repeated `Answer:` Count | Bad Tail After Boxed | Non-Math Loop | JSON |
|---|---:|---:|---:|---:|---|
| v4 checkpoint-25 | 3/5 | 33 | 5/6 | 1 | `qualitative_smoke_champion_20260603_121853.json` |
| v4 checkpoint-50 | 3/5 | 48 | 6/6 | 1 | `qualitative_smoke_champion_20260603_121928.json` |
| v4 checkpoint-75 | 5/5 | 56 | 6/6 | 1 | `qualitative_smoke_champion_20260603_122003.json` |
| v4 checkpoint-100 | 5/5 | 65 | 6/6 | 1 | `qualitative_smoke_champion_20260603_122043.json` |
| v4 checkpoint-125 | 4/5 | 61 | 6/6 | 1 | `qualitative_smoke_champion_20260603_122118.json` |
| v4 checkpoint-150 | 4/5 | 66 | 6/6 | 1 | `qualitative_smoke_champion_20260603_122153.json` |
| v4 checkpoint-175 | 4/5 | 61 | 6/6 | 1 | `qualitative_smoke_champion_20260603_122228.json` |
| v4 checkpoint-200 | 4/5 | 63 | 6/6 | 1 | `qualitative_smoke_champion_20260603_122301.json` |
| v4 final | 4/5 | 63 | 6/6 | 1 | `qualitative_smoke_champion_20260603_122336.json` |
| champion checkpoint-3937 | 5/5 | 1 | 4/6 | 1 | `qualitative_smoke_champion_20260603_122429.json` |

## Readout

The v4 probe did not fix release-blocking stop behavior. Checkpoints
`75` and `100` solve the five arithmetic smoke prompts, but every v4 probe
checkpoint still emits text after a boxed answer and tends to repeat the final
answer line.

The original `checkpoint-3937` remains the better raw adapter overall for now:
it solves the same math smoke prompts with far fewer repeated `Answer:` markers,
but it also fails the release gate because it continues after final answers and
loops on the non-math prompt.

## Next Move

Do not publish the v4 probe as the Hugging Face model. Use it as evidence that
terminal formatting alone in a broad continuation dataset is not enough.

The next fix should be smaller and more targeted:

1. Train from `checkpoint-3937`, not from a v4 probe checkpoint.
2. Use a tiny stop-specialist set with examples ending immediately after
   `Answer: \boxed{...}`.
3. Include short non-math sanity examples that do not use boxed answers.
4. Save every `10-25` steps and smoke-test very early checkpoints.
5. Keep benchmark eval separate from stop-behavior smoke eval.
