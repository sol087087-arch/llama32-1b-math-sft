# Stop-Token Sync Results

Date: 2026-06-03

## Goal

Test whether release-blocking continuation after `Answer: \boxed{...}` can be
fixed by a small continuation pass from the champion adapter:

```text
runs/llama32_1b_math_sft_20260521_103239/checkpoint-3937
```

## What Was Applied

1. Built a stop-specialist polish dataset:

```text
data/generated/release_polish_stop_token_v2.jsonl
```

Stats:

- rows: `1,400`
- median length: `104`
- p90 length: `172`
- repeated deterministic boxed-answer stop drills
- short non-math sanity examples without boxed answers
- small repair-data quota only

2. Added weighted `<|eot_id|>` loss support to the safe trainer:

```text
pipeline/train_release_polish_adapter.py --eot-loss-weight
```

3. Ran three continuation probes from `checkpoint-3937`:

| Run | Path | Settings | Result |
|---|---|---|---|
| stop-v2 ordinary SFT | `runs/llama32_1b_math_sft_stop_token_v2_20260603` | `lr=1e-5`, `120` steps | did not stop; repeated/byte tails |
| weighted stop SFT | `runs/llama32_1b_math_sft_stop_token_weighted_20260603` | `lr=8e-6`, `80` steps, `eot_loss_weight=50` | `<|eot_id|>` improved only slightly |
| hard-sync stop SFT | `runs/llama32_1b_math_sft_stop_token_hardsync_20260603` | `lr=5e-5`, `40` steps, `eot_loss_weight=500` | still did not stop; byte tails remained |

## Diagnostic Readout

The diagnostic prompt appends a completed final answer:

```text
Answer: \boxed{16}
```

Then it compares next-token probabilities.

| Candidate | `p(<|eot_id|>)` | rank `<|eot_id|>` | Readout |
|---|---:|---:|---|
| champion checkpoint-3937 | `0.00225` | `4` | junk tokens slightly beat stop |
| stop-v2 ordinary best range | `~0.00235` | often `1` | rank improved, but tied with byte tokens |
| weighted stop best range | `~0.00244` | often `1` | still tied with byte tokens |
| hard-sync final | `0.00253` | `1` | still tied with byte tokens; generation keeps going |

The key issue is not only rank. The stop token does not become a strong,
separated winner. Many byte/replacement tokens remain at essentially the same
probability, so greedy generation can still choose junk after the boxed answer.

## Smoke Readout

Hard-sync checkpoints produce correct short math more often, but they still
emit tails such as replacement characters, `);\r\r\r`, and other byte artifacts
after the boxed answer.

Example from hard-sync checkpoint-40:

```text
Answer: \boxed{16}��������������������������
```

## Conclusion

The stop problem is partly data-caused and partly model/adapter-limited.

- The old v1 data really did teach continuation after boxed answers:
  `18,099 / 31,491` rows had tail text after the last `\boxed{...}`.
- The v4/stop-polish data fixes that data issue almost entirely.
- However, LoRA continuation on this 1B base did not make `<|eot_id|>` a
  decisive next-token winner.

Do not publish these stop-sync probes as Hugging Face release weights.

## Practical Next Options

1. For a pure-weights release, train a merged/full SFT variant where `lm_head`
   and special-token behavior can move more directly.
2. For an adapter release, publish the benchmarked champion honestly as a
   research adapter and document a recommended stop-after-boxed generation
   wrapper.
3. If continuing with LoRA only, try a new adapter configuration that includes
   `lm_head`/token embeddings in trainable modules, then repeat this diagnostic.
