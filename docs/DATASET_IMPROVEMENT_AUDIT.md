# Dataset Improvement Audit

Current sweet-spot dataset:

```text
C:\lora_training\OLympiad\final_sft_train_benchmark_core_v2_plus_repair_plus_legacy_math_plus_short_math_v1.jsonl
```

## Current Findings

- Current rows: `31,491`
- Deterministically terminal-normalized rows: `29,130`
- Rows requiring review/API/manual repair: `2,361`
- Exact MATH500 `unique_id` overlap in current v1: `0`
- Exact MATH500 `unique_id` overlap in 50k candidate pool: `0`

The issue is not lack of boxes. The current dataset already has `\boxed{...}`
somewhere in `92.49%` of rows. The issue is terminal protocol:

- final line contains `\boxed{...}`: `89.33%`
- final line starts with `Answer:` and contains `\boxed{...}`: `36.13%`
- final line contains boxed answer without `Answer:` marker: `53.20%`

After deterministic normalization:

- rows: `29,130`
- `Answer:`/`Conclusion:` terminal marker: `100%`
- final line `Answer: \boxed{...}`: `99.60%`
- final line `Conclusion: ...`: `0.40%`

## Review Queue

The `2,361` rows that should not be blindly rewritten are concentrated in:

| Source | Count |
|---|---:|
| `legacy_math_train_11k_no_current_overlap_v1` | 1,764 |
| `math_problems_100k_short_filtered_v1` | 257 |
| `hf_olympiad_new_hard_seasoning_v1` | 206 |
| `local_olympiad_hard_seasoning_v1` | 121 |
| `training_data_v3_short_filtered_v1` | 13 |

Main topics in the review queue:

| Topic | Count |
|---|---:|
| `algebra` | 763 |
| `geometry` | 605 |
| `number_theory` | 360 |
| `precalculus` | 338 |
| `competition_math` | 209 |
| `counting_statistics` | 75 |

This is the right place for a cheap API or manual pass. The easy rows should stay deterministic.

## MATH500-Style Additions

MATH500 subject mix:

| Subject | Count |
|---|---:|
| Algebra | 124 |
| Intermediate Algebra | 97 |
| Prealgebra | 82 |
| Number Theory | 62 |
| Precalculus | 56 |
| Geometry | 41 |
| Counting & Probability | 38 |

The selector builds a small non-duplicate MATH500-style addition slice from the
50k candidate pool without using exact MATH500 examples.

Generated local artifact:

```text
data/generated/math500_style_terminal_additions_v1.jsonl
```

Current selection:

- rows: `3,344`
- final line `Answer: \boxed{...}`: `100%`
- exact MATH500 `unique_id` overlap: `0`

Selected by topic:

| Topic | Count |
|---|---:|
| `algebra` | 1,768 |
| `number_theory` | 496 |
| `precalculus` | 448 |
| `geometry` | 328 |
| `counting_statistics` | 304 |

Prealgebra was not filled from the 50k candidate pool because there were not
enough preferred-source non-duplicate rows. Do not fill that quota with dirty
legacy rows just to match MATH500 proportions.

## Recommendation

Build the next training candidate as:

1. deterministic terminal-normalized v1 rows;
2. reviewed/fixed subset of the `2,361` review rows, only if quality is clear;
3. the `3,344` MATH500-style terminal additions;
4. optional small Khan answer-only slice for stop discipline, if smoke still fails.

Avoid jumping to 100k+ rows. The previous 50k experiment improved hard/boxed
behavior but weakened word-problem and general robustness.

