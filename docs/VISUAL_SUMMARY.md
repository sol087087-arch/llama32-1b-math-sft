# Visual Summary

These figures summarize the dataset-size and composition trade-offs behind the
project's current conclusions.

## Dataset Size vs Benchmarks

![Dataset size vs benchmark deltas](figures/dataset_size_vs_benchmarks.svg)

This plot shows why "more data" was not the whole answer. The larger 50k run
improves hard/boxed math pressure, but it does not dominate the 31k run on
GSM8K, SVAMP old, or holdout.

## Benchmark Delta Heatmap

![Benchmark delta heatmap](figures/benchmark_delta_heatmap.svg)

The heatmap makes the forgetting pattern easier to see: math gains appear across
most runs, while ARC and HellaSwag begin to drop as the training pressure shifts
toward larger or harder math-heavy datasets.

## Math Gain vs General Retention

![Math gain vs general retention](figures/math_vs_general_tradeoff.svg)

This view compresses each run into two axes: average math improvement and
average general-benchmark retention. The best public story is not the largest
bubble; it is the point that gives useful math gains without pushing general
behavior too far down.

## Current Dataset Composition

![Current dataset composition](figures/current_dataset_composition.svg)

The current 21,361-example training mix is not one raw source. It combines a
verified base, rewritten OpenRouter examples, recovered examples, targeted
agentic examples, and a tiny set of selected repairs.

## Source Tables

The values come from:

- [`SWEET_SPOT_SUMMARY_20260524.md`](../eval_results/SWEET_SPOT_SUMMARY_20260524.md)
- [`FULL_EVAL_SHORT_MATH_V1_CHECKPOINTS_20260523_200847.md`](../eval_results/FULL_EVAL_SHORT_MATH_V1_CHECKPOINTS_20260523_200847.md)
- [`NIGHTLY_LEGACY_MATH_V1_REPORT_20260521_023716.md`](../eval_results/NIGHTLY_LEGACY_MATH_V1_REPORT_20260521_023716.md)
- [`NIGHTLY_SHORT_MATH_V1_REPORT_20260521_103406.md`](../eval_results/NIGHTLY_SHORT_MATH_V1_REPORT_20260521_103406.md)
- [`NIGHTLY_MIXED_CLEAN_V2_REPORT_20260521_164755.md`](../eval_results/NIGHTLY_MIXED_CLEAN_V2_REPORT_20260521_164755.md)
- [`EVAL_SHORT_MATH_V3_50K_20260522_224705.md`](../eval_results/EVAL_SHORT_MATH_V3_50K_20260522_224705.md)
- [`DATASET_LINEAGE.md`](DATASET_LINEAGE.md)

Regenerate the figures with:

```powershell
python pipeline\plot_github_story.py
```
