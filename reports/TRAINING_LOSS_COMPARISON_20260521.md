# Training Loss Comparison

Loss is useful as a dataset/optimization diagnostic, not as a direct benchmark score.
Lower loss often means the dataset is easier or more predictable, not necessarily better reasoning.

| Run | Points | Final Epoch | First Avg | Last Avg | Delta | Final Train Loss | Runtime | Samples/s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| legacy_math_22k | 279 | 1.000 | 1.0055 | 0.7766 | -0.2288 | 0.8007 | 2536s | 8.812 |
| short_math_31k | 393 | 1.000 | 1.0229 | 0.7927 | -0.2302 | 0.8231 | 3670s | 8.580 |
| mixed_clean_39k | 486 | 1.000 | 0.9914 | 0.7648 | -0.2266 | 0.8012 | 4918s | 7.918 |

## Files
- CSV: `C:\lora_training\math_professor_sft\reports\training_loss_curves_20260521.csv`
- JSON: `C:\lora_training\math_professor_sft\reports\training_loss_summary_20260521.json`
- Plot: `C:\lora_training\math_professor_sft\reports\training_loss_curves_20260521.png`

## Interpretation Guide
- `legacy_math_22k` is the compact competition-math merge that improved clean holdout and preserved general evals.
- `short_math_31k` added strong short-math pressure; it improved SVAMP and MATH500, but ARC regressed.
- `mixed_clean_39k` is designed to test whether extra clean math plus a small replay layer keeps math gains while reducing general regression.
- If two runs have similar final loss, prefer the one with better eval balance, not lower loss alone.