# Harness Completion Notes: Base Output Caching

Date: 2026-06-02

## What Was Finished

The main eval harness now supports base-output caching for the core comparison
scripts:

- `pipeline/eval_base_vs_sft_fixed.py`
- `pipeline/eval_gsm8k_official_style.py`
- `pipeline/eval_svamp_math500_terminal.py`
- `pipeline/eval_mc_regression.py`

Each script accepts:

```powershell
--base-cache-dir <path>
--refresh-base-cache
```

If `--base-cache-dir` is not provided, the cache lives under:

```text
<output-dir>/base_cache/
```

## Why This Matters

The sweet-spot audit showed that base generative outputs can drift across runs,
even with deterministic decoding. Reusing a cached base output keeps adapter
comparisons paired to the same raw base evidence and avoids repeatedly spending
GPU time on identical base evals.

## Cache Key

The cache key includes the eval family, benchmark, base model path, sample limit,
prompt/scoring mode, max generation length where relevant, and the eval script
SHA-256 digest.

For the internal holdout eval, the key also includes the validation file SHA-256.

## Operational Rule

Use cached base outputs for adapter sweeps. Use `--refresh-base-cache` only when
the base model, eval file, prompt/scoring logic, generation config, or eval script
has intentionally changed.
