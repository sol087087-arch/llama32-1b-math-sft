# Release-Polish Fix

The champion checkpoint has benchmark evidence worth publishing, but the first qualitative smoke test showed release-blocking behavior: it sometimes continues after the final answer, contradicts itself after a correct intermediate result, mishandles irrelevant numbers, and drifts on a non-math sanity prompt.

This should be fixed with a small targeted SFT pass, not by changing the benchmark story or relying on hidden inference wrappers.

## What to Train

Use a small release-polish dataset that reinforces:

- stop immediately after the final answer;
- final answer line exactly `Answer: \boxed{...}`;
- use only relevant numbers in word problems;
- no second solution after a boxed answer;
- short non-math responses without invented arithmetic.

The builder is:

```powershell
python pipeline\build_release_polish_dataset.py --overwrite
```

Default output:

```text
data/generated/release_polish_sft_v1.jsonl
```

The generated JSONL is intentionally ignored by git because it is a local training artifact. The script itself is tracked so the set can be regenerated.

## How to Train Safely

Do not use the main training script with `--resume-from` for this pass. That script writes into the parent directory of the resumed checkpoint.

Use the safe release-polish trainer instead:

```powershell
$env:PYTHONPATH='C:\lora_training\lora_env\Lib\site-packages'
$env:PYTHONIOENCODING='utf-8'
python pipeline\train_release_polish_adapter.py --epochs 0.45 --lr 5e-6
```

This writes a fresh run under:

```text
runs/llama32_1b_math_sft_release_polish_YYYYMMDD_HHMMSS/final
```

Recommended first-pass settings:

- learning rate: `5e-6`;
- epochs: `0.35` to `0.6`;
- batch size: `1`;
- gradient accumulation: `8`;
- max sequence length: `2048`.

## Gate Before Hugging Face

After training, run:

```powershell
$env:PYTHONPATH='C:\lora_training\lora_env\Lib\site-packages'
$env:PYTHONIOENCODING='utf-8'
python pipeline\qualitative_smoke_eval.py --adapter runs\llama32_1b_math_sft_release_polish_YYYYMMDD_HHMMSS\final
```

Only merge and upload to Hugging Face if the smoke report passes:

- arithmetic answers are correct on the six prompts;
- no completion continues after the boxed answer;
- irrelevant numbers are ignored;
- non-math response is coherent and short.

Then run the lightweight benchmark checks again, at minimum SVAMP old, GSM8K, MATH500 old, ARC, HellaSwag, and MMLU, so the polish pass does not erase the public benchmark gains.

## Release Positioning

If the polish pass works, publish it as a small math-SFT base/checkpoint candidate derived from a weak Llama-3.2-1B base. The honest claim is:

- strongest observed improvement: SVAMP old `+21.0 pp` on the original mini-eval and `+17.7 pp` on the later full eval;
- gains came primarily from dataset cleanliness, balance, and answer-format discipline;
- evaluation was done on plain local weights under strict conditions, without tools, retries, self-consistency, or hidden answer repair.

