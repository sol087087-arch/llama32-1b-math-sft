# Hugging Face Dataset Archive

Private dataset archive:

```text
https://huggingface.co/datasets/NecroMOnk/llama32-1b-math-sft-data
```

This archive was created to make the math-SFT experiments reproducible without
putting large JSONL files into GitHub.

## Uploaded Contents

- Repository type: Hugging Face `dataset`
- Visibility at upload time: `private`
- Files staged locally: `136` JSONL/data-card/manifest files
- Files visible on Hub after upload: `140` including Hub metadata
- JSONL records in staged package: `807,011`
- Staged size: `1084.16 MiB`

The uploaded package includes:

- `final_and_legacy/`: local train, validation, final, DPO, RAG, and legacy experiment JSONL files from `C:\lora_training\OLympiad`;
- `generated/`: teacher/OpenRouter outputs, audit outputs, synthetic repair data, and release-polish data;
- `intermediate/`: queues, candidate sets, repair queues, and source-tracing intermediates;
- `manifest.json` and `manifest.csv`: file-level record counts, byte sizes, SHA-256 hashes, original local paths, roles, and license notes;
- `README.md`: dataset card with source-lineage and redistribution caveats.

## Why Private First

The archive intentionally starts private because several files are human-derived
or source-derived. The useful math core is largely Khan-style/human-solution
math reformatted for SFT, while teacher/OpenRouter data was used for rewriting,
normalization, repair, and diversification.

Before making a public dataset release, review upstream redistribution terms and
consider publishing a smaller curated subset plus manifests/scripts for files
whose source rights are unclear.

## Rebuild Command

```powershell
python pipeline\prepare_hf_dataset_package.py --overwrite
```

Default local output:

```text
C:\tmp\llama32-1b-math-sft-data
```

