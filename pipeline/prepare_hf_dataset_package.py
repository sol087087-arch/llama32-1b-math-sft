#!/usr/bin/env python3
"""Prepare a Hugging Face dataset repository folder for reproducibility.

This script stages local JSONL datasets into a clean folder with a dataset card
and a machine-readable manifest. It does not upload anything by itself.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from dataclasses import dataclass
from pathlib import Path


PROJECT = Path(r"C:\lora_training\math_professor_sft")
OLYMPIAD = Path(r"C:\lora_training\OLympiad")
DEFAULT_OUTPUT = Path(r"C:\tmp\llama32-1b-math-sft-data")


@dataclass(frozen=True)
class SourceGroup:
    name: str
    root: Path
    pattern: str
    role: str
    license_note: str


GROUPS = [
    SourceGroup(
        name="final_and_legacy",
        root=OLYMPIAD,
        pattern="*.jsonl",
        role="Local train/validation/final/legacy experiment datasets used across the project.",
        license_note=(
            "Mixed local SFT artifacts. Some files are derived from Khan-style "
            "human-solution math and local MATH/olympiad sources; review upstream "
            "terms before making a public dataset release."
        ),
    ),
    SourceGroup(
        name="generated",
        root=PROJECT / "data" / "generated",
        pattern="*.jsonl",
        role="Teacher/OpenRouter outputs, audit outputs, synthetic repair data, and release-polish data.",
        license_note=(
            "Generated or transformed project artifacts. Some rows preserve "
            "source metadata and may trace back to non-generated seeds."
        ),
    ),
    SourceGroup(
        name="intermediate",
        root=PROJECT / "data" / "intermediate",
        pattern="*.jsonl",
        role="Queues, candidate sets, repair queues, and reproducibility intermediates.",
        license_note=(
            "Intermediate artifacts may contain raw source problems/solutions and "
            "source_path metadata. Treat as restricted until source rights are reviewed."
        ),
    ),
]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def count_jsonl(path: Path) -> int:
    with path.open("rb") as handle:
        return sum(1 for line in handle if line.strip())


def copy_group(group: SourceGroup, output: Path) -> list[dict]:
    rows: list[dict] = []
    if not group.root.exists():
        return rows
    destination_root = output / group.name
    destination_root.mkdir(parents=True, exist_ok=True)
    for source in sorted(group.root.glob(group.pattern)):
        if not source.is_file():
            continue
        destination = destination_root / source.name
        shutil.copy2(source, destination)
        rows.append(
            {
                "group": group.name,
                "file": f"{group.name}/{source.name}",
                "source_path": str(source),
                "bytes": source.stat().st_size,
                "mb": round(source.stat().st_size / (1024 * 1024), 4),
                "records": count_jsonl(source),
                "sha256": sha256_file(source),
                "role": group.role,
                "license_note": group.license_note,
            }
        )
    return rows


def write_manifest(output: Path, rows: list[dict]) -> None:
    manifest_json = output / "manifest.json"
    manifest_csv = output / "manifest.csv"
    manifest_json.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    with manifest_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()) if rows else [])
        writer.writeheader()
        writer.writerows(rows)


def write_readme(output: Path, rows: list[dict]) -> None:
    total_bytes = sum(row["bytes"] for row in rows)
    total_records = sum(row["records"] for row in rows)
    by_group: dict[str, dict[str, int | float]] = {}
    for row in rows:
        group = by_group.setdefault(row["group"], {"files": 0, "records": 0, "bytes": 0})
        group["files"] += 1
        group["records"] += row["records"]
        group["bytes"] += row["bytes"]

    lines = [
        "---",
        "language:",
        "- en",
        "task_categories:",
        "- text-generation",
        "tags:",
        "- math-sft",
        "- curated-data",
        "- reproducibility",
        "- llama-3.2",
        "license: other",
        "---",
        "",
        "# Llama 3.2 1B Math-SFT Reproducibility Data",
        "",
        "This dataset repository is intended to make the `llama32-1b-math-sft`",
        "experiment auditable and reproducible.",
        "",
        "It includes local train/validation variants, generated/teacher outputs,",
        "repair datasets, release-polish data, and intermediate queues used to",
        "construct the SFT mixtures described in the GitHub repository.",
        "",
        "## Important Source Note",
        "",
        "The math core is not simply synthetic data. A dominant part of the useful",
        "math mix is human-derived and curated, including Khan-style mathematics",
        "with existing human solutions reformatted for chat SFT. Teacher/OpenRouter",
        "passes were used mainly for rewriting, answer-format normalization,",
        "targeted repair, and small amounts of diversifying non-core chatter.",
        "",
        "Because some files may contain human-derived source material or metadata",
        "that traces back to upstream corpora, this repository should remain private",
        "or restricted until upstream redistribution terms are reviewed.",
        "",
        "## Contents",
        "",
        f"- Files: {len(rows)}",
        f"- Records: {total_records:,}",
        f"- Total size: {total_bytes / (1024 * 1024):.2f} MiB",
        "",
        "| Group | Files | Records | Size MiB | Meaning |",
        "|---|---:|---:|---:|---|",
    ]
    group_notes = {group.name: group.role for group in GROUPS}
    for group_name, stats in sorted(by_group.items()):
        lines.append(
            f"| `{group_name}` | {stats['files']} | {stats['records']:,} | "
            f"{stats['bytes'] / (1024 * 1024):.2f} | {group_notes.get(group_name, '')} |"
        )
    lines.extend(
        [
            "",
            "## Manifest",
            "",
            "`manifest.json` and `manifest.csv` list every file, record count,",
            "byte size, SHA-256 hash, local source path, role, and license note.",
            "",
            "## Recommended Training Files",
            "",
            "- `final_and_legacy/final_sft_train_math_strict_v2_plus_openrouter_agentic_v1.jsonl`",
            "- `final_and_legacy/final_sft_val_math_strict_v2.jsonl`",
            "- `final_and_legacy/final_sft_train_benchmark_core_v2_plus_repair_plus_legacy_math_plus_short_math_v1.jsonl`",
            "- `final_and_legacy/final_sft_train_benchmark_core_v2_plus_repair_plus_legacy_math_plus_short_math_v2_50k_candidate.jsonl`",
            "- `generated/release_polish_sft_v1.jsonl`",
            "",
            "## Public Release Caution",
            "",
            "For a public Hugging Face dataset release, prefer a smaller curated subset",
            "or publish manifests plus scripts for files whose upstream redistribution",
            "terms are unclear. The full package is best treated as a private",
            "reproducibility archive unless rights are explicitly confirmed.",
            "",
        ]
    )
    (output / "README.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    output = Path(args.output)
    if output.exists():
        if not args.overwrite:
            raise SystemExit(f"Output exists: {output}. Use --overwrite to rebuild it.")
        shutil.rmtree(output)
    output.mkdir(parents=True)

    rows: list[dict] = []
    for group in GROUPS:
        rows.extend(copy_group(group, output))
    if not rows:
        raise RuntimeError("No dataset files were staged.")
    write_manifest(output, rows)
    write_readme(output, rows)

    total_mb = sum(row["bytes"] for row in rows) / (1024 * 1024)
    print(f"Prepared {len(rows)} files, {sum(row['records'] for row in rows):,} records, {total_mb:.2f} MiB")
    print(f"Output: {output}")


if __name__ == "__main__":
    main()
