#!/usr/bin/env python3
"""Small helpers for reusing base-model eval outputs.

The cache key intentionally includes the benchmark config and script digest,
because generative base outputs drift when prompts, scoring code, tokenizer/model
state, or generation settings change.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path
from typing import Any


def _json_dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cache_key(payload: dict[str, Any]) -> str:
    return hashlib.sha256(_json_dumps(payload).encode("utf-8")).hexdigest()[:24]


def cache_paths(cache_dir: str | Path, family: str, key: str) -> tuple[Path, Path]:
    root = Path(cache_dir) / family
    return root / f"{key}.jsonl", root / f"{key}.meta.json"


def load_jsonl_count(path: str | Path, correct_field: str = "correct") -> int:
    correct = 0
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            correct += int(bool(row.get(correct_field)))
    return correct


def load_mc_jsonl_counts(path: str | Path) -> tuple[int, int]:
    raw_correct = 0
    norm_correct = 0
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            raw_correct += int(bool(row.get("raw_correct")))
            norm_correct += int(bool(row.get("norm_correct")))
    return raw_correct, norm_correct


def restore_cached_output(cache_path: str | Path, out_path: str | Path) -> None:
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(cache_path, out_path)


def save_cached_output(out_path: str | Path, cache_path: str | Path, meta_path: str | Path, meta: dict[str, Any]) -> None:
    Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(out_path, cache_path)
    Path(meta_path).write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
