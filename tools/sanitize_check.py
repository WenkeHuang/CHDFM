#!/usr/bin/env python3
"""Fail if a release tree contains private paths, secrets, or data artifacts."""

from __future__ import annotations

import re
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]

TEXT_SUFFIXES = {
    ".py",
    ".sh",
    ".yaml",
    ".yml",
    ".json",
    ".toml",
    ".md",
    ".html",
    ".txt",
    ".cfg",
    ".ini",
    ".jinja",
}

IGNORED_DIR_NAMES = {
    ".git",
}

BLOCKED_DIR_NAMES = {
    "__pycache__",
    "checkpoints",
    "saves",
    "wandb",
    "logs",
    "run_logs",
    "outputs",
    "output",
    "results",
    "tmp_eval_smoke",
    "tmp_launch_logs",
    "commercial",
    "summary",
    "ablation",
}

BLOCKED_SUFFIXES = {
    ".jsonl",
    ".parquet",
    ".arrow",
    ".csv",
    ".xlsx",
    ".png",
    ".jpg",
    ".jpeg",
    ".bmp",
    ".tif",
    ".tiff",
    ".pdf",
    ".pt",
    ".pth",
    ".bin",
    ".safetensors",
    ".ckpt",
    ".log",
}

ALLOWED_ARTIFACTS = {
    "assets/CHD_FM_Overview.jpg",
    "assets/SOTA_Comparison.png",
    "assets/CHD_SOTA_Vis.png",
}

TEXT_PATTERNS = {
    "private_path": re.compile("/" + r"data1/(huangwenke|[^\s'\"`]+)"),
    "openai_style_key": re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    "wandb_key": re.compile(r"wandb_[A-Za-z0-9_-]{20,}"),
}


def iter_files() -> list[Path]:
    files: list[Path] = []
    for path in ROOT.rglob("*"):
        rel_parts = path.relative_to(ROOT).parts
        if any(part in IGNORED_DIR_NAMES for part in rel_parts):
            continue
        if any(part in BLOCKED_DIR_NAMES for part in rel_parts[:-1]):
            continue
        if path.is_file():
            files.append(path)
    return files


def main() -> int:
    errors: list[str] = []

    for path in ROOT.rglob("*"):
        rel = path.relative_to(ROOT)
        if any(part in IGNORED_DIR_NAMES for part in rel.parts):
            continue
        if path.is_dir() and path.name in BLOCKED_DIR_NAMES:
            errors.append(f"blocked directory: {rel}")

    for path in iter_files():
        rel = path.relative_to(ROOT)
        rel_posix = rel.as_posix()
        if rel_posix in ALLOWED_ARTIFACTS:
            continue
        if path.suffix.lower() in BLOCKED_SUFFIXES:
            errors.append(f"blocked data/binary artifact: {rel}")
            continue

        if path.suffix.lower() not in TEXT_SUFFIXES:
            continue

        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            errors.append(f"non-text file with unexpected suffix: {rel}")
            continue

        for name, pattern in TEXT_PATTERNS.items():
            if pattern.search(text):
                errors.append(f"{name} found in {rel}")

    if errors:
        print("Sanitize check failed:")
        for item in errors:
            print(f"  - {item}")
        return 1

    print("Sanitize check passed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
