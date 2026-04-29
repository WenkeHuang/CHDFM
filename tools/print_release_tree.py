#!/usr/bin/env python3
"""Print a compact release tree for pre-push review."""

from __future__ import annotations

from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MAX_DEPTH = 4

SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
}


def walk(path: Path, depth: int = 0) -> None:
    if depth > MAX_DEPTH:
        return

    entries = sorted(
        [p for p in path.iterdir() if not (p.is_dir() and p.name in SKIP_DIRS)],
        key=lambda p: (not p.is_dir(), p.name.lower()),
    )
    for entry in entries:
        prefix = "  " * depth
        marker = "/" if entry.is_dir() else ""
        print(f"{prefix}{entry.name}{marker}")
        if entry.is_dir() and depth < MAX_DEPTH:
            walk(entry, depth + 1)


def main() -> None:
    print(f"{ROOT.name}/")
    walk(ROOT, 1)


if __name__ == "__main__":
    main()
