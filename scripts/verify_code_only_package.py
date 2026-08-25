#!/usr/bin/env python
"""Perform static submission checks without importing Torch or loading models."""

from __future__ import annotations

import ast
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
REQUIRED = (
    "README.md",
    "requirements.txt",
    "pyproject.toml",
    "configs/paper_protocol.json",
    "docs/PROTOCOL.md",
    "docs/COMMANDS.md",
    "docs/OUTPUTS.md",
    "scripts/run_caa.py",
    "scripts/run_angular.py",
    "scripts/run_caa_gradient_projection.py",
    "scripts/run_angular_gradient_axis.py",
    "scripts/run_gradient_alignment.py",
    "scripts/run_heldout_gradient_alignment.py",
    "scripts/run_rank_generation_proxy.py",
    "scripts/summarize_rank_generation_proxy.py",
)
GENERATED_SUFFIXES = {
    ".csv",
    ".jsonl",
    ".npz",
    ".f32",
    ".pt",
    ".pth",
    ".png",
    ".pdf",
    ".svg",
}
IGNORED_DIRECTORIES = {".git", ".venv", "__pycache__", ".pytest_cache"}


def files() -> list[Path]:
    return [
        path
        for path in ROOT.rglob("*")
        if path.is_file() and not IGNORED_DIRECTORIES.intersection(path.parts)
    ]


def main() -> None:
    missing = [relative for relative in REQUIRED if not (ROOT / relative).is_file()]
    if missing:
        raise SystemExit(f"Missing required files: {missing}")

    all_files = files()
    generated = [
        str(path.relative_to(ROOT))
        for path in all_files
        if path.suffix.lower() in GENERATED_SUFFIXES
    ]
    if generated:
        raise SystemExit(f"Generated result files are present: {generated}")

    for path in all_files:
        if path.suffix == ".py":
            ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    protocol = json.loads(
        (ROOT / "configs/paper_protocol.json").read_text(encoding="utf-8")
    )
    if protocol["persona_dataset"]["files"] != 26:
        raise SystemExit("Protocol manifest does not specify 26 persona files")

    print(
        json.dumps(
            {
                "status": "PASS",
                "files_checked": len(all_files),
                "python_files_parsed": sum(path.suffix == ".py" for path in all_files),
                "generated_result_files": 0,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
