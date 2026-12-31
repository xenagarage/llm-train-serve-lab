#!/usr/bin/env python3
"""Print every run in runs/results.jsonl as a comparison table (no dependencies).

python train/compare_runs.py
python train/compare_runs.py --file /workspace/runs/results.jsonl
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from llm_lab.cli import add_common_args, setup_logging
from llm_lab.jsonl import JsonlError, read_jsonl

COLS = [
    "run",
    "script",
    "gpu",
    "precision",
    "4bit",
    "packing",
    "batch",
    "grad_accum",
    "max_length",
    "load_s",
    "train_s",
    "tokens_per_s",
    "peak_mem_GB",
    "final_loss",
]


def format_table(rows: list[dict[str, Any]]) -> list[str]:
    """One header line and one line per run. Speedup is tokens/s relative to the first row."""
    base = rows[0].get("tokens_per_s") or 0
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in COLS}
    lines = ["  ".join(c.ljust(widths[c]) for c in COLS) + "  speedup"]
    for r in rows:
        tps = r.get("tokens_per_s") or 0
        speed = f"{tps / base:.2f}x" if base and tps else "-"
        lines.append("  ".join(str(r.get(c, "")).ljust(widths[c]) for c in COLS) + f"  {speed}")
    return lines


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--file", default="runs/results.jsonl")
    add_common_args(p)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    path = Path(args.file)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run a training script first.")
    try:
        rows = read_jsonl(path)
    except JsonlError as e:
        raise SystemExit(f"error: {e}") from None
    if not rows:
        raise SystemExit(f"error: {path} has no runs yet. Run a training script first.")
    for line in format_table(rows):
        print(line)
    print("\nspeedup is relative to the first row's tokens/s.")


if __name__ == "__main__":
    main()
