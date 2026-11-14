#!/usr/bin/env python3
"""Print every run in runs/results.jsonl as a comparison table (no dependencies).

    python train/compare_runs.py
    python train/compare_runs.py --file /workspace/runs/results.jsonl
"""

import argparse
import json
from pathlib import Path

COLS = ["run", "script", "gpu", "precision", "4bit", "packing", "batch", "grad_accum", "max_length",
        "load_s", "train_s", "tokens_per_s", "peak_mem_GB", "final_loss"]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--file", default="runs/results.jsonl")
    args = p.parse_args()
    path = Path(args.file)
    if not path.exists():
        raise SystemExit(f"{path} not found. Run a training script first.")
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    base = rows[0].get("tokens_per_s") or 0
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in COLS}
    print("  ".join(c.ljust(widths[c]) for c in COLS) + "  speedup")
    for r in rows:
        tps = r.get("tokens_per_s") or 0
        speed = f"{tps / base:.2f}x" if base and tps else "-"
        print("  ".join(str(r.get(c, "")).ljust(widths[c]) for c in COLS) + f"  {speed}")
    print("\nspeedup is relative to the first row's tokens/s.")


if __name__ == "__main__":
    main()
