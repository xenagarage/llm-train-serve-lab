"""The command-line flags shared by both training commands, so their runs are directly comparable."""

from __future__ import annotations

import argparse
import os

DEFAULT_MODEL = "google/gemma-3-1b-it"


def build_parser(description: str | None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--data", default="data/subset.jsonl",
                   help="local .jsonl with a 'messages' column, or a HF dataset id")
    p.add_argument("--eval-data", default=None, help="optional held-out .jsonl (see make_subset.py)")
    p.add_argument("--run-name", default=None, help="defaults to <script>-<timestamp>")
    p.add_argument("--output-root", default=os.environ.get("RUNS_DIR", "runs"),
                   help="put this on a persistent volume, e.g. /workspace/runs")
    # speed knobs (training/notes/03-training-speed.md)
    p.add_argument("--max-length", type=int, default=1024, help="tip 4: cap to what the data needs")
    p.add_argument("--batch", type=int, default=4, help="tip 3: per-device batch size")
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--packing", action=argparse.BooleanOptionalAction, default=True, help="tip 2")
    p.add_argument("--load-in-4bit", action="store_true", help="QLoRA. tip 5: only if bf16 doesn't fit")
    p.add_argument("--grad-ckpt", action=argparse.BooleanOptionalAction, default=True,
                   help="saves memory, costs speed; turn off on big GPUs if memory allows")
    p.add_argument("--precision", choices=["auto", "bf16", "fp16"], default="auto")
    # training length
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--max-steps", type=int, default=-1, help="overrides --epochs when > 0")
    p.add_argument("--lr", type=float, default=2e-4)
    # LoRA
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--alpha", type=int, default=None, help="defaults to rank")
    p.add_argument("--dropout", type=float, default=0.0)
    # checkpointing (training/notes/01-compute-options.md#saving-checkpoints-often)
    p.add_argument("--save-steps", type=int, default=50)
    p.add_argument("--resume", action="store_true", help="continue from the latest checkpoint in the run dir")
    p.add_argument("--seed", type=int, default=3407)
    return p
