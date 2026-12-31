"""The command-line flags shared by both training commands, so their runs are directly comparable."""

from __future__ import annotations

import argparse
import os
from collections.abc import Sequence
from pathlib import Path

from llm_lab.cli import add_common_args, positive_float, positive_int, probability

DEFAULT_MODEL = "google/gemma-3-1b-it"


def build_parser(description: str | None) -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument(
        "--data", default="data/subset.jsonl", help="local .jsonl with a 'messages' column, or a HF dataset id"
    )
    p.add_argument("--eval-data", default=None, help="optional held-out .jsonl (see make_subset.py)")
    p.add_argument("--run-name", default=None, help="defaults to <script>-<timestamp>")
    p.add_argument(
        "--output-root",
        default=os.environ.get("RUNS_DIR", "runs"),
        help="put this on a persistent volume, e.g. /workspace/runs",
    )
    # speed knobs (training/notes/03-training-speed.md)
    p.add_argument("--max-length", type=positive_int, default=1024, help="tip 4: cap to what the data needs")
    p.add_argument("--batch", type=positive_int, default=4, help="tip 3: per-device batch size")
    p.add_argument("--grad-accum", type=positive_int, default=4)
    p.add_argument("--packing", action=argparse.BooleanOptionalAction, default=True, help="tip 2")
    p.add_argument("--load-in-4bit", action="store_true", help="QLoRA. tip 5: only if bf16 doesn't fit")
    p.add_argument(
        "--grad-ckpt",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="saves memory, costs speed; turn off on big GPUs if memory allows",
    )
    p.add_argument("--precision", choices=["auto", "bf16", "fp16"], default="auto")
    # training length
    p.add_argument("--epochs", type=positive_float, default=1.0)
    p.add_argument("--max-steps", type=int, default=-1, help="overrides --epochs when > 0")
    p.add_argument("--lr", type=positive_float, default=2e-4)
    # LoRA
    p.add_argument("--rank", type=positive_int, default=16)
    p.add_argument("--alpha", type=positive_int, default=None, help="defaults to rank")
    p.add_argument("--dropout", type=probability, default=0.0)
    # checkpointing (training/notes/01-compute-options.md#saving-checkpoints-often)
    p.add_argument("--save-steps", type=positive_int, default=50)
    p.add_argument("--resume", action="store_true", help="continue from the latest checkpoint in the run dir")
    p.add_argument("--seed", type=int, default=3407)
    add_common_args(p)
    return p


def is_local_file_spec(spec: str) -> bool:
    """A data argument that names a local file. Anything else is treated as a Hugging Face dataset id."""
    return spec.endswith((".jsonl", ".json"))


def parse_args(parser: argparse.ArgumentParser, argv: Sequence[str] | None) -> argparse.Namespace:
    """Parse and cross-check the flags. Problems end the command with exit code 2 before any model loads."""
    args = parser.parse_args(argv)
    if args.max_steps == 0 or args.max_steps < -1:
        parser.error("--max-steps must be a positive step count, or -1 to train for --epochs")
    if args.resume and not args.run_name:
        parser.error("--resume needs --run-name (the same name as the run you want to continue)")
    for flag, spec in (("--data", args.data), ("--eval-data", args.eval_data)):
        if spec and is_local_file_spec(spec) and not Path(spec).is_file():
            hint = " Build it with train/make_subset.py." if flag == "--data" else ""
            parser.error(f"{flag}: file not found: {spec}.{hint}")
    return args
