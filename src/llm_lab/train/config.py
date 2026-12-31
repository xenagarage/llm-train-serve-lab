"""Run configuration shared by both training commands: precision, run directory and the SFTConfig.

torch and trl are imported inside the functions that need them. That keeps this module
importable on a machine without a GPU stack, and it lets the Unsloth command import
`unsloth` before transformers and trl, which Unsloth requires because it patches them
at import time.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any


def pick_precision(choice: str) -> str:
    """bf16 needs Ampere or newer (A100, RTX 30xx+, L4, H100). T4/P100 (Kaggle, Colab) need fp16."""
    if choice != "auto":
        return choice
    import torch

    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return "bf16"
    return "fp16"


def torch_dtype(precision: str) -> Any:
    import torch

    return torch.bfloat16 if precision == "bf16" else torch.float16


def run_dir(args: argparse.Namespace, script: str) -> Path:
    if args.resume and not args.run_name:
        raise SystemExit("--resume needs --run-name (the same name as the run you want to continue)")
    name = args.run_name or f"{script}-{time.strftime('%Y%m%d-%H%M%S')}"
    path = Path(args.output_root) / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def has_checkpoint(path: Path) -> bool:
    return any(path.glob("checkpoint-*"))


def sft_kwargs(args: argparse.Namespace, out_dir: Path, precision: str, *, grad_ckpt_in_trainer: bool,
               has_eval: bool) -> dict[str, Any]:
    """The keyword arguments both commands pass to trl.SFTConfig."""
    return dict(
        output_dir=str(out_dir),
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="linear",
        warmup_steps=5,
        optim="adamw_torch_fused" if not args.load_in_4bit else "adamw_8bit",
        bf16=precision == "bf16",
        fp16=precision == "fp16",
        max_length=args.max_length,
        packing=args.packing,
        gradient_checkpointing=grad_ckpt_in_trainer,
        logging_steps=5,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=2,
        eval_strategy="steps" if has_eval else "no",
        eval_steps=args.save_steps if has_eval else None,
        include_num_input_tokens_seen=True,
        report_to="none",
        seed=args.seed,
    )


def build_sft_config(args: argparse.Namespace, out_dir: Path, precision: str, *, grad_ckpt_in_trainer: bool,
                     has_eval: bool) -> Any:
    from trl import SFTConfig

    return SFTConfig(**sft_kwargs(args, out_dir, precision, grad_ckpt_in_trainer=grad_ckpt_in_trainer,
                                  has_eval=has_eval))
