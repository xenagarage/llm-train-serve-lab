"""Shared helpers for both training scripts, so the HF and Unsloth runs are directly comparable.

- the same CLI flags
- the same dataset loading
- the same SFTConfig (packing, batch, precision, checkpointing)
- the same report: load time vs train time, tokens/s, peak GPU memory

NOTE: in train_lora_unsloth.py, `import unsloth` must come before this module,
because Unsloth patches transformers/trl at import time.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path

import torch
from datasets import load_dataset
from trl import SFTConfig

DEFAULT_MODEL = "google/gemma-3-1b-it"


def build_parser(description: str) -> argparse.ArgumentParser:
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


def pick_precision(choice: str) -> str:
    """bf16 needs Ampere or newer (A100, RTX 30xx+, L4, H100). T4/P100 (Kaggle, Colab) need fp16."""
    if choice != "auto":
        return choice
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return "bf16"
    return "fp16"


def torch_dtype(precision: str) -> torch.dtype:
    return torch.bfloat16 if precision == "bf16" else torch.float16


def load_chat_dataset(spec: str, split: str = "train"):
    if spec.endswith((".jsonl", ".json")):
        ds = load_dataset("json", data_files=spec, split="train")
    else:
        ds = load_dataset(spec, split=split)
    if "messages" not in ds.column_names:
        raise ValueError(f"{spec}: expected a 'messages' column, got {ds.column_names}")
    return ds.remove_columns([c for c in ds.column_names if c != "messages"])


def run_dir(args, script: str) -> Path:
    if args.resume and not args.run_name:
        raise SystemExit("--resume needs --run-name (the same name as the run you want to continue)")
    name = args.run_name or f"{script}-{time.strftime('%Y%m%d-%H%M%S')}"
    path = Path(args.output_root) / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def has_checkpoint(path: Path) -> bool:
    return any(path.glob("checkpoint-*"))


def build_sft_config(args, out_dir: Path, precision: str, *, grad_ckpt_in_trainer: bool,
                     has_eval: bool) -> SFTConfig:
    return SFTConfig(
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


class PhaseTimer:
    """Splits wall time into phases, so download time doesn't hide inside 'training took 15 min' (tip 6)."""

    def __init__(self) -> None:
        self.phases: dict[str, float] = {}

    @contextmanager
    def phase(self, name: str):
        t0 = time.perf_counter()
        yield
        self.phases[name] = time.perf_counter() - t0


def report(timer: PhaseTimer, trainer, args, out_dir: Path, script: str, precision: str) -> None:
    tokens = getattr(trainer.state, "num_input_tokens_seen", 0) or 0
    train_s = timer.phases.get("train", 0.0)
    peak = torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
    total = torch.cuda.get_device_properties(0).total_memory / 1e9 if torch.cuda.is_available() else 0.0
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]

    result = {
        "script": script,
        "run": out_dir.name,
        "gpu": gpu,
        "model": args.model,
        "precision": precision,
        "4bit": args.load_in_4bit,
        "packing": args.packing,
        "batch": args.batch,
        "grad_accum": args.grad_accum,
        "max_length": args.max_length,
        "rank": args.rank,
        "grad_ckpt": args.grad_ckpt,
        **{f"{k}_s": round(v, 1) for k, v in timer.phases.items()},
        "steps": trainer.state.global_step,
        "tokens": tokens,
        "tokens_per_s": round(tokens / train_s) if train_s else None,
        "peak_mem_GB": round(peak, 2),
        "gpu_mem_GB": round(total, 1),
        "final_loss": round(losses[-1], 4) if losses else None,
    }

    print("\n" + "=" * 60 + f"\nRUN REPORT  {out_dir.name}\n" + "=" * 60)
    for k, v in result.items():
        print(f"  {k:<14} {v}")
    if total and peak / total < 0.5:
        print(f"\n  hint: only {peak / total:.0%} of GPU memory used. Try a bigger --batch (tip 3)"
              + (" or drop --load-in-4bit (tip 5)." if args.load_in_4bit else "."))
    load_share = timer.phases.get("load", 0) / max(sum(timer.phases.values()), 1e-9)
    if load_share > 0.25:
        print(f"  hint: {load_share:.0%} of wall time was model loading/downloading. "
              "Set HF_HOME to a persistent volume (tip 6).")

    with open(Path(args.output_root) / "results.jsonl", "a") as f:
        f.write(json.dumps(result) + "\n")
    print(f"\n  appended to {Path(args.output_root) / 'results.jsonl'}  (compare runs: python train/compare_runs.py)")
