"""The report both training commands print and append to results.jsonl.

It splits load time from train time and records tokens/s and peak GPU memory, so two
runs can be compared line by line.
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class PhaseTimer:
    """Splits wall time into phases, so download time doesn't hide inside 'training took 15 min' (tip 6)."""

    def __init__(self) -> None:
        self.phases: dict[str, float] = {}

    @contextmanager
    def phase(self, name: str) -> Generator[None]:
        t0 = time.perf_counter()
        yield
        self.phases[name] = time.perf_counter() - t0


@dataclass
class GpuStats:
    peak_gb: float  # peak memory allocated by torch since the last reset
    total_gb: float  # memory of device 0
    name: str


def gpu_stats() -> GpuStats:
    import torch

    if not torch.cuda.is_available():
        return GpuStats(0.0, 0.0, "cpu")
    return GpuStats(
        torch.cuda.max_memory_allocated() / 1e9,
        torch.cuda.get_device_properties(0).total_memory / 1e9,
        torch.cuda.get_device_name(0),
    )


def build_result(
    phases: dict[str, float],
    trainer: Any,
    args: argparse.Namespace,
    run_name: str,
    script: str,
    precision: str,
    gpu: GpuStats,
) -> dict[str, Any]:
    """One results.jsonl record. `trainer` only needs a `.state` like transformers' TrainerState."""
    tokens = getattr(trainer.state, "num_input_tokens_seen", 0) or 0
    train_s = phases.get("train", 0.0)
    losses = [h["loss"] for h in trainer.state.log_history if "loss" in h]
    return {
        "script": script,
        "run": run_name,
        "gpu": gpu.name,
        "model": args.model,
        "precision": precision,
        "4bit": args.load_in_4bit,
        "packing": args.packing,
        "batch": args.batch,
        "grad_accum": args.grad_accum,
        "max_length": args.max_length,
        "rank": args.rank,
        "grad_ckpt": args.grad_ckpt,
        **{f"{k}_s": round(v, 1) for k, v in phases.items()},
        "steps": trainer.state.global_step,
        "tokens": tokens,
        "tokens_per_s": round(tokens / train_s) if train_s else None,
        "peak_mem_GB": round(gpu.peak_gb, 2),
        "gpu_mem_GB": round(gpu.total_gb, 1),
        "final_loss": round(losses[-1], 4) if losses else None,
    }


def hints(phases: dict[str, float], gpu: GpuStats, load_in_4bit: bool) -> list[str]:
    """Advice lines derived from the measurements: unused GPU memory and time lost to loading."""
    out: list[str] = []
    if gpu.total_gb and gpu.peak_gb / gpu.total_gb < 0.5:
        out.append(
            f"\n  hint: only {gpu.peak_gb / gpu.total_gb:.0%} of GPU memory used. Try a bigger --batch (tip 3)"
            + (" or drop --load-in-4bit (tip 5)." if load_in_4bit else ".")
        )
    load_share = phases.get("load", 0) / max(sum(phases.values()), 1e-9)
    if load_share > 0.25:
        out.append(
            f"  hint: {load_share:.0%} of wall time was model loading/downloading. "
            "Set HF_HOME to a persistent volume (tip 6)."
        )
    return out


def report(
    timer: PhaseTimer, trainer: Any, args: argparse.Namespace, out_dir: Path, script: str, precision: str
) -> dict[str, Any]:
    """Print the run report, append it to <output-root>/results.jsonl and return the record."""
    gpu = gpu_stats()
    result = build_result(timer.phases, trainer, args, out_dir.name, script, precision, gpu)

    print("\n" + "=" * 60 + f"\nRUN REPORT  {out_dir.name}\n" + "=" * 60)
    for k, v in result.items():
        print(f"  {k:<14} {v}")
    for line in hints(timer.phases, gpu, args.load_in_4bit):
        print(line)

    results_path = Path(args.output_root) / "results.jsonl"
    with open(results_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(result) + "\n")
    print(f"\n  appended to {results_path}  (compare runs: python train/compare_runs.py)")
    return result
