#!/usr/bin/env python3
"""Rough GPU memory estimator for LoRA / QLoRA / full fine-tuning and for serving.

No dependencies; runs on a laptop. The numbers are estimates (about +/-30%).
The real answer comes from torch.cuda.max_memory_allocated(), which the
training scripts print at the end of every run.

Examples:
    python tools/vram_estimator.py --model gemma-3-4b --mode qlora --gpu T4
    python tools/vram_estimator.py --model gemma-3-12b --mode lora --batch 8 --seq 2048 --gpu H100
    python tools/vram_estimator.py --model gemma-3-12b --mode serve --seq 8192 --batch 32 --gpu H100
    python tools/vram_estimator.py --params 7 --mode lora --gpu 4090
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass, field

from llm_lab.cli import add_common_args, positive_float, positive_int, setup_logging

GB = 1e9


@dataclass
class Arch:
    params_b: float  # total parameters, billions
    layers: int
    hidden: int
    kv_heads: int
    head_dim: int
    vocab: int
    sliding_window: int | None = None  # local attention window (Gemma 3: 1024)
    global_every: int = 1  # 1 global-attention layer every N layers


# Text-model configs (from the HF config.json files). Gemma 3 uses a 5:1 local:global
# attention pattern with a 1024-token sliding window, which shrinks the KV cache.
PRESETS: dict[str, Arch] = {
    "gemma-3-1b": Arch(1.0, 26, 1152, 1, 256, 262_144, 1024, 6),
    "gemma-3-4b": Arch(3.9, 34, 2560, 4, 256, 262_144, 1024, 6),
    "gemma-3-12b": Arch(12.2, 48, 3840, 8, 256, 262_144, 1024, 6),
    "gemma-3-27b": Arch(27.4, 62, 5376, 16, 128, 262_144, 1024, 6),
}

GPUS: dict[str, float] = {
    "T4": 16,
    "P100": 16,
    "V100": 16,
    "L4": 24,
    "A10": 24,
    "3090": 24,
    "4090": 24,
    "5090": 32,
    "A6000": 48,
    "L40S": 48,
    "A100-40": 40,
    "A100": 80,
    "H100": 80,
    "H200": 141,
    "B200": 180,
}

BYTES = {"fp32": 4.0, "bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "int8": 1.0, "int4": 0.55}


def generic_arch(params_b: float, vocab: int) -> Arch:
    """Guess a shape for an unknown model from its parameter count (params ~ 12*L*h^2)."""
    layers = 32 if params_b < 20 else 64
    hidden = int(((params_b * GB) / (12 * layers)) ** 0.5 / 128) * 128
    hidden = max(hidden, 1024)
    return Arch(params_b, layers, hidden, max(hidden // 128 // 4, 1), 128, vocab)


def lora_trainable_params(a: Arch, rank: int) -> float:
    # LoRA on q,k,v,o,gate,up,down adds rank*(in+out) per matrix.
    # With MLP width ~4h this is about rank * 22h per layer.
    return a.layers * rank * 22 * a.hidden


def activations_bytes(a: Arch, batch: int, seq: int, ckpt: bool, act_bytes: float) -> float:
    tokens = batch * seq
    per_layer_full = tokens * a.hidden * act_bytes * 20  # heuristic, flash attention
    if ckpt:
        # keep one hidden state per layer + one layer's full working set
        return a.layers * tokens * a.hidden * act_bytes + per_layer_full
    return a.layers * per_layer_full


def logits_bytes(a: Arch, batch: int, seq: int, chunked: bool) -> float:
    full = batch * seq * a.vocab * 4.0 * 2  # fp32 logits + their gradient
    return full / 8 if chunked else full  # Unsloth computes the loss in chunks


def kv_cache_bytes(a: Arch, seq: int, batch: int, kv_bytes: float, use_window: bool) -> float:
    per_token_layer = 2 * a.kv_heads * a.head_dim * kv_bytes
    if use_window and a.sliding_window:
        n_global = a.layers // a.global_every
        n_local = a.layers - n_global
        tokens = n_global * seq + n_local * min(seq, a.sliding_window)
    else:
        tokens = a.layers * seq
    return per_token_layer * tokens * batch


def fmt(b: float) -> str:
    return f"{b / GB:7.2f} GB"


@dataclass
class Estimate:
    """One memory estimate: labelled rows in bytes, plus plain-text notes."""

    name: str
    mode: str
    rows: list[tuple[str, float]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    @property
    def total(self) -> float:
        return sum(b for _, b in self.rows)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", choices=sorted(PRESETS), help="known architecture preset")
    p.add_argument("--params", type=positive_float, help="parameter count in billions (for models without a preset)")
    p.add_argument("--vocab", type=positive_int, default=128_000, help="vocab size when using --params")
    p.add_argument("--mode", choices=["lora", "qlora", "full", "serve"], default="lora")
    p.add_argument(
        "--precision",
        choices=list(BYTES),
        default=None,
        help="weight precision (default: bf16; serve may use fp8/int4)",
    )
    p.add_argument("--kv-precision", choices=["bf16", "fp8"], default="bf16", help="serve mode KV cache")
    p.add_argument("--batch", type=positive_int, default=4, help="per-device batch (serve: concurrent sequences)")
    p.add_argument(
        "--seq", type=positive_int, default=2048, help="sequence length (serve: context length per sequence)"
    )
    p.add_argument("--rank", type=positive_int, default=16, help="LoRA rank")
    p.add_argument("--no-ckpt", action="store_true", help="disable gradient checkpointing")
    p.add_argument("--unsloth", action="store_true", help="assume Unsloth's chunked cross-entropy")
    p.add_argument("--gpu", choices=sorted(GPUS), help="compare against this GPU's memory")
    add_common_args(p)
    return p


def estimate(args: argparse.Namespace) -> Estimate:
    """Build the memory rows for one model and mode. Needs --model or --params to be set."""
    a = PRESETS[args.model] if args.model else generic_arch(args.params, args.vocab)
    est = Estimate(name=args.model or f"{args.params}B (generic shape guess)", mode=args.mode)
    rows, notes = est.rows, est.notes
    n = a.params_b * GB
    embed = a.vocab * a.hidden  # embedding table (tied with lm_head in Gemma)

    if args.mode == "serve":
        prec = args.precision or "bf16"
        rows.append((f"weights ({prec})", n * BYTES[prec]))
        kv_b = BYTES[args.kv_precision]
        kv = kv_cache_bytes(a, args.seq, args.batch, kv_b, use_window=True)
        kv_naive = kv_cache_bytes(a, args.seq, args.batch, kv_b, use_window=False)
        rows.append((f"KV cache ({args.batch} seqs x {args.seq} tok, {args.kv_precision})", kv))
        rows.append(("runtime overhead (CUDA ctx, activations, graphs)", 2 * GB))
        if a.sliding_window and kv_naive > kv * 1.05:
            notes.append(f"KV cache without sliding-window savings would be {fmt(kv_naive).strip()}.")
        notes.append(
            "vLLM pre-allocates ~90% of VRAM and fills whatever weights leave free with KV cache; "
            "more free memory = more concurrent users."
        )
    else:
        act_dtype = 2.0
        if args.mode == "full":
            rows.append(("weights bf16 + grads bf16 + Adam fp32 (16 B/param)", n * 16))
        else:
            if args.mode == "qlora":
                rows.append(("base weights 4-bit (embeddings kept bf16)", (n - embed) * 0.55 + embed * 2))
                notes.append(
                    f"Embeddings are {embed / GB:.2f}B params ({embed / n:.0%} of the model) "
                    "and stay in 16-bit; big-vocab models gain less from 4-bit."
                )
            else:
                prec = args.precision or "bf16"
                rows.append((f"base weights ({prec}, frozen)", n * BYTES[prec]))
            t = lora_trainable_params(a, args.rank)
            rows.append((f"LoRA r={args.rank}: {t / 1e6:.0f}M trainable x 16 B (w+grad+Adam)", t * 16))
        ckpt = not args.no_ckpt
        rows.append(
            (
                f"activations (batch {args.batch} x seq {args.seq}, ckpt={'on' if ckpt else 'off'})",
                activations_bytes(a, args.batch, args.seq, ckpt, act_dtype),
            )
        )
        lg = logits_bytes(a, args.batch, args.seq, args.unsloth)
        rows.append((f"logits + grad (vocab {a.vocab:,}{', chunked' if args.unsloth else ''})", lg))
        rows.append(("CUDA context / fragmentation", 1.5 * GB))
        if a.vocab > 200_000 and not args.unsloth:
            notes.append("Large vocab: logits are a big chunk. Try --unsloth to see chunked cross-entropy savings.")
    return est


def gpu_verdict(total: float, gpu: str, mode: str) -> tuple[str, list[str]]:
    """Compare a total (bytes) with one GPU. Returns the verdict line and any follow-up notes."""
    cap = GPUS[gpu] * GB
    ratio = total / cap
    verdict = "fits comfortably" if ratio < 0.75 else "fits, but tight" if ratio < 0.95 else "probably OOM"
    line = f"  {gpu} ({GPUS[gpu]:.0f} GB): {ratio:.0%} used -> {verdict}"
    notes: list[str] = []
    if ratio >= 0.95 and mode != "serve":
        notes.append(
            "To fit: lower --batch (raise grad accumulation), lower --seq, use --mode qlora, "
            "keep gradient checkpointing on, or use Unsloth."
        )
    elif ratio < 0.5 and mode != "serve":
        notes.append(
            "Lots of headroom: raise --batch for more throughput (tip 3)"
            + (", or switch to plain bf16 LoRA, which is faster (tip 5)." if mode == "qlora" else ".")
        )
    return line, notes


def render(est: Estimate, gpu: str | None) -> str:
    """Format an estimate as the text table the command prints."""
    total = est.total
    lines = [f"\nModel: {est.name}  |  mode: {est.mode}\n" + "-" * 72]
    lines.extend(f"  {label:<58}{fmt(b)}" for label, b in est.rows)
    lines.append("-" * 72 + f"\n  {'TOTAL (estimate, +/-30%)':<58}{fmt(total)}")
    notes = list(est.notes)
    if gpu:
        line, extra = gpu_verdict(total, gpu, est.mode)
        lines.append(line)
        notes.extend(extra)
    lines.extend(f"  note: {note}" for note in notes)
    lines.append("")
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> None:
    p = build_parser()
    args = p.parse_args(argv)
    setup_logging(args.log_level)
    if not args.model and not args.params:
        p.error("pass --model or --params")
    if args.model and args.params:
        p.error("pass only one of --model and --params")
    print(render(estimate(args), args.gpu))


if __name__ == "__main__":
    main()
