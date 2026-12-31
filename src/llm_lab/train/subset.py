#!/usr/bin/env python3
"""Build a small, representative training subset plus a fixed eval set, and suggest max_length.

A good subset (tip 7):
  * is a RANDOM sample, not the first N rows (files are often sorted by source, topic or length)
  * is STRATIFIED: every category keeps its share
  * comes with a FIXED held-out eval set, so every experiment is scored on the same examples
  * uses a FIXED seed, so "subset v1" is the same data tomorrow

Examples:
    # local file, no GPU, no downloads
    python train/make_subset.py --dataset train/data/sample.jsonl --fraction 0.5 --eval-size 2 \
        --stratify category --out data/subset.jsonl

    # real dataset from the HF Hub (needs `pip install datasets`)
    python train/make_subset.py --dataset HuggingFaceH4/no_robots --fraction 0.1 \
        --stratify category --eval-size 200 --out data/subset.jsonl \
        --tokenizer google/gemma-3-1b-it
"""

from __future__ import annotations

import argparse
import json
import logging
import random
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from llm_lab.cli import add_common_args, fraction, non_negative_int, setup_logging
from llm_lab.jsonl import JsonlError, read_jsonl

log = logging.getLogger(__name__)

Messages = list[dict[str, Any]]
MAX_LENGTH_CHOICES = (256, 512, 768, 1024, 1536, 2048, 4096, 8192, 10**9)


def load_rows(spec: str, split: str) -> list[dict]:
    if spec.endswith((".jsonl", ".json")):
        return read_jsonl(spec)
    from datasets import load_dataset  # only needed for Hub datasets
    return [dict(r) for r in load_dataset(spec, split=split)]


def stratified_sample(rows: list[dict], n: int, key: str | None, rng: random.Random) -> list[dict]:
    if not key:
        return rng.sample(rows, n)
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        groups[str(r.get(key))].append(r)
    picked: list[dict] = []
    for _, items in sorted(groups.items()):
        k = max(1, round(n * len(items) / len(rows)))   # keep proportions, at least 1 per group
        picked.extend(rng.sample(items, min(k, len(items))))
    rng.shuffle(picked)
    return picked[:n] if len(picked) > n else picked


def token_length_fn(tokenizer_id: str | None) -> tuple[Callable[[Messages], int], str]:
    if tokenizer_id:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(tokenizer_id)
        return lambda msgs: len(tok.apply_chat_template(msgs, tokenize=True)), "tokens"
    # ~4 characters per token for English text: fine for a first look
    return lambda msgs: sum(len(m["content"]) for m in msgs) // 4 + 4 * len(msgs), "approx tokens (chars/4)"


def pct(sorted_vals: list[int], q: float) -> int:
    return sorted_vals[min(len(sorted_vals) - 1, int(q * len(sorted_vals)))]


def suggest_max_length(p95: int) -> int:
    """Smallest standard length that covers the 95th percentile."""
    return next(c for c in MAX_LENGTH_CHOICES if c >= p95)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", default="HuggingFaceH4/no_robots")
    p.add_argument("--split", default="train")
    p.add_argument("--fraction", type=fraction, default=0.1, help="share of the (non-eval) data to keep")
    p.add_argument("--eval-size", type=non_negative_int, default=200, help="fixed held-out examples")
    p.add_argument("--stratify", default=None, help="column to keep proportions for, e.g. category")
    p.add_argument("--tokenizer", default=None, help="HF tokenizer id for exact lengths (gated for Gemma)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out", default="data/subset.jsonl")
    add_common_args(p)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    setup_logging(args.log_level)
    if args.dataset.endswith((".jsonl", ".json")) and not Path(args.dataset).is_file():
        parser.error(f"--dataset: file not found: {args.dataset}")

    rng = random.Random(args.seed)
    try:
        loaded = load_rows(args.dataset, args.split)
    except JsonlError as e:
        raise SystemExit(f"error: {e}") from None
    rows = [r for r in loaded if r.get("messages")]
    log.info("loaded %d conversations from %s", len(rows), args.dataset)
    if not rows:
        raise SystemExit(f"error: {args.dataset}: no rows with a non-empty 'messages' field "
                         f"({len(loaded)} rows read)")
    if args.stratify and not any(args.stratify in r for r in rows):
        raise SystemExit(f"error: --stratify {args.stratify}: no row has that field")

    # 1. carve out the eval set FIRST, so it never overlaps the training subset
    eval_n = min(args.eval_size, len(rows) // 5)
    eval_rows = stratified_sample(rows, eval_n, args.stratify, rng) if eval_n else []
    eval_ids = {id(r) for r in eval_rows}
    pool = [r for r in rows if id(r) not in eval_ids]

    # 2. sample the training subset from what's left
    n = max(1, int(len(pool) * args.fraction))
    subset = stratified_sample(pool, n, args.stratify, rng)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for path, data in [(out, subset), (out.with_name(out.stem + "_eval.jsonl"), eval_rows)]:
        if not data:
            continue
        with open(path, "w", encoding="utf-8") as f:
            for r in data:
                keep = {"messages": r["messages"]}
                if args.stratify:
                    keep[args.stratify] = r.get(args.stratify)
                f.write(json.dumps(keep, ensure_ascii=False) + "\n")
        log.info("wrote %6d rows -> %s", len(data), path)

    if args.stratify:
        full, sub = Counter(str(r.get(args.stratify)) for r in rows), Counter(str(r.get(args.stratify)) for r in subset)
        print(f"\n{args.stratify:<20}{'full':>8}{'subset':>8}   share full -> subset")
        for k in sorted(full):
            print(f"{k:<20}{full[k]:>8}{sub[k]:>8}   {full[k] / len(rows):6.1%} -> {sub[k] / len(subset):6.1%}")

    length, unit = token_length_fn(args.tokenizer)
    lens = sorted(length(r["messages"]) for r in subset)
    p95, mx = pct(lens, 0.95), lens[-1]
    suggestion = suggest_max_length(p95)
    print(f"\nlength ({unit}): p50={pct(lens, 0.5)}  p95={p95}  max={mx}")
    print(f"suggested --max-length {suggestion}  (covers ~95% of examples; longer ones get truncated)")
    print(f"total ~{sum(lens):,} {unit} in the subset")


if __name__ == "__main__":
    main()
