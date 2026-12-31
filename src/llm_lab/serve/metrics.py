"""Latency and throughput metrics for a set of benchmark requests.

TTFT  time to first token  (prefill + queueing)
ITL   inter-token latency  (decode speed)
E2E   full request time
throughput: requests/s and output tokens/s
goodput: requests/s that met the TTFT SLO (if one is given)
"""

from __future__ import annotations

import argparse
import statistics
from dataclasses import dataclass, field
from typing import Any


@dataclass
class Result:
    ok: bool
    ttft: float = 0.0
    e2e: float = 0.0
    itls: list[float] = field(default_factory=list)
    out_tokens: int = 0
    error: str = ""


def pctl(vals: list[float], q: float) -> float:
    """Nearest-rank percentile: the value at index int(q * n) of the sorted list. NaN for an empty list."""
    if not vals:
        return float("nan")
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(q * len(vals)))]


def summarize(results: list[Result], wall: float, args: argparse.Namespace) -> dict[str, Any]:
    """One results record for a finished run. `wall` is the wall time of the measured requests in seconds."""
    ok = [r for r in results if r.ok]
    errors = [r.error for r in results if not r.ok]
    ttft = [r.ttft for r in ok]
    itl = [x for r in ok for x in r.itls]
    e2e = [r.e2e for r in ok]
    out_tok = sum(r.out_tokens for r in ok)
    summary = {
        "label": args.label,
        "model": args.model,
        "mode": args.mode,
        "concurrency": args.concurrency,
        "requests_ok": len(ok),
        "errors": len(errors),
        "wall_s": round(wall, 2),
        "req_per_s": round(len(ok) / wall, 2),
        "out_tok_per_s": round(out_tok / wall, 1),
        "ttft_p50_ms": round(pctl(ttft, 0.5) * 1e3),
        "ttft_p99_ms": round(pctl(ttft, 0.99) * 1e3),
        "itl_p50_ms": round(pctl(itl, 0.5) * 1e3, 1),
        "itl_p99_ms": round(pctl(itl, 0.99) * 1e3, 1),
        "e2e_p50_s": round(pctl(e2e, 0.5), 2),
        "e2e_p99_s": round(pctl(e2e, 0.99), 2),
        "mean_out_tokens": round(statistics.mean(r.out_tokens for r in ok), 1) if ok else 0,
    }
    if args.slo_ttft:
        good = sum(1 for r in ok if r.ttft * 1e3 <= args.slo_ttft)
        summary["goodput_req_per_s"] = round(good / wall, 2)
        summary["slo_ttft_ms"] = args.slo_ttft
    return summary
