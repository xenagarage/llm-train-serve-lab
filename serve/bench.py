#!/usr/bin/env python3
"""Load-test any OpenAI-compatible chat endpoint (vLLM, SGLang, naive_server.py, ...).

Measures what users feel and what you pay for:
  TTFT  time to first token  (prefill + queueing)
  ITL   inter-token latency  (decode speed)
  E2E   full request time
  throughput: requests/s and output tokens/s
  goodput: requests/s that met --slo-ttft (if given)

Prompt modes (Lab 6, prefix caching):
  short          small unique prompts
  static-first   a long shared system prompt FIRST, dynamic bits last   -> cache friendly
  dynamic-first  a timestamp + user id BEFORE the same long prompt      -> cache never hits

    python serve/bench.py --concurrency 16 --requests 64
    python serve/bench.py --mode static-first  --concurrency 8 --requests 48 --label prefix-good
    python serve/bench.py --mode dynamic-first --concurrency 8 --requests 48 --label prefix-bad
    python serve/bench.py --model myadapter   # a LoRA served with --lora-modules myadapter=...
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time
from dataclasses import dataclass, field

import httpx

QUESTIONS = [
    "How do I reset my password?",
    "Can I change the billing date on my plan?",
    "Why was my card declined?",
    "How do I export my data to CSV?",
    "What is your refund policy for annual plans?",
    "How do I add a teammate to my workspace?",
    "The dashboard is loading slowly. What can I check?",
    "Can I use the API on the free tier?",
    "How do I delete my account?",
    "Where can I download my invoices?",
]

POLICY = (
    "You are the support assistant for Acme Analytics. Follow these rules strictly. "
    "Be concise and friendly. Never invent features. If you are unsure, say so and offer to escalate. "
    "Billing questions: plans renew on the signup date; annual plans are refundable within 30 days; "
    "invoices are under Settings > Billing. Account questions: admins manage seats under Settings > Team; "
    "deleting an account is permanent after 14 days. Data questions: exports are available as CSV and "
    "Parquet from any table view; the API is available on all paid plans and in read-only mode on free. "
    "Performance questions: check filters, date ranges and the number of widgets per dashboard. "
)


def system_prompt(target_tokens: int) -> str:
    reps = max(1, (target_tokens * 4) // len(POLICY))   # ~4 chars per token
    return "\n".join(f"[Section {i + 1}] {POLICY}" for i in range(reps))


def build_messages(mode: str, i: int, static: str) -> list[dict]:
    q = random.choice(QUESTIONS)
    if mode == "short":
        return [{"role": "user", "content": f"{q} (ticket {i})"}]
    dynamic = f"Current time: {time.time_ns()}. Customer id: {random.randint(10**6, 10**7)}."
    if mode == "static-first":
        return [{"role": "system", "content": static},
                {"role": "user", "content": f"{dynamic}\n{q}"}]
    # dynamic-first: the very first tokens differ on every request, so no shared prefix exists
    return [{"role": "system", "content": f"{dynamic}\n{static}"},
            {"role": "user", "content": q}]


@dataclass
class Result:
    ok: bool
    ttft: float = 0.0
    e2e: float = 0.0
    itls: list[float] = field(default_factory=list)
    out_tokens: int = 0
    error: str = ""


async def one_request(client: httpx.AsyncClient, args, messages: list[dict]) -> Result:
    body = {"model": args.model, "messages": messages, "max_tokens": args.max_tokens,
            "temperature": 0, "stream": True, "stream_options": {"include_usage": True}}
    if args.ignore_eos:
        body["ignore_eos"] = True   # vLLM extension: fixed output length, for fair comparisons
    t0 = time.perf_counter()
    first = last = None
    itls: list[float] = []
    chunks = 0
    usage_tokens = None
    try:
        async with client.stream("POST", f"{args.base_url}/chat/completions", json=body) as r:
            if r.status_code != 200:
                return Result(False, error=f"HTTP {r.status_code}: {(await r.aread())[:200]!r}")
            async for line in r.aiter_lines():
                if not line.startswith("data: ") or line == "data: [DONE]":
                    continue
                data = json.loads(line[6:])
                if data.get("usage"):
                    usage_tokens = data["usage"].get("completion_tokens")
                choices = data.get("choices") or []
                if choices and choices[0].get("delta", {}).get("content"):
                    now = time.perf_counter()
                    if first is None:
                        first = now
                    else:
                        itls.append(now - last)
                    last = now
                    chunks += 1
    except Exception as e:  # noqa: BLE001  (report, don't crash the benchmark)
        return Result(False, error=repr(e))
    end = time.perf_counter()
    if first is None:
        return Result(False, error="no tokens received")
    return Result(True, ttft=first - t0, e2e=end - t0, itls=itls, out_tokens=usage_tokens or chunks)


def pctl(vals: list[float], q: float) -> float:
    if not vals:
        return float("nan")
    vals = sorted(vals)
    return vals[min(len(vals) - 1, int(q * len(vals)))]


async def run(args) -> dict:
    static = system_prompt(args.system_tokens)
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    if not args.model:
        async with httpx.AsyncClient(headers=headers) as c:
            args.model = (await c.get(f"{args.base_url}/models")).json()["data"][0]["id"]
    print(f"model={args.model} mode={args.mode} concurrency={args.concurrency} requests={args.requests}")

    sem = asyncio.Semaphore(args.concurrency)
    limits = httpx.Limits(max_connections=args.concurrency + 4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600), limits=limits, headers=headers) as client:
        # warm-up so model load / CUDA graph capture doesn't pollute the numbers
        await one_request(client, args, build_messages(args.mode, -1, static))

        async def task(i: int) -> Result:
            async with sem:
                return await one_request(client, args, build_messages(args.mode, i, static))

        t0 = time.perf_counter()
        results = await asyncio.gather(*(task(i) for i in range(args.requests)))
        wall = time.perf_counter() - t0

    ok = [r for r in results if r.ok]
    errors = [r.error for r in results if not r.ok]
    ttft = [r.ttft for r in ok]
    itl = [x for r in ok for x in r.itls]
    e2e = [r.e2e for r in ok]
    out_tok = sum(r.out_tokens for r in ok)
    summary = {
        "label": args.label, "model": args.model, "mode": args.mode, "concurrency": args.concurrency,
        "requests_ok": len(ok), "errors": len(errors), "wall_s": round(wall, 2),
        "req_per_s": round(len(ok) / wall, 2), "out_tok_per_s": round(out_tok / wall, 1),
        "ttft_p50_ms": round(pctl(ttft, .5) * 1e3), "ttft_p99_ms": round(pctl(ttft, .99) * 1e3),
        "itl_p50_ms": round(pctl(itl, .5) * 1e3, 1), "itl_p99_ms": round(pctl(itl, .99) * 1e3, 1),
        "e2e_p50_s": round(pctl(e2e, .5), 2), "e2e_p99_s": round(pctl(e2e, .99), 2),
        "mean_out_tokens": round(statistics.mean(r.out_tokens for r in ok), 1) if ok else 0,
    }
    if args.slo_ttft:
        good = sum(1 for r in ok if r.ttft * 1e3 <= args.slo_ttft)
        summary["goodput_req_per_s"] = round(good / wall, 2)
        summary["slo_ttft_ms"] = args.slo_ttft

    print("\n" + "=" * 50)
    for k, v in summary.items():
        print(f"  {k:<20} {v}")
    if errors:
        print(f"\n  first error: {errors[0]}")
    if args.save:
        with open(args.save, "a") as f:
            f.write(json.dumps(summary) + "\n")
        print(f"\n  appended to {args.save}")
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default=None, help="defaults to the first model the server lists")
    p.add_argument("--api-key", default=None)
    p.add_argument("--mode", choices=["short", "static-first", "dynamic-first"], default="short")
    p.add_argument("--system-tokens", type=int, default=2000, help="size of the long system prompt")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--requests", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--ignore-eos", action="store_true", help="vLLM only: always generate max-tokens")
    p.add_argument("--slo-ttft", type=float, default=None, help="TTFT SLO in ms, for goodput")
    p.add_argument("--label", default="")
    p.add_argument("--save", default="serve_results.jsonl")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    random.seed(args.seed)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
