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
import time
from collections.abc import Sequence
from typing import Any

import httpx

from llm_lab.serve.metrics import Result, summarize
from llm_lab.serve.prompts import MODES, Message, build_messages, system_prompt


async def one_request(client: httpx.AsyncClient, args: argparse.Namespace, messages: list[Message]) -> Result:
    """Send one streaming chat request and time its first token, token gaps and total duration."""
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


async def first_model_id(base_url: str, headers: dict[str, str]) -> str:
    """Ask the server which models it serves and return the first id."""
    async with httpx.AsyncClient(headers=headers) as c:
        return (await c.get(f"{base_url}/models")).json()["data"][0]["id"]


async def run(args: argparse.Namespace) -> dict[str, Any]:
    rng = random.Random(args.seed)
    static = system_prompt(args.system_tokens)
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    if not args.model:
        args.model = await first_model_id(args.base_url, headers)
    print(f"model={args.model} mode={args.mode} concurrency={args.concurrency} requests={args.requests}")

    sem = asyncio.Semaphore(args.concurrency)
    limits = httpx.Limits(max_connections=args.concurrency + 4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600), limits=limits, headers=headers) as client:
        # warm-up so model load / CUDA graph capture doesn't pollute the numbers
        await one_request(client, args, build_messages(args.mode, -1, static, rng))

        async def task(i: int) -> Result:
            async with sem:
                return await one_request(client, args, build_messages(args.mode, i, static, rng))

        t0 = time.perf_counter()
        results = await asyncio.gather(*(task(i) for i in range(args.requests)))
        wall = time.perf_counter() - t0

    summary = summarize(results, wall, args)
    errors = [r.error for r in results if not r.ok]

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


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--base-url", default="http://localhost:8000/v1")
    p.add_argument("--model", default=None, help="defaults to the first model the server lists")
    p.add_argument("--api-key", default=None)
    p.add_argument("--mode", choices=list(MODES), default="short")
    p.add_argument("--system-tokens", type=int, default=2000, help="size of the long system prompt")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--requests", type=int, default=32)
    p.add_argument("--max-tokens", type=int, default=128)
    p.add_argument("--ignore-eos", action="store_true", help="vLLM only: always generate max-tokens")
    p.add_argument("--slo-ttft", type=float, default=None, help="TTFT SLO in ms, for goodput")
    p.add_argument("--label", default="")
    p.add_argument("--save", default="serve_results.jsonl")
    p.add_argument("--seed", type=int, default=0)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
