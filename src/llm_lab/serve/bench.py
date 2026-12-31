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

Environment: BENCH_BASE_URL and BENCH_API_KEY set the defaults of --base-url and --api-key.
Measured requests are never retried, because a retry would hide the latency being measured.
Only the model lookup that runs before the benchmark is retried.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import random
import time
from collections.abc import Awaitable, Callable, Sequence
from typing import Any

import httpx

from llm_lab.cli import add_common_args, http_url, positive_float, positive_int, setup_logging
from llm_lab.serve.metrics import Result, summarize
from llm_lab.serve.prompts import MODES, Message, build_messages, system_prompt

DEFAULT_BASE_URL = "http://localhost:8000/v1"
BASE_URL_ENV = "BENCH_BASE_URL"
API_KEY_ENV = "BENCH_API_KEY"
LOOKUP_TRIES = 3
LOOKUP_TIMEOUT_S = 10.0

log = logging.getLogger(__name__)


class BenchError(RuntimeError):
    """The benchmark could not run or produced nothing to measure."""


def _is_local(base_url: str) -> bool:
    host = httpx.URL(base_url).host
    return host in ("localhost", "127.0.0.1", "::1")


async def one_request(client: httpx.AsyncClient, args: argparse.Namespace, messages: list[Message]) -> Result:
    """Send one streaming chat request and time its first token, token gaps and total duration."""
    body = {
        "model": args.model,
        "messages": messages,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.ignore_eos:
        body["ignore_eos"] = True  # vLLM extension: fixed output length, for fair comparisons
    t0 = time.perf_counter()
    first: float | None = None
    last: float | None = None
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
                    if first is None or last is None:
                        first = now
                    else:
                        itls.append(now - last)
                    last = now
                    chunks += 1
    except Exception as e:  # any failure becomes a failed result; one bad request must not stop the run
        return Result(False, error=repr(e))
    end = time.perf_counter()
    if first is None:
        return Result(False, error="no tokens received")
    return Result(True, ttft=first - t0, e2e=end - t0, itls=itls, out_tokens=usage_tokens or chunks)


async def first_model_id(
    base_url: str,
    headers: dict[str, str],
    *,
    tries: int = LOOKUP_TRIES,
    timeout: float = LOOKUP_TIMEOUT_S,
    sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> str:
    """Ask the server which models it serves and return the first id.

    Network errors and HTTP 5xx are retried up to `tries` times with a pause of 1 s, 2 s, ...
    Anything else (HTTP 4xx, an unexpected reply) fails at once. Raises BenchError.
    """
    url = f"{base_url}/models"
    problem = ""
    async with httpx.AsyncClient(headers=headers, timeout=httpx.Timeout(timeout)) as c:
        for attempt in range(1, tries + 1):
            try:
                r = await c.get(url)
            except httpx.HTTPError as e:
                problem = repr(e)
            else:
                if r.status_code < 500:
                    return _model_id_from(r, url)
                problem = f"HTTP {r.status_code}"
            if attempt < tries:
                log.warning("model lookup %s failed (%s), try %d of %d", url, problem, attempt, tries)
                await sleep(float(attempt))
    raise BenchError(
        f"could not list models at {url} after {tries} tries: {problem}. "
        "Is the server running? Pass --model to skip the lookup."
    )


def _model_id_from(r: httpx.Response, url: str) -> str:
    if r.status_code != 200:
        raise BenchError(f"model lookup {url} returned HTTP {r.status_code}: {r.text[:200]!r}")
    try:
        return str(r.json()["data"][0]["id"])
    except (ValueError, KeyError, IndexError, TypeError):
        raise BenchError(f"model lookup {url} returned no model list: {r.text[:200]!r}") from None


async def run(args: argparse.Namespace) -> dict[str, Any]:
    rng = random.Random(args.seed)
    static = system_prompt(args.system_tokens)
    headers = {"Authorization": f"Bearer {args.api_key}"} if args.api_key else {}
    if args.api_key and args.base_url.startswith("http://") and not _is_local(args.base_url):
        log.warning("the API key is sent over plain http to %s; use https outside a trusted network", args.base_url)
    if not args.model:
        args.model = await first_model_id(args.base_url, headers, tries=args.lookup_tries)
    log.info("model=%s mode=%s concurrency=%d requests=%d", args.model, args.mode, args.concurrency, args.requests)

    sem = asyncio.Semaphore(args.concurrency)
    limits = httpx.Limits(max_connections=args.concurrency + 4)
    async with httpx.AsyncClient(timeout=httpx.Timeout(args.timeout), limits=limits, headers=headers) as client:
        # warm-up so model load / CUDA graph capture doesn't pollute the numbers
        await one_request(client, args, build_messages(args.mode, -1, static, rng))

        async def task(i: int) -> Result:
            async with sem:
                return await one_request(client, args, build_messages(args.mode, i, static, rng))

        t0 = time.perf_counter()
        results = await asyncio.gather(*(task(i) for i in range(args.requests)))
        wall = time.perf_counter() - t0

    errors = [r.error for r in results if not r.ok]
    if errors:
        log.warning("%d of %d requests failed; first error: %s", len(errors), len(results), errors[0])
    if len(errors) == len(results):
        raise BenchError("no request succeeded, so there is nothing to measure")
    summary = summarize(results, wall, args)

    print("\n" + "=" * 50)
    for k, v in summary.items():
        print(f"  {k:<20} {v}")
    if args.save:
        with open(args.save, "a", encoding="utf-8") as f:
            f.write(json.dumps(summary) + "\n")
        log.info("appended to %s", args.save)
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument(
        "--base-url",
        type=http_url,
        default=os.environ.get(BASE_URL_ENV, DEFAULT_BASE_URL),
        help=f"OpenAI-compatible base URL (default: ${BASE_URL_ENV} or {DEFAULT_BASE_URL})",
    )
    p.add_argument("--model", default=None, help="defaults to the first model the server lists")
    p.add_argument(
        "--api-key",
        default=os.environ.get(API_KEY_ENV),
        help=f"bearer token, if the server needs one (default: ${API_KEY_ENV})",
    )
    p.add_argument("--mode", choices=list(MODES), default="short")
    p.add_argument("--system-tokens", type=positive_int, default=2000, help="size of the long system prompt")
    p.add_argument("--concurrency", type=positive_int, default=8)
    p.add_argument("--requests", type=positive_int, default=32)
    p.add_argument("--max-tokens", type=positive_int, default=128)
    p.add_argument("--ignore-eos", action="store_true", help="vLLM only: always generate max-tokens")
    p.add_argument("--slo-ttft", type=positive_float, default=None, help="TTFT SLO in ms, for goodput")
    p.add_argument("--label", default="")
    p.add_argument("--save", default="serve_results.jsonl", help="append the summary to this file; '' to skip")
    p.add_argument("--seed", type=int, default=0, help="seeds the choice of questions and customer ids")
    p.add_argument(
        "--timeout",
        type=positive_float,
        default=600.0,
        help="seconds allowed for each phase of a request: connect, write, each read (default: 600)",
    )
    p.add_argument(
        "--lookup-tries",
        type=positive_int,
        default=LOOKUP_TRIES,
        help="tries for the model lookup that runs when --model is not given (default: 3)",
    )
    add_common_args(p)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)
    try:
        asyncio.run(run(args))
    except BenchError as e:
        raise SystemExit(f"error: {e}") from None
    except OSError as e:
        raise SystemExit(f"error: cannot write {args.save}: {e}") from None


if __name__ == "__main__":
    main()
