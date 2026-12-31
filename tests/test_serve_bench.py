"""The load tester, run against a fake OpenAI-compatible server through httpx.MockTransport."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import random
import time
from pathlib import Path
from typing import Any

import fake_openai
import httpx
import pytest
from hypothesis import given
from hypothesis import strategies as st

from llm_lab.serve import bench, metrics, prompts

FIXED_NS = 1_700_000_000_000_000_000


@pytest.fixture
def server(monkeypatch: pytest.MonkeyPatch) -> fake_openai.FakeChatServer:
    """Route every httpx.AsyncClient the benchmark creates to a fake server."""
    fake = fake_openai.FakeChatServer()
    real = httpx.AsyncClient

    def client(**kwargs: Any) -> httpx.AsyncClient:
        return real(transport=httpx.MockTransport(fake), **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", client)
    return fake


def test_prompts_match_the_original_script(golden: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    expected = golden("bench.json")
    monkeypatch.setattr(time, "time_ns", lambda: FIXED_NS)
    for tokens, want in expected["system_prompt"].items():
        text = prompts.system_prompt(int(tokens))
        assert {"len": len(text), "sha256": hashlib.sha256(text.encode()).hexdigest()} == want
    for mode, want in expected["messages_seed0"].items():
        rng = random.Random(0)
        assert [prompts.build_messages(mode, i, "STATIC", rng) for i in range(4)] == want


def test_prompt_modes_place_the_dynamic_part_differently(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "time_ns", lambda: FIXED_NS)
    static_first = prompts.build_messages("static-first", 0, "STATIC", random.Random(1))
    dynamic_first = prompts.build_messages("dynamic-first", 0, "STATIC", random.Random(1))
    assert static_first[0] == {"role": "system", "content": "STATIC"}
    assert static_first[1]["content"].startswith(f"Current time: {FIXED_NS}. Customer id: ")
    assert dynamic_first[0]["content"].startswith(f"Current time: {FIXED_NS}.")
    assert dynamic_first[0]["content"].endswith("\nSTATIC")


def test_percentiles_match_the_original_script(golden: Any) -> None:
    for values, q, want in golden("bench.json")["pctl"]:
        assert metrics.pctl(values, q) == want
    assert math.isnan(metrics.pctl([], 0.5))


@given(values=st.lists(st.floats(0, 1e6), min_size=1, max_size=50), q=st.floats(0, 1), q2=st.floats(0, 1))
def test_percentile_is_an_observed_value_and_monotone_in_q(values: list[float], q: float, q2: float) -> None:
    low, high = sorted((q, q2))
    assert metrics.pctl(values, low) in values
    assert metrics.pctl(values, low) <= metrics.pctl(values, high)


def summary_args(**overrides: Any) -> argparse.Namespace:
    base = {"label": "t", "model": "m", "mode": "short", "concurrency": 2, "slo_ttft": None}
    return argparse.Namespace(**{**base, **overrides})


def test_summary_counts_only_successful_requests() -> None:
    results = [
        metrics.Result(True, ttft=0.2, e2e=1.0, itls=[0.1, 0.3], out_tokens=10),
        metrics.Result(True, ttft=0.4, e2e=2.0, itls=[0.2], out_tokens=30),
        metrics.Result(False, error="HTTP 500"),
    ]
    summary = metrics.summarize(results, wall=4.0, args=summary_args())
    assert (summary["requests_ok"], summary["errors"]) == (2, 1)
    assert (summary["req_per_s"], summary["out_tok_per_s"], summary["mean_out_tokens"]) == (0.5, 10.0, 20.0)
    assert (summary["ttft_p50_ms"], summary["ttft_p99_ms"]) == (400, 400)
    assert (summary["itl_p50_ms"], summary["itl_p99_ms"]) == (200.0, 300.0)
    assert "goodput_req_per_s" not in summary


def test_goodput_counts_requests_within_the_ttft_slo() -> None:
    results = [
        metrics.Result(True, ttft=0.2, e2e=1.0, out_tokens=1),
        metrics.Result(True, ttft=0.9, e2e=1.0, out_tokens=1),
    ]
    summary = metrics.summarize(results, wall=2.0, args=summary_args(slo_ttft=500.0))
    assert (summary["goodput_req_per_s"], summary["slo_ttft_ms"]) == (0.5, 500.0)


def test_full_run_matches_the_original_script(
    golden: Any,
    server: fake_openai.FakeChatServer,
    fake_clock: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    expected = golden("bench.json")["run"]
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(time, "time_ns", lambda: FIXED_NS)
    fake_clock(fake_openai.BENCH_CLOCK)
    caplog.set_level(logging.INFO, logger="llm_lab")

    bench.main([*fake_openai.BENCH_ARGV, "--save", "out.jsonl"])

    assert Path("out.jsonl").read_text() == expected["saved"]
    # The original printed a header line, the summary block, the first error and the save notice.
    # The summary block is still stdout; the other three are log records now.
    header, rest = expected["stdout"].split("\n", 1)
    summary_block, tail = rest.split("\n\n  first error: ")
    first_error, save_notice = tail.split("\n\n  ")
    assert capsys.readouterr().out == summary_block + "\n"
    assert caplog.messages == [header, f"2 of 7 requests failed; first error: {first_error}", save_notice.strip()]
    sent = [{k: v for k, v in body.items() if k != "messages"} for body in server.requests]
    assert sent == expected["request_bodies_without_messages"]
    assert [[m["role"] for m in body["messages"]] for body in server.requests] == expected["message_roles"]
    assert server.model_lookups == expected["model_lookups"] == 1


def test_model_flag_skips_the_lookup_and_key_is_sent_as_bearer(
    server: fake_openai.FakeChatServer,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv(bench.API_KEY_ENV, "test-key")
    monkeypatch.setenv(bench.BASE_URL_ENV, "http://remote.test/v1/")
    bench.main(["--model", "mine", "--requests", "1", "--concurrency", "1", "--save", ""])
    assert server.model_lookups == 0
    assert {body["model"] for body in server.requests} == {"mine"}
    assert all(h["authorization"] == "Bearer test-key" for h in server.headers)
    assert all("ignore_eos" not in body for body in server.requests)
    assert not list(tmp_path.iterdir())
    assert any("plain http" in m for m in caplog.messages)


def test_run_with_no_successful_request_exits_with_code_1(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    real = httpx.AsyncClient
    down = httpx.MockTransport(lambda request: httpx.Response(503, text="overloaded"))
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kwargs: real(transport=down, **kwargs))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        bench.main(["--model", "m", "--requests", "2", "--concurrency", "2", "--save", "out.jsonl"])
    assert str(exit_info.value.code) == "error: no request succeeded, so there is nothing to measure"
    assert not Path("out.jsonl").exists()


def lookup(handler: Any, monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> tuple[str, list[float]]:
    real = httpx.AsyncClient
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    pauses: list[float] = []

    async def sleep(seconds: float) -> None:
        pauses.append(seconds)

    return asyncio.run(bench.first_model_id("http://fake.test/v1", {}, sleep=sleep, **kwargs)), pauses


def test_model_lookup_retries_server_errors_with_growing_pauses(monkeypatch: pytest.MonkeyPatch) -> None:
    replies = iter([httpx.Response(503), httpx.Response(502), httpx.Response(200, json={"data": [{"id": "m1"}]})])
    assert lookup(lambda request: next(replies), monkeypatch) == ("m1", [1.0, 2.0])


def test_model_lookup_retries_network_errors_then_gives_up(monkeypatch: pytest.MonkeyPatch) -> None:
    attempts: list[str] = []

    def refuse(request: httpx.Request) -> httpx.Response:
        attempts.append(str(request.url))
        raise httpx.ConnectError("connection refused")

    with pytest.raises(bench.BenchError, match=r"could not list models .* after 2 tries.*Is the server running"):
        lookup(refuse, monkeypatch, tries=2)
    assert attempts == ["http://fake.test/v1/models"] * 2


@pytest.mark.parametrize(
    ("reply", "message"),
    [
        (httpx.Response(401, text="no key"), "returned HTTP 401"),
        (httpx.Response(200, json={"data": []}), "returned no model list"),
        (httpx.Response(200, text="<html>"), "returned no model list"),
    ],
)
def test_model_lookup_fails_at_once_on_a_final_answer(
    reply: httpx.Response, message: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append(1)
        return reply

    with pytest.raises(bench.BenchError, match=message):
        lookup(handler, monkeypatch)
    assert len(calls) == 1


def test_one_request_reports_transport_errors_as_a_failed_result() -> None:
    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("too slow")

    async def go() -> metrics.Result:
        async with httpx.AsyncClient(transport=httpx.MockTransport(refuse)) as client:
            args = argparse.Namespace(model="m", max_tokens=8, ignore_eos=False, base_url="http://fake.test/v1")
            return await bench.one_request(client, args, [{"role": "user", "content": "hi"}])

    result = asyncio.run(go())
    assert not result.ok and "ReadTimeout" in result.error


@pytest.mark.parametrize(
    "argv",
    [
        ["--concurrency", "0"],
        ["--requests", "0"],
        ["--max-tokens", "-1"],
        ["--system-tokens", "0"],
        ["--slo-ttft", "0"],
        ["--timeout", "0"],
        ["--lookup-tries", "0"],
        ["--base-url", "localhost:8000/v1"],
        ["--mode", "long"],
        ["--seed", "x"],
    ],
)
def test_invalid_arguments_exit_with_code_2(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        bench.main(argv)
    assert exit_info.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(bench.BASE_URL_ENV, raising=False)
    monkeypatch.delenv(bench.API_KEY_ENV, raising=False)
    args = bench.build_parser().parse_args([])
    assert (args.base_url, args.api_key, args.model, args.mode) == ("http://localhost:8000/v1", None, None, "short")
    assert (args.concurrency, args.requests, args.max_tokens, args.system_tokens) == (8, 32, 128, 2000)
    assert (args.timeout, args.seed, args.save, args.lookup_tries) == (600.0, 0, "serve_results.jsonl", 3)
    assert json.dumps(args.slo_ttft) == "null"
