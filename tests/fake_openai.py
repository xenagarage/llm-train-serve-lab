"""A fake OpenAI-compatible chat server for httpx, used through httpx.MockTransport.

Replies are a fixed function of the request order, so a benchmark run against it is
repeatable: request 3 gets HTTP 500, request 5 streams no content, the others stream a
few content chunks, and every second successful stream ends with a usage record.
"""

from __future__ import annotations

import json
from typing import Any

import httpx

MODEL_ID = "fake-model"


def sse(payload: dict[str, Any] | str) -> str:
    return f"data: {payload if isinstance(payload, str) else json.dumps(payload)}\n\n"


def content_chunk(text: str) -> dict[str, Any]:
    return {"choices": [{"index": 0, "delta": {"content": text}, "finish_reason": None}]}


class FakeChatServer:
    def __init__(self) -> None:
        self.requests: list[dict[str, Any]] = []
        self.model_lookups = 0
        self.headers: list[dict[str, str]] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.headers.append(dict(request.headers))
        if request.method == "GET" and request.url.path.endswith("/models"):
            self.model_lookups += 1
            return httpx.Response(200, json={"object": "list", "data": [{"id": MODEL_ID, "object": "model"}]})
        body = json.loads(request.content)
        self.requests.append(body)
        n = len(self.requests)  # 1 is the warm-up request
        if n == 3:
            return httpx.Response(500, text="boom")
        lines = [": keep-alive comment\n\n"]
        if n != 5:
            lines.append(sse({"choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}]}))
            lines.extend(sse(content_chunk(f"tok{i} ")) for i in range(2 + n % 3))
            lines.append(sse({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}))
            if n % 2 == 0:
                lines.append(sse({"choices": [], "usage": {"prompt_tokens": 9, "completion_tokens": 10 + n}}))
        lines.append(sse("[DONE]"))
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, text="".join(lines))


BENCH_ARGV = [
    "--base-url",
    "http://fake.test/v1",
    "--concurrency",
    "1",
    "--requests",
    "7",
    "--mode",
    "static-first",
    "--system-tokens",
    "300",
    "--max-tokens",
    "16",
    "--slo-ttft",
    "1500",
    "--label",
    "golden",
    "--ignore-eos",
    "--seed",
    "3",
]
BENCH_CLOCK = [0.25, 0.5, 0.125, 1.0]
