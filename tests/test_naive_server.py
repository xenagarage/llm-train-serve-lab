"""The naive baseline server, driven through FastAPI's test client with a fake tokenizer and model."""

from __future__ import annotations

import json
import sys
import time
import types
import uuid
from typing import Any

import pytest

import fake_generation as fg
from llm_lab.serve import naive_server

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def served(monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, fg.FakeModel, fg.FakeTokenizer]:
    tokenizer, model = fg.FakeTokenizer(), fg.FakeModel()
    monkeypatch.setitem(sys.modules, "transformers", fg.fake_transformers(tokenizer, model, []))
    monkeypatch.setattr(uuid, "uuid4", fg.counting_uuid4())
    monkeypatch.setattr(time, "time", lambda: fg.FIXED_TIME)
    app = naive_server.create_app({"name": "fake/model", "req_id": "", "tok": tokenizer, "model": model})
    return TestClient(app), model, tokenizer


def test_responses_match_the_original_server(golden: Any, served: Any) -> None:
    client, model, tokenizer = served
    expected = golden("naive_server.json")
    got = []
    for name, method, path, body in fg.SERVER_REQUESTS:
        r = client.request(method, path, json=body)
        got.append({"name": name, "status": r.status_code, "content_type": r.headers["content-type"], "text": r.text})
    assert got == expected["responses"]
    assert json.loads(json.dumps(model.generate_calls)) == expected["generate_calls"]
    assert tokenizer.template_calls == expected["template_calls"]


@pytest.mark.parametrize(
    ("body", "message"),
    [
        ({}, "'messages' must be a non-empty list"),
        ({"messages": []}, "'messages' must be a non-empty list"),
        ({"messages": "hi"}, "'messages' must be a non-empty list"),
        ({"messages": [{"role": "user"}]}, "messages[0] must be an object with 'role' and 'content'"),
        ({"messages": [{"role": "user", "content": "hi"}], "max_tokens": 0}, "'max_tokens' must be a whole number"),
        (
            {"messages": [{"role": "user", "content": "hi"}], "max_tokens": "many"},
            "'max_tokens' must be a whole number",
        ),
        ({"messages": [{"role": "user", "content": "hi"}], "temperature": -1}, "'temperature' must be a number"),
        ({"messages": [{"role": "user", "content": "hi"}], "temperature": "hot"}, "'temperature' must be a number"),
    ],
)
def test_bad_requests_get_http_400_and_never_reach_the_model(served: Any, body: dict[str, Any], message: str) -> None:
    client, model, _ = served
    r = client.post("/v1/chat/completions", json=body)
    assert r.status_code == 400
    assert message in r.json()["error"]["message"]
    assert r.json()["error"]["type"] == "invalid_request_error"
    assert model.generate_calls == []


def test_non_object_body_is_described() -> None:
    assert naive_server.request_problem([1, 2]) == "the request body must be a JSON object"
    assert naive_server.request_problem({"messages": [{"role": "user", "content": "hi"}], "temperature": None}) is None


def test_format_chunk_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "time", lambda: 12.9)
    content = json.loads(naive_server.format_chunk("id1", "m", "hi").removeprefix("data: "))
    assert content == {
        "id": "id1",
        "object": "chat.completion.chunk",
        "created": 12,
        "model": "m",
        "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}],
    }
    finish = json.loads(naive_server.format_chunk("id1", "m", None, finish="stop").removeprefix("data: "))
    assert finish["choices"] == [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    usage = json.loads(
        naive_server.format_chunk("id1", "m", None, usage={"completion_tokens": 3}).removeprefix("data: ")
    )
    assert usage["choices"] == [] and usage["usage"] == {"completion_tokens": 3}
    assert naive_server.format_chunk("id1", "m", "x").endswith("\n\n")


@pytest.mark.parametrize(("bf16", "dtype"), [(True, "<torch.bfloat16>"), (False, "<torch.float16>")])
def test_main_loads_the_model_and_starts_uvicorn(
    monkeypatch: pytest.MonkeyPatch, fake_stack: Any, bf16: bool, dtype: str
) -> None:
    fake_stack(cuda=True, bf16=bf16)
    tokenizer, model, loads = fg.FakeTokenizer(), fg.FakeModel(), []
    monkeypatch.setitem(sys.modules, "transformers", fg.fake_transformers(tokenizer, model, loads))
    started: list[dict[str, Any]] = []
    uvicorn = types.ModuleType("uvicorn")
    uvicorn.run = lambda app, host, port: started.append({"app": app, "host": host, "port": port})  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "uvicorn", uvicorn)

    naive_server.main(["--model", "org/tiny", "--port", "9001"])

    assert [(name, model_id) for name, model_id, _ in loads] == [
        ("AutoTokenizer.from_pretrained", "org/tiny"),
        ("AutoModelForCausalLM.from_pretrained", "org/tiny"),
    ]
    assert {k: repr(v) if k == "dtype" else v for k, v in loads[1][2].items()} == {"dtype": dtype, "device_map": "auto"}
    assert (started[0]["host"], started[0]["port"]) == ("127.0.0.1", 9001)
    assert TestClient(started[0]["app"]).get("/v1/models").json()["data"][0]["id"] == "org/tiny"


@pytest.mark.parametrize("argv", [["--port", "0"], ["--port", "99999"], ["--port", "http"]])
def test_invalid_port_exits_with_code_2(argv: list[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        naive_server.main(argv)
    assert exit_info.value.code == 2
