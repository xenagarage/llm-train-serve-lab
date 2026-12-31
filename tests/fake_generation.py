"""A fake tokenizer, model and streamer for driving the naive server without torch or transformers."""

from __future__ import annotations

import itertools
import queue
import types
from typing import Any

_STOP = object()
PIECES = ["Hello", "", " brave", " new", " world", "!"]


class FakeTensor:
    """A 2-D token-id grid supporting the two operations the server uses: `.shape` and `t[row, a:b]`."""

    def __init__(self, rows: list[list[int]]) -> None:
        self.rows = rows

    @property
    def shape(self) -> tuple[int, int]:
        return (len(self.rows), len(self.rows[0]))

    def __getitem__(self, key: tuple[int, slice]) -> list[int]:
        row, columns = key
        return self.rows[row][columns]


class FakeInputs(dict):  # type: ignore[type-arg]
    def to(self, device: Any) -> FakeInputs:
        self["_moved_to"] = device
        moved = FakeInputs(self)
        del moved["_moved_to"]
        return moved


class FakeTokenizer:
    def __init__(self) -> None:
        self.template_calls: list[dict[str, Any]] = []

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> FakeInputs:
        self.template_calls.append({"messages": messages, **kwargs})
        n = 2 + sum(len(m["content"].split()) for m in messages)
        return FakeInputs(input_ids=FakeTensor([list(range(n))]))

    def decode(self, ids: list[int], skip_special_tokens: bool) -> str:
        return " ".join(f"w{i}" for i in ids)

    def encode(self, text: str, add_special_tokens: bool) -> list[str]:
        return text.split()


class FakeStreamer:
    """Stands in for transformers.TextIteratorStreamer: the model thread puts text, the server iterates."""

    def __init__(self, tokenizer: Any, **kwargs: Any) -> None:
        self.kwargs = kwargs
        self._queue: queue.Queue[Any] = queue.Queue()

    def put(self, piece: str) -> None:
        self._queue.put(piece)

    def end(self) -> None:
        self._queue.put(_STOP)

    def __iter__(self) -> FakeStreamer:
        return self

    def __next__(self) -> str:
        item = self._queue.get(timeout=5)
        if item is _STOP:
            raise StopIteration
        return item


class FakeModel:
    device = "fake-device"

    def __init__(self) -> None:
        self.generate_calls: list[dict[str, Any]] = []

    def eval(self) -> FakeModel:
        return self

    def generate(self, *, input_ids: FakeTensor, streamer: FakeStreamer | None = None, **kwargs: Any) -> Any:
        self.generate_calls.append({"prompt_len": input_ids.shape[1], "streaming": streamer is not None, **kwargs})
        n = min(kwargs["max_new_tokens"], len(PIECES))
        if streamer is None:
            return FakeTensor([[*input_ids.rows[0], *range(100, 100 + n)]])
        for piece in PIECES[:n]:
            streamer.put(piece)
        streamer.end()
        return None


def fake_transformers(
    tokenizer: FakeTokenizer, model: FakeModel, calls: list[tuple[str, Any, dict[str, Any]]]
) -> types.ModuleType:
    module = types.ModuleType("transformers")

    def tokenizer_from_pretrained(name: str, **kwargs: Any) -> FakeTokenizer:
        calls.append(("AutoTokenizer.from_pretrained", name, kwargs))
        return tokenizer

    def model_from_pretrained(name: str, **kwargs: Any) -> FakeModel:
        calls.append(("AutoModelForCausalLM.from_pretrained", name, kwargs))
        return model

    module.TextIteratorStreamer = FakeStreamer  # type: ignore[attr-defined]
    module.AutoTokenizer = types.SimpleNamespace(from_pretrained=tokenizer_from_pretrained)  # type: ignore[attr-defined]
    module.AutoModelForCausalLM = types.SimpleNamespace(from_pretrained=model_from_pretrained)  # type: ignore[attr-defined]
    return module


def counting_uuid4() -> Any:
    counter = itertools.count(1)
    return lambda: f"00000000-0000-4000-8000-{next(counter):012d}"


FIXED_TIME = 1_800_000_000.75

# (name, method, path, json body)
SERVER_REQUESTS: list[tuple[str, str, str, dict[str, Any] | None]] = [
    ("models", "GET", "/v1/models", None),
    (
        "plain",
        "POST",
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "say hello to the world"}], "max_tokens": 4},
    ),
    (
        "plain-defaults-sampled",
        "POST",
        "/v1/chat/completions",
        {
            "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}],
            "temperature": 0.7,
        },
    ),
    (
        "stream-with-usage",
        "POST",
        "/v1/chat/completions",
        {
            "messages": [{"role": "user", "content": "say hello"}],
            "max_tokens": 128,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        },
    ),
    (
        "stream-no-usage",
        "POST",
        "/v1/chat/completions",
        {"messages": [{"role": "user", "content": "one two three"}], "max_tokens": 3, "stream": True},
    ),
]
