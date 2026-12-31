"""Shared fixtures: golden files, the fake ML stack and a fake clock."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

import fake_ml

REPO = Path(__file__).resolve().parents[1]
GOLDEN = Path(__file__).resolve().parent / "golden"


@pytest.fixture
def repo() -> Path:
    return REPO


@pytest.fixture
def golden() -> Callable[[str], Any]:
    """Load a golden file: parsed JSON for .json, text otherwise."""

    def load(name: str) -> Any:
        text = (GOLDEN / name).read_text(encoding="utf-8")
        return json.loads(text) if name.endswith(".json") else text

    return load


@pytest.fixture
def fake_stack(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[..., tuple[fake_ml.Recorder, fake_ml.FakeFinder]]]:
    """Install fake torch/transformers/peft/trl/datasets/unsloth modules for one test."""

    def install(*, cuda: bool, bf16: bool, **kwargs: Any) -> tuple[fake_ml.Recorder, fake_ml.FakeFinder]:
        rec = fake_ml.Recorder()
        finder = fake_ml.FakeFinder(fake_ml.build_modules(rec, cuda=cuda, bf16=bf16, **kwargs))
        for name in fake_ml.MODULE_NAMES:
            monkeypatch.delitem(sys.modules, name, raising=False)
        monkeypatch.setattr(sys, "meta_path", [finder, *sys.meta_path])
        return rec, finder

    yield install
    for name in fake_ml.MODULE_NAMES:
        sys.modules.pop(name, None)


@pytest.fixture
def fake_clock(monkeypatch: pytest.MonkeyPatch) -> Callable[[list[float]], fake_ml.FakeClock]:
    """Replace time.perf_counter with a clock that advances by a fixed cycle of increments."""

    def install(increments: list[float]) -> fake_ml.FakeClock:
        clock = fake_ml.FakeClock(increments)
        monkeypatch.setattr(time, "perf_counter", clock)
        return clock

    return install
