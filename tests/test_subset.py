from __future__ import annotations

import json
import logging
import random
import shutil
import sys
import types
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from llm_lab.train import subset

MOVED_TO_LOG = ("loaded ", "wrote ")


@pytest.fixture
def workdir(tmp_path: Path, repo: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A working directory laid out like the repo root, with the sample data in place."""
    (tmp_path / "train" / "data").mkdir(parents=True)
    shutil.copy(repo / "train" / "data" / "sample.jsonl", tmp_path / "train" / "data" / "sample.jsonl")
    monkeypatch.chdir(tmp_path)
    return tmp_path


def split_golden(text: str) -> tuple[list[str], str]:
    """Split the original stdout into the progress lines (now logged) and the rest (still stdout)."""
    lines = text.splitlines(keepends=True)
    logged = [line.rstrip("\n") for line in lines if line.startswith(MOVED_TO_LOG)]
    return logged, "".join(line for line in lines if not line.startswith(MOVED_TO_LOG))


def test_stratified_subset_matches_the_original_script(
    workdir: Path, golden: Any, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="llm_lab")
    subset.main(
        [
            "--dataset",
            "train/data/sample.jsonl",
            "--fraction",
            "0.5",
            "--eval-size",
            "2",
            "--stratify",
            "category",
            "--out",
            "data/sample_subset.jsonl",
        ]
    )
    logged, printed = split_golden(golden("subset/stratified.stdout"))
    assert capsys.readouterr().out == printed
    assert caplog.messages == logged
    assert (workdir / "data" / "sample_subset.jsonl").read_text() == golden("subset/sample_subset.jsonl")
    assert (workdir / "data" / "sample_subset_eval.jsonl").read_text() == golden("subset/sample_subset_eval.jsonl")


def test_plain_subset_matches_the_original_script(
    workdir: Path, golden: Any, capsys: pytest.CaptureFixture[str], caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.INFO, logger="llm_lab")
    subset.main(
        [
            "--dataset",
            "train/data/sample.jsonl",
            "--fraction",
            "0.4",
            "--eval-size",
            "0",
            "--seed",
            "7",
            "--out",
            "out/plain.jsonl",
        ]
    )
    logged, printed = split_golden(golden("subset/plain.stdout"))
    assert capsys.readouterr().out == printed
    assert caplog.messages == logged
    assert (workdir / "out" / "plain.jsonl").read_text() == golden("subset/plain.jsonl")
    assert not (workdir / "out" / "plain_eval.jsonl").exists()


def test_same_seed_gives_the_same_subset(workdir: Path) -> None:
    argv = ["--dataset", "train/data/sample.jsonl", "--fraction", "0.5", "--eval-size", "2"]
    subset.main([*argv, "--out", "a/s.jsonl"])
    subset.main([*argv, "--out", "b/s.jsonl"])
    subset.main([*argv, "--out", "c/s.jsonl", "--seed", "43"])
    assert (workdir / "a" / "s.jsonl").read_text() == (workdir / "b" / "s.jsonl").read_text()
    assert (workdir / "a" / "s.jsonl").read_text() != (workdir / "c" / "s.jsonl").read_text()


def test_eval_set_never_overlaps_the_training_subset(workdir: Path) -> None:
    subset.main(["--dataset", "train/data/sample.jsonl", "--fraction", "1", "--eval-size", "2", "--out", "o/s.jsonl"])
    train = (workdir / "o" / "s.jsonl").read_text().splitlines()
    held_out = (workdir / "o" / "s_eval.jsonl").read_text().splitlines()
    assert len(train) == 10 and len(held_out) == 2
    assert not set(train) & set(held_out)


def test_approximate_token_length() -> None:
    length, unit = subset.token_length_fn(None)
    assert unit == "approx tokens (chars/4)"
    assert length([{"role": "user", "content": "a" * 40}, {"role": "assistant", "content": "b" * 8}]) == 48 // 4 + 8


def test_exact_token_length_uses_the_tokenizer(monkeypatch: pytest.MonkeyPatch) -> None:
    class Tokenizer:
        def apply_chat_template(self, messages: list[dict[str, str]], tokenize: bool) -> list[int]:
            assert tokenize
            return [0] * (3 * len(messages))

    module = types.ModuleType("transformers")
    module.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda name: Tokenizer())  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", module)
    length, unit = subset.token_length_fn("some/tokenizer")
    assert unit == "tokens"
    assert length([{"role": "user", "content": "x"}] * 2) == 6


def test_hub_datasets_load_through_the_datasets_library(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types.ModuleType("datasets")
    calls: list[tuple[str, str]] = []

    def load_dataset(name: str, split: str) -> list[dict[str, Any]]:
        calls.append((name, split))
        return [{"messages": [{"role": "user", "content": "hi"}]}]

    module.load_dataset = load_dataset  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "datasets", module)
    assert subset.load_rows("org/name", "validation") == [{"messages": [{"role": "user", "content": "hi"}]}]
    assert calls == [("org/name", "validation")]


@pytest.mark.parametrize(("p95", "expected"), [(1, 256), (256, 256), (257, 512), (1025, 1536), (9000, 10**9)])
def test_suggested_max_length_covers_p95(p95: int, expected: int) -> None:
    assert subset.suggest_max_length(p95) == expected


def test_percentile_is_nearest_rank() -> None:
    assert subset.pct([1, 2, 3, 4], 0.5) == 3
    assert subset.pct([1, 2, 3, 4], 0.95) == 4
    assert subset.pct([7], 0.5) == 7


@pytest.mark.parametrize(
    "argv",
    [
        ["--dataset", "missing.jsonl"],
        ["--dataset", "train/data/sample.jsonl", "--fraction", "0"],
        ["--dataset", "train/data/sample.jsonl", "--fraction", "1.5"],
        ["--dataset", "train/data/sample.jsonl", "--eval-size", "-1"],
    ],
)
def test_invalid_arguments_exit_with_code_2(workdir: Path, argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        subset.main(argv)
    assert exit_info.value.code == 2
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("content", "extra", "message"),
    [
        ('{"messages": [\n', [], "bad.jsonl:1: not valid JSON"),
        ('{"text": "no messages"}\n{"messages": []}\n', [], "no rows with a non-empty 'messages' field (2 rows read)"),
        (
            '{"messages": [{"role": "user", "content": "hi"}]}\n',
            ["--stratify", "topic"],
            "--stratify topic: no row has that field",
        ),
    ],
)
def test_bad_data_exits_with_a_clear_message(workdir: Path, content: str, extra: list[str], message: str) -> None:
    (workdir / "bad.jsonl").write_text(content)
    with pytest.raises(SystemExit) as exit_info:
        subset.main(["--dataset", "bad.jsonl", "--out", "o/s.jsonl", *extra])
    assert message in str(exit_info.value.code)
    assert not (workdir / "o").exists()


rows_strategy = st.lists(st.sampled_from(["a", "b", "c", "d"]), min_size=1, max_size=60).map(
    lambda cats: [{"id": i, "category": c} for i, c in enumerate(cats)]
)


@given(rows=rows_strategy, data=st.data(), seed=st.integers(0, 2**32 - 1))
def test_plain_sample_is_n_distinct_rows(rows: list[dict[str, Any]], data: st.DataObject, seed: int) -> None:
    n = data.draw(st.integers(0, len(rows)))
    picked = subset.stratified_sample(rows, n, None, random.Random(seed))
    assert len(picked) == n
    assert len({r["id"] for r in picked}) == n


@given(rows=rows_strategy, data=st.data(), seed=st.integers(0, 2**32 - 1))
def test_stratified_sample_is_distinct_and_at_most_n(
    rows: list[dict[str, Any]], data: st.DataObject, seed: int
) -> None:
    n = data.draw(st.integers(1, len(rows)))
    picked = subset.stratified_sample(rows, n, "category", random.Random(seed))
    assert 1 <= len(picked) <= n
    assert len({r["id"] for r in picked}) == len(picked)
    assert all(r in rows for r in picked)


def test_stratified_sample_keeps_every_category_when_n_allows() -> None:
    rows = [{"id": i, "category": c} for i, c in enumerate("aaaaaaaabbbbcc")]
    picked = subset.stratified_sample(rows, 7, "category", random.Random(0))
    assert sorted(json.dumps(r["category"]) for r in picked).count('"a"') == 4
    assert {r["category"] for r in picked} == {"a", "b", "c"}
