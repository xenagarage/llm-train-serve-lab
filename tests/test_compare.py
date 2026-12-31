from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from llm_lab.train import compare


def test_table_matches_the_original_script(tmp_path: Path, golden: Any, capsys: pytest.CaptureFixture[str]) -> None:
    results = tmp_path / "results.jsonl"
    shutil.copy(Path(__file__).parent / "golden" / "compare" / "results.jsonl", results)
    compare.main(["--file", str(results)])
    assert capsys.readouterr().out == golden("compare/compare.stdout")


def test_speedup_is_relative_to_the_first_row() -> None:
    lines = compare.format_table([{"run": "a", "tokens_per_s": 1000}, {"run": "b", "tokens_per_s": 2500},
                                  {"run": "c", "tokens_per_s": None}])
    assert [line.split()[-1] for line in lines] == ["speedup", "1.00x", "2.50x", "-"]


def test_no_speedup_without_a_baseline() -> None:
    lines = compare.format_table([{"run": "a"}, {"run": "b", "tokens_per_s": 2500}])
    assert [line.split()[-1] for line in lines[1:]] == ["-", "-"]


def test_missing_file_exits_with_a_message(tmp_path: Path) -> None:
    with pytest.raises(SystemExit) as exit_info:
        compare.main(["--file", str(tmp_path / "nope.jsonl")])
    assert "not found. Run a training script first." in str(exit_info.value.code)


@pytest.mark.parametrize(("content", "message"), [("", "has no runs yet"), ("\n\n", "has no runs yet"),
                                                  ('{"run": "a"}\nnot json\n', "results.jsonl:2: not valid JSON")])
def test_unusable_file_exits_with_a_message(tmp_path: Path, content: str, message: str) -> None:
    results = tmp_path / "results.jsonl"
    results.write_text(content)
    with pytest.raises(SystemExit) as exit_info:
        compare.main(["--file", str(results)])
    assert message in str(exit_info.value.code)
