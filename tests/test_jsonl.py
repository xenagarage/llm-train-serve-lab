from __future__ import annotations

from pathlib import Path

import pytest

from llm_lab.jsonl import JsonlError, read_jsonl


def test_reads_objects_and_skips_blank_lines(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n\n   \n{"b": "ü"}\n', encoding="utf-8")
    assert read_jsonl(path) == [{"a": 1}, {"b": "ü"}]


def test_bad_json_names_file_and_line(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text('{"a": 1}\n{"b": \n')
    with pytest.raises(JsonlError, match=r"rows\.jsonl:2: not valid JSON"):
        read_jsonl(path)


def test_non_object_line_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    path.write_text("[1, 2]\n")
    with pytest.raises(JsonlError, match=r"rows\.jsonl:1: expected a JSON object, got list"):
        read_jsonl(path)
