"""Reading JSON Lines files (one JSON object per line) with errors that name the file and line."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class JsonlError(ValueError):
    """A line of a .jsonl file is not a JSON object."""


def read_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Return every non-blank line as a dict. Raises JsonlError with `<path>:<line>` on a bad line."""
    rows: list[dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for number, line in enumerate(f, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as e:
                raise JsonlError(f"{path}:{number}: not valid JSON ({e.msg})") from None
            if not isinstance(row, dict):
                raise JsonlError(f"{path}:{number}: expected a JSON object, got {type(row).__name__}")
            rows.append(row)
    return rows
