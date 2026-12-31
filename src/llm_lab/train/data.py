"""Loading chat-format training data: one conversation per row in a `messages` column."""

from __future__ import annotations

from typing import Any


class DataError(ValueError):
    """The training data does not have the expected shape."""


def load_chat_dataset(spec: str, split: str = "train") -> Any:
    """Load a local .jsonl/.json file or a Hugging Face dataset id and keep only `messages`."""
    from datasets import load_dataset

    if spec.endswith((".jsonl", ".json")):
        ds = load_dataset("json", data_files=spec, split="train")
    else:
        ds = load_dataset(spec, split=split)
    if "messages" not in ds.column_names:
        raise DataError(f"{spec}: expected a 'messages' column, got {ds.column_names}")
    return ds.remove_columns([c for c in ds.column_names if c != "messages"])


def load_datasets(data: str, eval_data: str | None) -> tuple[Any, Any | None]:
    """Load the training set and the optional eval set. A wrong shape ends the command with exit code 1."""
    try:
        return load_chat_dataset(data), load_chat_dataset(eval_data) if eval_data else None
    except DataError as e:
        raise SystemExit(f"error: {e}") from None
