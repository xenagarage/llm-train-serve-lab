"""Loading chat-format training data: one conversation per row in a `messages` column."""

from __future__ import annotations

from typing import Any


def load_chat_dataset(spec: str, split: str = "train") -> Any:
    """Load a local .jsonl/.json file or a Hugging Face dataset id and keep only `messages`."""
    from datasets import load_dataset

    if spec.endswith((".jsonl", ".json")):
        ds = load_dataset("json", data_files=spec, split="train")
    else:
        ds = load_dataset(spec, split=split)
    if "messages" not in ds.column_names:
        raise ValueError(f"{spec}: expected a 'messages' column, got {ds.column_names}")
    return ds.remove_columns([c for c in ds.column_names if c != "messages"])
