"""Fake torch, transformers, peft, trl, datasets and unsloth modules that record every call.

The training entry points only wire arguments into these libraries. The fakes let the
tests run that wiring offline and compare the recorded calls with the calls the
pre-refactor scripts made (stored in tests/golden/train_runs.json).
"""

from __future__ import annotations

import importlib.abc
import importlib.machinery
import importlib.util
import types
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import Any

MODULE_NAMES = ("torch", "transformers", "peft", "trl", "datasets", "unsloth")


class Fake:
    """A stand-in object that is identified by a readable label."""

    def __init__(self, label: str) -> None:
        self.label = label

    def __repr__(self) -> str:
        return f"<{self.label}>"


def normalise(value: Any) -> Any:
    """Turn call arguments into JSON-friendly values."""
    if isinstance(value, Fake):
        return repr(value)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return f"Path({value.as_posix()})"
    if isinstance(value, dict):
        return {str(k): normalise(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [normalise(v) for v in value]
    return repr(value)


class Recorder:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def add(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.calls.append(
            {
                "call": name,
                "args": [normalise(a) for a in args],
                "kwargs": {k: normalise(v) for k, v in sorted(kwargs.items())},
            }
        )


class FakeClock:
    """Replacement for time.perf_counter that advances by a fixed cycle of increments."""

    def __init__(self, increments: list[float]) -> None:
        self.increments = increments
        self.now = 100.0
        self.n = 0

    def __call__(self) -> float:
        self.now += self.increments[self.n % len(self.increments)]
        self.n += 1
        return self.now


class FakeDataset(Fake):
    column_names = ("messages", "category")

    def __init__(self, label: str, rec: Recorder, columns: tuple[str, ...] | None = None) -> None:
        super().__init__(label)
        self._rec = rec
        self.column_names = list(columns if columns is not None else FakeDataset.column_names)

    def remove_columns(self, cols: list[str]) -> FakeDataset:
        self._rec.add("Dataset.remove_columns", self, cols)
        return FakeDataset(f"{self.label}.messages_only", self._rec, ("messages",))


class FakeSavable(Fake):
    def __init__(self, label: str, rec: Recorder) -> None:
        super().__init__(label)
        self._rec = rec

    def save_pretrained(self, path: str) -> None:
        self._rec.add(f"{self.label}.save_pretrained", path)

    def print_trainable_parameters(self) -> None:
        self._rec.add(f"{self.label}.print_trainable_parameters")


class FakeTrainer(Fake):
    def __init__(self, rec: Recorder, model: Any) -> None:
        super().__init__("trainer")
        self._rec = rec
        self.model = model if isinstance(model, FakeSavable) else FakeSavable("trainer.model", rec)
        self.state = SimpleNamespace(
            num_input_tokens_seen=120_000,
            global_step=60,
            log_history=[{"loss": 2.0, "step": 5}, {"eval_loss": 1.5, "step": 50}, {"loss": 1.234567, "step": 60}],
        )

    def train(self, **kwargs: Any) -> None:
        self._rec.add("SFTTrainer.train", **kwargs)

    def save_model(self, path: str) -> None:
        self._rec.add("SFTTrainer.save_model", path)


def build_modules(
    rec: Recorder, *, cuda: bool, bf16: bool, dataset_columns: tuple[str, ...] | None = None
) -> dict[str, types.ModuleType]:
    torch = types.ModuleType("torch")
    torch.bfloat16 = Fake("torch.bfloat16")
    torch.float16 = Fake("torch.float16")
    torch.dtype = Fake
    torch.cuda = SimpleNamespace(
        is_available=lambda: cuda,
        is_bf16_supported=lambda: bf16,
        reset_peak_memory_stats=lambda: rec.add("torch.cuda.reset_peak_memory_stats"),
        max_memory_allocated=lambda: 6.0e9,
        get_device_properties=lambda index: SimpleNamespace(total_memory=16.0e9),
        get_device_name=lambda index: "Fake GPU",
    )

    def recording(name: str, result: Any):
        def call(*args: Any, **kwargs: Any) -> Any:
            rec.add(name, *args, **kwargs)
            return result() if callable(result) else result

        return call

    transformers = types.ModuleType("transformers")
    transformers.AutoTokenizer = SimpleNamespace(
        from_pretrained=recording("AutoTokenizer.from_pretrained", lambda: FakeSavable("tokenizer", rec))
    )
    transformers.AutoModelForCausalLM = SimpleNamespace(
        from_pretrained=recording("AutoModelForCausalLM.from_pretrained", lambda: Fake("hf_model"))
    )
    transformers.BitsAndBytesConfig = recording("BitsAndBytesConfig", lambda: Fake("bnb_config"))

    peft = types.ModuleType("peft")
    peft.LoraConfig = recording("LoraConfig", lambda: Fake("lora_config"))

    trl = types.ModuleType("trl")
    trl.SFTConfig = recording("SFTConfig", lambda: Fake("sft_config"))

    def sft_trainer(**kwargs: Any) -> FakeTrainer:
        rec.add("SFTTrainer", **kwargs)
        return FakeTrainer(rec, kwargs.get("model"))

    trl.SFTTrainer = sft_trainer

    datasets = types.ModuleType("datasets")

    def load_dataset(*args: Any, **kwargs: Any) -> FakeDataset:
        rec.add("load_dataset", *args, **kwargs)
        source = kwargs.get("data_files") or args[0]
        return FakeDataset(f"dataset:{source}", rec, dataset_columns)

    datasets.load_dataset = load_dataset

    unsloth = types.ModuleType("unsloth")

    def unsloth_from_pretrained(**kwargs: Any) -> tuple[Fake, FakeSavable]:
        rec.add("FastLanguageModel.from_pretrained", **kwargs)
        return Fake("unsloth_base_model"), FakeSavable("tokenizer", rec)

    def unsloth_get_peft_model(model: Any, **kwargs: Any) -> FakeSavable:
        rec.add("FastLanguageModel.get_peft_model", model, **kwargs)
        return FakeSavable("unsloth_peft_model", rec)

    unsloth.FastLanguageModel = SimpleNamespace(
        from_pretrained=unsloth_from_pretrained, get_peft_model=unsloth_get_peft_model
    )

    return {
        "torch": torch,
        "transformers": transformers,
        "peft": peft,
        "trl": trl,
        "datasets": datasets,
        "unsloth": unsloth,
    }


class FakeFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Serves the fake modules through the import system and records the order of first imports."""

    def __init__(self, modules: dict[str, types.ModuleType]) -> None:
        self.modules = modules
        self.order: list[str] = []

    def find_spec(
        self, fullname: str, path: Sequence[str] | None = None, target: types.ModuleType | None = None
    ) -> importlib.machinery.ModuleSpec | None:
        if fullname in self.modules:
            return importlib.util.spec_from_loader(fullname, self)
        return None

    def create_module(self, spec: importlib.machinery.ModuleSpec) -> types.ModuleType:
        self.order.append(spec.name)
        return self.modules[spec.name]

    def exec_module(self, module: types.ModuleType) -> None:
        return None


# Scenarios shared by the golden capture and the tests. Paths are relative to a temp cwd.
SCENARIOS: list[dict[str, Any]] = [
    {
        "name": "hf-defaults-bf16",
        "script": "hf",
        "cuda": True,
        "bf16": True,
        "clock": [0.0, 5.0, 0.0, 1.0, 0.0, 0.5, 0.0, 10.0],
        "argv": ["--data", "data/subset.jsonl", "--max-steps", "60", "--run-name", "hf-base", "--output-root", "runs"],
        "mkdirs": [],
    },
    {
        "name": "hf-t4-4bit-resume",
        "script": "hf",
        "cuda": True,
        "bf16": False,
        "clock": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 20.0],
        "argv": [
            "--data",
            "data/subset.jsonl",
            "--eval-data",
            "data/subset_eval.jsonl",
            "--load-in-4bit",
            "--no-packing",
            "--resume",
            "--run-name",
            "crashy",
            "--output-root",
            "runs",
            "--save-steps",
            "25",
            "--batch",
            "16",
            "--grad-accum",
            "1",
            "--max-length",
            "512",
            "--epochs",
            "2",
            "--lr",
            "1e-4",
        ],
        "mkdirs": ["runs/crashy/checkpoint-25"],
    },
    {
        "name": "hf-cpu-forced-bf16",
        "script": "hf",
        "cuda": False,
        "bf16": False,
        "clock": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 4.0],
        "argv": [
            "--data",
            "some-org/some-dataset",
            "--precision",
            "bf16",
            "--no-grad-ckpt",
            "--rank",
            "8",
            "--alpha",
            "32",
            "--dropout",
            "0.05",
            "--output-root",
            "runs",
            "--model",
            "google/gemma-3-4b-it",
            "--seed",
            "7",
        ],
        "mkdirs": [],
    },
    {
        "name": "unsloth-defaults-bf16",
        "script": "unsloth",
        "cuda": True,
        "bf16": True,
        "clock": [0.0, 5.0, 0.0, 1.0, 0.0, 0.5, 0.0, 10.0],
        "argv": [
            "--data",
            "data/subset.jsonl",
            "--max-steps",
            "60",
            "--run-name",
            "unsloth-base",
            "--output-root",
            "runs",
        ],
        "mkdirs": [],
    },
    {
        "name": "unsloth-t4-4bit-resume-no-checkpoint",
        "script": "unsloth",
        "cuda": True,
        "bf16": False,
        "clock": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 20.0],
        "argv": [
            "--data",
            "data/subset.jsonl",
            "--eval-data",
            "data/subset_eval.jsonl",
            "--load-in-4bit",
            "--no-grad-ckpt",
            "--resume",
            "--run-name",
            "crashy2",
            "--output-root",
            "runs",
            "--rank",
            "32",
            "--precision",
            "fp16",
        ],
        "mkdirs": [],
    },
]

FIXED_STRFTIME = "20260101-000000"
