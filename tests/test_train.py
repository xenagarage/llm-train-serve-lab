"""The two training commands, run against recording fakes of the GPU libraries."""

from __future__ import annotations

import argparse
import importlib
import json
import logging
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import fake_ml
import pytest

from llm_lab.train import args as train_args
from llm_lab.train import config, data, report

SCENARIOS = {s["name"]: s for s in fake_ml.SCENARIOS}


def touch_data_files(argv: list[str]) -> None:
    """Create the local data files a scenario names, because the commands check that they exist."""
    for flag in ("--data", "--eval-data"):
        if flag in argv:
            spec = argv[argv.index(flag) + 1]
            if train_args.is_local_file_spec(spec):
                Path(spec).parent.mkdir(parents=True, exist_ok=True)
                Path(spec).write_text('{"messages": []}\n')


@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_run_makes_the_same_library_calls_as_the_original_script(
    name: str,
    golden: Any,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    fake_stack: Any,
    fake_clock: Any,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    scenario = SCENARIOS[name]
    expected = next(g for g in golden("train_runs.json") if g["name"] == name)
    monkeypatch.chdir(tmp_path)
    for d in scenario["mkdirs"]:
        Path(d).mkdir(parents=True)
    touch_data_files(scenario["argv"])
    rec, _ = fake_stack(cuda=scenario["cuda"], bf16=scenario["bf16"])
    fake_clock(scenario["clock"])
    monkeypatch.setattr(time, "strftime", lambda fmt: fake_ml.FIXED_STRFTIME)
    caplog.set_level(logging.INFO, logger="llm_lab")

    importlib.import_module(f"llm_lab.train.lora_{scenario['script']}").main(scenario["argv"])

    assert json.loads(json.dumps(rec.calls)) == expected["calls"]
    # The first line the original printed is now a log record; the rest is still stdout.
    assert f"{caplog.messages[0]}\n{capsys.readouterr().out}" == expected["stdout"]
    assert Path("runs/results.jsonl").read_text() == expected["results_jsonl"]
    dirs = sorted(p.as_posix() for p in Path(".").rglob("*") if p.is_dir() and p.parts[0] == "runs")
    assert dirs == expected["dirs"]


def test_unsloth_is_imported_before_the_libraries_it_patches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_stack: Any, fake_clock: Any
) -> None:
    scenario = SCENARIOS["unsloth-defaults-bf16"]
    monkeypatch.chdir(tmp_path)
    touch_data_files(scenario["argv"])
    _, finder = fake_stack(cuda=True, bf16=True)
    fake_clock(scenario["clock"])
    importlib.import_module("llm_lab.train.lora_unsloth").main(scenario["argv"])
    assert finder.order[0] == "unsloth"
    assert set(finder.order) == {"unsloth", "torch", "trl", "datasets"}


def test_package_imports_without_the_gpu_stack(repo: Path) -> None:
    code = (
        "import sys; import llm_lab.train.lora_hf, llm_lab.train.lora_unsloth, llm_lab.serve.naive_server, "
        "llm_lab.serve.bench, llm_lab.train.subset, llm_lab.train.compare, llm_lab.vram; "
        "heavy = {'torch', 'transformers', 'trl', 'peft', 'datasets', 'unsloth', 'fastapi', 'uvicorn'}; "
        "print(sorted(heavy & set(sys.modules)))"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True, cwd=repo)
    assert done.stdout.strip() == "[]"


def test_dataset_without_messages_column_stops_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fake_stack: Any, fake_clock: Any
) -> None:
    monkeypatch.chdir(tmp_path)
    argv = ["--data", "data/subset.jsonl", "--run-name", "bad-data", "--output-root", "runs"]
    touch_data_files(argv)
    rec, _ = fake_stack(cuda=True, bf16=True, dataset_columns=("prompt", "completion"))
    fake_clock([0.0, 1.0])
    with pytest.raises(SystemExit) as exit_info:
        importlib.import_module("llm_lab.train.lora_hf").main(argv)
    assert str(exit_info.value.code) == (
        "error: data/subset.jsonl: expected a 'messages' column, got ['prompt', 'completion']"
    )
    assert "SFTTrainer" not in [c["call"] for c in rec.calls]


def parse(*argv: str) -> argparse.Namespace:
    return train_args.build_parser("test").parse_args(list(argv))


def test_parser_defaults_are_the_documented_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("RUNS_DIR", raising=False)
    monkeypatch.delenv("LLM_LAB_LOG_LEVEL", raising=False)
    assert vars(parse()) == {
        "model": "google/gemma-3-1b-it",
        "data": "data/subset.jsonl",
        "eval_data": None,
        "run_name": None,
        "output_root": "runs",
        "max_length": 1024,
        "batch": 4,
        "grad_accum": 4,
        "packing": True,
        "load_in_4bit": False,
        "grad_ckpt": True,
        "precision": "auto",
        "epochs": 1.0,
        "max_steps": -1,
        "lr": 2e-4,
        "rank": 16,
        "alpha": None,
        "dropout": 0.0,
        "save_steps": 50,
        "resume": False,
        "seed": 3407,
        "log_level": "INFO",
    }


def test_output_root_defaults_to_runs_dir_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("RUNS_DIR", "/somewhere/persistent")
    assert parse().output_root == "/somewhere/persistent"


@pytest.mark.parametrize(
    "argv",
    [
        ["--batch", "0"],
        ["--max-length", "-1"],
        ["--grad-accum", "0"],
        ["--rank", "0"],
        ["--alpha", "0"],
        ["--lr", "0"],
        ["--epochs", "0"],
        ["--dropout", "1"],
        ["--save-steps", "0"],
        ["--max-steps", "0"],
        ["--max-steps", "-5"],
        ["--precision", "fp8"],
        ["--resume"],
        ["--data", "missing.jsonl"],
        ["--data", "org/dataset", "--eval-data", "missing_eval.json"],
    ],
)
def test_invalid_training_arguments_exit_with_code_2(
    argv: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    if "--data" not in argv:
        argv = ["--data", "org/dataset", *argv]
    with pytest.raises(SystemExit) as exit_info:
        train_args.parse_args(train_args.build_parser("test"), argv)
    assert exit_info.value.code == 2
    assert "error:" in capsys.readouterr().err


def test_hub_dataset_ids_are_not_checked_on_disk(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    args = train_args.parse_args(train_args.build_parser("test"), ["--data", "HuggingFaceH4/no_robots"])
    assert args.data == "HuggingFaceH4/no_robots"


def test_sft_kwargs_follow_the_flags(tmp_path: Path) -> None:
    kwargs = config.sft_kwargs(
        parse("--load-in-4bit", "--batch", "16", "--save-steps", "25"),
        tmp_path,
        "fp16",
        grad_ckpt_in_trainer=False,
        has_eval=True,
    )
    assert kwargs["optim"] == "adamw_8bit"
    assert (kwargs["bf16"], kwargs["fp16"]) == (False, True)
    assert (kwargs["eval_strategy"], kwargs["eval_steps"], kwargs["save_steps"]) == ("steps", 25, 25)
    assert kwargs["per_device_train_batch_size"] == 16
    assert kwargs["gradient_checkpointing"] is False
    assert kwargs["output_dir"] == str(tmp_path)
    plain = config.sft_kwargs(parse(), tmp_path, "bf16", grad_ckpt_in_trainer=True, has_eval=False)
    assert plain["optim"] == "adamw_torch_fused"
    assert (plain["eval_strategy"], plain["eval_steps"]) == ("no", None)
    assert (plain["seed"], plain["save_total_limit"], plain["warmup_steps"], plain["report_to"]) == (3407, 2, 5, "none")


@pytest.mark.parametrize(
    ("cuda", "bf16", "choice", "expected"),
    [
        (True, True, "auto", "bf16"),
        (True, False, "auto", "fp16"),
        (False, True, "auto", "fp16"),
        (False, False, "bf16", "bf16"),
        (True, True, "fp16", "fp16"),
    ],
)
def test_pick_precision(fake_stack: Any, cuda: bool, bf16: bool, choice: str, expected: str) -> None:
    fake_stack(cuda=cuda, bf16=bf16)
    assert config.pick_precision(choice) == expected
    assert repr(config.torch_dtype(expected)) == ("<torch.bfloat16>" if expected == "bf16" else "<torch.float16>")


def test_run_dir_and_checkpoint_detection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(time, "strftime", lambda fmt: "20260101-000000")
    unnamed = config.run_dir(parse("--output-root", str(tmp_path)), "hf")
    assert unnamed == tmp_path / "hf-20260101-000000" and unnamed.is_dir()
    named = config.run_dir(parse("--output-root", str(tmp_path), "--run-name", "exp1", "--resume"), "unsloth")
    assert named == tmp_path / "exp1"
    assert not config.has_checkpoint(named)
    (named / "checkpoint-50").mkdir()
    assert config.has_checkpoint(named)
    with pytest.raises(SystemExit, match="--resume needs --run-name"):
        config.run_dir(parse("--resume"), "hf")


def test_load_chat_dataset_uses_the_split_for_hub_ids(fake_stack: Any) -> None:
    rec, _ = fake_stack(cuda=False, bf16=False)
    data.load_chat_dataset("org/name", split="validation")
    assert rec.calls[0] == {"call": "load_dataset", "args": ["org/name"], "kwargs": {"split": "validation"}}


def fake_trainer(**state: Any) -> SimpleNamespace:
    defaults = {"num_input_tokens_seen": 50_000, "global_step": 10, "log_history": [{"loss": 1.23456}]}
    return SimpleNamespace(state=SimpleNamespace(**{**defaults, **state}))


def test_result_record_computes_throughput_from_train_time_only() -> None:
    gpu = report.GpuStats(peak_gb=9.876, total_gb=15.84, name="Tesla T4")
    result = report.build_result(
        {"load": 30.04, "train": 25.0}, fake_trainer(), parse("--rank", "8"), "exp1", "hf", "fp16", gpu
    )
    assert result["tokens_per_s"] == 2000
    assert (result["load_s"], result["train_s"]) == (30.0, 25.0)
    assert (result["peak_mem_GB"], result["gpu_mem_GB"], result["final_loss"]) == (9.88, 15.8, 1.2346)
    assert (result["run"], result["script"], result["rank"], result["gpu"]) == ("exp1", "hf", 8, "Tesla T4")


def test_result_record_without_tokens_losses_or_train_phase() -> None:
    trainer = fake_trainer(num_input_tokens_seen=None, log_history=[{"eval_loss": 2.0}])
    result = report.build_result({}, trainer, parse(), "r", "hf", "bf16", report.GpuStats(0.0, 0.0, "cpu"))
    assert (result["tokens"], result["tokens_per_s"], result["final_loss"]) == (0, None, None)


def test_hints_fire_on_unused_memory_and_slow_loading() -> None:
    gpu = report.GpuStats(4.0, 16.0, "gpu")
    both = report.hints({"load": 30.0, "train": 60.0}, gpu, load_in_4bit=True)
    assert len(both) == 2 and "25% of GPU memory" in both[0] and "drop --load-in-4bit" in both[0]
    assert "33% of wall time" in both[1]
    assert report.hints({"load": 1.0, "train": 60.0}, report.GpuStats(12.0, 16.0, "gpu"), False) == []
    assert report.hints({}, report.GpuStats(0.0, 0.0, "cpu"), False) == []


def test_phase_timer_records_each_phase(fake_clock: Any) -> None:
    fake_clock([0.0, 2.5, 0.0, 4.0])
    timer = report.PhaseTimer()
    with timer.phase("load"):
        pass
    with timer.phase("train"):
        pass
    assert timer.phases == {"load": 2.5, "train": 4.0}
