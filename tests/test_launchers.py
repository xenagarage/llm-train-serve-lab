"""The scripts at the paths the labs use must keep working from a checkout, without installing the package."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

LAUNCHERS = [
    "tools/vram_estimator.py",
    "train/make_subset.py",
    "train/compare_runs.py",
    "train/train_lora_hf.py",
    "train/train_lora_unsloth.py",
    "serve/bench.py",
    "serve/naive_server.py",
]


def run(repo: Path, script: str, *argv: str, cwd: Path | None = None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    return subprocess.run(
        [sys.executable, str(repo / script), *argv], capture_output=True, text=True, cwd=cwd or repo, env=env
    )


@pytest.mark.parametrize("script", LAUNCHERS)
def test_help_works_without_the_gpu_stack(repo: Path, script: str) -> None:
    done = run(repo, script, "--help")
    assert done.returncode == 0, done.stderr
    assert done.stdout.startswith("usage: " + Path(script).name)
    assert "--log-level" in done.stdout


def test_lab_1_command_runs_from_the_repo_root(repo: Path, tmp_path: Path) -> None:
    out = tmp_path / "sample_subset.jsonl"
    done = run(
        repo,
        "train/make_subset.py",
        "--dataset",
        "train/data/sample.jsonl",
        "--fraction",
        "0.5",
        "--eval-size",
        "2",
        "--stratify",
        "category",
        "--out",
        str(out),
    )
    assert done.returncode == 0, done.stderr
    assert "suggested --max-length 256" in done.stdout
    assert "INFO llm_lab.train.subset: loaded 12 conversations from train/data/sample.jsonl" in done.stderr
    assert len(out.read_text().splitlines()) == 5


def test_errors_use_stderr_and_a_non_zero_exit_code(repo: Path, tmp_path: Path) -> None:
    done = run(repo, "train/compare_runs.py", "--file", "missing.jsonl", cwd=tmp_path)
    assert done.returncode == 1 and done.stdout == ""
    assert "missing.jsonl not found" in done.stderr
    done = run(repo, "train/train_lora_hf.py", "--data", "missing.jsonl", cwd=tmp_path)
    assert done.returncode == 2 and "--data: file not found: missing.jsonl" in done.stderr
