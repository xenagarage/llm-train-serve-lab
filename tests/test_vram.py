from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from hypothesis import given
from hypothesis import strategies as st

from llm_lab import vram

GB = 1e9
GEMMA_4B = vram.PRESETS["gemma-3-4b"]


def test_output_matches_the_original_script(golden: Any, capsys: pytest.CaptureFixture[str]) -> None:
    for case in golden("vram_cases.json"):
        vram.main(case["args"])
        assert capsys.readouterr().out == case["stdout"], case["args"]


def test_launcher_script_runs_from_a_checkout(golden: Any, repo: Path) -> None:
    case = golden("vram_cases.json")[0]
    done = subprocess.run(
        [sys.executable, str(repo / "tools" / "vram_estimator.py"), *case["args"]],
        capture_output=True,
        text=True,
        check=True,
        cwd=repo,
    )
    assert done.stdout == case["stdout"]


def test_weights_memory_is_parameters_times_bytes() -> None:
    args = vram.build_parser().parse_args(["--model", "gemma-3-12b", "--mode", "serve", "--precision", "fp8"])
    label, weight_bytes = vram.estimate(args).rows[0]
    assert label == "weights (fp8)"
    assert weight_bytes == pytest.approx(12.2 * GB)


def test_lora_trainable_params_formula() -> None:
    assert vram.lora_trainable_params(GEMMA_4B, 16) == 34 * 16 * 22 * 2560


def test_kv_cache_uses_the_sliding_window_on_local_layers() -> None:
    # 34 layers, 1 global every 6 -> 5 global layers see the full context, 29 see at most 1024 tokens
    per_token_layer = 2 * 4 * 256 * 2.0
    assert vram.kv_cache_bytes(GEMMA_4B, 4096, 1, 2.0, use_window=True) == per_token_layer * (5 * 4096 + 29 * 1024)
    assert vram.kv_cache_bytes(GEMMA_4B, 4096, 1, 2.0, use_window=False) == per_token_layer * 34 * 4096


def test_chunked_logits_are_an_eighth() -> None:
    assert vram.logits_bytes(GEMMA_4B, 8, 2048, chunked=True) * 8 == vram.logits_bytes(GEMMA_4B, 8, 2048, chunked=False)
    assert vram.logits_bytes(GEMMA_4B, 8, 2048, chunked=False) == 8 * 2048 * 262_144 * 8.0


def test_generic_arch_guesses_a_shape_from_the_parameter_count() -> None:
    arch = vram.generic_arch(7, 128_000)
    assert (arch.layers, arch.hidden, arch.kv_heads, arch.head_dim, arch.sliding_window) == (32, 4224, 8, 128, None)
    assert vram.generic_arch(30, 50_000).layers == 64
    assert vram.generic_arch(0.01, 1000).hidden == 1024


@pytest.mark.parametrize(
    ("ratio", "verdict"), [(0.5, "fits comfortably"), (0.8, "fits, but tight"), (0.95, "probably OOM")]
)
def test_gpu_verdict_thresholds(ratio: float, verdict: str) -> None:
    line, _ = vram.gpu_verdict(ratio * 16 * GB, "T4", "serve")
    assert line.endswith(verdict)


def test_gpu_verdict_notes_depend_on_mode() -> None:
    assert vram.gpu_verdict(20 * GB, "T4", "serve")[1] == []
    assert "To fit" in vram.gpu_verdict(20 * GB, "T4", "lora")[1][0]
    assert vram.gpu_verdict(2 * GB, "T4", "qlora")[1][0].endswith("(tip 5).")
    assert vram.gpu_verdict(2 * GB, "T4", "lora")[1][0].endswith("(tip 3).")


@pytest.mark.parametrize(
    "argv",
    [
        [],
        ["--model", "gemma-3-4b", "--params", "7"],
        ["--model", "gemma-3-4b", "--batch", "0"],
        ["--model", "gemma-3-4b", "--seq", "-5"],
        ["--model", "gemma-3-4b", "--rank", "1.5"],
        ["--params", "0"],
        ["--params", "nan"],
        ["--model", "gemma-9"],
        ["--model", "gemma-3-4b", "--gpu", "TI-84"],
    ],
)
def test_invalid_arguments_exit_with_code_2(argv: list[str], capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        vram.main(argv)
    assert exit_info.value.code == 2
    assert "error:" in capsys.readouterr().err


@given(seq=st.integers(1, 200_000), batch=st.integers(1, 512), preset=st.sampled_from(sorted(vram.PRESETS)))
def test_sliding_window_never_increases_the_kv_cache(seq: int, batch: int, preset: str) -> None:
    arch = vram.PRESETS[preset]
    windowed = vram.kv_cache_bytes(arch, seq, batch, 2.0, use_window=True)
    assert 0 < windowed <= vram.kv_cache_bytes(arch, seq, batch, 2.0, use_window=False)


@given(seq=st.integers(1, 100_000), batch=st.integers(1, 256))
def test_kv_cache_is_linear_in_concurrent_sequences(seq: int, batch: int) -> None:
    one = vram.kv_cache_bytes(GEMMA_4B, seq, 1, 1.0, use_window=True)
    assert vram.kv_cache_bytes(GEMMA_4B, seq, batch, 1.0, use_window=True) == batch * one


@given(batch=st.integers(1, 64), seq=st.integers(1, 8192))
def test_gradient_checkpointing_never_needs_more_activation_memory(batch: int, seq: int) -> None:
    with_ckpt = vram.activations_bytes(GEMMA_4B, batch, seq, True, 2.0)
    assert with_ckpt <= vram.activations_bytes(GEMMA_4B, batch, seq, False, 2.0)
