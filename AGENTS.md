# AGENTS.md

Guidance for coding agents and new contributors.

## Setup and checks

Requires [uv](https://docs.astral.sh/uv/) and Python 3.11 or newer. No GPU and no model download is needed.

```bash
uv sync --locked          # dev tools only; the GPU extras (train, serve) are never needed for checks
make check                # sync, format check, lint, type check, tests with coverage
make format-check         # ruff format --check .
make lint                 # ruff check .
make typecheck            # ty check
make test                 # pytest with coverage; fails below the threshold in the Makefile
make format               # rewrites files: ruff format + safe lint fixes
UV_PYTHON=3.11 make check # same checks on another interpreter (CI runs 3.11 to 3.15)
```

## Layout

```
src/llm_lab/            the package
  vram.py               GPU memory estimator
  cli.py, jsonl.py      shared argument validators, logging setup, JSON Lines reader
  train/                args, config, data, report, subset, compare, lora_hf, lora_unsloth
  serve/                prompts, metrics, bench (load tester), naive_server (baseline to beat)
tools/ train/ serve/    thin launchers at the paths the labs use, plus serve/vllm_recipes.sh
train/data/sample.jsonl sample chat-format data used by Lab 1 and the tests
tests/                  pytest suite; fake_*.py replace the GPU libraries and the chat endpoint
tests/golden/           outputs recorded from the pre-restructuring scripts
training/               educational material: LABS.md and notes/
```

## Rules

- Measured results are never edited. That covers `tests/golden/`, numbers in the README and in
  `training/`, and any results a reader fills into the lab tables.
- Educational material lives in `training/`. Code the labs run stays in `src/llm_lab`; lab text points to it.
- Do not change what the training, serving, estimating or scoring code computes without saying so in
  `CHANGELOG.md`. A refactor must keep the golden tests passing without touching the golden files.
- `torch`, `transformers`, `trl`, `peft`, `datasets`, `unsloth`, `fastapi` and `uvicorn` are imported
  inside functions, never at module level. In `lora_unsloth.py`, `unsloth` must be the first of them.
- Tests run offline: no GPU, no model, no API key, no network. Use the fakes in `tests/`.
- Results go to stdout. Diagnostics go through `logging` to stderr.
- Commands in `training/LABS.md` and the README must keep working from the repository root.
- New settings are command-line flags, with an environment variable default where a secret or a
  machine-specific path is involved. Document environment variables in `.env.example`.
- Never commit a real token. `.env` is ignored.
- Raise `COV_MIN` in the Makefile only to a value you measured; do not lower it to make a change pass.
- Every public function has type hints. Update `uv.lock` with `uv lock` when dependencies change.
