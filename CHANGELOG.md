# Changelog

All notable changes to this project are documented in this file.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and the project uses [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.1.0] - 2026-12-31

The scripts became an installable, tested package. What the estimator, the training commands, the
load tester and the naive server compute is unchanged; tests compare them with outputs recorded
from the scripts before this change.

### Added

- Package `llm_lab` under `src/`, with console commands `llm-lab-vram`, `llm-lab-subset`,
  `llm-lab-train-hf`, `llm-lab-train-unsloth`, `llm-lab-compare`, `llm-lab-bench` and
  `llm-lab-naive-server`. The version is read at runtime from the installed package metadata.
- `pyproject.toml` with the GPU libraries in the optional extras `train` and `serve`, a `dev`
  dependency group, and `uv.lock`.
- `--log-level` and `--version` on every command. `LLM_LAB_LOG_LEVEL` sets the default level.
- Load tester: `--timeout`, `--lookup-tries`, and the environment defaults `BENCH_BASE_URL` and
  `BENCH_API_KEY`. The model lookup has a 10 second timeout and is tried up to three times.
- `.env.example` listing every environment variable the commands read.
- Test suite (pytest, hypothesis) that runs offline, type hints checked with ty, ruff lint and format
  settings, a Makefile, pre-commit hooks, a CI workflow for Python 3.11 to 3.15, Dependabot updates,
  `AGENTS.md`.
- `training/README.md`, an index of the notes and labs.

### Changed

- The study notes and `LABS.md` moved to `training/`.
- The scripts under `tools/`, `train/` and `serve/` are now launchers for the package. They take the
  same arguments and still run from a checkout without installing anything.
- Progress and warning lines are log records on stderr: `loaded ...` and `wrote ...` in the subset
  builder, `precision=... run_dir=...` in the training commands, and the header, `first error` and
  `appended to ...` lines in the load tester. Results stay on stdout.
- Arguments are validated before any work starts, and a bad value ends the command with exit code 2:
  counts and sizes must be positive, `--fraction` must be in (0, 1], `--dropout` in [0, 1),
  `--base-url` must start with `http://` or `https://`, `--port` must be a valid port,
  `--max-steps` must be positive or -1, local `--data`, `--eval-data` and `--dataset` files must exist.
- The estimator rejects `--model` together with `--params`. It used to ignore `--params`.
- The subset builder and `compare_runs` report a broken JSON line with file and line number, and
  an empty or unusable file with a one-line message and exit code 1.
- The load tester exits with code 1 and a message when no request succeeds. It used to stop with a
  traceback while rounding an empty percentile.
- The load tester removes a trailing slash from `--base-url`.
- The naive server answers a malformed request body with HTTP 400 and an error message.
- Install instructions use `pip install -e ".[train]"` / `".[serve]"` or `uv sync --extra ...`, and
  `hf auth login` for the Hugging Face login.
- Python 3.11 is the lowest supported version.

### Removed

- `requirements-train.txt` and `requirements-serve.txt`. The `train` and `serve` extras hold the
  same dependencies.
