# LLM Train & Serve Lab

Tools for two jobs, each built to report what it measured:

- **Fine-tuning LoRA adapters fast and cheaply.** LoRA (Low-Rank Adaptation) freezes a base model and trains small add-on matrices, called an adapter. The target is Kaggle Gemma hackathons.
- **Serving LLMs efficiently.** This covers the inference-engineering basics an AI-assistant company needs.

The repository holds an installable Python package (`llm_lab`), launcher scripts for it, and study material. Every idea in [`training/notes/`](training/notes/) has a command you can run and a lab in [`training/LABS.md`](training/LABS.md) that has you measure it yourself.

## What is in it

| Command | Script from a checkout | What it does |
|---|---|---|
| `llm-lab-vram` | `python tools/vram_estimator.py` | Estimates GPU memory (VRAM) for LoRA, QLoRA, full fine-tuning and serving. QLoRA is LoRA on a base model stored in 4 bits per weight. Runs on a laptop with no dependencies. |
| `llm-lab-subset` | `python train/make_subset.py` | Builds a small random or stratified training subset and a fixed held-out eval set, and suggests a `--max-length`. |
| `llm-lab-train-hf` | `python train/train_lora_hf.py` | Baseline LoRA fine-tune with Transformers, PEFT and TRL. |
| `llm-lab-train-unsloth` | `python train/train_lora_unsloth.py` | The same run with Unsloth, a library that replaces slow parts of the training path with faster GPU code. Flags are identical, so the two runs compare directly. |
| `llm-lab-compare` | `python train/compare_runs.py` | Prints every recorded run as one table with a speedup column. |
| `llm-lab-bench` | `python serve/bench.py` | Load-tests any OpenAI-compatible chat endpoint, which is a server that accepts the same HTTP requests as the OpenAI chat API. Reports TTFT (time to first token), ITL (inter-token latency), throughput and goodput (requests per second that met a latency target). |
| `llm-lab-naive-server` | `python serve/naive_server.py` | A deliberately slow server (`model.generate()` behind FastAPI, one request at a time), kept as the baseline that a real inference server has to beat. |
| | `bash serve/vllm_recipes.sh <recipe>` | Start commands for vLLM, an inference server for LLMs: baseline, FP8, multi-LoRA, speculative decoding. |

Each training run prints a run report (load time, train time, tokens per second, peak GPU memory, final loss) and appends it to `<output-root>/results.jsonl`. Each benchmark run prints a summary and appends it to `serve_results.jsonl`.

## Install

Python 3.11 or newer. The estimator, the subset builder, the comparison table and the load tester need no GPU.

```bash
# With uv (https://docs.astral.sh/uv/), which installs the exact versions in uv.lock
uv sync --locked                 # the package, the load tester's httpx, and the development tools
uv run llm-lab-vram --model gemma-3-4b --mode qlora --gpu T4

# Or with pip
pip install -e .
```

The estimator also runs straight from a checkout with nothing installed: `python tools/vram_estimator.py ...`.

The GPU libraries are optional extras, for a Linux machine with a CUDA GPU:

```bash
pip install -e ".[train]"        # torch, transformers, trl, peft, datasets, accelerate, bitsandbytes, unsloth
pip install -e ".[serve]"        # vllm, fastapi, uvicorn, transformers, peft
# with uv: uv sync --locked --extra train   or   uv sync --locked --extra serve
```

Install the two extras in separate virtual environments, because vLLM and Unsloth pin different torch versions. Unsloth and vLLM declare support for Python below 3.15, so use Python 3.11 to 3.14 on the GPU machine. `uv.lock` covers Linux and macOS. On Kaggle and Colab most of the training libraries are preinstalled, and `pip install unsloth` is often enough.

## Usage

```bash
# 1. Laptop, no GPU needed: will a model fit?
python tools/vram_estimator.py --model gemma-3-4b --mode qlora --gpu T4
python tools/vram_estimator.py --model gemma-3-12b --mode lora --batch 8 --seq 2048 --gpu H100

# 2. On a GPU machine (Kaggle / Colab / RunPod / Vast / Azure)
pip install -e ".[train]"
hf auth login                    # Gemma is gated: accept the license on its HF page first
python train/make_subset.py --fraction 0.1 --out data/subset.jsonl
python train/train_lora_unsloth.py --data data/subset.jsonl
python train/compare_runs.py

# 3. Serving labs
pip install -e ".[serve]"        # in its own virtualenv: vLLM pins its own torch
bash serve/vllm_recipes.sh baseline
python serve/bench.py --concurrency 16 --requests 64
```

Every command has `--help`. Results are printed on stdout. Progress, warnings and errors go to stderr through `logging`, with `--log-level` to change the detail. A wrong argument ends a command with exit code 2 before any model loads, and a runtime failure ends it with exit code 1.

> **Model IDs:** the commands default to `google/gemma-3-1b-it` because it is small, text-only, and fits on a free T4. Pass `--model` to use the Gemma version your competition requires.

### Settings

| Environment variable | Used by | Meaning |
|---|---|---|
| `HF_TOKEN` | Hugging Face libraries | Token for gated models such as Gemma. `hf auth login` stores one too. |
| `HF_HOME` | Hugging Face libraries | Model and dataset cache. |
| `RUNS_DIR` | training commands | Default for `--output-root` (otherwise `runs`). |
| `BENCH_BASE_URL`, `BENCH_API_KEY` | load tester | Defaults for `--base-url` and `--api-key`. |
| `LLM_LAB_LOG_LEVEL` | every command | Default for `--log-level` (`INFO`). |

[`.env.example`](.env.example) lists them with placeholder values.

Seeds are fixed by default and can be changed: `--seed 42` for the subset builder, `--seed 3407` for training, `--seed 0` for the load tester's choice of questions.

The load tester never retries a measured request, because a retry would hide the latency being measured. It retries only the model lookup that runs when `--model` is not given (three tries, 10 second timeout each). `--timeout` sets the time allowed for each phase of a measured request (default 600 seconds).

### Persistent storage

Point the Hugging Face cache at storage that survives restarts so models download only once:

```bash
export HF_HOME=/workspace/hf-cache   # RunPod network volume / Vast volume / Azure data disk
```

See [training/notes/01-compute-options.md](training/notes/01-compute-options.md#persistent-volume).

## Results

This repository contains no measured training or serving results. The result tables in [`training/LABS.md`](training/LABS.md) are blank on purpose: you fill them with the numbers your own runs print.

The figures quoted in [`training/notes/`](training/notes/) (prices, speedups, memory rules of thumb) are study notes taken from the pages listed in [`training/notes/sources.md`](training/notes/sources.md). They were not measured with this code.

The estimator prints estimates, stated as plus or minus 30%. The training commands print the measured peak memory at the end of every run, and that number is the one to trust.

## What is tested

`make check` runs the format check, lint, type check and 176 tests. The tests need no GPU, no model, no API key and no network. Measured on 31 December 2026 on macOS with Python 3.11, 3.12, 3.13, 3.14 and 3.15: all 176 tests pass on each, with 99.52% line and branch coverage of `src/llm_lab`.

The tests compare the package with outputs recorded from the original scripts ([`tests/golden/`](tests/golden/README.md)):

- the estimator's full output for twelve argument sets;
- the subset builder's output and written files for the sample data;
- the comparison table;
- every call the two training commands make into torch, transformers, peft, trl, datasets and unsloth, with those libraries replaced by recording fakes;
- a complete load-test run against a fake chat server with a fake clock;
- the naive server's HTTP responses with a fake tokenizer and model.

## Not tested

- **No training run.** Neither training command has been run on a GPU or with the real libraries as part of this work. The tests show that they pass the same arguments to the libraries as the original scripts did.
- **No real server.** The load tester has only been run against the fake server in the tests, and the naive server only with a fake model. No model was loaded and no port was opened.
- **`serve/vllm_recipes.sh`** has not been run.
- **The `train` and `serve` extras have never been installed.** `uv.lock` resolves them from package metadata: `serve` to vLLM 0.36.0 with torch 2.14.0, `train` to Unsloth 2026.12.19 with torch 2.16.0, transformers 5.27.1 and trl 1.20.0. The training code was written against transformers 4.56 and trl 0.20, and has not been run against the newer versions in the lock.
- **`pip install -e ".[train]"`, `pip install -e ".[serve]"` and `hf auth login`** have not been run here.
- **Linux and Windows.** Every local run was on macOS. The CI workflow targets Linux and has not run yet. The lockfile does not cover Windows.
- **Estimator accuracy.** No estimate has been compared with a real run in this repository.
- **Hub datasets and exact token counts** in the subset builder (`--dataset <hub id>`, `--tokenizer`) need the `datasets` and `transformers` libraries and are tested with fakes only.

## Layout

```
src/llm_lab/             the package
  vram.py                  "will this model fit?" estimator
  cli.py, jsonl.py         shared argument validators, logging setup, JSON Lines reader
  train/                   flags, run config, data loading, run report, subset builder, both trainers
  serve/                   prompts, metrics and client of the load tester; the naive baseline server

tools/ train/ serve/     launcher scripts at the paths the labs use
  train/data/sample.jsonl  what a chat-format training example looks like
  serve/vllm_recipes.sh    vLLM commands: baseline, FP8, multi-LoRA, speculative decoding

training/                educational material, indexed in training/README.md
  LABS.md                  step-by-step exercises with result tables to fill in
  notes/                   compute options, GPU memory math, training speed, serving, glossary, sources

tests/                   offline test suite; tests/golden holds outputs recorded from the original scripts
```

## Development

```bash
make check                  # uv sync --locked, ruff format --check, ruff check, ty check, pytest with coverage
UV_PYTHON=3.11 make check   # the same on another Python version
uvx pre-commit install      # optional: run ruff and whitespace hooks on every commit
```

[`AGENTS.md`](AGENTS.md) has the repository rules and [`CHANGELOG.md`](CHANGELOG.md) lists what changed in the restructuring.
