# LLM Train & Serve Lab

My hands-on practice repo for **fine-tuning LoRA adapters fast and cheaply** (aimed at Kaggle Gemma hackathons) and **serving LLMs efficiently** (the inference-engineering basics an AI-assistant company needs).

Every idea in [`training/notes/`](training/notes/) has a script you can run and a lab in [`training/LABS.md`](training/LABS.md) that makes you measure it yourself.

## Layout

```
training/              educational material (start here), indexed in training/README.md
  LABS.md                  step-by-step exercises + a results table to fill in
  notes/
    01-compute-options.md    where to get GPUs: free tiers, marketplaces, Azure credits
    02-gpu-memory-math.md    what "4B" means, bf16 vs fp16, will it fit on my GPU?
    03-training-speed.md     the 7 speed tips + how Unsloth actually works
    04-serving.md            inference engineering, from naive Flask to vLLM
    glossary.md              short definitions
    sources.md               links

src/llm_lab/           the package; the scripts below are thin launchers for it
  vram.py                "will this model fit?" calculator
  train/                 shared flags, run config, data loading, run report, subset builder, both trainers
  serve/                 load tester (prompts, metrics, client) and the naive baseline server

tools/
  vram_estimator.py      "will this model fit?" calculator (no dependencies, runs on a laptop)

train/
  make_subset.py         build a small, representative data subset + pick max_seq_length
  train_lora_hf.py       baseline: plain Transformers + PEFT + TRL
  train_lora_unsloth.py  same run with Unsloth, to compare speed
  compare_runs.py        print every recorded run as one comparison table
  data/sample.jsonl      what a chat-format training example looks like

serve/
  naive_server.py        the anti-pattern: HF generate() behind FastAPI, one request at a time
  vllm_recipes.sh        vLLM commands: baseline, FP8, multi-LoRA, speculative decoding
  bench.py               load tester: TTFT, ITL, throughput, p50/p99, prefix-cache experiment
```

## Quick start

```bash
# 1. Laptop, no GPU needed: will a model fit?
python tools/vram_estimator.py --model gemma-3-4b --mode qlora --gpu T4
python tools/vram_estimator.py --model gemma-3-12b --mode lora --batch 8 --seq 2048 --gpu H100

# 2. On a GPU machine (Kaggle / Colab / RunPod / Vast / Azure)
pip install -e ".[train]"
hf auth login                    # Gemma is gated: accept the license on its HF page first
python train/make_subset.py --fraction 0.1 --out data/subset.jsonl
python train/train_lora_unsloth.py --data data/subset.jsonl

# 3. Serving labs
pip install -e ".[serve]"        # in its own virtualenv: vLLM pins its own torch
bash serve/vllm_recipes.sh baseline
python serve/bench.py --concurrency 16 --requests 64
```

> **Model IDs:** the scripts default to `google/gemma-3-1b-it` because it is small, text-only, and fits on a free T4. Pass `--model` to use the Gemma version your competition requires.

## Persistent storage

Point the Hugging Face cache at storage that survives restarts so models download only once:

```bash
export HF_HOME=/workspace/hf-cache   # RunPod network volume / Vast volume / Azure data disk
```

See [training/notes/01-compute-options.md](training/notes/01-compute-options.md#persistent-volume).
