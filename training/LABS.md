# Labs

Each lab answers one question from the [notes](notes/) by measuring it. Run every command from the repository root. Write your numbers in the tables. They will mean more to you than any blog post.

**Where to run:** Labs 0–1 run on a laptop. Labs 2–4 run on Kaggle/Colab (T4) or a rented GPU. Labs 5–10 need a CUDA GPU with vLLM (an L4, A100 or H100 on RunPod/Vast/Azure Spot). One H100 hour covers all the serving labs.

**Setup on a GPU box:**
```bash
git clone <this repo> && cd llm-train-serve-lab
export HF_HOME=/workspace/hf-cache RUNS_DIR=/workspace/runs    # persistent volume
pip install -e ".[train]"                                        # serving labs: pip install -e ".[serve]" in a separate virtualenv
hf auth login                                                    # accept the Gemma license on HF first
```
On Kaggle and Colab most of the training libraries are preinstalled, and `pip install unsloth` is often enough.
The scripts under `train/`, `serve/` and `tools/` then run straight from the checkout.

---

## Training

### Lab 0 · Will it fit? (laptop)
Predict memory before you rent anything.
```bash
python tools/vram_estimator.py --model gemma-3-4b --mode qlora --batch 2 --seq 1024 --gpu T4
python tools/vram_estimator.py --model gemma-3-4b --mode lora  --batch 2 --seq 1024 --gpu T4
python tools/vram_estimator.py --model gemma-3-12b --mode lora --batch 8 --seq 2048 --gpu H100
python tools/vram_estimator.py --model gemma-3-12b --mode lora --batch 8 --seq 2048 --gpu H100 --unsloth
```
- [ ] Which Gemma sizes can you LoRA-train on a free T4? With QLoRA?
- [ ] How much of the 12B run's memory is logits? What does `--unsloth` change?
- [ ] Later, compare a prediction against the `peak_mem_GB` a real run reports.

### Lab 1 · Build a subset (laptop)
```bash
python train/make_subset.py --dataset train/data/sample.jsonl --fraction 0.5 --eval-size 2 --stratify category --out data/sample_subset.jsonl
python train/make_subset.py --dataset HuggingFaceH4/no_robots --fraction 0.1 --stratify category --eval-size 200 --out data/subset.jsonl
```
- [ ] Open `train/data/sample.jsonl`: this is the chat format every script expects.
- [ ] Do the category shares match between the full set and the subset?
- [ ] What `--max-length` does it suggest? Use that value in Lab 3.

### Lab 2 · HF baseline vs Unsloth (tip 1)
Same data, same flags, fixed step count:
```bash
python train/train_lora_hf.py      --data data/subset.jsonl --max-steps 60 --run-name hf-base
python train/train_lora_unsloth.py --data data/subset.jsonl --max-steps 60 --run-name unsloth-base
python train/compare_runs.py
```
Watch `nvidia-smi` in a second terminal.

| run | GPU | load_s | train_s | tokens/s | peak_mem_GB | speedup |
|---|---|---|---|---|---|---|
| hf-base | | | | | | 1.0× |
| unsloth-base | | | | | | |

### Lab 3 · Ablate the speed tips, one at a time
Start from `unsloth-base` and change one flag per run:

| run | change | tip | tokens/s | peak_mem_GB | notes |
|---|---|---|---|---|---|
| no-pack | `--no-packing` | 2 | | | |
| big-batch | `--batch 16 --grad-accum 1` | 3 | | | same effective batch |
| short-seq | `--max-length <Lab 1 value>` | 4 | | | |
| qlora | `--load-in-4bit` | 5 | | | slower on big GPUs? |
| no-ckpt | `--no-grad-ckpt` | – | | | speed vs memory |

- [ ] Which single change gave the biggest speedup on *your* GPU?
- [ ] On a T4 (fp16), does the ranking change compared with an A100/H100 (bf16)?

### Lab 4 · Checkpoint, crash, resume
```bash
python train/train_lora_unsloth.py --data data/subset.jsonl --max-steps 200 --save-steps 25 --run-name crashy
# press Ctrl+C around step 80, then:
python train/train_lora_unsloth.py --data data/subset.jsonl --max-steps 200 --save-steps 25 --run-name crashy --resume
```
- [ ] Did it resume from step 75, and did the loss curve continue smoothly?
- [ ] How big is one `checkpoint-*` folder? (`du -sh $RUNS_DIR/crashy/checkpoint-*`)
- [ ] Bonus: run on a Vast.ai or Azure Spot instance with `RUNS_DIR` on a persistent volume, destroy the instance, and resume on a new one.

---

## Serving

Put the server in terminal 1 and the benchmark in terminal 2. Results append to `serve_results.jsonl`.

### Lab 5 · Naive server vs vLLM (lesson 1)
```bash
python serve/naive_server.py --port 8001
python serve/bench.py --base-url http://localhost:8001/v1 --concurrency 1  --requests 8  --label naive-c1
python serve/bench.py --base-url http://localhost:8001/v1 --concurrency 16 --requests 32 --label naive-c16

bash serve/vllm_recipes.sh baseline
python serve/bench.py --concurrency 1  --requests 8  --label vllm-c1
python serve/bench.py --concurrency 16 --requests 64 --label vllm-c16
python serve/bench.py --concurrency 64 --requests 256 --label vllm-c64
```

| label | req/s | out tok/s | TTFT p50 | TTFT p99 | ITL p50 |
|---|---|---|---|---|---|
| naive-c1 | | | | | |
| naive-c16 | | | | | |
| vllm-c1 | | | | | |
| vllm-c16 | | | | | |
| vllm-c64 | | | | | |

- [ ] At concurrency 1, the two are close. Why? (Hint: decode is memory-bound, see [notes/04-serving.md](notes/04-serving.md).)
- [ ] At concurrency 16, what happens to the naive server's TTFT p99?

### Lab 6 · Prefix caching (lesson 2)
```bash
bash serve/vllm_recipes.sh baseline
python serve/bench.py --mode static-first  --system-tokens 3000 --concurrency 8 --requests 48 --label prefix-static-first
python serve/bench.py --mode dynamic-first --system-tokens 3000 --concurrency 8 --requests 48 --label prefix-dynamic-first
# control group: restart with caching off
bash serve/vllm_recipes.sh no-prefix-cache
python serve/bench.py --mode static-first  --system-tokens 3000 --concurrency 8 --requests 48 --label nocache-static-first
```
- [ ] How much lower is TTFT for static-first? Check vLLM's log line `Prefix cache hit rate`.
- [ ] Go through a real prompt template from work: is anything dynamic near the top?

### Lab 7 · FP8 (lesson 3)
Use the 4B or 12B model on an H100/L40S. Run `baseline`, `fp8` and `fp8-kv`, benchmarking each at concurrency 64.
- [ ] Memory used by weights (vLLM logs it at startup), out tok/s, ITL p50.
- [ ] Spot-check quality: ask each version the same 5 questions.

### Lab 8 · Serve your own adapter (lesson 4)
```bash
ADAPTER=$RUNS_DIR/unsloth-base/final bash serve/vllm_recipes.sh lora
python serve/bench.py --model mine --label lora
python serve/bench.py --model google/gemma-3-1b-it --label lora-base   # same server, base model
ADAPTER=$RUNS_DIR/unsloth-base/final bash serve/vllm_recipes.sh merge   # then serve the merged model
```
- [ ] What is the overhead of serving through LoRA compared with the merged model?

### Lab 9 · Speculative decoding (lesson 6)
```bash
bash serve/vllm_recipes.sh spec-ngram
python serve/bench.py --concurrency 1  --label spec-c1
python serve/bench.py --concurrency 32 --requests 128 --label spec-c32
```
- [ ] Compare against `vllm-c1` and `vllm-c64`. Speculation helps at low load. Does it hurt at high load?
- [ ] N-gram speculation works best when the output repeats the prompt (RAG, code edits). Try a prompt like that.

### Lab 10 · Latency vs throughput, and goodput (lesson 7)
```bash
MAX_SEQS=4  bash serve/vllm_recipes.sh low-batch   # then MAX_SEQS=16, 64, 256
python serve/bench.py --concurrency 128 --requests 512 --slo-ttft 1000 --label seqs-4
```
- [ ] Plot `max-num-seqs` against `out_tok_per_s` and `ttft_p99_ms`. Where is the best goodput at an SLO of p99 TTFT < 1 s?
