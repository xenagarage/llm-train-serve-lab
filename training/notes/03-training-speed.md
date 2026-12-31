# 03 · Making each training run faster

**Symptom that started this:** laptop 40 min, H200 15 min. That is only about 2.7× faster, but an H200 should be more than 10× faster than a laptop GPU. When a big GPU gives a small speedup, **the GPU was waiting most of the time** (on downloads, data loading, padding, or tiny batches).

The result depends on four things: **the training script, the Gemma model, the LoRA config, and the dataset size.** Change one at a time and measure.

## The 7 tips

1. **Use Unsloth.** It is typically about 2× faster with less memory than plain HF/PEFT. *How* is explained below.
2. **Sequence packing** (`packing=True` in TRL's `SFTConfig`). Without packing, each short example is padded up to the longest one in its batch, so the GPU does real math on padding tokens. Packing concatenates examples into full-length sequences.
3. **bf16 and a big batch on large GPUs.** An H200 has 141 GB. Raise `per_device_train_batch_size` and lower `gradient_accumulation_steps` (keep their product, the *effective batch*, the same). A batch of 2–4 leaves most of the GPU's parallelism unused.
4. **Cap `max_seq_length` (`max_length` in TRL)** at what your data actually needs. Attention cost grows faster than linearly with length. `train/make_subset.py` prints p50/p95/max token lengths and suggests a value.
5. **Skip 4-bit QLoRA on big GPUs.** 4-bit weights must be dequantized on every forward pass, which costs extra compute. It only pays off when the model wouldn't fit otherwise.
6. **Separate download time from train time.** A fresh cloud machine can spend 5+ minutes downloading the model. The scripts print `load_s`, `data_s` and `train_s` separately. Use a [persistent volume](01-compute-options.md#persistent-volume).
7. **Experiment on a 10–20% subset.** Do the full run only once a config looks good.

## What a data subset should look like

- **Same format and same distribution** as the full dataset, just smaller. It is a *random sample*, not the first N rows: files are often sorted by source, topic or length.
- **Stratified** if there are categories (e.g. task type), so every category is still represented in the same proportions.
- **A fixed held-out eval set**, using the same eval examples for every experiment. Otherwise you can't compare runs.
- **A fixed seed**, so "subset v1" is the same data tomorrow.

```bash
python train/make_subset.py --dataset HuggingFaceH4/no_robots --split train \
    --fraction 0.1 --stratify category --eval-size 200 --out data/subset.jsonl
```

Each line is one conversation in chat format (see `train/data/sample.jsonl`):
```json
{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
```

The subset should rank configs the same way the full dataset would. It won't give the same final score.

## How Unsloth is faster

It doesn't change the math. It replaces the slow parts of the PyTorch/HF path with hand-written GPU kernels:

1. **Fused Triton kernels** for RoPE, RMSNorm, GeGLU/SwiGLU and cross-entropy. Each runs as one kernel instead of a chain of small PyTorch ops that each read from and write to GPU memory. Memory traffic, not math, is usually the bottleneck.
2. **Hand-derived LoRA backward pass.** Unsloth writes out the LoRA gradients itself and orders the matrix multiplications to do fewer FLOPs, instead of letting autograd record and replay every op.
3. **Chunked cross-entropy.** This is a big deal for Gemma's ~262k vocabulary: the loss is computed chunk by chunk, so the full `batch × seq × vocab` logits tensor (often 10+ GB) is never built. That frees memory for a bigger batch.
4. **"Unsloth" gradient checkpointing.** Saved activations are offloaded to CPU RAM asynchronously while the GPU keeps computing. You get checkpointing's memory savings with less of its slowdown.
5. **Padding-free batching.** No compute is spent on padding tokens.

In short: fewer memory round-trips, fewer wasted FLOPs, and less memory used, which lets you raise the batch size.

**Unsloth vs Axolotl:** Unsloth is a Python library you call from your own script and is the fastest on a single GPU. Axolotl is a YAML-config-driven trainer with lots of recipes and multi-GPU support, and it can use some of the same kernel optimizations. For hackathon-style quick iteration, Unsloth is the better fit.

## What to measure

The scripts print these at the end of every run:

| Metric | Meaning |
|---|---|
| `load_s` | Model download + load time (tip 6) |
| `train_s` | Pure training time |
| `tokens/s` | Training throughput, the number to compare between configs |
| `peak_mem_GB` | Peak GPU memory. If it is far below the GPU's total, raise the batch size (tip 3) |

Also run `watch -n1 nvidia-smi` in a second terminal. **GPU-Util constantly below ~90%** means something other than the GPU is the bottleneck.
