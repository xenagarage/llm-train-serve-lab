# 02 · GPU memory math: will it fit?

## What the "B" in model sizes means

**B = billions of parameters** (the learned numbers, or weights). `gemma-3-4b` has about 4 billion of them.

Each parameter takes a fixed number of bytes depending on its number format, so:

> **weights memory ≈ parameters × bytes per parameter**

| Format | Bytes/param | 1B model | 4B | 12B | 27B |
|---|---|---|---|---|---|
| fp32 | 4 | 4 GB | 16 GB | 48 GB | 108 GB |
| bf16 / fp16 | 2 | 2 GB | 8 GB | 24 GB | 54 GB |
| fp8 / int8 | 1 | 1 GB | 4 GB | 12 GB | 27 GB |
| 4-bit (QLoRA, AWQ) | ~0.5 | 0.5 GB | 2 GB | 6 GB | 13.5 GB |

That covers the weights only. Training and serving need memory on top of that (below).

## Number formats: what "bf16" means

A floating-point number is stored as **sign + exponent (range) + mantissa (precision)**.

| Format | Bits | Exponent | Mantissa | Notes |
|---|---|---|---|---|
| fp32 | 32 | 8 | 23 | Full precision, used for optimizer state |
| **bf16** | 16 | **8** | 7 | Same *range* as fp32, less precision. **The default for training.** |
| fp16 | 16 | 5 | 10 | More precision, tiny range, so values can overflow to `inf` (needs loss scaling) |
| fp8 (E4M3) | 8 | 4 | 3 | H100/H200/L40S+, mostly used for inference |

**Why bf16 wins for training:** gradients span a huge range of magnitudes. bf16 keeps fp32's range, so you don't get overflow (NaN) problems, and it halves the memory and doubles the speed compared with fp32.

**Hardware catch:** bf16 needs an **Ampere or newer** GPU (A100, RTX 30/40/50, L4, H100). **T4 and P100 don't support it**, so on Kaggle and Colab you must use fp16. The training scripts here detect this automatically (`torch.cuda.is_bf16_supported()`).

## Memory needed for training

| Component | Full fine-tune (bf16 mixed) | LoRA (bf16 base) | QLoRA (4-bit base) |
|---|---|---|---|
| Base weights | 2 B/param | 2 B/param | ~0.5 B/param |
| Gradients | 2 B/param | only on adapters | only on adapters |
| Optimizer (Adam m, v + fp32 master copy) | 12 B/param | only on adapters | only on adapters |
| **Rough total for weights + states** | **~16 B/param** | **~2 B/param** | **~0.6 B/param** |
| Activations | grow with batch × seq_len × hidden × layers | same | same |

LoRA trains small low-rank matrices (typically 0.5–2% of the parameters), so gradients and optimizer state become negligible. That is why a 4B model needs about 64 GB to fully fine-tune but only around 10 GB with LoRA.

**Activations** are the intermediate values kept for the backward pass. They grow with `batch × seq_len`, which is why a bigger batch or longer sequences can trigger OOM even when the model fits. **Gradient checkpointing** recomputes activations instead of storing them, trading about 20–30% speed for a large memory saving.

**Gemma-specific trap: the logits.** Gemma's vocabulary is about 262k tokens. The output layer produces `batch × seq_len × 262,144` numbers. At batch 8, seq 2048 and fp32, that is **17 GB** just for logits. Unsloth's chunked cross-entropy avoids building that tensor (see [03](03-training-speed.md)).

## Memory needed for inference (serving)

> **weights + KV cache + ~1–2 GB overhead**

The **KV cache** stores the attention keys and values of every token generated so far, for every concurrent user:

```
KV bytes = 2 (K and V) × layers × kv_heads × head_dim × tokens_in_context × concurrent_seqs × bytes
```

The KV cache sets how many users fit at once. vLLM pre-allocates most of the free GPU memory for it (`--gpu-memory-utilization 0.9`).

## Calculator

```bash
python tools/vram_estimator.py --model gemma-3-4b --mode qlora --batch 2 --seq 1024 --gpu T4
python tools/vram_estimator.py --model gemma-3-12b --mode lora --batch 8 --seq 2048 --gpu H100
python tools/vram_estimator.py --model gemma-3-12b --mode serve --seq 8192 --batch 32 --gpu H100
python tools/vram_estimator.py --params 7 --mode lora      # any model, by parameter count
```

These are estimates (±30%). The ground truth comes from running with `nvidia-smi` or `torch.cuda.max_memory_allocated()`, and the training scripts print peak memory at the end.

## Rules of thumb

- **LoRA in bf16:** you need roughly 2.5–3 GB of VRAM per billion parameters.
- **QLoRA:** roughly 1 GB per billion parameters, plus activations. A 4B model fits comfortably on a 16 GB T4. A 12B model is tight but possible with a short seq_len and batch 1–2.
- **Serving in bf16:** 2 GB per billion parameters, plus 20–40% headroom for the KV cache.
