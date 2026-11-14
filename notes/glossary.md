# Glossary

| Term | Meaning |
|---|---|
| **B (as in 4B)** | Billions of parameters |
| **Parameter / weight** | One learned number in the model |
| **VRAM** | GPU memory |
| **LoRA** | Low-Rank Adaptation: freeze the base model and train small add-on matrices (an *adapter*) |
| **QLoRA** | LoRA on top of a 4-bit quantized base model, to save memory |
| **Adapter** | The small trained LoRA weights (MBs), loaded on top of a base model |
| **Rank (r)** | Size of the LoRA matrices. Higher means more capacity and more memory. 8–64 is typical |
| **bf16 / fp16 / fp8** | Number formats, see [02](02-gpu-memory-math.md#number-formats-what-bf16-means) |
| **Quantization** | Storing weights in fewer bits (8, 4) |
| **Batch size** | Examples processed per forward pass |
| **Gradient accumulation** | Sum gradients over N small batches before one optimizer step, to simulate a bigger batch |
| **Effective batch** | `per_device_batch × grad_accum × num_gpus` |
| **Sequence length** | Tokens per training example (after truncation/packing) |
| **Packing** | Concatenating short examples into full-length sequences to avoid padding |
| **Gradient checkpointing** | Recompute activations in the backward pass instead of storing them |
| **Checkpoint** | Saved snapshot of the training state, so you can resume |
| **Persistent volume** | Storage that survives the GPU machine being deleted |
| **Spot / interruptible** | Cheap capacity the provider can reclaim at any time |
| **Reliability score** | Vast.ai metric for how consistently a host stays online |
| **TPU** | Google's AI accelerator chip; programmed with JAX/XLA |
| **Prefill / decode** | Reading the prompt / generating tokens one at a time |
| **KV cache** | Stored attention keys/values for every token in context |
| **TTFT** | Time to first token |
| **ITL / TPOT** | Inter-token latency / time per output token |
| **Throughput** | Tokens per second across all users |
| **Goodput** | Requests per second that still meet latency SLOs |
| **SLO** | Service-level objective, e.g. "p99 TTFT < 1 s" |
| **p50 / p99** | Median / 99th percentile (the worst 1%) |
| **Continuous batching** | Adding and removing requests from the running batch at every step |
| **PagedAttention** | KV cache stored in fixed-size pages (vLLM) |
| **Prefix caching** | Reusing the KV of a shared prompt prefix across requests |
| **Speculative decoding** | A cheap model drafts tokens and the big model verifies them in parallel |
| **Tensor parallelism (TP)** | Splitting one model's layers across several GPUs |
