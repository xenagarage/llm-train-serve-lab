# 04 · Serving: inference engineering from zero

The scenario: a company serves an AI assistant and has no inference-engineering expertise. What should they learn, and in what order?

## Mental model: prefill vs decode

| Phase | What happens | Bottleneck | Metric users feel |
|---|---|---|---|
| **Prefill** | Reads the whole prompt in one pass | Compute (FLOPs) | **TTFT** (time to first token) |
| **Decode** | Generates one token at a time | **Memory bandwidth** | **ITL / TPOT** (time per output token) |

**Decode is memory-bound.** Each new token requires reading *all* the weights from GPU memory. An 8B model in bf16 is 16 GB, and an H100 reads about 3.35 TB/s, so one stream is capped at roughly 200 tok/s. Serving 64 users reads the weights once per step, almost as fast as serving one. **Batching is nearly free throughput**, and almost every serving optimization follows from that.

## Lesson 1: Don't serve with `model.generate()` in Flask

`serve/naive_server.py` is this anti-pattern, kept as a baseline for comparison. Use an inference engine instead:

- **vLLM**: the default choice, with an OpenAI-compatible API.
- **SGLang**: very fast, especially for shared prefixes, agents and structured output.
- **TensorRT-LLM**: the highest peak performance on NVIDIA GPUs, but more work to operate.

The 10–20× gain comes from:
- **Continuous batching**: new requests join the running batch at every decode step instead of waiting for the current batch to finish.
- **PagedAttention**: the KV cache is stored in fixed-size pages, like OS virtual memory, so little memory is wasted and more concurrent users fit.

## Lesson 2: Prefix caching

Assistants send the same long system prompt, tool definitions and few-shot examples with every request. The engine can compute that shared prefix's KV once and reuse it.
- On by default in recent vLLM, and in SGLang (as RadixAttention).
- **Put static content first and dynamic content last.** A timestamp or user name at the top of the prompt changes the prefix on every request, so the cache never hits.
- Multi-turn chat benefits automatically, because each turn reuses the earlier conversation.

## Lesson 3: Quantization

- **FP8 weights** (H100/H200/L40S): about half the memory and 1.5–2× faster decode, with near-zero quality loss. Try this first.
- **INT4 (AWQ/GPTQ)**: more savings but some quality risk. Evaluate it on your own tasks.
- **FP8 KV cache**: roughly doubles the concurrent users or context length that fit.

Decode is memory-bound, so fewer bytes per weight means faster tokens.

## Lesson 4: Multi-LoRA serving

Serve **one base model with many LoRA adapters** and pick the adapter per request (`"model": "support"`). Dozens of fine-tunes then share one GPU. If you only have one adapter, merge it into the base weights so there's zero overhead.

## Lesson 5: Use the smallest model that works

- A fine-tuned 4B–12B model often matches a general 70B model on a narrow task.
- **Routing**: send easy queries to the small model and hard ones to the big model.
- **Limit output length.** Output tokens are sequential and expensive, so set `max_tokens` and prompt for concise answers.

## Lesson 6: Latency techniques

- **Streaming**: perceived latency drops even when total time doesn't change.
- **Speculative decoding** (EAGLE, a draft model, n-gram): a cheap model proposes several tokens and the big model verifies them in one pass. Often 2–3× faster decode, mostly when traffic is light.
- **Chunked prefill**: long prompts stop stalling other users' decoding. On by default in recent vLLM.

## Lesson 7: Measure before tuning

- **TTFT** p50/p99, **ITL** p50/p99, **throughput** (tok/s per GPU, which sets cost per user), and **goodput** (req/s that still meet the latency targets).
- Load-test with realistic prompt and output lengths: `serve/bench.py`, `vllm bench serve`, GenAI-Perf, Locust.
- Throughput and latency trade off. **Pick the latency SLO first, then maximize throughput within it.**

## Lesson 8: Scaling out

- **Replicas before tensor parallelism.** Split a model across GPUs only if it doesn't fit on one.
- **Prefix-aware routing**: send a user back to the same replica so their prefix cache is reused (vLLM production stack, SGLang router, llm-d).
- At large scale: disaggregated prefill/decode, autoscaling on queue depth, and an app-level cache for repeated questions.

## Rollout order

1. vLLM + streaming
2. Restructure prompts for prefix caching
3. FP8
4. Load-test, set SLOs, tune `--max-num-seqs`
5. Smaller fine-tuned model + multi-LoRA + routing
6. Speculative decoding, replicas, smart routing

Steps 1–3 usually cut serving cost by **5–10×** with no change in quality.
