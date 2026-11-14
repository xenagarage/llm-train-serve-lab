#!/usr/bin/env bash
# vLLM recipes for the serving labs. Run one at a time; each starts a server on $PORT.
#
#   bash serve/vllm_recipes.sh baseline
#   MODEL=google/gemma-3-4b-it bash serve/vllm_recipes.sh fp8
#   ADAPTER=runs/my-run/final bash serve/vllm_recipes.sh lora
#
# Then, in another terminal:  python serve/bench.py --label <recipe-name>
set -euo pipefail

MODEL="${MODEL:-google/gemma-3-1b-it}"
PORT="${PORT:-8000}"
MAX_LEN="${MAX_LEN:-8192}"
COMMON=(--port "$PORT" --max-model-len "$MAX_LEN" --gpu-memory-utilization 0.90)

case "${1:-help}" in
  baseline)       # Lab 5: continuous batching + PagedAttention + prefix caching (on by default)
    vllm serve "$MODEL" "${COMMON[@]}" ;;

  no-prefix-cache) # Lab 6: the control group for prefix caching
    vllm serve "$MODEL" "${COMMON[@]}" --no-enable-prefix-caching ;;

  fp8)            # Lab 7: FP8 weights (H100/H200/L40S/RTX 40xx+); ~half the memory, faster decode
    vllm serve "$MODEL" "${COMMON[@]}" --quantization fp8 ;;

  fp8-kv)         # Lab 7: FP8 weights + FP8 KV cache, so ~2x the concurrent sequences fit
    vllm serve "$MODEL" "${COMMON[@]}" --quantization fp8 --kv-cache-dtype fp8 ;;

  lora)           # Lab 8: one base model, many adapters, chosen per request via "model": "<name>"
    : "${ADAPTER:?set ADAPTER=path/to/adapter (e.g. runs/<run>/final)}"
    vllm serve "$MODEL" "${COMMON[@]}" --enable-lora --max-lora-rank 64 --max-loras 4 \
      --lora-modules "mine=$ADAPTER" ;;

  merge)          # Lab 8 alt: one adapter only -> merge into the base weights, zero LoRA overhead
    : "${ADAPTER:?set ADAPTER=path/to/adapter}"
    python - <<EOF
from peft import AutoPeftModelForCausalLM
from transformers import AutoTokenizer
m = AutoPeftModelForCausalLM.from_pretrained("$ADAPTER", dtype="auto").merge_and_unload()
m.save_pretrained("$ADAPTER-merged"); AutoTokenizer.from_pretrained("$MODEL").save_pretrained("$ADAPTER-merged")
print("saved $ADAPTER-merged. Serve it with: MODEL=$ADAPTER-merged bash serve/vllm_recipes.sh baseline")
EOF
    ;;

  spec-ngram)     # Lab 9: speculative decoding with prompt lookup (no draft model needed)
    vllm serve "$MODEL" "${COMMON[@]}" \
      --speculative-config '{"method": "ngram", "num_speculative_tokens": 4, "prompt_lookup_max": 4}' ;;

  low-batch)      # Lab 10: cap concurrent sequences to see the latency/throughput trade-off
    vllm serve "$MODEL" "${COMMON[@]}" --max-num-seqs "${MAX_SEQS:-4}" ;;

  bench)          # vLLM's own benchmark (random data, fixed lengths) against a running server
    vllm bench serve --model "$MODEL" --port "$PORT" --dataset-name random \
      --random-input-len 1024 --random-output-len 256 --num-prompts 200 --max-concurrency 32 ;;

  *)
    grep -E '^  [a-z0-9-]+\)' "$0" | sed 's/)//' ; exit 1 ;;
esac
