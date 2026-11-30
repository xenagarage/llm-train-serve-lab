#!/usr/bin/env python3
"""THE ANTI-PATTERN: HF `model.generate()` behind FastAPI. Kept as a baseline to beat.

It speaks the same OpenAI-compatible API as vLLM (streaming included), so serve/bench.py
can load-test both and you can compare the numbers directly (Lab 5).

What is wrong with it:
  * one request at a time (the lock): user #16 waits for 15 full generations
  * no continuous batching: the GPU reads all the weights once per token for ONE user
  * KV cache memory is allocated per request and padded, not paged
  * no prefix caching: the same system prompt is recomputed on every request

    python serve/naive_server.py --model google/gemma-3-1b-it --port 8001
    python serve/bench.py --base-url http://localhost:8001/v1 --concurrency 8 --requests 32
"""

from __future__ import annotations

import argparse
import asyncio
import json
import threading
import time
import uuid

import torch
import uvicorn
from fastapi import FastAPI
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer

app = FastAPI()
STATE: dict = {}
LOCK = asyncio.Lock()   # the bottleneck, on purpose


def chunk(content: str | None, finish: str | None = None, usage: dict | None = None) -> str:
    body = {
        "id": STATE["req_id"], "object": "chat.completion.chunk", "created": int(time.time()),
        "model": STATE["name"],
        "choices": [] if usage else [{"index": 0, "delta": {"content": content} if content else {},
                                      "finish_reason": finish}],
    }
    if usage:
        body["usage"] = usage
    return f"data: {json.dumps(body)}\n\n"


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": STATE["name"], "object": "model"}]}


@app.post("/v1/chat/completions")
async def chat(req: dict):
    tok, model = STATE["tok"], STATE["model"]
    inputs = tok.apply_chat_template(req["messages"], add_generation_prompt=True,
                                     return_tensors="pt", return_dict=True).to(model.device)
    prompt_len = inputs["input_ids"].shape[1]
    gen_kwargs = dict(**inputs, max_new_tokens=req.get("max_tokens", 256),
                      do_sample=req.get("temperature", 0) > 0, temperature=req.get("temperature") or None)

    if not req.get("stream"):
        async with LOCK:
            out = await asyncio.to_thread(model.generate, **gen_kwargs)
        new = out[0, prompt_len:]
        return JSONResponse({
            "id": str(uuid.uuid4()), "object": "chat.completion", "model": STATE["name"],
            "choices": [{"index": 0, "message": {"role": "assistant",
                                                 "content": tok.decode(new, skip_special_tokens=True)},
                         "finish_reason": "stop"}],
            "usage": {"prompt_tokens": prompt_len, "completion_tokens": len(new)},
        })

    async def stream():
        async with LOCK:
            STATE["req_id"] = str(uuid.uuid4())
            streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
            thread = threading.Thread(target=model.generate, kwargs={**gen_kwargs, "streamer": streamer})
            thread.start()
            text = ""
            it = iter(streamer)
            while True:
                piece = await asyncio.to_thread(next, it, None)
                if piece is None:
                    break
                if piece:
                    text += piece
                    yield chunk(piece)
            thread.join()
            yield chunk(None, finish="stop")
            if (req.get("stream_options") or {}).get("include_usage"):
                # the streamer yields word-sized pieces, not tokens, so re-tokenize to count
                n = len(tok.encode(text, add_special_tokens=False))
                yield chunk(None, usage={"prompt_tokens": prompt_len, "completion_tokens": n})
            yield "data: [DONE]\n\n"

    return StreamingResponse(stream(), media_type="text/event-stream")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="google/gemma-3-1b-it")
    p.add_argument("--port", type=int, default=8001)
    p.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 only on a trusted network; there is no authentication")
    args = p.parse_args()
    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    STATE.update(name=args.model, req_id="",
                 tok=AutoTokenizer.from_pretrained(args.model),
                 model=AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="auto").eval())
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
