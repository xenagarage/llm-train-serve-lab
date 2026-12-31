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
import logging
import threading
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from typing import Any

from llm_lab.cli import add_common_args, port, setup_logging

DEFAULT_MODEL = "google/gemma-3-1b-it"

log = logging.getLogger(__name__)


def request_problem(req: Any) -> str | None:
    """Why a chat request body cannot be served, or None when it is usable."""
    if not isinstance(req, dict):
        return "the request body must be a JSON object"
    messages = req.get("messages")
    if not isinstance(messages, list) or not messages:
        return "'messages' must be a non-empty list"
    for i, m in enumerate(messages):
        if not isinstance(m, dict) or not isinstance(m.get("role"), str) or "content" not in m:
            return f"messages[{i}] must be an object with 'role' and 'content'"
    max_tokens = req.get("max_tokens", 256)
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        return "'max_tokens' must be a whole number of at least 1"
    temperature = req.get("temperature", 0)
    if temperature is not None and (
        isinstance(temperature, bool) or not isinstance(temperature, (int, float)) or temperature < 0
    ):
        return "'temperature' must be a number of at least 0"
    return None


def format_chunk(
    req_id: str, model_name: str, content: str | None, finish: str | None = None, usage: dict[str, int] | None = None
) -> str:
    """One server-sent event in the OpenAI streaming format: a content delta, a finish marker or usage."""
    body: dict[str, Any] = {
        "id": req_id,
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model_name,
        "choices": []
        if usage
        else [{"index": 0, "delta": {"content": content} if content else {}, "finish_reason": finish}],
    }
    if usage:
        body["usage"] = usage
    return f"data: {json.dumps(body)}\n\n"


def create_app(state: dict[str, Any]) -> Any:
    """Build the FastAPI app. `state` holds `name`, `tok` (tokenizer), `model` and `req_id`."""
    from fastapi import FastAPI
    from fastapi.responses import JSONResponse, StreamingResponse
    from transformers import TextIteratorStreamer

    app = FastAPI()
    lock = asyncio.Lock()  # the bottleneck, on purpose

    def chunk(content: str | None, finish: str | None = None, usage: dict[str, int] | None = None) -> str:
        return format_chunk(state["req_id"], state["name"], content, finish, usage)

    @app.get("/v1/models", response_model=None)
    async def models() -> dict[str, Any]:
        return {"object": "list", "data": [{"id": state["name"], "object": "model"}]}

    @app.post("/v1/chat/completions", response_model=None)
    async def chat(req: dict) -> Any:  # type: ignore[type-arg]
        problem = request_problem(req)
        if problem:
            return JSONResponse({"error": {"message": problem, "type": "invalid_request_error"}}, status_code=400)
        tok, model = state["tok"], state["model"]
        inputs = tok.apply_chat_template(
            req["messages"], add_generation_prompt=True, return_tensors="pt", return_dict=True
        ).to(model.device)
        prompt_len = inputs["input_ids"].shape[1]
        gen_kwargs = dict(
            **inputs,
            max_new_tokens=req.get("max_tokens", 256),
            do_sample=req.get("temperature", 0) > 0,
            temperature=req.get("temperature") or None,
        )

        if not req.get("stream"):
            async with lock:
                out = await asyncio.to_thread(model.generate, **gen_kwargs)
            new = out[0, prompt_len:]
            return JSONResponse(
                {
                    "id": str(uuid.uuid4()),
                    "object": "chat.completion",
                    "model": state["name"],
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": tok.decode(new, skip_special_tokens=True)},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": prompt_len, "completion_tokens": len(new)},
                }
            )

        async def stream() -> AsyncIterator[str]:
            async with lock:
                state["req_id"] = str(uuid.uuid4())
                streamer = TextIteratorStreamer(tok, skip_prompt=True, skip_special_tokens=True)
                thread = threading.Thread(target=model.generate, kwargs={**gen_kwargs, "streamer": streamer})
                thread.start()
                text = ""
                it = iter(streamer)

                def next_piece() -> str | None:
                    return next(it, None)

                while True:
                    piece = await asyncio.to_thread(next_piece)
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

    return app


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--port", type=port, default=8001)
    p.add_argument(
        "--host", default="127.0.0.1", help="use 0.0.0.0 only on a trusted network; there is no authentication"
    )
    add_common_args(p)
    return p


def main(argv: Sequence[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    setup_logging(args.log_level)

    # Imported here so --help and the tests work on a machine without the GPU stack.
    import torch
    import uvicorn
    from transformers import AutoModelForCausalLM, AutoTokenizer

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    log.info("loading %s as %s on %s:%d", args.model, dtype, args.host, args.port)
    state: dict[str, Any] = dict(
        name=args.model,
        req_id="",
        tok=AutoTokenizer.from_pretrained(args.model),
        model=AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map="auto").eval(),
    )
    uvicorn.run(create_app(state), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
