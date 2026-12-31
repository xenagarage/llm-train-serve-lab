"""Benchmark prompts: short questions and a long shared system prompt for the prefix-caching lab.

Prompt modes (Lab 6, prefix caching):
  short          small unique prompts
  static-first   a long shared system prompt FIRST, dynamic bits last   -> cache friendly
  dynamic-first  a timestamp + user id BEFORE the same long prompt      -> cache never hits
"""

from __future__ import annotations

import random
import time

MODES = ("short", "static-first", "dynamic-first")
Message = dict[str, str]

QUESTIONS = [
    "How do I reset my password?",
    "Can I change the billing date on my plan?",
    "Why was my card declined?",
    "How do I export my data to CSV?",
    "What is your refund policy for annual plans?",
    "How do I add a teammate to my workspace?",
    "The dashboard is loading slowly. What can I check?",
    "Can I use the API on the free tier?",
    "How do I delete my account?",
    "Where can I download my invoices?",
]

POLICY = (
    "You are the support assistant for Acme Analytics. Follow these rules strictly. "
    "Be concise and friendly. Never invent features. If you are unsure, say so and offer to escalate. "
    "Billing questions: plans renew on the signup date; annual plans are refundable within 30 days; "
    "invoices are under Settings > Billing. Account questions: admins manage seats under Settings > Team; "
    "deleting an account is permanent after 14 days. Data questions: exports are available as CSV and "
    "Parquet from any table view; the API is available on all paid plans and in read-only mode on free. "
    "Performance questions: check filters, date ranges and the number of widgets per dashboard. "
)


def system_prompt(target_tokens: int) -> str:
    reps = max(1, (target_tokens * 4) // len(POLICY))   # ~4 chars per token
    return "\n".join(f"[Section {i + 1}] {POLICY}" for i in range(reps))


def build_messages(mode: str, i: int, static: str, rng: random.Random) -> list[Message]:
    """Messages for request number `i`. `rng` picks the question and the customer id."""
    q = rng.choice(QUESTIONS)
    if mode == "short":
        return [{"role": "user", "content": f"{q} (ticket {i})"}]
    dynamic = f"Current time: {time.time_ns()}. Customer id: {rng.randint(10**6, 10**7)}."
    if mode == "static-first":
        return [{"role": "system", "content": static},
                {"role": "user", "content": f"{dynamic}\n{q}"}]
    # dynamic-first: the very first tokens differ on every request, so no shared prefix exists
    return [{"role": "system", "content": f"{dynamic}\n{static}"},
            {"role": "user", "content": q}]
