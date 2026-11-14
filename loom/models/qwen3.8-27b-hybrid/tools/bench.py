#!/usr/bin/env python3
"""Measure decode and prefill on a running Loom OpenAI endpoint.

Decode: streamed chat completion, steady-state inter-token rate between the
first and last delta. Prefill: a long prompt with a tiny completion, taking
time-to-first-token as the prefill latency.

Both are reported as medians over repeated trials, with the server's own
usage accounting (prompt_tokens / completion_tokens) so the client does not
guess token counts.
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import urllib.request

WORDS = (
    "the quick brown fox jumps over the lazy dog while a patient heron "
    "watches from the riverbank and the afternoon light falls across the "
    "water in long slow bands of amber and grey "
)


def post(url: str, body: dict, timeout: float = 900.0):
    data = json.dumps(body).encode()
    request = urllib.request.Request(
        url, data=data, headers={"Content-Type": "application/json"}
    )
    return urllib.request.urlopen(request, timeout=timeout)


def stream_chat(url: str, prompt: str, max_tokens: int) -> dict:
    body = {
        "model": "qwen3.8-27b",
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
        "stream_options": {"include_usage": True},
        "chat_template_kwargs": {"enable_thinking": False},
    }
    start = time.perf_counter()
    first = None
    deltas = 0
    usage = {}
    with post(url + "/v1/chat/completions", body) as response:
        for raw in response:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            chunk = json.loads(payload)
            if chunk.get("usage"):
                usage = chunk["usage"]
            for choice in chunk.get("choices") or []:
                delta = choice.get("delta") or {}
                if delta.get("content"):
                    if first is None:
                        first = time.perf_counter()
                    deltas += 1
    end = time.perf_counter()
    return {
        "ttft_s": (first - start) if first else None,
        "total_s": end - start,
        "deltas": deltas,
        "usage": usage,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://127.0.0.1:8082")
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--decode-tokens", type=int, default=128)
    parser.add_argument("--prefill-tokens", type=int, default=1024)
    parser.add_argument("--label", default="")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    # Decode: short prompt so the measurement is dominated by generation.
    decode_prompt = "Explain in detail how a river forms, step by step."
    decodes = []
    for _ in range(args.trials):
        r = stream_chat(args.url, decode_prompt, args.decode_tokens)
        tokens = r["usage"].get("completion_tokens") or r["deltas"]
        span = r["total_s"] - (r["ttft_s"] or 0.0)
        rate = (tokens - 1) / span if span > 0 and tokens > 1 else None
        decodes.append({"rate": rate, "ttft": r["ttft_s"], "tokens": tokens,
                        "total": r["total_s"]})
        time.sleep(1.0)

    # Prefill: as many characters as the token target implies (~4 chars/token).
    prefill_prompt = (WORDS * ((args.prefill_tokens * 4) // len(WORDS) + 1))[
        : args.prefill_tokens * 4
    ]
    prefills = []
    for _ in range(args.trials):
        body = {
            "model": "qwen3.8-27b",
            "messages": [{"role": "user", "content": prefill_prompt}],
            "max_tokens": 4,
            "temperature": 0.0,
            "stream": False,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        start = time.perf_counter()
        with post(args.url + "/v1/chat/completions", body) as response:
            reply = json.loads(response.read())
        elapsed = time.perf_counter() - start
        prompt_tokens = reply["usage"]["prompt_tokens"]
        prefills.append(
            {"prompt_tokens": prompt_tokens, "total_s": elapsed,
             "rate": prompt_tokens / elapsed if elapsed else None}
        )
        time.sleep(1.0)

    decode_rates = [d["rate"] for d in decodes if d["rate"]]
    prefill_rates = [p["rate"] for p in prefills if p["rate"]]
    summary = {
        "label": args.label,
        "decode_tokens": args.decode_tokens,
        "prefill_target": args.prefill_tokens,
        "decode_tps_median": statistics.median(decode_rates) if decode_rates else None,
        "decode_tps_trials": decode_rates,
        "decode_ttft_median_s": statistics.median(
            [d["ttft"] for d in decodes if d["ttft"]]
        ) if decodes else None,
        "prefill_tokens": prefills[0]["prompt_tokens"] if prefills else None,
        "prefill_tps_median": statistics.median(prefill_rates) if prefill_rates else None,
        "prefill_tps_trials": prefill_rates,
        "detail": {"decode": decodes, "prefill": prefills},
    }
    print(json.dumps(summary, indent=2))
    if args.out:
        with open(args.out, "w", encoding="utf-8") as handle:
            json.dump(summary, handle, indent=2)


if __name__ == "__main__":
    main()
