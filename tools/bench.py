"""Same-protocol decode benchmark for OpenAI-compatible servers.

Usage: python3 -I bench.py BASE_URL MODEL LABEL [runs]
Streams a chat completion, measures time to first token (TTFT) and decode
tok/s = (completion_tokens - 1) / (t_last - t_first). Prints one JSON line per run.
BENCH_EXTRA='{"depth": 4}' merges extra request fields (e.g. MTPLX draft depth).
"""
import json
import os
import sys
import time
import urllib.request

PROMPTS = {
    "code": "Write a Python module implementing an LRU cache class with get, put, "
            "and a decorator for memoizing functions, with type hints and docstrings.",
    "chat": "Explain, in about 300 words, why the sky is blue and why sunsets are red.",
}


def run(base, model, prompt, max_tokens=768):
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    payload.update(json.loads(os.environ.get("BENCH_EXTRA") or "{}"))
    body = json.dumps(payload).encode()
    req = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    t_first = t_last = None
    chunks = 0
    usage = None
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            for ch in ev.get("choices", []):
                d = ch.get("delta", {})
                if any(d.get(k) for k in ("content", "reasoning_content", "reasoning", "tool_calls")):
                    now = time.perf_counter()
                    t_first = t_first or now
                    t_last = now
                    chunks += 1
    n = (usage or {}).get("completion_tokens") or chunks
    dec = None
    if t_first is not None and t_last is not None and t_last > t_first:
        dec = (n - 1) / (t_last - t_first)
    return {"ttft_s": round(t_first - t0, 2) if t_first is not None else None,
            "completion_tokens": n,
            "decode_tok_s": round(dec, 1) if dec else None,
            "total_s": round(time.perf_counter() - t0, 1)}


if __name__ == "__main__":
    base, model, label = sys.argv[1:4]
    runs = int(sys.argv[4]) if len(sys.argv) > 4 else 2
    run(base, model, "Say hi.", 16)  # warm-up
    for name, p in PROMPTS.items():
        for i in range(runs):
            print(json.dumps({"runtime": label, "prompt": name, "run": i + 1, **run(base, model, p)}), flush=True)
