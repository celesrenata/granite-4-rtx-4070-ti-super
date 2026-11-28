#!/usr/bin/env python3
"""Inter-token stall probe (P5.0): streaming decoders while a large prefill arrives.

`gaps(times)` and `summarize(...)` are pure and unit-tested. The CLI starts N
streaming chat completions against an OpenAI-compatible endpoint, submits one
large prompt after --delay seconds, records per-chunk arrival times and prints
inter-token gaps before / during / after that submission as JSON.
"""
from __future__ import annotations

import argparse
import json
import statistics
import threading
import time
import urllib.request


def gaps(times: list[float]) -> list[float]:
    return [b - a for a, b in zip(times, times[1:])]


def _pct(xs: list[float], q: float) -> float | None:
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, int(q * len(s)))]


def summarize(times: list[float], t_submit: float, t_done: float) -> dict:
    """Gaps bucketed by when the later chunk arrived relative to the big request."""
    buckets: dict[str, list[float]] = {"before": [], "during": [], "after": []}
    for t, g in zip(times[1:], gaps(times)):
        key = "before" if t < t_submit else "during" if t <= t_done else "after"
        buckets[key].append(g)
    return {
        k: {"n": len(v), "max": max(v) if v else None, "p50": _pct(v, 0.5),
            "p95": _pct(v, 0.95), "mean": statistics.fmean(v) if v else None}
        for k, v in buckets.items()
    }


def _stream(url: str, body: dict, times: list[float]) -> None:
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as resp:
        for raw in resp:
            if raw.startswith(b"data:") and b"[DONE]" not in raw:
                times.append(time.monotonic())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--url", default="http://localhost:2701/v1/chat/completions")
    ap.add_argument("--model", default="granite-4.2-8b")
    ap.add_argument("--decoders", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=400)
    ap.add_argument("--big-file", required=True, help="text file used as the large prompt")
    ap.add_argument("--delay", type=float, default=5.0)
    args = ap.parse_args()
    big = open(args.big_file, encoding="utf-8").read()
    series: list[list[float]] = [[] for _ in range(args.decoders)]
    ths = [threading.Thread(target=_stream, args=(args.url, {
        "model": args.model, "stream": True, "max_tokens": args.max_tokens,
        "messages": [{"role": "user", "content": f"Count slowly from 1, run {i}."}]}, series[i]))
        for i in range(args.decoders)]
    for t in ths:
        t.start()
    time.sleep(args.delay)
    t_submit = time.monotonic()
    _stream(args.url, {"model": args.model, "stream": True, "max_tokens": 8,
                       "messages": [{"role": "user", "content": big}]}, [])
    t_done = time.monotonic()
    for t in ths:
        t.join()
    print(json.dumps({"submit_to_done_s": t_done - t_submit,
                      "decoders": [summarize(s, t_submit, t_done) for s in series]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
