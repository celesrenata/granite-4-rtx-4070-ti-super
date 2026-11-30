#!/usr/bin/env python3
"""P5.1 Stage 2 API-level scenario driver (stdlib only, runs on gremlin-1 next to the staging API; reuses the P5.0 Ctx).
Protocol: Granite docs/p5-1-protocols/s2-scheduler-PROTOCOL-2026-11-29.md sections 3, 4, 6.
  matrix  --label L --pass N --readers 1,2,3 --modes sync,stag --rounds 3 --warm 1    one task per reader per round (section 4)
  stall   --label L --trials 5 --warm 1                                               2 decoders + one cold doc_32k at +4 s (section 3)
  idle4   --label L --repeats 3                                                        4 conversations, cold then new question (section 6)
  abandon --label L                                                                    send a cold doc_32k request, close the socket after 3 s (F4)
  probe   --label L --text T --max-tokens N                                            one fixed request (F4 reference and follow-up)
Every record carries the key fields the analysis joins on. Nonces are a pure function of the key, so the same prompt is sent in
every arm (the reply of arm P0 is the validation reference)."""
from __future__ import annotations
import argparse
import json
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from p5_run import DEC_PROMPT, Q_OK, Q_SUM, Ctx, nonce  # noqa: E402

DOCS = ["doc_17k", "doc_32k", "doc_25k_cached"]


def cmd_matrix(c: Ctx, a: argparse.Namespace) -> None:
    for readers in [int(x) for x in a.readers.split(",")]:
        for mode in a.modes.split(","):
            for rnd in range(a.warm + a.rounds):
                k = rnd - a.warm  # warm-up rounds are -1, -2, ... (distinct nonces)
                go = threading.Event()
                t0 = [0.0]

                def work(r: int) -> None:
                    go.wait()
                    delay = t0[0] + (r * a.stagger if mode == "stag" else 0.0) - time.time()
                    if delay > 0:
                        time.sleep(delay)
                    doc = DOCS[(k + r) % len(DOCS)]
                    key = f"mx p{a.pass_} k{k} n{readers} {mode} r{r} {doc}"
                    c.req(nonce(key) + "\n" + c.doc(doc) + Q_SUM, 128, scenario="matrix", key=key, pass_=a.pass_, round=k,
                          warmup=k < 0, readers=readers, mode=mode, reader=r, doc=doc, label=key)

                ts = [threading.Thread(target=work, args=(r,)) for r in range(readers)]
                for t in ts:
                    t.start()
                t0[0] = time.time()
                go.set()
                for t in ts:
                    t.join()
                c.out.write(json.dumps({**c.meta, "scenario": "matrix", "kind": "round", "pass_": a.pass_, "round": k, "warmup": k < 0,
                                        "readers": readers, "mode": mode, "epoch_start": t0[0], "epoch_end": time.time()}) + "\n")
                c.out.flush()
                time.sleep(1.0)


def cmd_stall(c: Ctx, a: argparse.Namespace) -> None:
    big = c.doc("doc_32k")
    for trial in range(-a.warm, a.trials):
        tag = f"{a.label} trial{trial}"
        ths = []
        for i in range(a.decoders):
            ths.append(threading.Thread(target=lambda i=i: c.req(
                nonce(f"decoder{i} {tag}") + "\n" + DEC_PROMPT, a.max_tokens, scenario="stall", role="decoder", decoder=i, trial=trial,
                warmup=trial < 0, label=f"stall decoder{i} {tag}")))
            ths[-1].start()
        time.sleep(a.delay)
        submit = time.time()
        c.req(nonce(f"big {tag}") + "\n" + big + "\n\nSummarize in one word.", 8, scenario="stall", role="big", trial=trial,
              warmup=trial < 0, submit_epoch=submit, label=f"stall big {tag}")
        for t in ths:
            t.join()
        time.sleep(2.0)


def cmd_idle4(c: Ctx, a: argparse.Namespace) -> None:
    d = c.doc("doc_32k")
    for rep in range(a.repeats):
        base = [nonce(f"idle4 {a.label} rep{rep} conv{i}") + "\n" + d for i in range(4)]
        for i in range(4):
            c.req(base[i] + Q_OK, 16, scenario="idle4", turn=1, conv="ABCD"[i], rep=rep, label=f"idle4 rep{rep} cold {'ABCD'[i]}")
        for i in range(4):
            c.req(base[i] + Q_SUM, 64, scenario="idle4", turn=2, conv="ABCD"[i], rep=rep, label=f"idle4 rep{rep} resume {'ABCD'[i]}")


def cmd_abandon(c: Ctx, a: argparse.Namespace) -> None:
    text = nonce(f"abandon {a.label}") + "\n" + c.doc("doc_32k") + Q_SUM
    body = json.dumps({"model": "granite-4.2-8b", "temperature": 0, "max_tokens": 128, "messages": [{"role": "user", "content": text}]}).encode()
    req = urllib.request.Request(a.url + "/v1/chat/completions", body, {"Content-Type": "application/json"})
    t0 = time.time()
    outcome = "completed"
    try:
        urllib.request.urlopen(req, timeout=a.abandon_after).read()
    except (socket.timeout, TimeoutError, urllib.error.URLError) as e:
        outcome = f"abandoned: {type(e).__name__}"
    rec = {**c.meta, "scenario": "abandon", "epoch_start": t0, "epoch_end": time.time(), "outcome": outcome}
    c.out.write(json.dumps(rec) + "\n")
    c.out.flush()
    print(rec)


def cmd_probe(c: Ctx, a: argparse.Namespace) -> None:
    c.req(a.text, a.max_tokens, scenario="probe", label=f"probe {a.label}", probe=a.label)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["matrix", "stall", "idle4", "abandon", "probe"])
    ap.add_argument("--url", default="http://127.0.0.1:2711")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", required=True)
    ap.add_argument("--label", default="x")
    ap.add_argument("--pass", dest="pass_", type=int, default=1)
    ap.add_argument("--readers", default="1,2,3")
    ap.add_argument("--modes", default="sync,stag")
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--warm", type=int, default=1)
    ap.add_argument("--stagger", type=float, default=3.0)
    ap.add_argument("--trials", type=int, default=5)
    ap.add_argument("--decoders", type=int, default=2)
    ap.add_argument("--max-tokens", type=int, default=2500)
    ap.add_argument("--delay", type=float, default=4.0)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--abandon-after", type=float, default=3.0)
    ap.add_argument("--text", default="Say hi.")
    a = ap.parse_args()
    c = Ctx(a)
    {"matrix": cmd_matrix, "stall": cmd_stall, "idle4": cmd_idle4, "abandon": cmd_abandon, "probe": cmd_probe}[a.cmd](c, a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
