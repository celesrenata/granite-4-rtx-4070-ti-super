#!/usr/bin/env python3
"""P5.1 stage 1 worst-memory workload (stdlib, runs on gremlin-1 next to the staging API; reuses the P5.0 client).
Phases (each record carries `phase`, so the nvidia-smi trace can be cut per phase):
  1 cold3     3 concurrent cold readers, distinct ~29.6K-token documents (doc_32k), max_tokens 256
  2 cached3   the same 3 conversations with a new final question (cached prefix resume), concurrent, max_tokens 256
  3 cold3b    3 concurrent cold readers with new nonces (idle-session eviction and re-prefill), max_tokens 256
  4 sweep     one cached conversation, reply lengths 4/16/64/256
  5 cold1     one cold serial request, max_tokens 256
usage: p5_1_worst.py --repo CLIENT_ROOT --out RAW.jsonl --config LABEL [--url URL]"""
from __future__ import annotations
import argparse
import sys
import threading
import time
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p5_run as pr  # noqa: E402
Q1 = pr.Q_SUM
Q2 = "\n\nName three numbers that appear in the text above and say where each one appears."
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:2711")
    ap.add_argument("--repo", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", required=True)
    a = ap.parse_args()
    c = pr.Ctx(a)
    doc = c.doc("doc_32k")
    def conc(phase: str, build, mt: int) -> None:
        bar = threading.Barrier(3)
        def work(i: int) -> None:
            bar.wait()
            c.req(build(i), mt, scenario="worst", phase=phase, reader=i, label=f"{phase} reader{i}")
        ts = [threading.Thread(target=work, args=(i,)) for i in range(3)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        c.out.write(f'{{"kind":"phase","phase":"{phase}","epoch_end":{time.time()}}}\n')
        c.out.flush()
    base = lambda i, tag: pr.nonce(f"worst {tag} reader{i}") + "\n" + doc  # noqa: E731
    conc("cold3", lambda i: base(i, "A") + Q1, 256)
    conc("cached3", lambda i: base(i, "A") + Q2, 256)
    conc("cold3b", lambda i: base(i, "B") + Q1, 256)
    for mt in (4, 16, 64, 256):
        c.req(base(0, "B") + Q2, mt, scenario="worst", phase="sweep", sweep_max_tokens=mt, label=f"sweep {mt}")
    c.req(base(9, "C") + Q1, 256, scenario="worst", phase="cold1", label="cold1")
    return 0
if __name__ == "__main__":
    raise SystemExit(main())
