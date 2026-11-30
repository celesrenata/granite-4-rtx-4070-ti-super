#!/usr/bin/env python3
"""P6 stage 5 engine-level driver (stdlib only, gremlin-1 inside a GPU window). Reuses the P5.1 Stage 2 Engine class
(docs/p5-1-results/s2/host-scripts/p5_1_s2_engine.py, copied beside this file on the host) with the P6 build and the shipped flag stack.
  p6_s5_engine.py rc OUTDIR NAME[,NAME...]    root-cause arms (protocol chunked-prefill-rootcause-PROTOCOL-2026-11-30.md), see ARMS
Arm name = <sched>-<config>-<mode>: config in ser, serr (repeat of ser), c3, c3r (repeat of c3), c2, off3, optionally with suffix m0 (G4_EAGLE_MIN_ACCEPT=0); mode E (EAGLE k4) or P (plain). Prefix S3 = synchronous admit,
C1024 = G4_PREFILL_BUDGET=1024. Example: C1024-c3-E. Each arm writes OUTDIR/<arm>.json (turn ids, traces) plus the engine's logs."""
from __future__ import annotations
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p5_1_s2_engine as base  # noqa: E402
from p5_1_s2_engine import Engine, gen, idx_of, load_prompts, save, EXTRA16  # noqa: E402

STAGE = Path("/root/p6-stage")
BUILD = Path(open("/root/p6-stage/TS5").read().strip())
base.BIN = BUILD / "build/engine/granite4-infer"
base.BIN_F = BUILD / "buildf/engine/granite4-infer"
base.STAGE = Path("/root/p5-1-stage")  # prompts.jsonl and the Stage 1 reference outputs stay where Stage 1 wrote them
# the shipped flag stack (docs/p6-results/activation: services.granite4-rtx.extraEnvironment) on top of the Engine defaults (G4_KV8=5, G4_DRAFT_KV=4, split 9)
SHIPPED = {"G4_REQUIRE_PREFILL_SCRATCH": "1", "G4_SELFCHECK_PREFILL": "1", "G4_MIN_RESERVE_MIB": "256", "G4_PREFILL_ATTN_VEC": "1",
           "G4_PREFILL_GEMM_BM": "128", "G4_PREFILL_ALIAS": "1"}


def arm_env(sched: str, config: str) -> dict:
    env = dict(SHIPPED)
    if config.endswith("m0"):
        env["G4_EAGLE_MIN_ACCEPT"] = "0"  # EAGLE adaptive policy off (always draft): removes its wall-clock decisions (RC2 addendum)
    if sched.startswith("C"):
        env["G4_PREFILL_BUDGET"] = sched[1:]
    if config == "off3":
        env["G4_FORCE_REPREFILL"] = "1"  # cache off: every turn re-prefills from 0 (diagnostic arm)
    return env


def run_arm(outdir: Path, arm: str) -> None:
    sched, config, mode = arm.split("-")
    ek = 4 if mode == "E" else 0
    group = {"ser": 1, "serr": 1, "c3": 3, "c3r": 3, "c2": 2, "off3": 3}[config.removesuffix("m0")]
    P = load_prompts()
    firsts = [idx_of(P, L, 0) for L in sorted({r["length"] for r in P.values()})]
    e = Engine(arm, outdir, binary=base.BIN, eagle=ek > 0, env=arm_env(sched, config))
    turn1: dict[int, list[int] | str] = {}
    turn2: dict[int, list[int] | str] = {}
    try:
        for k in range(0, len(firsts), group):
            grp = firsts[k:k + group]
            for i in grp:
                e.request(i, P[i]["tokens"], 96, ek)
            for i in grp:
                turn1[i] = gen(e.wait_reply(i))
            for i in grp:
                e.request(1000 + i, P[i]["tokens"] + turn1[i] + EXTRA16, 64, ek)
            for i in grp:
                turn2[i] = gen(e.wait_reply(1000 + i))
        traces = {i: {"t1": e.req_trace(i), "t2": e.req_trace(1000 + i)} for i in firsts}
    finally:
        rc = e.close()
    doc = {"arm": arm, "sched": sched, "config": config, "mode": mode, "group": group, "env": e.config["env"], "binary": str(base.BIN),
           "engine_rc": rc, "plen": {i: len(P[i]["tokens"]) for i in firsts}, "turn1": turn1, "turn2": turn2, "traces": traces}
    (outdir / f"{arm}.json").write_text(json.dumps(doc))
    print(arm, "rc", rc, flush=True)


def main() -> int:
    cmd, outdir = sys.argv[1], Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    if cmd == "rc":
        for arm in sys.argv[3].split(","):
            run_arm(outdir, arm)
        save(outdir, "rc-summary-" + sys.argv[3].replace(",", "_")[:60], {"arms": sys.argv[3].split(",")})
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
