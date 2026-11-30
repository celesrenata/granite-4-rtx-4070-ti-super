#!/usr/bin/env python3
"""P6 stage 5 engine-level driver (stdlib only, gremlin-1 inside a GPU window). Reuses the P5.1 Stage 2 Engine class
(docs/p5-1-results/s2/host-scripts/p5_1_s2_engine.py, copied beside this file on the host) with the P6 build and the shipped flag stack.
  p6_s5_engine.py refs OUTDIR                 reference outputs for the fault tests (synchronous engine, cold requests)
  p6_s5_engine.py fault OUTDIR F1[,F2e,...]   Q6 fault tests (F1 F2e F2p F3 F5 F5b F6r F7 F8; needs OUTDIR/refs.json and P6_ISO_REF)
  P6_VARIANTS=0,1 selects the prompt variants of the rc/resume arms (default 0).
  p6_s5_engine.py rc OUTDIR NAME[,NAME...]    root-cause and resumed-turn arms (protocol chunked-prefill-rootcause-PROTOCOL-2026-11-30.md), see ARMS
Arm name = <sched>-<config>-<mode>: config in ser, serr (repeat of ser), c3, c3r (repeat of c3), c2, off3, optionally with suffix m0 (G4_EAGLE_MIN_ACCEPT=0); mode E (EAGLE k4) or P (plain). Prefix S3 = synchronous admit,
C1024 = G4_PREFILL_BUDGET=1024. Example: C1024-c3-E. Each arm writes OUTDIR/<arm>.json (turn ids, traces) plus the engine's logs."""
from __future__ import annotations
import json
import os
import re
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


class ShippedEngine(base.Engine):
    """The P5.1 Engine with the P6 build as default binary and the shipped flag stack under any per-test env."""
    def __init__(self, label, outdir, *, binary=None, env=None, **kw):
        super().__init__(label, outdir, binary=binary or base.BIN, env={**SHIPPED, **(env or {})}, **kw)


base.Engine = ShippedEngine  # fault() and cmd_refs() of the P5.1 driver look `Engine` up in their module at call time
base.ISO_REF = Path(os.environ.get("P6_ISO_REF", "/root/p6-stage/raw-chunked/q1/ident/S3-E.out"))  # Q1 arm S3-E: same build and flags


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
    variants = [int(v) for v in os.environ.get("P6_VARIANTS", "0").split(",")]
    firsts = [idx_of(P, L, v) for v in variants for L in sorted({r["length"] for r in P.values()})]
    e = ShippedEngine(arm, outdir, binary=base.BIN, eagle=ek > 0, env=arm_env(sched, config))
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


def fault_p6(outdir: Path, test: str) -> None:
    """Q6 of chunked-prefill-PROTOCOL-2026-11-30.md: the P5.1 tests, with F2p's post-state check corrected (plain has no head: head=-1),
    F1's precondition enforced and F7 compared with the synchronous engine's reply to the same sequence (F7c)."""
    P = load_prompts()
    refs = json.loads((outdir / "refs.json").read_text())
    dec = [P[idx_of(P, 1024, v)]["tokens"] for v in range(2)]
    if test == "F2p":
        e = ShippedEngine("F2p", outdir, eagle=False, env={"G4_PREFILL_BUDGET": "512"})
        ev: dict = {"test": "F2p"}
        try:
            e.request(1, dec[0], 1500, 0)
            e.request(2, dec[1], 1500, 0)
            e.wait_err(r'"ev":"dec","t_us":\d+,"ids":\[1,2\]', count=20)
            e.send({"cancel": 2})
            r2 = e.wait_reply(2)
            ev["cancel_reply"] = r2.get("error")
            cl = e.wait_err(r"granite4: cancel id=2 ")
            ev["cancel_log"] = e.err[cl][1]
            ev["post_state_ok"] = bool(re.search(r"written=0 head=-1 pool_pages=0 busy=0", e.err[cl][1]))
            ev["dec_events_with_both_before_cancel"] = len([1 for _, ln in e.err[:cl] if re.search(r'"ev":"dec","t_us":\d+,"ids":\[1,2\]', ln)])
            ev["other_equals_ref"] = gen(e.wait_reply(1)) == refs["dec0"]
            e.request(3, dec[1], 1500, 0)
            ev["resent_equals_ref"] = gen(e.wait_reply(3)) == refs["dec1"]
            ev["resent_target_prefix_matched"] = (e.req_trace(3) or {}).get("target_prefix_matched")
            ok = r2.get("error") == "cancelled" and ev["post_state_ok"] and ev["dec_events_with_both_before_cancel"] >= 20 \
                and ev["other_equals_ref"] and ev["resent_equals_ref"] and ev["resent_target_prefix_matched"] == 0
        finally:
            ev["engine_rc"] = e.close()
        ev["pass"] = bool(ok) and ev["engine_rc"] == 0
        save(outdir, test, ev)
    elif test == "F7":
        convs = base.conv_prompts(P)
        ev = {"test": "F7"}
        c = ShippedEngine("F7c", outdir)  # synchronous control: conversation 0, then conversation 1 resumes the shared prefix
        try:
            c.request(1, convs[0], 96)
            ev["control_conv0_equals_ref"] = gen(c.wait_reply(1)) == refs["conv0"]
            c.request(4, convs[1], 96)
            ctrl = gen(c.wait_reply(4))
            ev["control_resumed_prefix_matched"] = (c.req_trace(4) or {}).get("target_prefix_matched")
        finally:
            ev["control_engine_rc"] = c.close()
        e = ShippedEngine("F7", outdir, env={"G4_PREFILL_BUDGET": "512"})
        try:
            for i, t in enumerate(convs):
                e.request(1 + i, t, 96)
            e.wait_err(r'"ev":"pf","t_us":\d+,"id":2', count=3)
            e.send({"cancel": 2})
            r2 = e.wait_reply(2)
            ev["cancel_reply"] = r2.get("error")
            e.request(4, convs[1], 96)
            out = {rid: gen(e.wait_reply(rid)) for rid in (1, 3, 4)}
            ev["resent_prefix_matched"] = (e.req_trace(4) or {}).get("target_prefix_matched")
            ev["equal_ref"] = {"conv0": out[1] == refs["conv0"], "conv2": out[3] == refs["conv2"]}
            ev["resent_equals_sync_control"] = out[4] == ctrl
            ev["cross_equal"] = {"conv0_eq_conv1_ref": out[1] == refs["conv1"], "conv2_eq_conv0_ref": out[3] == refs["conv0"],
                                 "resent_eq_conv0_ref": out[4] == refs["conv0"], "resent_eq_conv2_ref": out[4] == refs["conv2"]}
            ok = r2.get("error") == "cancelled" and all(ev["equal_ref"].values()) and ev["resent_equals_sync_control"] \
                and ev["control_conv0_equals_ref"] and not any(ev["cross_equal"].values())
        finally:
            ev["engine_rc"] = e.close()
        ev["pass"] = bool(ok) and ev["engine_rc"] == 0 and ev["control_engine_rc"] == 0
        save(outdir, test, ev)
    elif test == "F3":
        # The P5.1 check read the engine's `cancel ... queued` log line right after the reply arrived on stdout; the engine writes the
        # reply first and the log line after it, and the two pipes are read by separate threads (window Qc: F3 failed on that race
        # with the log line present, 1796048499.444457). Same test and pass condition, the log line is waited for (30 s).
        big = P[idx_of(P, 32768, 0)]["tokens"]
        big2 = P[idx_of(P, 32768, 1)]["tokens"]
        iso = base.read_out(base.ISO_REF)
        ev = {"test": "F3"}
        e = ShippedEngine("F3", outdir, env={"G4_PREFILL_BUDGET": "512"})
        try:
            e.request(1, big, 96)
            e.request(2, big2, 96)
            e.wait_err(r'"ev":"pf","t_us":\d+,"id":1', count=2)
            e.send({"cancel": 2})
            r2 = e.wait_reply(2)
            ev["cancel_reply"] = r2.get("error")
            try:
                e.wait_err(r"granite4: cancel id=2 queued", timeout=30)
            except RuntimeError:
                pass
            ev["queued_log"] = e.err_lines(r"granite4: cancel id=2 queued")
            ev["first_equals_ref"] = gen(e.wait_reply(1)) == iso[idx_of(P, 32768, 0)]
            e.request(3, dec[1], 1500)
            ev["follow_equals_ref"] = gen(e.wait_reply(3)) == refs["dec1"]
            ev["pf_events_for_cancelled"] = len(e.err_lines(r'"ev":"pf","t_us":\d+,"id":2'))
            ev["trace_for_cancelled"] = e.req_trace(2)
            ok = r2.get("error") == "cancelled" and len(ev["queued_log"]) == 1 and ev["first_equals_ref"] and ev["follow_equals_ref"] \
                and ev["pf_events_for_cancelled"] == 0 and ev["trace_for_cancelled"] is None
        finally:
            ev["engine_rc"] = e.close()
        ev["pass"] = bool(ok) and ev["engine_rc"] == 0
        save(outdir, test, ev)
    else:
        base.fault(outdir, test)
        if test == "F1":  # precondition: the cancel really arrived mid-prefill
            d = json.loads((outdir / "F1.json").read_text())
            d["precondition_pf_events_ge_5"] = d.get("pf_events_before_cancel", 0) >= 5
            d["pass"] = bool(d.get("pass")) and d["precondition_pf_events_ge_5"]
            save(outdir, "F1", d)


def main() -> int:
    cmd, outdir = sys.argv[1], Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    if cmd == "refs":
        base.cmd_refs(outdir)
        return 0
    if cmd == "fault":
        for t in sys.argv[3].split(","):
            fault_p6(outdir, t)
        return 0
    if cmd == "rc":
        for arm in sys.argv[3].split(","):
            run_arm(outdir, arm)
        save(outdir, "rc-summary-" + sys.argv[3].replace(",", "_")[:60], {"arms": sys.argv[3].split(",")})
        return 0
    print(__doc__)
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
