#!/usr/bin/env python3
"""P5.1 Stage 2 engine-level driver (stdlib only, gremlin-1 inside a GPU window). The engine runs directly on stdin/stdout, as
Stage 1's isolation runs. Protocol: Granite docs/p5-1-protocols/s2-scheduler-PROTOCOL-2026-11-29.md sections 2 (RESUME) and 5.
  p5_1_s2_engine.py refs   OUTDIR                 reference outputs for the fault tests, from a synchronous engine (flag unset)
  p5_1_s2_engine.py resume OUTDIR                 RESUME arm: S3 and C1024, EAGLE and plain, turn 2 resumes the cached KV
  p5_1_s2_engine.py fault  OUTDIR F1|F2e|F2p|F3|F5|F5b|F6|F7|F8   one fault test (needs OUTDIR/refs.json and the S3-E.out of the ident arms)
Each run writes OUTDIR/<name>.json (verdicts and the evidence they rest on) and OUTDIR/<name>.err.log (engine stderr, epoch-stamped)."""
from __future__ import annotations
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

STAGE = Path("/root/p5-1-stage")
BIN = STAGE / "build-s2/engine/granite4-infer"
BIN_F = STAGE / "build-s2f/engine/granite4-infer"
CKPT = "/opt/granite4-rtx-4070-ti-super/ckpt"
HEAD = "/opt/granite4-rtx-4070-ti-super/eagle/heads/r15long.safetensors"
PROMPTS = STAGE / "prompts.jsonl"
ISO_REF = STAGE / "raw/iso/S3-E.out"  # the section-2 synchronous 3-session EAGLE outputs (96 tokens), by prompt idx
EXTRA16 = [271, 3923, 374, 279, 1176, 3857, 922, 30, 3234, 539, 1005, 904, 1023, 2565, 13, 198]


def load_prompts() -> dict[int, dict]:
    return {r["idx"]: r for r in (json.loads(x) for x in open(PROMPTS))}


def idx_of(prompts: dict[int, dict], length: int, variant: int) -> int:
    return next(i for i, r in prompts.items() if r["length"] == length and r["variant"] == variant)


def read_out(path: Path) -> dict[int, list[int]]:
    out = {}
    for line in path.read_text().splitlines():
        if line.startswith("{") and '"generated"' in line:
            d = json.loads(line)
            out[int(d["id"])] = [int(x) for x in d["generated"]]
    return out


class Engine:
    def __init__(self, label: str, outdir: Path, *, binary: Path = BIN, sessions: int = 3, pool: int = 139264, maxctx: int = 65536,
                 eagle: bool = True, env: dict | None = None) -> None:
        self.label, self.outdir = label, outdir
        self.replies: dict[int, dict] = {}
        self.stdout_lines: list[str] = []
        self.err: list[tuple[float, str]] = []
        self.cv = threading.Condition()
        args = [str(binary), "serve", "--checkpoint", CKPT, "--gpu", "1", "--max-context", str(maxctx), "--sessions", str(sessions),
                "--kv-pool-tokens", str(pool)]
        if eagle:
            args += ["--eagle", HEAD, "--eagle-k", "4"]
        e = dict(os.environ, LD_LIBRARY_PATH="/run/opengl-driver/lib", G4_DRAFT_KV="4", G4_KV8="5", G4_ATTN_SPLIT_TPS="9",
                 G4_SCHED_TRACE="1", G4_REQ_TRACE="1")
        e.update(env or {})
        self.config = {"label": label, "binary": str(binary), "args": args[1:], "env": {k: v for k, v in e.items() if k.startswith("G4_")}}
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1, env=e)
        threading.Thread(target=self._pump_out, daemon=True).start()
        threading.Thread(target=self._pump_err, daemon=True).start()
        self.wait_ready()

    def _pump_out(self) -> None:
        for line in self.p.stdout:
            with self.cv:
                self.stdout_lines.append(line.rstrip("\n"))
                try:
                    d = json.loads(line)
                except ValueError:
                    d = None
                if isinstance(d, dict) and "id" in d:
                    d["_t"] = time.time()
                    self.replies[int(d["id"])] = d
                self.cv.notify_all()

    def _pump_err(self) -> None:
        for line in self.p.stderr:
            with self.cv:
                self.err.append((time.time(), line.rstrip("\n")))
                self.cv.notify_all()

    def wait_ready(self, timeout: float = 600.0) -> None:
        end = time.time() + timeout
        with self.cv:
            while not any('"ready"' in x for x in self.stdout_lines):
                if self.p.poll() is not None:
                    raise RuntimeError(f"engine exited before ready: rc={self.p.returncode}")
                if time.time() > end:
                    raise RuntimeError("engine ready timeout")
                self.cv.wait(1.0)

    def send(self, obj: dict) -> None:
        self.p.stdin.write(json.dumps(obj) + "\n")
        self.p.stdin.flush()

    def request(self, rid: int, tokens: list[int], max_tokens: int, eagle: int = 4) -> None:
        self.send({"id": rid, "tokens": tokens, "max_tokens": max_tokens, "eagle": eagle})

    def wait_reply(self, rid: int, timeout: float = 900.0) -> dict:
        end = time.time() + timeout
        with self.cv:
            while rid not in self.replies:
                if self.p.poll() is not None:
                    raise RuntimeError(f"engine exited: rc={self.p.returncode}")
                if time.time() > end:
                    raise RuntimeError(f"reply {rid} timeout")
                self.cv.wait(0.5)
            return self.replies[rid]

    def wait_err(self, pattern: str, count: int = 1, timeout: float = 600.0, start: int = 0) -> int:
        """Index in self.err of the count-th line (from `start`) matching the regex."""
        rx = re.compile(pattern)
        end = time.time() + timeout
        with self.cv:
            while True:
                hits = [i for i in range(start, len(self.err)) if rx.search(self.err[i][1])]
                if len(hits) >= count:
                    return hits[count - 1]
                if self.p.poll() is not None:
                    raise RuntimeError(f"engine exited waiting for {pattern}")
                if time.time() > end:
                    raise RuntimeError(f"timeout waiting for {pattern} x{count}")
                self.cv.wait(0.2)

    def err_lines(self, pattern: str) -> list[str]:
        rx = re.compile(pattern)
        with self.cv:
            return [ln for _, ln in self.err if rx.search(ln)]

    def req_trace(self, rid: int) -> dict | None:
        for ln in self.err_lines(r"granite4: req \{"):
            d = json.loads(ln[ln.index("{"):])
            if d.get("id") == rid:
                return d
        return None

    def alive(self) -> bool:
        return self.p.poll() is None

    def close(self) -> int:
        try:
            self.p.stdin.close()
        except OSError:
            pass
        try:
            rc = self.p.wait(timeout=120)
        except subprocess.TimeoutExpired:
            self.p.kill()
            rc = self.p.wait()
        (self.outdir / f"{self.label}.err.log").write_text("".join(f"{t:.6f} {ln}\n" for t, ln in self.err))
        (self.outdir / f"{self.label}.out.log").write_text("\n".join(self.stdout_lines) + "\n")
        (self.outdir / f"{self.label}.config.json").write_text(json.dumps(self.config, indent=1))
        return rc


def gen(d: dict) -> list[int] | str:
    return [int(x) for x in d["generated"]] if "generated" in d else "error: " + str(d.get("error"))


def save(outdir: Path, name: str, doc: dict) -> None:
    (outdir / f"{name}.json").write_text(json.dumps(doc, indent=1) + "\n")
    print(f"{name}: " + ("PASS" if doc.get("pass") else "FAIL" if "pass" in doc else "done"), flush=True)


def conv_prompts(P: dict[int, dict]) -> list[list[int]]:
    """F7: three conversations sharing an 8,000-token prefix with distinct 1,500-token tails."""
    base = P[idx_of(P, 8192, 0)]["tokens"][:8000]
    return [base + P[idx_of(P, 2048, v)]["tokens"][:1500] for v in range(3)]


def cmd_refs(outdir: Path) -> None:
    P = load_prompts()
    refs: dict[str, list[int]] = {}
    e = Engine("refs", outdir, env={"G4_FORCE_REPREFILL": "1"})  # flag unset (synchronous path); every request cold
    try:
        short = [P[idx_of(P, 1024, v)]["tokens"] for v in range(2)]
        for i, t in enumerate(short):
            e.request(10 + i, t, 1500)
            refs[f"dec{i}"] = gen(e.wait_reply(10 + i))
        big = P[idx_of(P, 32768, 0)]["tokens"]
        e.request(20, big[:1024], 96)
        refs["bigprefix1024"] = gen(e.wait_reply(20))
        for i, t in enumerate(conv_prompts(P)):
            e.request(30 + i, t, 96)
            refs[f"conv{i}"] = gen(e.wait_reply(30 + i))
    finally:
        rc = e.close()
    refs["_meta"] = {"binary": str(BIN), "engine_rc": rc}
    (outdir / "refs.json").write_text(json.dumps(refs))
    save(outdir, "refs-summary", {"keys": sorted(refs), "lengths": {k: len(v) for k, v in refs.items() if isinstance(v, list)}})


def cmd_resume(outdir: Path, arms: list[str] | None = None, out_name: str = "resume") -> None:
    """arms: names like S3-E, C1024-E, S3-P (default the four protocol arms); a suffix after a second dash labels a repeat."""
    P = load_prompts()
    firsts = [idx_of(P, L, 0) for L in sorted({r["length"] for r in P.values()})]
    res: dict[str, dict] = {}
    arms = arms or ["S3-E", "C1024-E", "S3-P", "C1024-P"]
    for spec in arms:
        arm, mode = spec.split("-")[0], spec.split("-")[1]
        ek = 4 if mode == "E" else 0
        env = {} if arm == "S3" else {"G4_PREFILL_BUDGET": arm[1:]}
        if True:
            name = f"RESUME-{spec}"
            e = Engine(name, outdir, eagle=(ek > 0), env=env)
            turn1: dict[int, list[int]] = {}
            turn2: dict[int, list[int]] = {}
            try:
                for k in range(0, len(firsts), 3):  # three conversations at a time: one per session
                    grp = firsts[k:k + 3]
                    for i in grp:
                        e.request(i, P[i]["tokens"], 96, ek)
                    for i in grp:
                        turn1[i] = gen(e.wait_reply(i))
                    for i in grp:
                        e.request(1000 + i, P[i]["tokens"] + turn1[i] + EXTRA16, 64, ek)
                    for i in grp:
                        turn2[i] = gen(e.wait_reply(1000 + i))
                matched = {i: (e.req_trace(1000 + i) or {}).get("target_prefix_matched") for i in firsts}
            finally:
                rc = e.close()
            res[name] = {"turn1": turn1, "turn2": turn2, "matched_turn2": matched, "engine_rc": rc,
                         "plen": {i: len(P[i]["tokens"]) for i in firsts}}
            print(name, "rc", rc, flush=True)
    (outdir / f"{out_name}.json").write_text(json.dumps(res))
    save(outdir, f"{out_name}-summary", {"arms": sorted(res)})


def fault(outdir: Path, test: str) -> None:
    P = load_prompts()
    refs = json.loads((outdir / "refs.json").read_text())
    iso = read_out(ISO_REF)
    big_i = idx_of(P, 32768, 0)
    big = P[big_i]["tokens"]
    dec = [P[idx_of(P, 1024, v)]["tokens"] for v in range(2)]
    ok = True
    ev: dict = {"test": test}
    if test == "F1":
        e = Engine("F1", outdir, env={"G4_PREFILL_BUDGET": "512"})
        try:
            e.request(1, dec[0], 1500)
            e.wait_err(r'"ev":"dec","t_us":\d+,"ids":\[1\]', count=5)
            e.request(2, big, 96)
            e.wait_err(r'"ev":"pf","t_us":\d+,"id":2', count=5)
            e.send({"cancel": 2})
            r2 = e.wait_reply(2)
            ev["cancel_reply"] = r2.get("error")
            cl = e.wait_err(r"granite4: cancel id=2 ")
            ev["cancel_log"] = e.err[cl][1]
            ev["post_state_ok"] = bool(re.search(r"written=0 head=0 pool_pages=0 busy=0", e.err[cl][1]))
            ev["pf_events_before_cancel"] = len([1 for _, ln in e.err[:cl] if '"ev":"pf"' in ln and '"id":2' in ln])
            ev["decoder_equals_ref"] = gen(e.wait_reply(1)) == refs["dec0"]
            e.request(3, big, 96)
            ev["rerun_equals_ref"] = gen(e.wait_reply(3)) == iso[big_i]
            ev["rerun_target_prefix_matched"] = (e.req_trace(3) or {}).get("target_prefix_matched")
            ok = r2.get("error") == "cancelled" and ev["post_state_ok"] and ev["decoder_equals_ref"] and ev["rerun_equals_ref"] \
                and ev["rerun_target_prefix_matched"] == 0
        finally:
            ev["engine_rc"] = e.close()
    elif test in ("F2e", "F2p"):
        e = Engine(test, outdir, eagle=test == "F2e", env={"G4_PREFILL_BUDGET": "512"})
        ek = 4 if test == "F2e" else 0
        try:
            e.request(1, dec[0], 1500, ek)
            e.request(2, dec[1], 1500, ek)
            e.wait_err(r'"ev":"dec","t_us":\d+,"ids":\[1,2\]', count=20)
            e.send({"cancel": 2})
            r2 = e.wait_reply(2)
            ev["cancel_reply"] = r2.get("error")
            cl = e.wait_err(r"granite4: cancel id=2 ")
            ev["cancel_log"] = e.err[cl][1]
            ev["post_state_ok"] = bool(re.search(r"written=0 head=0 pool_pages=0 busy=0", e.err[cl][1]))
            ev["other_equals_ref"] = gen(e.wait_reply(1)) == refs["dec0"]
            e.request(3, dec[1], 1500, ek)
            ev["resent_equals_ref"] = gen(e.wait_reply(3)) == refs["dec1"]
            ev["resent_target_prefix_matched"] = (e.req_trace(3) or {}).get("target_prefix_matched")
            ok = r2.get("error") == "cancelled" and ev["post_state_ok"] and ev["other_equals_ref"] and ev["resent_equals_ref"] \
                and ev["resent_target_prefix_matched"] == 0
        finally:
            ev["engine_rc"] = e.close()
    elif test == "F3":
        big2 = P[idx_of(P, 32768, 1)]["tokens"]
        e = Engine("F3", outdir, env={"G4_PREFILL_BUDGET": "512"})
        try:
            e.request(1, big, 96)
            e.request(2, big2, 96)
            e.wait_err(r'"ev":"pf","t_us":\d+,"id":1', count=2)
            e.send({"cancel": 2})
            r2 = e.wait_reply(2)
            ev["cancel_reply"] = r2.get("error")
            ev["queued_log"] = e.err_lines(r"granite4: cancel id=2 queued")
            ev["first_equals_ref"] = gen(e.wait_reply(1)) == iso[big_i]
            e.request(3, dec[1], 1500)
            ev["follow_equals_ref"] = gen(e.wait_reply(3)) == refs["dec1"]
            ev["pf_events_for_cancelled"] = len(e.err_lines(r'"ev":"pf","t_us":\d+,"id":2'))
            ev["trace_for_cancelled"] = e.req_trace(2)
            ok = r2.get("error") == "cancelled" and len(ev["queued_log"]) == 1 and ev["first_equals_ref"] and ev["follow_equals_ref"] \
                and ev["pf_events_for_cancelled"] == 0 and ev["trace_for_cancelled"] is None
        finally:
            ev["engine_rc"] = e.close()
    elif test == "F5":
        e = Engine("F5", outdir, binary=BIN_F, env={"G4_PREFILL_BUDGET": "512", "G4_FAULT_OOM_AT": "3"})
        try:
            e.request(1, dec[0], 1500)
            e.wait_err(r'"ev":"dec","t_us":\d+,"ids":\[1\]', count=5)
            e.request(2, big, 96)
            r2 = e.wait_reply(2)
            ev["failed_reply"] = r2.get("error")
            ev["decoder_equals_ref"] = gen(e.wait_reply(1)) == refs["dec0"]
            e.request(3, big[:1024], 96)  # a prefix the failed job had written KV for; a stale watermark would resume it
            ev["followup_equals_ref"] = gen(e.wait_reply(3)) == refs["bigprefix1024"]
            ev["followup_target_prefix_matched"] = (e.req_trace(3) or {}).get("target_prefix_matched")
            ok = isinstance(ev["failed_reply"], str) and "injected OOM" in ev["failed_reply"] and ev["decoder_equals_ref"] \
                and ev["followup_equals_ref"] and ev["followup_target_prefix_matched"] == 0
        finally:
            ev["engine_rc"] = e.close()
    elif test == "F5b":  # the same big prompt on the plain build, hook absent: equals the reference
        e = Engine("F5b", outdir, env={"G4_PREFILL_BUDGET": "512", "G4_FAULT_OOM_AT": "3"})
        try:
            e.request(2, big, 96)
            ev["equals_ref"] = gen(e.wait_reply(2)) == iso[big_i]
            ok = ev["equals_ref"]
        finally:
            ev["engine_rc"] = e.close()
    elif test == "F6":
        a16 = [idx_of(P, 16384, v) for v in range(3)]
        d32 = idx_of(P, 32768, 0)
        over = idx_of(P, 40960, 0)
        e = Engine("F6", outdir, pool=40960, env={"G4_PREFILL_BUDGET": "512", "G4_SERVE_DEBUG": "1"})
        try:
            order = a16 + [d32, over]
            for rid in order:
                e.request(rid, P[rid]["tokens"], 96)
            res = {rid: gen(e.wait_reply(rid)) for rid in order}
            ev["fit_equal_ref"] = {str(r): res[r] == iso[r] for r in a16 + [d32]}
            ev["oversize_reply"] = res[over] if isinstance(res[over], str) else "unexpected generation"
            ev["deferrals_logged"] = len(e.err_lines(r"G4_SERVE defer"))
            ev["alive_after"] = e.alive()
            e.request(9000, dec[1], 200)
            ev["probe_ok"] = isinstance(gen(e.wait_reply(9000)), list)
            ok = all(ev["fit_equal_ref"].values()) and "kv pool exhausted" in ev["oversize_reply"] and ev["alive_after"] and ev["probe_ok"]
        finally:
            ev["engine_rc"] = e.close()
    elif test == "F6r":  # F6 as written cannot start (pool < max-context is refused); pool = max-context = 65,536 instead
        a16 = [idx_of(P, 16384, v) for v in range(3)]
        d32 = idx_of(P, 32768, 0)
        over = P[idx_of(P, 61440, 0)]["tokens"] + P[idx_of(P, 8192, 0)]["tokens"]  # 69,632 tokens > max-context
        e = Engine("F6r", outdir, pool=65536, env={"G4_PREFILL_BUDGET": "512", "G4_SERVE_DEBUG": "1"})
        try:
            for rid in a16 + [d32]:
                e.request(rid, P[rid]["tokens"], 96)
            e.request(7, over, 96)
            res = {rid: gen(e.wait_reply(rid)) for rid in a16 + [d32, 7]}
            ev["fit_equal_ref"] = {str(r): res[r] == iso[r] for r in a16 + [d32]}
            ev["oversize_reply"] = res[7] if isinstance(res[7], str) else "unexpected generation"
            ev["deferrals_logged"] = len(e.err_lines(r"G4_SERVE defer"))
            ev["evicted_pages_while_running"] = [(e.req_trace(r) or {}).get("evicted_pages") for r in a16 + [d32]]
            ev["alive_after"] = e.alive()
            e.request(9000, dec[1], 200)
            ev["probe_ok"] = isinstance(gen(e.wait_reply(9000)), list)
            ok = all(ev["fit_equal_ref"].values()) and "exceeds the context" in ev["oversize_reply"] and ev["deferrals_logged"] > 0 \
                and ev["alive_after"] and ev["probe_ok"]
        finally:
            ev["engine_rc"] = e.close()
    elif test == "F7c":  # control for F7: the synchronous engine resumes conv1 on conv0's session (shared 8,000-token prefix)
        convs = conv_prompts(P)
        f7 = read_out(outdir / "F7.out.log")
        e = Engine("F7c", outdir)
        try:
            e.request(1, convs[0], 96)
            first = gen(e.wait_reply(1))
            e.request(4, convs[1], 96)
            r4 = gen(e.wait_reply(4))
            ev["conv0_equals_ref"] = first == refs["conv0"]
            ev["resumed_conv1_equals_F7_resent"] = r4 == f7.get(4)
            ev["resumed_conv1_equals_cold_ref"] = r4 == refs["conv1"]
            ev["resumed_target_prefix_matched"] = (e.req_trace(4) or {}).get("target_prefix_matched")
            ok = ev["conv0_equals_ref"] and ev["resumed_conv1_equals_F7_resent"]
        finally:
            ev["engine_rc"] = e.close()
    elif test == "F7":
        convs = conv_prompts(P)
        e = Engine("F7", outdir, env={"G4_PREFILL_BUDGET": "512"})
        try:
            for i, t in enumerate(convs):
                e.request(1 + i, t, 96)
            e.wait_err(r'"ev":"pf","t_us":\d+,"id":2', count=3)
            e.send({"cancel": 2})
            r2 = e.wait_reply(2)
            ev["cancel_reply"] = r2.get("error")
            e.request(4, convs[1], 96)
            out = {rid: gen(e.wait_reply(rid)) for rid in (1, 3, 4)}
            ev["equal_ref"] = {"conv0": out[1] == refs["conv0"], "conv2": out[3] == refs["conv2"], "conv1_resent": out[4] == refs["conv1"]}
            ev["cross_equal"] = {"conv0_eq_conv1_ref": out[1] == refs["conv1"], "conv2_eq_conv0_ref": out[3] == refs["conv0"]}
            ok = r2.get("error") == "cancelled" and all(ev["equal_ref"].values()) and not any(ev["cross_equal"].values())
        finally:
            ev["engine_rc"] = e.close()
    elif test == "F8":
        e = Engine("F8", outdir)  # flag unset
        try:
            e.send({"cancel": 1})
            time.sleep(1.0)
            n_before = len(e.stdout_lines)
            e.request(1, P[idx_of(P, 1024, 0)]["tokens"], 96)
            ev["equals_ref"] = gen(e.wait_reply(1)) == iso[idx_of(P, 1024, 0)]
            ev["extra_reply_lines"] = len([x for x in e.stdout_lines[n_before:] if x.strip()]) - 1
            ev["cancel_log_lines"] = len(e.err_lines(r"granite4: cancel"))
            ok = ev["equals_ref"] and ev["extra_reply_lines"] == 0 and ev["cancel_log_lines"] == 0
        finally:
            ev["engine_rc"] = e.close()
    else:
        raise SystemExit(f"unknown test {test}")
    ev["pass"] = bool(ok) and ev.get("engine_rc") == 0
    save(outdir, test, ev)


def main() -> int:
    outdir = Path(sys.argv[2])
    outdir.mkdir(parents=True, exist_ok=True)
    {"refs": lambda: cmd_refs(outdir), "resume": lambda: cmd_resume(outdir, sys.argv[4].split(",") if len(sys.argv) > 4 else None,
                                                                    sys.argv[3] if len(sys.argv) > 3 else "resume"),
     "fault": lambda: fault(outdir, sys.argv[3])}[sys.argv[1]]()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
