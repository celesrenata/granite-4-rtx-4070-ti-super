#!/usr/bin/env python3
"""End-to-end two-session scenario for RAM parking (`granite4-infer serve --kv-park-mib N --queue-control`).

Two conversations (A: 100,000-token first turn, B: 118,000-token first turn, four turns each, every later turn
appends the previous output plus ~1,000 new tokens) run against one engine with maxContext 131,072 and a
131,072-position KV pool, so only one of them fits in VRAM at a time. The real Python queue logic
(frontend.engine_service.ServeProcess) drives the real engine. Model: scripts/serve_oversub_check.py.

Phases (each starts its own engine; `--phase all` runs them as subprocesses with their stderr in OUT/<phase>.engine.err):
  M   memory: parking on, G4_SELFCHECK_TOKENS=max, reserve_mib from the selfcheck line, nvidia-smi used MiB, host store alloc ms, RSS
  R   reference: parking OFF, A1..A4 then B1..B4 each alone, output ids recorded (OUT/reference.json)
  P   parked run: parking ON, A1 B1 A2 B2 A3 B3 then A4 and B4 at the same instant; prompts come from the REFERENCE outputs
  S1  small host store (256 MiB, 32,768-position shape, 20K-token contexts): drop fallback, requests succeed, drops > 0
  S2  queue timeout (5 s): B1 queued behind a running A1 -> queue_timeout, engine alive, A1 completes, a later B1 succeeds
  S3  parking ON with a pool that fits both (no pressure) equals parking OFF
  O   scripts/serve_oversub_check.py with parking off (existing regression)
Full-size run (`--phase full`, results in its own summary-full.json): FR reference (parking off) and FP parked run with
two sessions at 128K-131K positions (128,000 -> 129,500 -> 131,000-token prompts, 48 new tokens), a timed cold prefill per
session, alternating turns A1 B1 A2 B2 A3 B3, then two fresh 128,000-token cold prompts C1 D1 submitted at the same instant;
VRAM and host RSS are sampled once a second. Outputs of every FP turn are compared with the FR output of the same turn.
`--dry-run` builds the prompts, validates token counts (95K-120K first turns, <= max_context) and needs no engine.
Stdlib only apart from the repo's own frontend package (needs the `regex` package, as the API does).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(REPO))

HOST_PATH = os.environ.get("PATH", "")   # the engine gets the captured live PATH; host tools (nvidia-smi, ps) use this one
MAX_CTX = 131072
MAX_TOKENS = 64
EAGLE_K = 4
TAG_LEN = 64
CHUNK = 1000
TURNS = 4
A_FIRST, B_FIRST = 100_000, 118_000
B_OFFSET = 104_000          # A reads corpus[0:104000], B reads corpus[104000:]
SMALL_CTX, SMALL_FIRST = 32768, 20_000
PHASES = ["M", "R", "P", "S1", "S2", "S3", "O"]
FULL_PHASES = ["FR", "FP"]
F_LENS = (128_000, 129_500, 131_000)   # prompt tokens of turns 1..3 of the full-size conversations A and B
F_MAX_TOKENS = 48                       # 131,000 + 48 = 131,048 <= MAX_CTX
F_BODY = 131_100                        # corpus tokens per full-size conversation (A, B, C, D)
F_SEEDS = {"A": 11, "B": 12, "C": 13, "D": 14}
SKIP_DIRS = ("docs/ram-parking-results", ".agents", ".worktrees", ".git", "build", ".venv")


# ---------------------------------------------------------------- corpus and prompts
def corpus_files() -> list[Path]:
    out: list[Path] = []
    for p in sorted(REPO.rglob("*")):
        rel = p.relative_to(REPO).as_posix()
        if not p.is_file() or any(rel == s or rel.startswith(s + "/") for s in SKIP_DIRS):
            continue
        if p.suffix in {".md", ".cc", ".cu", ".h", ".py", ".nix", ".sh"} and p.stat().st_size < 400_000:
            out.append(p)
    return out


def load_corpus(ckpt: str, want: int, cache: Path | None) -> list[int]:
    if cache is not None and cache.is_file():
        toks = json.loads(cache.read_text())
        if len(toks) >= want:
            return toks[:want]
    from frontend.tokenizer import ByteBPE
    tok = ByteBPE(Path(ckpt) / "tokenizer.json")
    toks: list[int] = []
    for p in corpus_files():
        toks += tok.encode(p.read_text(encoding="utf-8", errors="replace"), allowed_special=False)
        if len(toks) >= want:
            break
    if len(toks) < want:
        raise SystemExit(f"corpus too short: {len(toks)} < {want} tokens")
    toks = toks[:want]
    if cache is not None:
        cache.write_text(json.dumps(toks))
    return toks


def tag(seed: int) -> list[int]:
    return [100 + (t * 7919 + seed * 104729) % 40000 for t in range(TAG_LEN)]


class Conv:
    """One conversation: turn 1 = unique tag + corpus slice; turn t+1 = turn t + its output + CHUNK new tokens."""

    def __init__(self, name: str, seed: int, body: list[int], first: int, turns: int = TURNS) -> None:
        self.name, self.turns = name, turns
        self.first = tag(seed) + body[: first - TAG_LEN]
        self.chunks = [body[first - TAG_LEN + i * CHUNK: first - TAG_LEN + (i + 1) * CHUNK]
                       for i in range(turns - 1)]

    def prompt(self, turn: int, outs: list[list[int]]) -> list[int]:
        """Prompt of turn `turn` (1-based) built from the outputs of the earlier turns."""
        p = list(self.first)
        for t in range(turn - 1):
            p += outs[t] + self.chunks[t]
        return p


def make_convs(corpus: list[int]) -> tuple[Conv, Conv]:
    return (Conv("A", 1, corpus[:B_OFFSET], A_FIRST), Conv("B", 2, corpus[B_OFFSET:], B_FIRST))


def make_small(corpus: list[int]) -> tuple[Conv, Conv]:
    return (Conv("A", 3, corpus[:B_OFFSET], SMALL_FIRST, 2), Conv("B", 4, corpus[B_OFFSET:], SMALL_FIRST, 2))


class FConv(Conv):
    """Full-size conversation: turn t prompt has exactly lens[t-1] tokens (previous prompt + previous output + new corpus tokens)."""
    def __init__(self, name: str, seed: int, body: list[int], lens: tuple[int, ...]) -> None:
        self.name, self.turns, self.lens, self.body = name, len(lens), lens, body
        self.first = tag(seed) + body[: lens[0] - TAG_LEN]
    def prompt(self, turn: int, outs: list[list[int]]) -> list[int]:
        p = list(self.first)
        cur = self.lens[0] - TAG_LEN
        for t in range(turn - 1):
            p += outs[t]
            n = self.lens[t + 1] - len(p)
            if n <= 0:
                raise ValueError(f"{self.name}{t + 2}: output of {len(outs[t])} tokens leaves no room for new tokens")
            p += self.body[cur: cur + n]
            cur += n
        return p
def make_full(corpus: list[int]) -> dict[str, FConv]:
    """A, B: three-turn conversations; C, D: one cold 128,000-token turn each (the simultaneous pair)."""
    out = {}
    for i, n in enumerate("ABCD"):
        out[n] = FConv(n, F_SEEDS[n], corpus[i * F_BODY:(i + 1) * F_BODY], F_LENS if n in "AB" else F_LENS[:1])
    return out
def queue_timeout_analysis(cold_s: list[float], pair_wait_s: float, timeout_s: float, swap_s: float = 0.0) -> dict[str, Any]:
    """What the measured cold 128K prefill says about the queue timeout. A request that arrives behind k cold 128K requests
    waits about k * (prefill + swap); the timeout covers k = floor(timeout / that)."""
    per = max(cold_s) + swap_s
    k = int(timeout_s // per) if per > 0 else 0
    return {"cold_prefill_s_max": round(max(cold_s), 1), "swap_s": round(swap_s, 2), "pair_second_wait_s": round(pair_wait_s, 1),
            "timeout_s": timeout_s, "cold_128k_requests_covered": k,
            "adequate_for_two_sessions": pair_wait_s < timeout_s and k >= 2}
def dry_run_full(args: argparse.Namespace) -> int:
    corpus = load_corpus(args.ckpt, 4 * F_BODY, Path(args.corpus_cache) if args.corpus_cache else None)
    dummy = [[7] * F_MAX_TOKENS for _ in range(3)]
    plan, bad = {}, []
    for n, c in make_full(corpus).items():
        lens = [len(c.prompt(t, dummy)) for t in range(1, c.turns + 1)]
        plan[n] = lens
        if lens != list(c.lens):
            bad.append(f"{n}: prompt lengths {lens} != {list(c.lens)}")
        if lens[-1] + F_MAX_TOKENS > MAX_CTX:
            bad.append(f"{n}: {lens[-1]} + {F_MAX_TOKENS} exceeds max_context {MAX_CTX}")
    print(json.dumps({"dry_run": "full", "corpus_tokens": len(corpus), "prompt_tokens": plan, "problems": bad}, indent=1))
    print("dry-run:", "FAIL" if bad else "OK")
    return 1 if bad else 0
def dry_run(args: argparse.Namespace) -> int:
    need = B_OFFSET + B_FIRST + CHUNK * TURNS
    corpus = load_corpus(args.ckpt, need, Path(args.corpus_cache) if args.corpus_cache else None)
    dummy = [[7] * MAX_TOKENS for _ in range(TURNS)]
    bad = []
    plan: dict[str, Any] = {}
    for c in make_convs(corpus):
        lens = [len(c.prompt(t, dummy)) for t in range(1, TURNS + 1)]
        plan[c.name] = lens
        if not 95_000 <= lens[0] <= 120_000:
            bad.append(f"{c.name}1 has {lens[0]} tokens, want 95K-120K")
        if any(n + MAX_TOKENS > MAX_CTX for n in lens):
            bad.append(f"{c.name}: prompt + max_tokens exceeds max_context {MAX_CTX}: {lens}")
    if len(set(tag(1)) & set(tag(2))) == TAG_LEN or tag(1) == tag(2):
        bad.append("session tags are not unique")
    for c in make_small(corpus):
        lens = [len(c.prompt(t, dummy[:1])) for t in (1, 2)]
        plan["small-" + c.name] = lens
        if lens[1] + MAX_TOKENS > SMALL_CTX:
            bad.append(f"small {c.name}: {lens} does not fit {SMALL_CTX}")
    print(json.dumps({"dry_run": True, "corpus_tokens": len(corpus), "prompt_tokens": plan,
                      "max_context": MAX_CTX, "max_tokens": MAX_TOKENS, "problems": bad}, indent=1))
    print("dry-run:", "FAIL" if bad else "OK")
    return 1 if bad else 0


# ---------------------------------------------------------------- engine helpers
def engine_env(args: argparse.Namespace, extra: dict[str, str]) -> dict[str, str]:
    env: dict[str, str] = {"HOME": os.environ.get("HOME", "/root")}
    if args.env_file:
        for line in Path(args.env_file).read_text().splitlines():
            k, _, v = line.partition("=")
            if re.match(r"^(G4_|PATH$|LOCALE_ARCHIVE$|TZDIR$)", k):
                env[k] = v
    env.update({"G4_SERVE_DEBUG": "1", "G4_REQ_TRACE": "1", "G4_MEM_LOG": "1"})
    if args.min_reserve is not None:
        env["G4_MIN_RESERVE_MIB"] = str(args.min_reserve)
    env.update(extra)
    return env


def start_engine(args: argparse.Namespace, *, max_context: int, pool: int, park_mib: int = 0,
                 queue_timeout_s: float = 0.0, queue_max: int = 0, extra_env: dict[str, str] | None = None):
    from frontend.engine_service import ServeProcess
    cmd = [args.engine, "serve", "--checkpoint", args.ckpt, "--gpu", "1", "--max-context", str(max_context),
           "--sessions", "2", "--kv-pool-tokens", str(pool),
           "--eagle", args.eagle, "--eagle-k", str(EAGLE_K)]
    if park_mib > 0:
        cmd += ["--kv-park-mib", str(park_mib), "--queue-control"]
    os.environ.clear()
    os.environ.update(engine_env(args, extra_env or {}))
    t0 = time.monotonic()
    sp = ServeProcess(cmd, startup_timeout_s=3600.0, queue_timeout_s=queue_timeout_s, queue_max=queue_max)
    sp.warm()
    return sp, time.monotonic() - t0, cmd


def eos_id(ckpt: str) -> int | None:
    from frontend.engine_service import EngineService
    return EngineService._eos_id(ckpt)


def send(sp, args, tokens: list[int], max_tokens: int = MAX_TOKENS, timeout_s: float = 3600.0) -> dict[str, Any]:
    """One request through ServeProcess; never raises: {'ok', 'out', 's', 'err', 'code'}."""
    payload: dict[str, Any] = {"tokens": tokens, "max_tokens": max_tokens, "seed": 0, "eagle": EAGLE_K}
    if args._eos is not None:
        payload["eos"] = args._eos
    t0 = time.monotonic()
    try:
        doc = sp.request(payload, timeout_s)
    except Exception as e:  # noqa: BLE001 - recorded, the checks decide
        return {"ok": False, "out": [], "s": time.monotonic() - t0, "err": str(e)[:300],
                "code": getattr(e, "code", e.__class__.__name__), "status": getattr(e, "status", None)}
    s = time.monotonic() - t0
    if "error" in doc:
        return {"ok": False, "out": [], "s": s, "err": str(doc["error"])[:300], "code": "engine_error"}
    return {"ok": True, "out": list(doc.get("generated", [])), "s": s, "err": None, "code": None}


def read_err(args) -> str:
    return Path(args.stderr_file).read_text(errors="replace") if args.stderr_file else ""


def parse_log(text: str) -> dict[str, Any]:
    ev = []
    for m in re.finditer(r"kvpark (park|restore) session=(\d+) pages=(\d+) bytes=(\d+) ms=([\d.]+) GBps=([\d.]+)", text):
        ev.append({"kind": m[1], "session": int(m[2]), "pages": int(m[3]), "bytes": int(m[4]),
                   "ms": float(m[5]), "gbps": float(m[6])})
    serve = [{"id": int(m[1]), "session": int(m[2]), "resume": int(m[3]), "prompt": int(m[4])}
             for m in re.finditer(r"G4_SERVE id=(-?\d+) session=(\d+) resume=(\d+) prompt=(\d+)", text)]
    traces = []
    for m in re.finditer(r"granite4: req (\{.*\})", text):
        try:
            traces.append(json.loads(m[1]))
        except json.JSONDecodeError:
            pass
    sc = re.search(r"granite4: selfcheck (\{.*\})", text)
    hs = re.search(r"kvpark host store (\d+) records \((\d+) MiB\) in (\d+) chunks, alloc (\d+) ms", text)
    return {"events": ev, "drops_logged": len(re.findall(r"kvpark drop session=", text)), "serve": serve,
            "traces": traces, "defers": len(re.findall(r"G4_SERVE defer", text)),
            "selfcheck": json.loads(sc[1]) if sc else None,
            "host_store": ({"records": int(hs[1]), "mib": int(hs[2]), "chunks": int(hs[3]), "alloc_ms": int(hs[4])}
                           if hs else None),
            "mem_lines": re.findall(r"granite4: mem .*", text)}


def stats_of(sp) -> dict[str, Any]:
    time.sleep(0.3)
    return sp.engine_stats()


def smi_used() -> dict[str, int] | None:
    try:
        r = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=30, env={"PATH": HOST_PATH})
        u, t = (int(x) for x in r.stdout.split(",")[:2])
        return {"used_mib": u, "total_mib": t}
    except Exception:  # noqa: BLE001
        return None


def finish(name: str, args, checks: dict[str, bool], detail: dict[str, Any]) -> int:
    ok = all(checks.values())
    doc = {"phase": name, "ok": ok, "checks": checks, **detail}
    Path(args.out, f"{name}.json").write_text(json.dumps(doc, indent=1))
    print(f"phase {name}: {'OK' if ok else 'FAIL'} " + json.dumps(checks))
    return 0 if ok else 1


# ---------------------------------------------------------------- phases
def phase_M(args, corpus) -> int:
    sp, boot_s, cmd = start_engine(args, max_context=MAX_CTX, pool=MAX_CTX, park_mib=args.park_mib,
                                   queue_timeout_s=900, queue_max=32,
                                   extra_env={"G4_SELFCHECK_PREFILL": "1", "G4_SELFCHECK_TOKENS": str(MAX_CTX - 16)})
    try:
        smi = smi_used()
        rss = subprocess.run(["ps", "-o", "rss=,vsz=", "-p", str(sp._proc.pid)], capture_output=True, text=True, env={"PATH": HOST_PATH}).stdout.split()
        log = parse_log(read_err(args))
        sc = log["selfcheck"] or {}
        res = sc.get("reserve_mib")
        checks = {"selfcheck_reported": res is not None, "reserve_ge_256": (res or 0) >= 256,
                  "host_store_allocated": log["host_store"] is not None}
        detail = {"boot_s": round(boot_s, 1), "cmd": cmd, "selfcheck": sc, "host_store": log["host_store"],
                  "nvidia_smi": smi, "engine_rss_kib": int(rss[0]) if rss else None, "engine_vsz_kib": int(rss[1]) if len(rss) > 1 else None,
                  "mem_lines": log["mem_lines"],
                  "note": "reserve below 256 MiB is a shortfall, stated in the summary" if (res or 0) < 256 else ""}
        return finish("M", args, checks, detail)
    finally:
        sp.close(final=True)


def run_conv_alone(sp, args, conv: Conv, max_tokens: int = MAX_TOKENS) -> list[dict[str, Any]]:
    outs: list[list[int]] = []
    rows = []
    for t in range(1, conv.turns + 1):
        p = conv.prompt(t, outs)
        r = send(sp, args, p, max_tokens=max_tokens)
        rows.append({"turn": f"{conv.name}{t}", "prompt": len(p), **r})
        if not r["ok"]:
            break
        outs.append(r["out"])
    return rows


def phase_R(args, corpus) -> int:
    sp, boot_s, _ = start_engine(args, max_context=MAX_CTX, pool=MAX_CTX)
    try:
        ref: dict[str, Any] = {}
        for c in make_convs(corpus):
            ref[c.name] = run_conv_alone(sp, args, c)
        Path(args.out, "reference.json").write_text(json.dumps(ref))
        ok = all(r["ok"] and r["out"] for rows in ref.values() for r in rows)
        return finish("R", args, {"all_turns_ok": ok and all(len(v) == TURNS for v in ref.values())},
                      {"boot_s": round(boot_s, 1), "turns": {k: [{x: y for x, y in r.items() if x != "out"} | {"out_len": len(r["out"])} for r in v]
                                                             for k, v in ref.items()}})
    finally:
        sp.close(final=True)


def phase_P(args, corpus) -> int:
    ref = json.loads(Path(args.out, "reference.json").read_text())
    convs = {c.name: c for c in make_convs(corpus)}
    refouts = {k: [r["out"] for r in v] for k, v in ref.items()}
    sp, boot_s, _ = start_engine(args, max_context=MAX_CTX, pool=MAX_CTX, park_mib=args.park_mib,
                                 queue_timeout_s=900, queue_max=32)
    rows: list[dict[str, Any]] = []
    try:
        def go(name: str, t: int) -> dict[str, Any]:
            p = convs[name].prompt(t, refouts[name])
            r = send(sp, args, p)
            row = {"turn": f"{name}{t}", "prompt": len(p), "ok": r["ok"], "s": round(r["s"], 2), "err": r["err"],
                   "equal_to_reference": r["ok"] and r["out"] == refouts[name][t - 1]}
            if not row["equal_to_reference"] and r["ok"]:
                row["first_diff"] = next((i for i, (a, b) in enumerate(zip(r["out"], refouts[name][t - 1])) if a != b),
                                         min(len(r["out"]), len(refouts[name][t - 1])))
            row["stats"] = stats_of(sp)
            return row
        for t in (1, 2, 3):
            for n in ("A", "B"):
                rows.append(go(n, t))
        res: dict[str, dict[str, Any]] = {}
        bar = threading.Barrier(2)

        def worker(n: str) -> None:
            bar.wait()
            res[n] = go(n, 4)
        th = [threading.Thread(target=worker, args=(n,)) for n in ("A", "B")]
        for x in th:
            x.start()
        for x in th:
            x.join()
        rows += [res["A"], res["B"]]
        final = stats_of(sp)
        log = parse_log(read_err(args))
        resume_by_prompt = {s["prompt"]: s["resume"] for s in log["serve"]}
        for r in rows:
            r["resume"] = resume_by_prompt.get(r["prompt"])
        qms = {t["prompt_tokens"]: t.get("queue_ms") for t in log["traces"]}
        pair_q = [qms.get(res["A"]["prompt"]), qms.get(res["B"]["prompt"])]
        checks = {
            "every_request_ok": all(r["ok"] for r in rows),
            "outputs_equal_reference_A1_A4_B1_B4": all(r["equal_to_reference"] for r in rows),
            "parks_gt_0": final.get("parks", 0) > 0,
            "restores_gt_0": final.get("restores", 0) > 0,
            "drops_eq_0": final.get("drops", -1) == 0 and log["drops_logged"] == 0,
            "resumed_turns_resume_gt_0": all((r["resume"] or 0) > 0 for r in rows if not r["turn"].endswith("1")),
            "simultaneous_pair_ok": res["A"]["ok"] and res["B"]["ok"],
            "one_of_pair_waited": max([q for q in pair_q if q is not None] or [0]) > 0 and log["defers"] > 0,
        }
        return finish("P", args, checks, {"boot_s": round(boot_s, 1), "turns": rows, "final_stats": final,
                                          "pair_queue_ms": pair_q, "defers": log["defers"], "events": log["events"],
                                          "host_store": log["host_store"]})
    finally:
        sp.close(final=True)


class Sampler(threading.Thread):
    """Polls nvidia-smi memory.used and the engine's RSS once a second; keeps the series and the peaks."""
    def __init__(self, pid: int, csv_path: Path) -> None:
        super().__init__(daemon=True)
        self.pid, self.csv_path, self.stop_ev = pid, csv_path, threading.Event()
        self.vram_peak_mib = 0
        self.rss_peak_kib = 0
        self.rows: list[str] = ["t_s,vram_used_mib,rss_kib"]
    def run(self) -> None:
        t0 = time.monotonic()
        while not self.stop_ev.is_set():
            smi = smi_used()
            r = subprocess.run(["ps", "-o", "rss=", "-p", str(self.pid)], capture_output=True, text=True, env={"PATH": HOST_PATH}).stdout.split()
            used, rss = (smi or {}).get("used_mib", 0), int(r[0]) if r else 0
            self.vram_peak_mib, self.rss_peak_kib = max(self.vram_peak_mib, used), max(self.rss_peak_kib, rss)
            self.rows.append(f"{time.monotonic() - t0:.1f},{used},{rss}")
            self.stop_ev.wait(1.0)
    def finish(self) -> None:
        self.stop_ev.set()
        self.join(timeout=30)
        self.csv_path.write_text("\n".join(self.rows) + "\n")
def phase_FR(args, corpus) -> int:
    """Reference for the full-size run: parking off, pool = one window, each conversation alone, then C1 and D1."""
    convs = make_full(corpus)
    sp, boot_s, _ = start_engine(args, max_context=MAX_CTX, pool=MAX_CTX)
    sampler = Sampler(sp._proc.pid, Path(args.out, "FR.samples.csv"))
    sampler.start()
    try:
        ref = {n: run_conv_alone(sp, args, convs[n], F_MAX_TOKENS) for n in "ABCD"}
        Path(args.out, "fref.json").write_text(json.dumps(ref))
        log = parse_log(read_err(args))
        ok = all(r["ok"] and r["out"] for rows in ref.values() for r in rows) and all(len(ref[n]) == convs[n].turns for n in "ABCD")
        return finish("FR", args, {"all_turns_ok": ok},
                      {"boot_s": round(boot_s, 1), "traces": log["traces"],
                       "turns": {k: [{x: y for x, y in r.items() if x != "out"} | {"out_len": len(r["out"])} for r in v] for k, v in ref.items()}})
    finally:
        sampler.finish()
        sp.close(final=True)
def phase_FP(args, corpus) -> int:
    ref = json.loads(Path(args.out, "fref.json").read_text())
    convs = make_full(corpus)
    refouts = {k: [r["out"] for r in v] for k, v in ref.items()}
    sp, boot_s, cmd = start_engine(args, max_context=MAX_CTX, pool=MAX_CTX, park_mib=args.park_mib, queue_timeout_s=900, queue_max=32)
    sampler = Sampler(sp._proc.pid, Path(args.out, "FP.samples.csv"))
    smi_ready = smi_used()
    sampler.start()
    rows: list[dict[str, Any]] = []
    seen = {"ev": 0, "tr": 0}
    try:
        def row_for(name: str, t: int, r: dict[str, Any], prompt_len: int) -> dict[str, Any]:
            want = refouts[name][t - 1]
            row = {"turn": f"{name}{t}", "prompt": prompt_len, "ok": r["ok"], "s": round(r["s"], 2), "err": r["err"],
                   "positions_after": prompt_len + len(r["out"]), "out_len": len(r["out"]),
                   "equal_to_reference": r["ok"] and r["out"] == want, "ref_out_len": len(want)}
            if r["ok"] and not row["equal_to_reference"]:
                row["first_diff"] = next((i for i, (a, b) in enumerate(zip(r["out"], want)) if a != b), min(len(r["out"]), len(want)))
            return row
        def attach(new_rows: list[dict[str, Any]]) -> None:
            log = parse_log(read_err(args))
            ev, tr = log["events"][seen["ev"]:], log["traces"][seen["tr"]:]
            seen["ev"], seen["tr"] = len(log["events"]), len(log["traces"])
            for r in new_rows:
                r["stats"] = stats_of(sp)
            new_rows[0]["swap_events"] = ev
            new_rows[0]["engine_traces"] = tr
            if len(new_rows) == 1 and tr:
                t = tr[-1]
                new_rows[0].update({k: t.get(k) for k in ("queue_ms", "target_prefill_ms", "eagle_catchup_ms", "decode_ms",
                                                         "target_prefix_matched", "target_tokens_recomputed", "prompt_tps")})
        for t in (1, 2, 3):
            for n in ("A", "B"):
                p = convs[n].prompt(t, refouts[n])
                r = send(sp, args, p, max_tokens=F_MAX_TOKENS)
                row = row_for(n, t, r, len(p))
                rows.append(row)
                attach([row])
        res: dict[str, dict[str, Any]] = {}
        pair_t0 = time.monotonic()
        bar = threading.Barrier(2)
        def worker(n: str) -> None:
            p = convs[n].prompt(1, [])
            bar.wait()
            res[n] = row_for(n, 1, send(sp, args, p, max_tokens=F_MAX_TOKENS), len(p))
        th = [threading.Thread(target=worker, args=(n,)) for n in ("C", "D")]
        for x in th:
            x.start()
        for x in th:
            x.join()
        pair_s = time.monotonic() - pair_t0
        pair = [res["C"], res["D"]]
        attach(pair)
        rows += pair
        final = stats_of(sp)
        log = parse_log(read_err(args))
        sc = log["selfcheck"] or {}
        pair_q = sorted((t.get("queue_ms") or 0) for t in pair[0].get("engine_traces", []))
        seq = [r for r in rows if r["turn"][0] in "AB"]
        swap = [e for r in seq for e in r.get("swap_events", [])]
        cold = [r["s"] for r in seq if r["turn"].endswith("1")]
        big_park = [e for e in swap if e["kind"] == "park" and e["pages"] >= 2000]
        big_restore = [e for e in swap if e["kind"] == "restore" and e["pages"] >= 2000]
        ana = queue_timeout_analysis(cold, (pair_q[-1] if pair_q else 0) / 1000.0, 900.0,
                                     (big_park[0]["ms"] + big_restore[0]["ms"]) / 1000.0 if big_park and big_restore else 0.0)
        checks = {
            "every_request_ok": all(r["ok"] for r in rows),
            "both_sessions_reach_131000_positions": all(max(r["positions_after"] for r in seq if r["turn"][0] == n) >= 131_000 for n in "AB"),
            "outputs_equal_reference_all_8_turns": all(r["equal_to_reference"] for r in rows),
            "cold_prefill_128k_timed_for_each_session": len(cold) == 2 and all(r["prompt"] >= 128_000 for r in seq if r["turn"].endswith("1")),
            "parks_gt_0": final.get("parks", 0) > 0,
            "restores_gt_0": final.get("restores", 0) > 0,
            "drops_eq_0": final.get("drops", -1) == 0 and log["drops_logged"] == 0,
            "swap_of_a_session_at_131k_park_ge_2000_pages": bool(big_park),
            "restore_ge_2000_pages": bool(big_restore),
            "resumed_turns_resume_gt_0": all((r.get("target_prefix_matched") or 0) > 0 for r in seq if not r["turn"].endswith("1")),
            "pair_ok": all(r["ok"] for r in pair),
        }
        return finish("FP", args, checks, {
            "boot_s": round(boot_s, 1), "cmd": cmd, "turns": rows, "pair_wall_s": round(pair_s, 1), "pair_engine_queue_ms": pair_q,
            "final_stats": final, "events": log["events"], "defers": log["defers"], "host_store": log["host_store"], "selfcheck": sc,
            "reserve_mib": sc.get("reserve_mib"), "nvidia_smi_after_ready": smi_ready,
            "vram_peak_mib": sampler.vram_peak_mib, "engine_rss_peak_kib": sampler.rss_peak_kib,
            "queue_timeout_analysis": ana, "mem_lines": log["mem_lines"]})
    finally:
        sampler.finish()
        sp.close(final=True)
def small_seq(sp, args, convs, sequence, outs: dict[str, list[list[int]]]) -> list[dict[str, Any]]:
    rows = []
    for name, t in sequence:
        c = next(x for x in convs if x.name == name)
        p = c.prompt(t, outs.setdefault(name, []))
        r = send(sp, args, p)
        rows.append({"turn": f"{name}{t}", "prompt": len(p), "ok": r["ok"], "s": round(r["s"], 2), "err": r["err"],
                     "out": r["out"]})
        if r["ok"]:
            outs[name].append(r["out"])
    return rows


SEQ = [("A", 1), ("B", 1), ("A", 2), ("B", 2)]


def phase_S1(args, corpus) -> int:
    convs = make_small(corpus)
    sp, boot_s, _ = start_engine(args, max_context=SMALL_CTX, pool=SMALL_CTX, park_mib=256, queue_timeout_s=900, queue_max=32)
    try:
        rows = small_seq(sp, args, convs, SEQ, {})
        final = stats_of(sp)
        log = parse_log(read_err(args))
        checks = {"every_request_ok": all(r["ok"] for r in rows), "drops_gt_0": final.get("drops", 0) > 0 and log["drops_logged"] > 0}
        return finish("S1", args, checks, {"boot_s": round(boot_s, 1), "turns": [{k: v for k, v in r.items() if k != "out"} for r in rows],
                                           "final_stats": final, "events": log["events"], "host_store": log["host_store"]})
    finally:
        sp.close(final=True)


def phase_S2(args, corpus) -> int:
    a, b = make_small(corpus)
    sp, boot_s, _ = start_engine(args, max_context=SMALL_CTX, pool=SMALL_CTX, park_mib=1024, queue_timeout_s=5, queue_max=32)
    try:
        res: dict[str, Any] = {}
        t_a = threading.Thread(target=lambda: res.__setitem__("A1", send(sp, args, a.prompt(1, []), max_tokens=1500)))
        t_a.start()
        time.sleep(1.0)
        r_b = send(sp, args, b.prompt(1, []))
        a_running_at_timeout = t_a.is_alive()
        alive = sp._proc is not None and sp._proc.poll() is None
        t_a.join()
        r_b2 = send(sp, args, b.prompt(1, []))
        checks = {
            "queued_request_got_queue_timeout": (not r_b["ok"]) and r_b["code"] == "queue_timeout",
            "timeout_after_about_5s": 4.5 <= r_b["s"] <= 8.0,
            "a1_still_running_at_timeout": a_running_at_timeout,
            "engine_alive_after_timeout": alive,
            "a1_completed": bool(res.get("A1", {}).get("ok")),
            "later_b1_succeeds": r_b2["ok"],
        }
        return finish("S2", args, checks, {"boot_s": round(boot_s, 1), "b1_first": {k: v for k, v in r_b.items() if k != "out"},
                                           "a1": {k: v for k, v in res.get("A1", {}).items() if k != "out"},
                                           "b1_later": {k: v for k, v in r_b2.items() if k != "out"},
                                           "queue_state": sp.queue_state(), "final_stats": stats_of(sp)})
    finally:
        sp.close(final=True)


def phase_S3(args, corpus) -> int:
    convs = make_small(corpus)
    pool = 2 * SMALL_CTX
    outs_off: dict[str, list[list[int]]] = {}
    sp, _, _ = start_engine(args, max_context=SMALL_CTX, pool=pool)
    try:
        off = small_seq(sp, args, convs, SEQ, outs_off)
    finally:
        sp.close(final=True)
    sp, boot_s, _ = start_engine(args, max_context=SMALL_CTX, pool=pool, park_mib=1024, queue_timeout_s=900, queue_max=32)
    try:
        on = small_seq(sp, args, convs, SEQ, {})
        final = stats_of(sp)
        log = parse_log(read_err(args))
        # The ON run builds its own prompts from its own outputs: equal outputs imply equal prompts.
        checks = {"all_ok": all(r["ok"] for r in off + on),
                  "outputs_equal_off_vs_on": [r["out"] for r in off] == [r["out"] for r in on],
                  "no_parking_events": final.get("parks", 0) == 0 and final.get("restores", 0) == 0 and final.get("drops", 0) == 0}
        return finish("S3", args, checks, {"boot_s": round(boot_s, 1), "turns_on": [{k: v for k, v in r.items() if k != "out"} for r in on],
                                           "final_stats": final, "events": log["events"]})
    finally:
        sp.close(final=True)


def phase_O(args, corpus) -> int:
    env = engine_env(args, {})
    env["G4_KV8"] = env.get("G4_KV8", "5")
    cmd = [sys.executable, str(REPO / "scripts" / "serve_oversub_check.py"), "--engine", args.engine, "--ckpt", args.ckpt,
           "--kv", env["G4_KV8"], "--eagle", args.eagle, "--stderr", str(Path(args.out) / "O.oversub.stderr")]
    env["PYTHONPATH"] = str(REPO)
    r = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=3600)
    (Path(args.out) / "O.oversub.stdout").write_text(r.stdout + r.stderr)
    return finish("O", args, {"oversub_check_pass": r.returncode == 0 and "RESULT: PASS" in r.stdout},
                  {"cmd": cmd, "stdout_tail": r.stdout[-600:]})


# ---------------------------------------------------------------- orchestration
def latency_table(out: Path) -> str:
    rows = []
    for ph in ("P", "S1"):
        f = out / f"{ph}.json"
        if f.is_file():
            for e in json.loads(f.read_text()).get("events", []):
                rows.append((ph, e))
    L = ["# Park / restore latency per event (measured)", "",
         "Source: `e2e/P.json` (phase P, 131,072-position pool, K5:V4 + EAGLE draft KV) and `e2e/S1.json`; raw kvpark log lines in `e2e/*.engine.err`.",
         "", "| phase | event | session | pages | positions | bytes | ms | GB/s |", "| --- | --- | --- | --- | --- | --- | --- | --- |"]
    for ph, e in rows:
        L.append(f"| {ph} | {e['kind']} | {e['session']} | {e['pages']} | {e['pages'] * 64} | {e['bytes']} | {e['ms']} | {e['gbps']} |")
    for kind in ("park", "restore"):
        ev = [e for ph, e in rows if ph == "P" and e["kind"] == kind]
        if ev:
            tp, tb, tm = sum(e["pages"] for e in ev), sum(e["bytes"] for e in ev), sum(e["ms"] for e in ev)
            per100k = tm / tp * 1563 if tp else 0
            L.append(f"\nPhase P {kind}: {len(ev)} events, {tp} pages, {tb} bytes, {tm:.1f} ms in total, "
                     f"{tb / tm / 1e6:.2f} GB/s average, {per100k:.0f} ms per 1,563 pages (100K positions, scaled linearly from this phase's events).")
    return "\n".join(L) + "\n"


def run_all(args) -> int:
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    full = args.phase == "full"
    phases = FULL_PHASES if full else PHASES
    order = [p for p in (args.only.split(",") if args.only else phases)]
    for ph in order:
        extra: list[str] = []
        for attempt in (1, 2):
            err = out / f"{ph}.engine.err"
            cmd = [sys.executable, __file__, "--phase", ph, "--engine", args.engine, "--ckpt", args.ckpt, "--eagle", args.eagle,
                   "--env-file", args.env_file or "", "--out", str(out), "--park-mib", str(args.park_mib),
                   "--stderr-file", str(err), "--corpus-cache", args.corpus_cache or ""] + extra
            if args.min_reserve is not None:
                cmd += ["--min-reserve", str(args.min_reserve)]
            print(f"== phase {ph} attempt {attempt} {time.strftime('%H:%M:%S')}", flush=True)
            (out / f"{ph}.json").unlink(missing_ok=True)
            with open(err, "w") as ef, open(out / f"{ph}.log", "w") as lf:
                rc = subprocess.run(cmd, stdout=lf, stderr=ef).returncode
            doc_f = out / f"{ph}.json"
            if rc == 0:
                break
            txt = err.read_text(errors="replace") if err.is_file() else ""
            if attempt == 1 and ph != "O" and not doc_f.is_file() and re.search(r"reserve", txt):
                # the self-check refused to start (reserve < G4_MIN_RESERVE_MIB): measure it with the gate relaxed, state the shortfall
                err.rename(out / f"{ph}.engine.err.attempt1-reserve-refusal")
                extra = ["--min-reserve", "1"]
                results.setdefault("min_reserve_relaxed", []).append(ph)
                continue
            break
        f = out / f"{ph}.json"
        results[ph] = json.loads(f.read_text()) if f.is_file() else {"ok": False, "checks": {"phase_produced_result": False}}
    sname = "summary-full.json" if full else "summary.json"
    prev = json.loads((out / sname).read_text()) if (out / sname).is_file() else {}
    docs = {p: json.loads((out / f"{p}.json").read_text()) for p in phases if (out / f"{p}.json").is_file()}
    relaxed = sorted(set(prev.get("min_reserve_relaxed", [])) | set(results.get("min_reserve_relaxed", [])))
    summary = {"all_ok": all(docs.get(p, {}).get("ok") for p in phases),
               "phases": {p: {"ok": docs.get(p, {}).get("ok", False), "checks": docs.get(p, {}).get("checks", {})} for p in phases},
               "min_reserve_relaxed": relaxed,
               "reserve_mib": (docs.get("M", {}).get("selfcheck") or {}).get("reserve_mib")}
    (out / sname).write_text(json.dumps(summary, indent=1))
    if not full:
        (out / "latency-per-100k.md").write_text(latency_table(out))
    print(json.dumps(summary, indent=1))
    return 0 if summary["all_ok"] else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase", default="all", help="all | full | " + " | ".join(PHASES + FULL_PHASES))
    ap.add_argument("--only", default="", help="with --phase all: comma list of phases to run")
    ap.add_argument("--engine", default="")
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--eagle", default="")
    ap.add_argument("--env-file", default="", help="captured live engine environ (KEY=VALUE lines); only G4_*, PATH, LOCALE_ARCHIVE, TZDIR are used")
    ap.add_argument("--out", default="e2e-out")
    ap.add_argument("--park-mib", type=int, default=12432)
    ap.add_argument("--min-reserve", type=int, default=None, help="override G4_MIN_RESERVE_MIB (default: the live value)")
    ap.add_argument("--stderr-file", default="", help="file the engine's stderr goes to (set by --phase all)")
    ap.add_argument("--corpus-cache", default="", help="JSON cache of the tokenized corpus")
    ap.add_argument("--dry-run", action="store_true", help="build prompts and validate token counts; no engine")
    args = ap.parse_args()
    if not args.ckpt:
        ap.error("--ckpt is required (tokenizer.json is read from it)")
    if args.dry_run:
        return dry_run_full(args) if args.phase == "full" else dry_run(args)
    if not args.engine or not args.eagle:
        ap.error("--engine and --eagle are required")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.phase in ("all", "full"):
        return run_all(args)
    args._eos = eos_id(args.ckpt)
    need = 4 * F_BODY if args.phase in FULL_PHASES else B_OFFSET + B_FIRST + CHUNK * TURNS
    corpus = load_corpus(args.ckpt, need, Path(args.corpus_cache) if args.corpus_cache else None)
    return globals()["phase_" + args.phase](args, corpus)


if __name__ == "__main__":
    raise SystemExit(main())
