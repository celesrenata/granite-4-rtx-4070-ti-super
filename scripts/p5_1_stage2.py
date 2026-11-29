#!/usr/bin/env python3
"""P5.1 Stage 2 raw-result analysis (stdlib only). Protocol: docs/p5-1-protocols/s2-scheduler-PROTOCOL-2026-11-29.md
  p5_1_stage2.py ident RAW_ISO_DIR S1_ISO_DIR RAW_S2_DIR OUT.json      section 2: bit-identity arms, RESUME arm, interleaving evidence
  p5_1_stage2.py stall RAW_DIR OUT.json                                 section 3: max decoder stall per arm and trial
  p5_1_stage2.py matrix RAW_DIR OUT.json [ARM_A ARM_B ...]              section 4/6: tasks/GPU-h, p95, ratios with intervals
  p5_1_stage2.py idle RAW_DIR OUT.json                                  section 6: idle-conversation cache
  p5_1_stage2.py faults RAW_S2_DIR OUT.json                             section 5: the fault-test verdicts
Pure functions (gaps, percentiles, intervals) are unit-tested in tests/test_p5_1_tools.py."""
from __future__ import annotations

import gzip
import json
import math
import random
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p5_1_s1_analyze as s1  # noqa: E402

T_975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179}
SCHED = re.compile(r"granite4: sched (\{.*\})\s*$")
BOOT_N, BOOT_SEED = 10000, 20261129


def _open(p: Path):
    return gzip.open(p, "rt") if str(p).endswith(".gz") else open(p)


def parse_sched(lines) -> list[dict]:
    """Scheduler events from stderr lines (with or without a leading epoch stamp): {ev, t (s), id, ids}."""
    out = []
    for ln in lines:
        m = SCHED.search(ln)
        if not m:
            continue
        d = json.loads(m.group(1))
        out.append({"ev": d["ev"], "t": d["t_us"] / 1e6, "id": d.get("id"), "ids": d.get("ids", [])})
    return out


def decoder_gaps(events: list[dict], dec_id: int) -> list[tuple[float, float]]:
    """(end time, gap) between consecutive `dec` events that advanced `dec_id`."""
    ts = [e["t"] for e in events if e["ev"] == "dec" and dec_id in e["ids"]]
    return [(b, b - a) for a, b in zip(ts, ts[1:])]


def stall_trial(events: list[dict], t_submit: float, t_done: float, decoders: list[int] | None = None) -> dict:
    """Max gap of any decoder whose gap ends inside [t_submit, t_done]. Decoders default to the ids that were advancing in the
    second before the big request arrived."""
    if decoders is None:
        ids: set[int] = set()
        for e in events:
            if e["ev"] == "dec" and t_submit - 1.0 <= e["t"] <= t_submit:
                ids.update(i for i in e["ids"] if i >= 0)
        decoders = sorted(ids)
    per = {}
    for d in decoders:
        gs = [g for t, g in decoder_gaps(events, d) if t_submit <= t <= t_done]
        last = max((e["t"] for e in events if e["ev"] == "dec" and d in e["ids"]), default=0.0)
        per[d] = {"max_gap_s": max(gs) if gs else None, "n_gaps": len(gs), "finished_before_done": last < t_done}
    vals = [v["max_gap_s"] for v in per.values() if v["max_gap_s"] is not None]
    pf = [e["t"] for e in events if e["ev"] == "pf" and t_submit <= e["t"] <= t_done]
    return {"decoders": per, "max_gap_s": max(vals) if vals else None, "pf_steps": len(pf),
            "pf_step_gap_max_s": max((b - a for a, b in zip(pf, pf[1:])), default=None)}


def percentile(xs: list[float], q: float) -> float | None:
    """Nearest-rank percentile."""
    if not xs:
        return None
    s = sorted(xs)
    return s[min(len(s) - 1, max(0, math.ceil(q * len(s)) - 1))]


def t_ratio_interval(a: list[float], b: list[float]) -> dict:
    """a/b paired by index: mean of log ratios with a two-sided 95% t interval, exponentiated."""
    r = [math.log(x / y) for x, y in zip(a, b) if x > 0 and y > 0]
    n = len(r)
    if n < 2:
        return {"n": n, "ratio": None, "lo": None, "hi": None}
    m = statistics.fmean(r)
    se = statistics.stdev(r) / math.sqrt(n)
    t = T_975.get(n - 1, 1.96)
    return {"n": n, "ratio": math.exp(m), "lo": math.exp(m - t * se), "hi": math.exp(m + t * se)}


def boot_p95_ratio(a_rounds: list[list[float]], b_rounds: list[list[float]], n_boot: int = BOOT_N, seed: int = BOOT_SEED) -> dict:
    """p95(a)/p95(b), pooled latencies per arm; percentile bootstrap over round indices drawn jointly for both arms."""
    k = min(len(a_rounds), len(b_rounds))
    pa = percentile([x for r in a_rounds[:k] for x in r], 0.95)
    pb = percentile([x for r in b_rounds[:k] for x in r], 0.95)
    if k < 2 or not pa or not pb:
        return {"n_rounds": k, "p95_a": pa, "p95_b": pb, "ratio": None, "lo": None, "hi": None}
    rng = random.Random(seed)
    rs = []
    for _ in range(n_boot):
        idx = [rng.randrange(k) for _ in range(k)]
        xa = percentile([x for i in idx for x in a_rounds[i]], 0.95)
        xb = percentile([x for i in idx for x in b_rounds[i]], 0.95)
        if xa and xb:
            rs.append(xa / xb)
    rs.sort()
    return {"n_rounds": k, "p95_a": pa, "p95_b": pb, "ratio": pa / pb, "lo": rs[int(0.025 * len(rs))], "hi": rs[min(len(rs) - 1, int(0.975 * len(rs)))]}


# ---------------------------------------------------------------------------- section 2
def ident(raw_iso: Path, s1_iso: Path, raw_s2: Path, out: Path) -> dict:
    arms = {p.name[:-4]: s1.read_arm(p) for p in sorted(raw_iso.glob("*.out")) if p.name.split("-")[0] in ("S3", "C512", "C1024", "C2048")}
    res: dict = {"arms": sorted(arms), "compare": {}, "interleave": {}}
    for mode in ("E", "P"):
        ref = arms.get(f"S3-{mode}")
        pin = s1.read_arm(s1_iso / f"PIN3-{mode}.out") if (s1_iso / f"PIN3-{mode}.out").exists() else None
        for name, arm in arms.items():
            if not name.endswith(f"-{mode}") or name == f"S3-{mode}" and ref is None:
                continue
            for label, r in (("S3", ref), ("PIN3(s1)", pin)):
                if r is None or (label == "S3" and name == f"S3-{mode}"):
                    continue
                ids = sorted(set(arm) & set(r))
                diff = [i for i in ids if arm[i] != r[i]]
                res["compare"][f"{name}_vs_{label}"] = {"compared": len(ids), "diverged": len(diff), "diverged_ids": diff[:20],
                                                         "upper95_divergence_rate": s1.upper95(len(diff), len(ids)),
                                                         "first_diff": {str(i): s1.first_diff(arm[i], r[i]) for i in diff[:20]
                                                                        if not isinstance(arm[i], str) and not isinstance(r[i], str)}}
    for name in arms:
        if name.endswith("-E"):
            p = arms.get(name[:-2] + "-P")
            if p is not None:
                ids = sorted(set(arms[name]) & set(p))
                d = [i for i in ids if arms[name][i] != p[i]]
                res["compare"][f"{name}_vs_{name[:-2]}-P(spec==plain)"] = {"compared": len(ids), "diverged": len(d)}
    for err in sorted(raw_iso.glob("*.err")):
        name = err.name[:-4]
        if not name.startswith(("C512", "C1024", "C2048")):
            continue
        ev = parse_sched(open(err))
        pf = [e["t"] for e in ev if e["ev"] == "pf"]
        done = [e["t"] for e in ev if e["ev"] == "pfdone"]
        if not pf or not done:
            res["interleave"][name] = {"pf_events": len(pf), "dec_between": 0}
            continue
        t0, t1 = min(pf), max(done)
        res["interleave"][name] = {"pf_events": len(pf), "pfdone": len(done),
                                   "dec_between": len([e for e in ev if e["ev"] == "dec" and t0 <= e["t"] <= t1])}
    rp = raw_s2 / "resume.json"
    if rp.exists():
        r = json.loads(rp.read_text())
        for mode in ("E", "P"):
            s, c = r.get(f"RESUME-S3-{mode}"), r.get(f"RESUME-C1024-{mode}")
            if not s or not c:
                continue
            d1 = [k for k in s["turn1"] if s["turn1"][k] != c["turn1"].get(k)]
            d2 = [k for k in s["turn2"] if s["turn2"][k] != c["turn2"].get(k)]
            frac = {k: (c["matched_turn2"].get(k) or 0) / c["plen"][k] for k in c["plen"]}
            res.setdefault("resume", {})[mode] = {"turn1_compared": len(s["turn1"]), "turn1_diverged": len(d1), "turn2_compared": len(s["turn2"]),
                                                  "turn2_diverged": len(d2), "turn2_errors": [k for k, v in c["turn2"].items() if isinstance(v, str)],
                                                  "chunked_matched_fraction_min": min(frac.values()) if frac else None,
                                                  "sync_matched_min": min(((s["matched_turn2"].get(k) or 0) / s["plen"][k]) for k in s["plen"]),
                                                  "engine_rc": [s["engine_rc"], c["engine_rc"]]}
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


# ---------------------------------------------------------------------------- sections 3, 4, 6
def read_jsonl(p: Path) -> list[dict]:
    return [json.loads(x) for x in _open(p) if x.strip().startswith("{")]


def stall(raw: Path, out: Path) -> dict:
    """RAW holds ARM-stall.jsonl (client records) and ARM.err (engine stderr, epoch-stamped) per arm."""
    res: dict = {}
    for cj in sorted(raw.glob("*-stall.jsonl")):
        arm = cj.name[: -len("-stall.jsonl")]
        err = raw / f"{arm}.err"
        if not err.exists():
            err = raw / f"{arm}.err.gz"
        events = parse_sched(_open(err))
        recs = read_jsonl(cj)
        trials = []
        for t in sorted({r["trial"] for r in recs if r.get("role") == "big"}):
            big = next(r for r in recs if r.get("role") == "big" and r["trial"] == t)
            dec = [r for r in recs if r.get("role") == "decoder" and r["trial"] == t]
            s = stall_trial(events, big["submit_epoch"], big["epoch_end"])
            s.update({"trial": t, "warmup": t < 0, "big_wall_s": big["wall_s"], "big_status": big["status"],
                      "decoder_wall_s": [d["wall_s"] for d in dec], "decoder_tokens": [(d["usage"] or {}).get("completion_tokens") for d in dec]})
            trials.append(s)
        meas = [x for x in trials if not x["warmup"]]
        mg = [x["max_gap_s"] for x in meas if x["max_gap_s"] is not None]
        res[arm] = {"trials": trials, "n_measured": len(meas), "max_gap_s_per_trial": mg, "worst_max_gap_s": max(mg) if mg else None,
                    "median_max_gap_s": statistics.median(mg) if mg else None,
                    "all_le_1s": bool(mg) and len(mg) == len(meas) and all(g <= 1.0 for g in mg),
                    "big_wall_median_s": statistics.median([x["big_wall_s"] for x in meas]) if meas else None,
                    "decoder_wall_median_s": statistics.median([w for x in meas for w in x["decoder_wall_s"]]) if meas else None,
                    "pf_steps_median": statistics.median([x["pf_steps"] for x in meas]) if meas else None}
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def _cell_tasks(recs: list[dict], ref_sha: dict[str, str]) -> dict:
    """{(pass, round, readers, mode): {tasks, validated, wall_s, lat}} for measured rounds."""
    cells: dict = {}
    rounds = {(r["pass_"], r["round"], r["readers"], r["mode"]): r for r in recs if r.get("kind") == "round" and not r["warmup"]}
    for r in recs:
        if r.get("scenario") != "matrix" or r.get("kind") == "round" or r.get("warmup"):
            continue
        k = (r["pass_"], r["round"], r["readers"], r["mode"])
        c = cells.setdefault(k, {"tasks": 0, "validated": 0, "lat": [], "t0": None})
        c["tasks"] += 1
        ok = r["status"] == 200 and r["finish_reason"] in ("stop", "length") and (ref_sha.get(r["key"]) in (None, r["reply_sha256"]))
        c["validated"] += int(ok)
        c["lat"].append(r["wall_s"])
    for k, c in cells.items():
        rd = rounds.get(k)
        c["wall_s"] = (rd["epoch_end"] - rd["epoch_start"]) if rd else None
        c["tasks_per_gpu_h"] = c["validated"] / c["wall_s"] * 3600 if c["wall_s"] else None
    return cells


def load_matrix(raw: Path) -> dict[str, list[dict]]:
    arms: dict[str, list[dict]] = {}
    for p in sorted(raw.glob("*-matrix-p*.jsonl")):
        arm = p.name.split("-matrix-")[0]
        arms.setdefault(arm, []).extend(read_jsonl(p))
    return arms


def matrix(raw: Path, out: Path, pairs: list[tuple[str, str]] | None = None, ref_arm: str = "P0",
           ref_dirs: list[Path] | None = None) -> dict:
    """ref_dirs: more matrix directories whose `ref_arm` records also serve as the validation reference (same keys, same prompts)."""
    arms = load_matrix(raw)
    ref_recs = list(arms.get(ref_arm, []))
    for d in ref_dirs or []:
        ref_recs += load_matrix(d).get(ref_arm, [])
    ref_sha = {r["key"]: r["reply_sha256"] for r in ref_recs if r.get("scenario") == "matrix" and r.get("kind") != "round"
               and r["status"] == 200}
    cells = {a: _cell_tasks(recs, ref_sha) for a, recs in arms.items()}
    res: dict = {"arms": sorted(arms), "cells": {}, "ratios": {},
                 "validation_reference_keys": len(ref_sha)}
    keys = sorted({(rd, m) for c in cells.values() for (_, _, rd, m) in c})
    for a, c in cells.items():
        for (rd, m) in keys:
            rows = [v for (p, k, r_, m_), v in sorted(c.items()) if (r_, m_) == (rd, m)]
            if not rows:
                continue
            lat = [x for v in rows for x in v["lat"]]
            res["cells"][f"{a}|n{rd}|{m}"] = {
                "rounds": len(rows), "tasks": sum(v["tasks"] for v in rows), "validated": sum(v["validated"] for v in rows),
                "tasks_per_gpu_h_per_round": [v["tasks_per_gpu_h"] for v in rows], "tasks_per_gpu_h_mean": statistics.fmean(
                    [v["tasks_per_gpu_h"] for v in rows if v["tasks_per_gpu_h"] is not None] or [0.0]),
                "p50_s": percentile(lat, 0.5), "p95_s": percentile(lat, 0.95), "max_s": max(lat),
                "unreferenced_tasks": sum(1 for r in arms[a] if r.get("scenario") == "matrix" and r.get("kind") != "round" and not r.get("warmup")
                                          and (r["readers"], r["mode"]) == (rd, m) and r["key"] not in ref_sha)}
    pairs = pairs or [("C3", "S3"), ("C3", "P0"), ("S3", "P0")]
    for a, b in pairs:
        if a not in cells or b not in cells:
            continue
        for (rd, m) in keys:
            ka = sorted(k for k in cells[a] if k[2:] == (rd, m))
            kb = sorted(k for k in cells[b] if k[2:] == (rd, m))
            common = [k for k in ka if k in cells[b]]
            if not common or len(common) < 2:
                continue
            thr = t_ratio_interval([cells[a][k]["tasks_per_gpu_h"] for k in common], [cells[b][k]["tasks_per_gpu_h"] for k in common])
            p95 = boot_p95_ratio([cells[a][k]["lat"] for k in common], [cells[b][k]["lat"] for k in common])
            res["ratios"][f"{a}/{b}|n{rd}|{m}"] = {"throughput": thr, "p95": p95}
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def verdicts_c(res: dict) -> dict:
    """Protocol section 4 margins M1 to M3 from a matrix result."""
    v: dict = {}
    for key, r in res["ratios"].items():
        pair, n, mode = key.split("|")
        rd = int(n[1:])
        if pair == "C3/S3":
            if rd >= 2:
                v[f"M1 p95 C3/S3 n{rd} {mode}"] = {"bound": r["p95"]["hi"], "limit": 1.10, "pass": r["p95"]["hi"] is not None and r["p95"]["hi"] <= 1.10}
            v[f"M3 thr C3/S3 n{rd} {mode}"] = {"bound": r["throughput"]["lo"], "limit": 0.97,
                                                "pass": r["throughput"]["lo"] is not None and r["throughput"]["lo"] >= 0.97}
        if pair == "C3/P0" and rd == 1:
            v[f"M2 p95 C3/P0 n{rd} {mode}"] = {"bound": r["p95"]["hi"], "limit": 1.05, "pass": r["p95"]["hi"] is not None and r["p95"]["hi"] <= 1.05}
    v["all_pass"] = bool(v) and all(x["pass"] for x in v.values())
    return v


def reserve(gpu_dir: Path, out: Path, total_mib: int = 16376) -> dict:
    """Reserve per launch = total minus the peak memory.used of the 200 ms sampler (whole file: launch to stop)."""
    res = {}
    for p in sorted(gpu_dir.glob("*.csv.gz")):
        used = [int(row.rsplit(",", 1)[1]) for row in _open(p) if row.strip() and row.rsplit(",", 1)[1].strip().isdigit()]
        res[p.name[: -len(".csv.gz")]] = {"samples": len(used), "peak_mib": max(used), "reserve_mib": total_mib - max(used)} if used else {"samples": 0}
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def sessions_verdict(m: dict, reserve_s4: int | None) -> dict:
    """Protocol section 6 rule (addendum: C3 = S3b, C4 = S4b)."""
    r4 = [m["ratios"].get(f"S4b/S3b|n4|{mode}") for mode in ("sync", "stag")]
    r3 = [m["ratios"].get(f"S4b/S3b|n3|{mode}") for mode in ("sync", "stag")]
    i = {mode: (r["throughput"]["lo"] if r else None) for mode, r in zip(("sync", "stag"), r4)}
    ii = {mode: (r["p95"]["hi"] if r else None) for mode, r in zip(("sync", "stag"), r3)}
    ok_i = all(v is not None and v > 1.0 for v in i.values())
    ok_ii = all(v is not None and v <= 1.10 for v in ii.values())
    ok_iii = reserve_s4 is not None and reserve_s4 >= 512
    return {"i_thr_lo_n4": i, "i_pass": ok_i, "ii_p95_hi_n3": ii, "ii_pass": ok_ii, "iii_reserve_s4_min_mib": reserve_s4, "iii_pass": ok_iii,
            "recommend_4": ok_i and ok_ii and ok_iii}


def idle(raw: Path, out: Path) -> dict:
    """ARM-idle4.jsonl (client) and ARM.err (engine req trace). Requests are sequential; the engine's req lines with a prompt over
    20,000 tokens are matched to the client records in start order."""
    res: dict = {}
    for cj in sorted(raw.glob("*-idle4.jsonl")):
        arm = cj.name[: -len("-idle4.jsonl")]
        err = raw / f"{arm}.err"
        if not err.exists():
            err = raw / f"{arm}.err.gz"
        traces = []
        for ln in _open(err):
            m = re.search(r"granite4: req (\{.*\})\s*$", ln)
            if m:
                d = json.loads(m.group(1))
                if d.get("prompt_tokens", 0) > 20000:
                    traces.append(d)
        recs = sorted((r for r in read_jsonl(cj) if r.get("scenario") == "idle4"), key=lambda r: r["epoch_start"])
        rows = []
        for r, t in zip(recs, traces):
            rows.append({"rep": r["rep"], "turn": r["turn"], "conv": r["conv"], "wall_s": r["wall_s"], "status": r["status"],
                         "prompt_tokens": t["prompt_tokens"], "matched": t["target_prefix_matched"],
                         "hit": t["target_prefix_matched"] >= 0.9 * t["prompt_tokens"]})
        t2 = [x for x in rows if x["turn"] == 2]
        res[arm] = {"n_records": len(recs), "n_traces": len(traces), "rows": rows, "second_turn_hits": sum(x["hit"] for x in t2),
                    "second_turn_n": len(t2), "second_turn_wall_median_s": statistics.median([x["wall_s"] for x in t2]) if t2 else None,
                    "second_turn_wall_hit_median_s": statistics.median([x["wall_s"] for x in t2 if x["hit"]]) if any(x["hit"] for x in t2) else None,
                    "second_turn_wall_miss_median_s": statistics.median([x["wall_s"] for x in t2 if not x["hit"]]) if any(not x["hit"] for x in t2) else None}
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def f4_verdict(d: Path) -> dict:
    """F4 from the API client records and the engine logs: a = GRANITE_ENGINE_CANCEL=1, b = unset (negative control)."""
    ev: dict = {"test": "F4"}
    for v in ("a", "b"):
        recs = read_jsonl(d / f"F4{v}.jsonl")
        probes = {r["probe"]: r for r in recs if r.get("scenario") == "probe"}
        ab = next(r for r in recs if r.get("scenario") == "abandon")
        lines = list(_open(d / f"F4{v}.err.gz"))
        big = [json.loads(m.group(1)) for ln in lines for m in [re.search(r"granite4: req (\{.*\})\s*$", ln)] if m
               and json.loads(m.group(1)).get("prompt_tokens", 0) > 20000]
        cancels = [ln.split(" ", 1) for ln in lines if "granite4: cancel" in ln]
        health = json.loads((d / f"F4{v}.health.json").read_text())
        ev[v] = {"abandon_outcome": ab["outcome"], "abandon_epoch_end": ab["epoch_end"],
                 "cancel_lines": [c[1].strip() for c in cancels],
                 "cancel_after_close_s": (float(cancels[0][0]) - ab["epoch_end"]) if cancels else None,
                 "big_request_completed": bool(big), "big_generated_tokens": big[0].get("generated_tokens") if big else None,
                 "probe_after_status": probes["after"]["status"], "probe_after_equals_before": probes["after"]["reply_sha256"] == probes["before"]["reply_sha256"],
                 "health": health.get("status")}
    a, b = ev["a"], ev["b"]
    ev["pass"] = (len(a["cancel_lines"]) == 1 and "written=0 head=0 pool_pages=0 busy=0" in a["cancel_lines"][0] and not a["big_request_completed"]
                  and a["probe_after_status"] == 200 and a["probe_after_equals_before"] and a["health"] == "ok"
                  and not b["cancel_lines"] and b["big_request_completed"] and b["probe_after_status"] == 200 and b["health"] == "ok")
    return ev


def faults(raw_s2: Path, out: Path) -> dict:
    res = {}
    for p in sorted(raw_s2.glob("F*.json")):
        if re.fullmatch(r"F\d\w*", p.stem):
            res[p.stem] = json.loads(p.read_text())
    f4 = raw_s2.parent / "f4"
    if (f4 / "F4a.jsonl").exists():
        res["F4"] = f4_verdict(f4)
    res["all_pass"] = bool(res) and all(v.get("pass") for v in res.values())
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def main() -> int:
    a = sys.argv[1:]
    if not a:
        print(__doc__)
        return 2
    if a[0] == "ident":
        ident(Path(a[1]), Path(a[2]), Path(a[3]), Path(a[4]))
    elif a[0] == "stall":
        stall(Path(a[1]), Path(a[2]))
    elif a[0] == "matrix":
        pairs = [tuple(x.split("/")) for x in a[3:]] or None
        r = matrix(Path(a[1]), Path(a[2]), pairs)
        Path(a[2]).with_name(Path(a[2]).stem + "-verdicts.json").write_text(json.dumps(verdicts_c(r), indent=1) + "\n")
    elif a[0] == "sessions":  # sessions RAW_SESSIONS RAW_MATRIX GPU_DIR OUT.json
        m = matrix(Path(a[1]), Path(a[4]), [("S4b", "S3b"), ("S3b", "P0"), ("S4b", "P0")], ref_dirs=[Path(a[2])])
        rv = reserve(Path(a[3]), Path(a[4]).with_name("reserve.json"))
        s4 = [v["reserve_mib"] for k, v in rv.items() if k.startswith("S4b-") and "reserve_mib" in v]
        Path(a[4]).with_name(Path(a[4]).stem + "-verdict.json").write_text(json.dumps(sessions_verdict(m, min(s4) if s4 else None), indent=1) + "\n")
    elif a[0] == "idle":
        idle(Path(a[1]), Path(a[2]))
    elif a[0] == "faults":
        faults(Path(a[1]), Path(a[2]))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
