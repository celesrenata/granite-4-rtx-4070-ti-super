#!/usr/bin/env python3
"""P6 stage 2 raw-result analysis (stdlib only). Criteria: docs/p6-protocols/staging-check-PROTOCOL-2026-11-30.md (section 5).
  p6_stage2_analyze.py w1 RAW_W1_DIR OUT.json                 G4 parity, G5 speculative == plain and flags, G6 device tests
  p6_stage2_analyze.py w2 STAGE_DIR OUT.json                  G1 reserve, G2 startup, G3 lazy growth, G7 calibration, R1 latency and cost, R3 identity
  (R2 order sensitivity is scored by Bonsai benchmarks/p6/p6_s2_order_score.py, which needs the frozen scorer)
  p6_stage2_analyze.py w4 RAW_W4_DIR OUT.json                 G8 fail-closed observations
  p6_stage2_analyze.py hygiene RAW_DIR [RAW_DIR ...] OUT.json G9 after-window health, timers, unit state
STAGE_DIR (w2) holds logs/LABEL.{err,config.json} and raw/mem/{LABEL.jsonl,gpu-LABEL.csv} as written by benchmarks/p6/p6_mem_run.sh."""
from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p5_1_s1_analyze as s1  # noqa: E402

TOTAL_MIB = s1.TOTAL_MIB
RULE_MIB = s1.RULE_MIB
GROWTH_BOUND_MIB = 106
S_LABELS = ("S1", "S2", "S3")
N_LABELS = ("N1",)


def _med(v: list[float]) -> float | None:
    return round(statistics.median(v), 3) if v else None


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def w1(raw: Path, out: Path) -> dict:
    res: dict = {"schema": "p6.stage2.w1.v1"}
    dev = {}
    for t in ("granite4-kernel-test", "granite4-verify-gemv-test", "granite4-skinny-test"):
        f = raw / "dev" / f"{t}.exit"
        dev[t] = int(f.read_text().strip().split("=")[1]) if f.exists() else None
    ident = raw / "dev" / "bit-identical-lines.txt"
    differs = raw / "dev" / "differs-lines.txt"
    res["device_exit_codes"] = dev
    res["bit_identical_lines"] = int(ident.read_text().strip()) if ident.exists() else None
    res["differs_lines"] = int(differs.read_text().strip()) if differs.exists() else None
    res["G6_pass"] = all(v == 0 for v in dev.values()) and res["bit_identical_lines"] == 57 and res["differs_lines"] == 0
    p4 = raw / "p4" / "p4.json"
    if p4.exists():
        runs = json.loads(p4.read_text())["runs"]
        by_prompt: dict[str, list[tuple[str, list[int]]]] = {}
        for name, r in runs.items():
            for pid, toks in r["generated"].items():
                by_prompt.setdefault(pid, []).append((name, toks))
        res["p4_runs"] = sorted(runs)
        res["p4_tokens_per_prompt"] = {pid: len(v[0][1]) for pid, v in by_prompt.items()}
        res["p4_all_equal"] = {pid: all(t == v[0][1] for _, t in v) for pid, v in by_prompt.items()}
        res["G5_pass"] = bool(by_prompt) and all(res["p4_all_equal"].values()) and len(runs) == 8
    else:
        res["G5_pass"] = False
    parity = {}
    for arm in ("none", "full"):
        o = raw / "parity" / f"{arm}.out"
        rc = raw / "parity" / f"{arm}.exit"
        text = o.read_text(errors="replace") if o.exists() else ""
        parity[arm] = {"rc": rc.read_text().strip() if rc.exists() else None, "pass_line": next((ln for ln in text.splitlines() if "PARITY" in ln), None)}
    res["parity"] = parity
    res["G4_pass"] = all((p["pass_line"] or "").startswith("PARITY PASS") and "min-match 100.0%" in (p["pass_line"] or "") for p in parity.values())
    ck = {}
    for w in ("before", "after"):
        f = raw / f"ckpt-{w}.txt"
        ck[w] = [ln.split()[-1] for ln in f.read_text().splitlines()[1:]] if f.exists() else None
    res["checkpoint_cache_vs_disk"] = ck
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def _phase_wall(recs: list[dict]) -> dict[str, dict]:
    ph: dict[str, dict] = {}
    for r in recs:
        if "wall_s" in r and "phase" in r:
            p = ph.setdefault(r["phase"], {"a": r["epoch_start"], "b": r["epoch_end"], "walls": [], "prefill_tokens": []})
            p["a"], p["b"] = min(p["a"], r["epoch_start"]), max(p["b"], r["epoch_end"])
            p["walls"].append(r["wall_s"])
    return {k: {"wall_s": round(v["b"] - v["a"], 3), "request_walls_s": [round(x, 3) for x in v["walls"]]} for k, v in ph.items()}


def w2(stage: Path, out: Path) -> dict:
    launches = {}
    for lab in S_LABELS + N_LABELS:
        if (stage / "logs" / f"{lab}.config.json").exists():
            rec = s1.mem_launch(stage, lab)
            recs = _read_jsonl(stage / "raw" / "mem" / f"{lab}.jsonl")
            rec["phase_wall"] = _phase_wall(recs)
            pw = rec["phase_wall"]
            if "cold3" in pw and "cached3" in pw:
                rec["reader_tasks_per_gpu_hour"] = round(3 / (pw["cold3"]["wall_s"] + pw["cached3"]["wall_s"]) * 3600, 2)
            rec["sweep_walls_s"] = {str(r.get("sweep_max_tokens")): round(r["wall_s"], 3) for r in recs if r.get("phase") == "sweep"}
            rec["replies"] = {f'{r["phase"]}/{r.get("reader", r.get("sweep_max_tokens", ""))}': r["reply_sha256"] for r in recs if "reply_sha256" in r}
            rec["non_200"] = [r.get("status") for r in recs if "wall_s" in r and r.get("status") != 200]
            launches[lab] = rec
    s = [launches[x] for x in S_LABELS if x in launches]
    g: dict = {"schema": "p6.stage2.w2.v1", "total_mib": TOTAL_MIB, "rule_min_reserve_mib": RULE_MIB, "growth_bound_mib": GROWTH_BOUND_MIB, "launches": launches}
    g["G1_reserves_mib"] = [r.get("reserve_mib") for r in s]
    g["G1_pass"] = len(s) >= 3 and all(r.get("reserve_mib") is not None and r["reserve_mib"] >= RULE_MIB for r in s)
    g["G2_pass"] = len(s) >= 3 and all((r.get("selfcheck") or {}).get("prefill_ok") is True and not r["non_200"] and r["requests"] > 0 for r in s)
    g["G3_growth_mib"] = [r.get("growth_after_ready_mib") for r in s]
    g["G3_pass"] = len(s) >= 3 and all(r.get("growth_after_ready_mib") is not None and r["growth_after_ready_mib"] <= GROWTH_BOUND_MIB for r in s)
    sc = [r["selfcheck"]["reserve_mib"] for r in s if r.get("selfcheck") and r["selfcheck"].get("reserve_mib") is not None]
    g["G7_selfcheck_reserves_mib"] = sc
    g["G7_min_selfcheck_mib"] = min(sc) if sc else None
    g["G7_keep_256"] = bool(sc) and min(sc) >= 256 and g["G1_pass"]
    g["G7_literal_512_engine_units_would_pass"] = bool(sc) and min(sc) >= 512
    cached = {k: [launches[k]["phase_wall"]["cached3"]["wall_s"] for k in ks if k in launches and "cached3" in launches[k]["phase_wall"]]
              for k, ks in (("on", S_LABELS), ("off", N_LABELS))}
    tph = {k: [launches[x]["reader_tasks_per_gpu_hour"] for x in ks if x in launches and "reader_tasks_per_gpu_hour" in launches[x]] for k, ks in (("on", S_LABELS), ("off", N_LABELS))}
    sweep = {k: {m: [launches[x]["sweep_walls_s"].get(m) for x in ks if x in launches] for m in ("4", "16", "64", "256")} for k, ks in (("on", S_LABELS), ("off", N_LABELS))}
    g["R1"] = {"cached3_wall_s": cached, "cached3_median_s": {k: _med(v) for k, v in cached.items()}, "reader_tasks_per_gpu_hour": tph,
               "reader_tasks_per_gpu_hour_median": {k: _med(v) for k, v in tph.items()}, "sweep_walls_s": sweep}
    ids = {}
    for a in range(len(s)):
        for b in range(a + 1, len(s)):
            ra, rb = s[a]["replies"], s[b]["replies"]
            keys = sorted(set(ra) & set(rb))
            ids[f"{S_LABELS[a]}_vs_{S_LABELS[b]}"] = {"identical": sum(ra[k] == rb[k] for k in keys), "of": len(keys)}
    g["R3_reply_identity"] = ids
    out.write_text(json.dumps(g, indent=1) + "\n")
    return g


def w4(raw: Path, out: Path) -> dict:
    res: dict = {"schema": "p6.stage2.w4.v1"}
    a = raw / "a-observe.log"
    codes_health, codes_chat = [], []
    if a.exists():
        for ln in a.read_text(errors="replace").splitlines():
            ln = ln.strip()
            if ln.startswith("health:"):
                codes_health.append(ln.split()[1])
            elif ln.startswith("chat:"):
                codes_chat.append(ln.split()[1])
    res["a_refuse"] = {"health_codes": sorted(set(codes_health)), "chat_codes": sorted(set(codes_chat)), "samples": len(codes_health),
                       "any_500": any(c.startswith("5") and c != "503" for c in codes_health + codes_chat)}
    for m in ("kill1", "kill2"):
        f = raw / f"{m}.json"
        if not f.exists():
            res[m] = None
            continue
        d = json.loads(f.read_text())
        polls = d["polls"]
        hs = [p["health"]["status"] for p in polls]
        cs = [p["chat"]["status"] for p in polls if "chat" in p]
        res[m] = {"events": d["events"], "inflight": d.get("long"), "health_status_counts": {str(k): hs.count(k) for k in sorted(set(hs))},
                  "chat_status_counts": {str(k): cs.count(k) for k in sorted(set(cs))},
                  "any_500": any(x == 500 for x in hs + cs) or any((v or {}).get("status") == 500 for v in (d.get("long") or {}).values()),
                  "first_non200_health_t": next((p["t"] for p in polls if p["health"]["status"] != 200), None),
                  "unit_final": polls[-1].get("unit") if polls else None}
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def hygiene(dirs: list[Path], out: Path) -> dict:
    res = {"schema": "p6.stage2.hygiene.v1", "windows": {}}
    for d in dirs:
        h = d / "health-after.json"
        t = d / "guard-timer-count.txt"
        txt = h.read_text(errors="replace").strip().splitlines() if h.exists() else []
        res["windows"][d.name] = {"health": txt[0] if txt else None, "unit_active": txt[-1] if txt else None,
                                  "guard_timers": int(t.read_text().strip()) if t.exists() else None}
    res["G9_pass"] = all(w["health"] and '"status":"ok"' in w["health"] and w["unit_active"] == "active" and w["guard_timers"] == 0 for w in res["windows"].values())
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd in ("w1", "w2", "w4") and len(argv) == 4:
        r = {"w1": w1, "w2": w2, "w4": w4}[cmd](Path(argv[2]), Path(argv[3]))
    elif cmd == "hygiene" and len(argv) >= 4:
        r = hygiene([Path(x) for x in argv[2:-1]], Path(argv[-1]))
    else:
        print(__doc__)
        return 2
    print(json.dumps({k: v for k, v in r.items() if k not in ("launches", "runs")}, indent=1)[:3000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
