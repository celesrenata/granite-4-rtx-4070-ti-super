#!/usr/bin/env python3
"""P5.1 Stage 3a raw-result analysis (stdlib only). Protocol: docs/p5-1-protocols/s3a-prefill-attention-PROTOCOL-2026-11-29.md
  p5_1_s3a_analyze.py micro BENCH.jsonl OUT.json [REF]     paired micro A/B of granite4-prefill-attn-bench output (section 2, 3)
  p5_1_s3a_analyze.py e2e   RAW_DIR OUT.json [REF]         paired end-to-end A/B of r<round>-<arm>.json launch records (section 2, 3)
  p5_1_s3a_analyze.py dev   DEV_DIR OUT.json               device test results (P1: bit-identical lines, no DIFFERS)
  p5_1_s3a_analyze.py p4    P4_DIR OUT.json                speculative == plain, default == stack (P4)
  p5_1_s3a_analyze.py p4s1  P4_DIR OUT.json S1_ISO_DIR    P4 outputs against the Stage 1 reference outputs
  p5_1_s3a_analyze.py parity PARITY_DIR OUT.json           teacher-forced parity gate, default vs stack (P5)
imp = 1 - B/A for a round's paired totals; the interval is a 95% percentile bootstrap of the median over rounds (10,000 resamples, seed 20261130)."""
from __future__ import annotations
import json
import random
import statistics
import sys
from pathlib import Path

SEED = 20261130
BOOT = 10000
PEAK_TFLOPS = 191.0          # P5.0 measured dense BF16 m16n8k16 mma peak
CHUNKS_REPORTED = [0, 14, 28, 42, 57]
SCREEN_MIN, KEEP_MIN = 0.02, 0.03


def boot_median_ci(values: list[float], n: int = BOOT, seed: int = SEED) -> tuple[float, float]:
    rng = random.Random(seed)
    k = len(values)
    meds = sorted(statistics.median(values[rng.randrange(k)] for _ in range(k)) for _ in range(n))
    return meds[int(0.025 * n)], meds[int(0.975 * n) - 1]


def imp_stats(imps: list[float]) -> dict:
    lo, hi = boot_median_ci(imps)
    med = statistics.median(imps)
    return {"n": len(imps), "median_imp": med, "ci_lo": lo, "ci_hi": hi, "half_width": (hi - lo) / 2, "min": min(imps), "max": max(imps),
            "median_imp_pct": 100 * med, "ci_lo_pct": 100 * lo, "ci_hi_pct": 100 * hi}


def causal_flops(tokens: int, layers: int, hq: int = 32, d: int = 128) -> float:
    return 4.0 * hq * d * (tokens * (tokens + 1) / 2) * layers


def read_micro(path: Path) -> tuple[dict, list[dict], dict[str, str]]:
    cfg, passes, hashes = {}, [], {}
    for line in path.read_text().splitlines():
        if not line.startswith("{"):
            continue
        d = json.loads(line)
        if d["kind"] == "config":
            cfg = d
        elif d["kind"] == "pass":
            passes.append(d)
        elif d["kind"] == "hash":
            hashes[d["arm"]] = d["fnv1a"]
    return cfg, passes, hashes


def micro_summary(path: Path, ref: str = "base") -> dict:
    cfg, passes, hashes = read_micro(path)
    by = {}
    for p in passes:
        by.setdefault(p["arm"], {})[p["round"]] = p
    arms = [a["name"] for a in cfg["arms"]]
    rounds = sorted(by[ref])
    flops = causal_flops(cfg["tokens"], cfg["layers"])
    out = {"schema": "p5-1.s3a.micro.v1", "source": str(path), "config": cfg, "ref": ref, "hash_equal_all_arms": len(set(hashes.values())) == 1,
           "hashes": hashes, "arms": {}}
    for a in arms:
        rs = [r for r in rounds if r in by[a]]
        tot = [by[a][r]["total_ms"] for r in rs]
        entry = {"rounds": len(rs), "median_total_ms": statistics.median(tot), "min_total_ms": min(tot), "max_total_ms": max(tot),
                 "median_tflops": flops / (statistics.median(tot) / 1e3) / 1e12}
        entry["median_pct_of_bf16_peak"] = 100.0 * entry["median_tflops"] / PEAK_TFLOPS
        entry["chunk_median_ms"] = {str(c): statistics.median(by[a][r]["chunk_ms"][c] for r in rs) for c in CHUNKS_REPORTED
                                    if c < cfg["chunks"]}
        if a != ref:
            imps = [1.0 - by[a][r]["total_ms"] / by[ref][r]["total_ms"] for r in rs]
            entry["total"] = imp_stats(imps)
            entry["chunks"] = {str(c): imp_stats([1.0 - by[a][r]["chunk_ms"][c] / by[ref][r]["chunk_ms"][c] for r in rs])
                               for c in CHUNKS_REPORTED if c < cfg["chunks"]}
        entry["hash_equal_ref"] = hashes.get(a) == hashes.get(ref)
        out["arms"][a] = entry
    aa = out["arms"].get("base2", {}).get("total")
    noise = aa["half_width"] if aa else None
    out["aa_noise_half_width"] = noise
    out["screen_threshold"] = max(SCREEN_MIN, 2 * noise) if noise is not None else None
    for a, e in out["arms"].items():
        if "total" in e and out["screen_threshold"] is not None and a != "base2":
            t = e["total"]
            e["screen_pass"] = bool(t["median_imp"] >= out["screen_threshold"] and t["ci_lo"] > 0)
    return out


def err_traces(path: Path) -> dict[int, dict]:
    """id -> the engine's `granite4: req {...}` trace object, from a launch's stderr log (epoch-stamped lines)."""
    out: dict[int, dict] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if "granite4: req {" in line:
                d = json.loads(line[line.index("{"):])
                out[int(d["id"])] = d
    return out


def read_e2e(raw: Path) -> dict[tuple[int, str], dict]:
    """Launch records. The driver read the trace right after the reply and can race the engine's stderr line (a None
    target_prefill_ms); those are filled from the launch's err.log, which the driver writes after the engine exits."""
    recs = {}
    for f in sorted(p for p in raw.glob("r*-*.json") if not p.name.endswith(".config.json")):
        d = json.loads(f.read_text())
        if any(q["target_prefill_ms"] is None for q in d["requests"]):
            tr = err_traces(raw / f"{f.stem}.err.log")
            for q in d["requests"]:
                t = tr.get(q.get("id"))
                if q["target_prefill_ms"] is None and t is not None:
                    q.update({"target_prefill_ms": t.get("target_prefill_ms"), "prompt_tokens": t.get("prompt_tokens"),
                              "target_prefix_matched": t.get("target_prefix_matched"), "eagle_catchup_ms": t.get("eagle_catchup_ms"),
                              "trace_from_err_log": True})
        recs[(d["round"], d["arm"])] = d
    return recs


def launch_prefill(rec: dict) -> float | None:
    v = [q["target_prefill_ms"] for q in rec["requests"] if q["idx"] != 0]
    return statistics.median(v) if v and all(x is not None for x in v) else None


def e2e_summary(raw: Path, ref: str = "base") -> dict:
    recs = read_e2e(raw)
    arms = sorted({a for _, a in recs})
    rounds = sorted({r for r, _ in recs})
    out = {"schema": "p5-1.s3a.e2e.v1", "source": str(raw), "ref": ref, "rounds": rounds, "arms": {}}
    ref_tokens = {r: [q["generated"] for q in recs[(r, ref)]["requests"]] for r in rounds if (r, ref) in recs}
    base_tokens = next(iter(ref_tokens.values())) if ref_tokens else None
    for a in arms:
        rs = [r for r in rounds if (r, a) in recs and (r, ref) in recs and launch_prefill(recs[(r, a)]) and launch_prefill(recs[(r, ref)])]
        pre = [launch_prefill(recs[(r, a)]) for r in rs]
        entry = {"rounds": len(rs), "median_prefill_ms": statistics.median(pre) if pre else None,
                 "prefill_ms_by_round": dict(zip(map(str, rs), pre)),
                 "tokens_equal_all_rounds": all([q["generated"] for q in recs[(r, a)]["requests"]] == base_tokens
                                                for r in rounds if (r, a) in recs),
                 "invalid_prefix_matched": [(r, q["idx"]) for r in rounds if (r, a) in recs for q in recs[(r, a)]["requests"]
                                            if q["idx"] != 0 and q["target_prefix_matched"] != 0],
                 "engine_rc": sorted({recs[(r, a)].get("rc") for r in rounds if (r, a) in recs}, key=str)}
        if a != ref and rs:
            entry["imp"] = imp_stats([1.0 - launch_prefill(recs[(r, a)]) / launch_prefill(recs[(r, ref)]) for r in rs])
        out["arms"][a] = entry
    aa = out["arms"].get("base2", {}).get("imp")
    noise = aa["half_width"] if aa else None
    out["aa_noise_half_width"] = noise
    out["keep_threshold"] = max(KEEP_MIN, 2 * noise) if noise is not None else KEEP_MIN
    for a, e in out["arms"].items():
        if "imp" in e and a != "base2":
            i = e["imp"]
            e["keep_pass"] = bool(i["median_imp"] >= out["keep_threshold"] and i["ci_lo"] > 0 and e["tokens_equal_all_rounds"]
                                  and not e["invalid_prefix_matched"])
    return out


def dev_summary(dev: Path) -> dict:
    out = {"schema": "p5-1.s3a.dev.v1", "tests": {}}
    for f in sorted(dev.glob("*.exit")):
        name = f.stem
        text = (dev / f"{name}.out").read_text() if (dev / f"{name}.out").exists() else ""
        out["tests"][name] = {"exit": f.read_text().strip(), "bit_identical_lines": text.count("bit-identical"),
                              "differs_lines": text.count("DIFFERS"), "fail_lines": text.count("FAIL")}
    k = out["tests"].get("granite4-kernel-test")
    out["p1_pass"] = bool(k and k["exit"] == "rc=0" and k["differs_lines"] == 0 and k["bit_identical_lines"] > 0)
    return out


def p4_summary(raw: Path) -> dict:
    """P4: all runs of p4.json (arms x eagle/plain) must give the same token ids for every prompt (speculative == plain, default == stack)."""
    d = json.loads((raw / "p4.json").read_text())
    runs = d["runs"]
    ref_key = next(iter(runs))
    ref = runs[ref_key]["generated"]
    out = {"schema": "p5-1.s3a.p4.v1", "runs": len(runs), "prompts": len(ref), "tokens_per_prompt": {k: len(v) for k, v in ref.items()},
           "compared_runs": list(runs), "differing_runs": [k for k, r in runs.items() if r["generated"] != ref],
           "driver_pass": bool(d.get("pass"))}
    out["all_equal"] = 1 if not out["differing_runs"] and out["driver_pass"] else 0
    return out


def p4_vs_stage1(raw: Path, s1_iso: Path) -> dict:
    """Every P4 run against the Stage 1 reference outputs (REF-E / REF-P, build 09e0ca9, same production shape, same prompt idx = request id)."""
    runs = json.loads((raw / "p4.json").read_text())["runs"]
    refs = {}
    for lab in ("REF-E", "REF-P"):
        refs[lab] = {}
        for line in (s1_iso / f"{lab}.out").read_text().splitlines():
            if line.startswith("{") and '"generated"' in line:
                d = json.loads(line)
                refs[lab][int(d["id"])] = d["generated"]
    cmp = {f"{k}_vs_{lab}": {i: refs[lab].get(int(i)) == g for i, g in r["generated"].items()}
           for k, r in runs.items() for lab in refs}
    out = {"schema": "p5-1.s3a.p4s1.v1", "compared": len(cmp), "equal": sum(all(v.values()) for v in cmp.values()), "detail": cmp}
    return out


def parity_summary(raw: Path) -> dict:
    """P5: teacher-forced parity gate reports for the default and the stack (flags in the environment)."""
    reps = {a: json.loads((raw / f"report-{a}.json").read_text()) for a in ("default", "stack") if (raw / f"report-{a}.json").exists()}
    out = {"schema": "p5-1.s3a.parity.v1", "arms": {a: {"n_ref": r["n_ref"], "matched": r["matched"], "exact": r["exact"],
                                                         "exit": (raw / f"{a}.exit").read_text().strip()} for a, r in reps.items()}}
    keys = ("n_ref", "matched", "exact", "misses", "ref")
    out["reports_equal"] = 1 if len(reps) == 2 and all(reps["default"].get(k) == reps["stack"].get(k) for k in keys) else 0
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 4 or argv[1] not in ("micro", "e2e", "dev", "p4", "parity", "p4s1"):
        print(__doc__)
        return 2
    mode, src, dst = argv[1], Path(argv[2]), Path(argv[3])
    ref = argv[4] if len(argv) > 4 else "base"
    res = {"micro": lambda: micro_summary(src, ref), "e2e": lambda: e2e_summary(src, ref), "dev": lambda: dev_summary(src), "p4": lambda: p4_summary(src),
           "parity": lambda: parity_summary(src),
           "p4s1": lambda: p4_vs_stage1(src, Path(argv[4]))}[mode]()
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
