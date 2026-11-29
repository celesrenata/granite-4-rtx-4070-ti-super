#!/usr/bin/env python3
"""P5.1 Stage 3c raw-result analysis (stdlib only). Protocol: docs/p5-1-protocols/s3c-fp8-w8a8-PROTOCOL-2026-11-29.md and its addendum.
  p5_1_s3c_analyze.py micro BENCH.jsonl OUT.json
Reads granite4-fp8-gemm-bench output: per-arm pass-time medians, the S statistic (median over rounds of best-BF16-arm time / best-FP8-arm
time, arms fixed by their median pass time; bootstrap interval as Stage 3a/3b), the validity and error records against their gates, and the
continue/kill decision under the registered rules. The FP8 arms considered are those of one promotion rung ("fp8" = P0, "fp8p1", "fp8p2");
the decision kernel is the first rung of the ladder (P1, then P2) whose validity gate passes (addendum), or P0 for a protocol-run-1 file."""
from __future__ import annotations
import json
import statistics
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p5_1_s3a_analyze as s3a  # noqa: E402
CONTINUE_S = 1.5
VALIDITY_LIMIT = 1e-3
CHAINED_LIMIT = 0.06
def _rung(arm: str) -> int | None:
    if arm.startswith("fp8p1_"):
        return 1
    if arm.startswith("fp8p2_"):
        return 2
    if arm.startswith("fp8_"):
        return 0
    return None
def micro_summary(path: Path) -> dict:
    cfg, passes, validity, errors, breakdown = None, [], [], [], {}
    for line in path.read_text().splitlines():
        if not line.startswith("{"):
            continue
        d = json.loads(line)
        k = d["kind"]
        if k == "config":
            cfg = d
        elif k == "pass":
            passes.append(d)
        elif k == "validity":
            validity.append(d)
        elif k == "error":
            errors.append(d)
        elif k == "breakdown":
            breakdown[d["arm"]] = {x: v for x, v in d.items() if x not in ("kind", "arm")}
    assert cfg is not None
    by: dict[str, dict[int, float]] = {}
    for p in passes:
        by.setdefault(p["arm"], {})[p["round"]] = p["total_ms"]
    flops = cfg["mlp_gemm_flops"]
    arms = {}
    for name, rounds in by.items():
        tot = list(rounds.values())
        med = statistics.median(tot)
        arms[name] = {"rounds": len(tot), "median_total_ms": med, "min_total_ms": min(tot), "max_total_ms": max(tot),
                      "median_tflops": flops / (med / 1e3) / 1e12, "rung": _rung(name)}
    bf16 = [a for a in arms if a.startswith("bf16_")]
    best_bf = min(bf16, key=lambda a: arms[a]["median_total_ms"])
    for v in validity:
        v["promo"] = v.get("promo", 0)
        v["gate_pass"] = v["gate_up_rel_rms"] <= VALIDITY_LIMIT and v["down_rel_rms"] <= VALIDITY_LIMIT
    for e in errors:
        e["promo"] = e.get("promo", 0)
        e["gate_pass"] = e["chained_mlp_rel_rms"] <= CHAINED_LIMIT
    rungs = sorted({r for r in (a["rung"] for a in arms.values()) if r is not None})
    per_rung = {}
    for r in rungs:
        names = [a for a in arms if arms[a]["rung"] == r]
        best = min(names, key=lambda a: arms[a]["median_total_ms"])
        rounds = sorted(set(by[best_bf]) & set(by[best]))
        ratios = [by[best_bf][i] / by[best][i] for i in rounds]
        lo, hi = s3a.boot_median_ci(ratios)
        vr = [v for v in validity if v["promo"] == r]
        er = [e for e in errors if e["promo"] == r]
        per_rung[str(r)] = {"best_fp8_arm": best, "S_median": statistics.median(ratios), "S_ci_lo": lo, "S_ci_hi": hi, "S_min": min(ratios),
                            "S_max": max(ratios), "n": len(ratios), "validity": vr, "error": er,
                            "validity_gate_pass": bool(vr) and all(v["gate_pass"] for v in vr),
                            "error_gate_pass": bool(er) and all(e["gate_pass"] for e in er),
                            "S_ge_1_5": statistics.median(ratios) >= CONTINUE_S,
                            "quant_share_of_fp8_breakdown": _quant_share(breakdown.get(best))}
    decision_rung = None
    for r in (0,) if rungs == [0] else (1, 2):
        if str(r) in per_rung and per_rung[str(r)]["validity_gate_pass"]:
            decision_rung = r
            break
    out = {"schema": "p5-1.s3c.micro.v1", "source": str(path), "config": cfg, "arms": arms, "best_bf16_arm": best_bf, "per_rung": per_rung,
           "breakdown_ms": breakdown, "decision_rung": decision_rung}
    if decision_rung is None:
        out["decision"] = "KILL"
        out["reason"] = "kernel validity gate (C2) not passed by any registered rung"
    else:
        d = per_rung[str(decision_rung)]
        ok = d["S_ge_1_5"] and d["error_gate_pass"]
        out["decision"] = "CONTINUE" if ok else "KILL"
        out["reason"] = ("S >= 1.5, validity and error gates pass" if ok else
                         "; ".join(x for x in (None if d["S_ge_1_5"] else f"S {d['S_median']:.4f} < 1.5",
                                               None if d["error_gate_pass"] else "chained-MLP error gate (C3) failed") if x))
    return out
def _quant_share(b: dict | None) -> float | None:
    if not b:
        return None
    tot = sum(b.values())
    return (b["quant_in_ms"] + b["quant_act_ms"]) / tot if tot else None
def main(argv: list[str]) -> int:
    if len(argv) != 4 or argv[1] != "micro":
        print(__doc__)
        return 2
    s = micro_summary(Path(argv[2]))
    Path(argv[3]).write_text(json.dumps(s, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: s[k] for k in ("best_bf16_arm", "decision_rung", "decision", "reason")}))
    return 0
if __name__ == "__main__":
    sys.exit(main(sys.argv))
