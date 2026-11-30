#!/usr/bin/env python3
"""P5.1 Stage 4c analysis (offline). Protocol: Granite docs/p5-1-protocols/s4c-unit-conversion-PROTOCOL-2026-11-29.md.
  p5_1_s4c_analyze.py dev  RAW_DIR OUT.json      DEV runs  r<k>-<V>-c9.json for k = 1..3, V in V0..V4  (selection rule applied)
  p5_1_s4c_analyze.py held RAW_DIR OUT.json --variant Vk [--selection DEV_ANALYSIS.json]   HELD-OUT runs for V0 and the selected variant (confirmation rule applied)
Scoring: p5c_accuracy.score_run (frozen golden_eval.score_case + b6_summary.call_values, verifier v2, unchanged). Unit: the case (mean over its calls, one per replicate).
Intervals: 95% percentile bootstrap, 10,000 resamples, seed 20261128; second interval resamples the shared source behind a case (b9_summary.cluster_key, meta.facts[0])."""
from __future__ import annotations
import argparse
import json
import sys
import tempfile
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "benchmarks/p5-0"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchlib  # noqa: E402
import p5c_accuracy as p5c  # noqa: E402
import p5_1_s3c_quality_analyze as q3  # noqa: E402
VARIANTS = ("V0", "V1", "V2", "V3", "V4")
REPS = (1, 2, 3)
SEL = {"min_conv_fp_reduction": 0.15, "max_recall_loss": 0.03, "max_schema_loss": 0.02, "tie_order": ("V1", "V2", "V4", "V3")}
CONF = {"conv_fp_upper_bound_below": 0.0, "recall_lower_bound_at_least": -0.05}
def load(raw: Path, rep: int, variant: str, cases) -> list[dict]:
    f = raw / f"r{rep}-{variant}-c9.json"
    return p5c.score_run([f], cases) if f.exists() else []
def subset(rows: list[dict], variant: str | None = None, metric: str | None = None) -> list[dict]:
    return [r for r in rows if (variant is None or r["variant"] == variant) and (metric is None or metric in r["v2"])]
def mean_case(rows: list[dict], metric: str) -> float | None:
    pc = p5c.per_case(rows, metric, "v2")
    return benchlib.mean([benchlib.mean(v) for v in pc.values()]) if pc else None
def diff(rows_a, rows_b, metric: str, cases, n_boot: int) -> dict:
    d = {"case_cluster": p5c.paired(rows_a, rows_b, metric, "v2", "v2", n_boot)}
    d["source_cluster"] = q3.paired_cluster(rows_a, rows_b, metric, cases, n_boot) if metric in p5c.b9.SENSITIVITY_METRICS else None
    return d
def clusters(rows: list[dict], cases, metric: str) -> int:
    return len({p5c.b9.cluster_key(metric, cases[r["case_id"]]) for r in rows if metric in r["v2"]})
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("dev", "held"))
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--variant")
    ap.add_argument("--n-boot", type=int, default=p5c.N_BOOT)
    a = ap.parse_args()
    cases = p5c.load_cases()["c9"]
    variants = VARIANTS if a.mode == "dev" else ("V0", a.variant)
    rows = {(v, r): load(a.raw, r, v, cases) for v in variants for r in REPS}
    pooled = {v: [x for r in REPS for x in rows[(v, r)]] for v in variants}
    res: dict = {"schema": "granite.p5-1.s4c.v1", "mode": a.mode, "n_boot": a.n_boot, "seed": p5c.SEED, "missing": sorted(f"r{r}-{v}" for (v, r), x in rows.items() if not x), "variants": {}, "paired_vs_V0": {}, "by_rep": {}}
    fp_all = lambda rs: subset(rs, None, "contradiction_fp_rate")  # noqa: E731
    for v in variants:
        pr = pooled[v]
        res["variants"][v] = {"n_calls": len(pr), "n_cases": len({x["case_id"] for x in pr}), "http_not_200": sum(1 for x in pr if x["http"] != 200),
                              "finish_length": sum(1 for x in pr if x["finish_reason"] == "length"),
                              "metrics": {"contradiction_fp_rate": p5c.block(pr, "contradiction_fp_rate", "v2", a.n_boot),
                                          "contradiction_fp_rate_conv": p5c.block(subset(pr, "conv", "contradiction_fp_rate"), "contradiction_fp_rate", "v2", a.n_boot),
                                          "contradiction_fp_rate_diffsubj": p5c.block(subset(pr, "diffsubj", "contradiction_fp_rate"), "contradiction_fp_rate", "v2", a.n_boot),
                                          "contradiction_fp_rate_equal": p5c.block(subset(pr, "equal", "contradiction_fp_rate"), "contradiction_fp_rate", "v2", a.n_boot),
                                          "contradiction_recall": p5c.block(pr, "contradiction_recall", "v2", a.n_boot),
                                          "schema_first_try": p5c.block(pr, "schema_first_try", "v2", a.n_boot),
                                          "fabricated_rate": p5c.block(pr, "fabricated_rate", "v2", a.n_boot)}}
    base = pooled["V0"]
    res["n"] = {"fp_cases": len({x["case_id"] for x in fp_all(base)}), "fp_conv_cases": len({x["case_id"] for x in subset(base, "conv", "contradiction_fp_rate")}),
                "fp_conv_source_clusters": clusters(subset(base, "conv", "contradiction_fp_rate"), cases, "contradiction_fp_rate"),
                "fp_source_clusters": clusters(fp_all(base), cases, "contradiction_fp_rate"),
                "recall_cases": len({x["case_id"] for x in subset(base, None, "contradiction_recall")}),
                "recall_source_clusters": clusters(subset(base, None, "contradiction_recall"), cases, "contradiction_recall")}
    for v in variants:
        if v == "V0":
            continue
        pv = pooled[v]
        res["paired_vs_V0"][v] = {"conv_fp": diff(subset(pv, "conv", "contradiction_fp_rate"), subset(base, "conv", "contradiction_fp_rate"), "contradiction_fp_rate", cases, a.n_boot),
                                  "all_fp": diff(fp_all(pv), fp_all(base), "contradiction_fp_rate", cases, a.n_boot),
                                  "recall": diff(subset(pv, None, "contradiction_recall"), subset(base, None, "contradiction_recall"), "contradiction_recall", cases, a.n_boot),
                                  "schema_first_try": diff(pv, base, "schema_first_try", cases, a.n_boot)}
        res["by_rep"][v] = {f"r{r}": {"conv_fp_diff": (mean_case(subset(rows[(v, r)], "conv", "contradiction_fp_rate"), "contradiction_fp_rate") -
                                                       mean_case(subset(rows[("V0", r)], "conv", "contradiction_fp_rate"), "contradiction_fp_rate"))
                                      if rows[(v, r)] and rows[("V0", r)] else None} for r in REPS}
    if a.mode == "dev":
        elig, why = [], {}
        for v in ("V1", "V2", "V3", "V4"):
            pv = res["paired_vs_V0"].get(v)
            if not pv or res["missing"]:
                why[v] = "missing data"
                continue
            d_conv = pv["conv_fp"]["case_cluster"]["mean_diff"]
            d_rec = pv["recall"]["case_cluster"]["mean_diff"]
            d_sch = pv["schema_first_try"]["case_cluster"]["mean_diff"]
            reps = [res["by_rep"][v][f"r{r}"]["conv_fp_diff"] for r in REPS]
            checks = {"conv_fp_reduction_at_least": d_conv <= -SEL["min_conv_fp_reduction"], "recall_loss_within": d_rec >= -SEL["max_recall_loss"],
                      "schema_loss_within": d_sch >= -SEL["max_schema_loss"], "reduction_in_every_replicate": all(x is not None and x < 0 for x in reps)}
            why[v] = {"d_conv": d_conv, "d_recall": d_rec, "d_schema": d_sch, "per_rep_conv": reps, "checks": checks, "eligible": all(checks.values())}
            if all(checks.values()):
                elig.append((d_conv, SEL["tie_order"].index(v), v))
        res["selection"] = {"rule": SEL, "per_variant": why, "selected": min(elig)[2] if elig else None,
                            "note": "most negative DEV conv-FP difference among eligible variants; ties by smaller edit (V1, V2, V4, V3); none eligible = no confirmation run"}
    else:
        v = a.variant
        pv = res["paired_vs_V0"][v]
        ok = {}
        for k in ("case_cluster", "source_cluster"):
            ok[f"conv_fp_upper_{k}"] = pv["conv_fp"][k]["ci_high"] < CONF["conv_fp_upper_bound_below"]
            ok[f"recall_lower_{k}"] = pv["recall"][k]["ci_low"] >= CONF["recall_lower_bound_at_least"]
        res["confirmation"] = {"variant": v, "rule": CONF, "checks": ok, "confirmed": (not res["missing"]) and all(ok.values())}
    a.out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"missing": res["missing"], "selection": res.get("selection", {}).get("selected"), "confirmation": res.get("confirmation")}, indent=1))
    return 0
if __name__ == "__main__":
    sys.exit(main())
