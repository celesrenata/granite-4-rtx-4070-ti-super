#!/usr/bin/env python3
"""P5.1 Stage 3c quality analysis (offline, stdlib + the frozen Bonsai scorer). Protocol: Granite docs/p5-1-protocols/s3c-quality-PROTOCOL-2026-11-29.md.
  p5_1_s3c_quality_analyze.py RAW_DIR OUT.json [--n-boot N]
RAW_DIR holds <arm>-r<k>-{c9,real50dev,real50held}.json (arm bf16|fp8, k 1..3) and <arm>-r<k>.err (engine stderr with request traces).
Scoring is p5c_accuracy.score_run (frozen golden_eval.score_case + b6_summary.call_values, verifier v2). Interval: 95% percentile bootstrap, 10,000 resamples,
seed 20261128 (benchlib.cluster_bootstrap). The unit is the case; for the two primary metrics the shared source behind a case (b9_summary.cluster_key)
is also resampled as the cluster, and the decision needs both intervals inside the margin."""
from __future__ import annotations
import argparse
import json
import re
import statistics
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "benchmarks/p5-0"))
import benchlib  # noqa: E402
import b9_summary as b9  # noqa: E402
import p5c_accuracy as p5c  # noqa: E402
ARMS = ("bf16", "fp8")
REPS = (1, 2, 3)
PRIMARY = {"risk_accuracy": {"kind": "lower", "margin": -0.03}, "contradiction_fp_rate": {"kind": "upper", "margin": 0.03}}
SECONDARY = ("contradiction_recall", "recall", "abstention", "schema_first_try", "risk_underrate", "fabricated_rate", "validated_rate")
def load_rows(raw: Path, arm: str, rep: int, dataset: str, cases) -> list[dict]:
    files = [raw / f"{arm}-r{rep}-c9.json"] if dataset == "c9" else [raw / f"{arm}-r{rep}-real50dev.json", raw / f"{arm}-r{rep}-real50held.json"]
    if not all(f.exists() for f in files):
        return []
    return p5c.score_run(files, cases[dataset])
def paired_cluster(rows_a, rows_b, metric: str, cases_ds: dict, n_boot: int) -> dict:
    """Mean over shared cases of (case mean a - case mean b), resampling the shared source behind a case (c9 only; metrics in b9.SENSITIVITY_METRICS)."""
    pa, pb = p5c.per_case(rows_a, metric, "v2"), p5c.per_case(rows_b, metric, "v2")
    shared = sorted(set(pa) & set(pb))
    groups: dict[str, list[float]] = {}
    for c in shared:
        groups.setdefault(b9.cluster_key(metric, cases_ds[c]), []).append(benchlib.mean(pa[c]) - benchlib.mean(pb[c]))
    cl = list(groups.values())
    lo, hi = benchlib.cluster_bootstrap(cl, n_boot, p5c.SEED)
    return {"mean_diff": benchlib.mean([x for c in cl for x in c]), "ci_low": lo, "ci_high": hi, "n_cases": len(shared), "n_clusters": len(cl)}
def reply_identity(raw: Path, a: str, b: str, ds: str) -> dict | None:
    fa, fb = raw / f"{a}-{ds}.json", raw / f"{b}-{ds}.json"
    if not (fa.exists() and fb.exists()):
        return None
    ra = {(r["case_id"], r.get("repeat", 0)): r["content"] for r in json.loads(fa.read_text())["responses"]}
    rb = {(r["case_id"], r.get("repeat", 0)): r["content"] for r in json.loads(fb.read_text())["responses"]}
    keys = sorted(set(ra) & set(rb))
    same = sum(1 for k in keys if ra[k] == rb[k])
    return {"n": len(keys), "identical": same, "fraction": same / len(keys) if keys else None}
TRACE = re.compile(r"\{.*\"target_prefill_ms\".*\}")
def trace_summary(raw: Path, label: str) -> dict | None:
    f = raw / f"{label}.err"
    if not f.exists():
        return None
    txt = f.read_text(errors="replace")
    pre, ms = [], []
    for line in txt.splitlines():
        m = TRACE.search(line)
        if not m:
            continue
        try:
            d = json.loads(m.group(0))
        except ValueError:
            continue
        if d.get("target_prefill_ms") is not None and d.get("prompt_tokens"):
            ms.append(d["target_prefill_ms"])
            pre.append(d["prompt_tokens"] - (d.get("target_prefix_matched") or 0))
    out = {"fp8_banner": "EXPERIMENTAL G4_PREFILL_FP8=1" in txt, "n_traces": len(ms)}
    if ms:
        out.update(median_prefill_ms=statistics.median(ms), sum_prefill_ms=sum(ms), median_prefilled_tokens=statistics.median(pre), sum_prefilled_tokens=sum(pre), min_prefilled_tokens=min(pre), max_prefilled_tokens=max(pre),
                   n_prefilled_le_48=sum(1 for x in pre if x <= 48))
    return out
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--n-boot", type=int, default=p5c.N_BOOT)
    a = ap.parse_args()
    cases = p5c.load_cases()
    rows: dict[tuple[str, int, str], list[dict]] = {}
    for arm in ARMS:
        for rep in REPS:
            for ds in ("c9", "real50"):
                rows[(arm, rep, ds)] = load_rows(a.raw, arm, rep, ds, cases)
    res: dict = {"schema": "granite.p5-1.s3c.quality.v1", "n_boot": a.n_boot, "seed": p5c.SEED, "missing": sorted(f"{k[0]}-r{k[1]}-{k[2]}" for k, v in rows.items() if not v),
                 "arms": {}, "paired_pooled": {}, "paired_by_rep": {}, "bf16_noise": {}, "identity": {}, "traces": {}}
    pooled = {(arm, ds): [r for rep in REPS for r in rows[(arm, rep, ds)]] for arm in ARMS for ds in ("c9", "real50")}
    metrics = tuple(PRIMARY) + SECONDARY
    for ds in ("c9", "real50"):
        res["arms"][ds] = {arm: {"n_calls": len(pooled[(arm, ds)]), "n_cases": len({r["case_id"] for r in pooled[(arm, ds)]}),
                                 "http_not_200": sum(1 for r in pooled[(arm, ds)] if r["http"] != 200), "finish_length": sum(1 for r in pooled[(arm, ds)] if r["finish_reason"] == "length"),
                                 "metrics": {m: p5c.block(pooled[(arm, ds)], m, "v2", a.n_boot) for m in metrics}} for arm in ARMS}
        res["paired_pooled"][ds] = {m: {"case_cluster": p5c.paired(pooled[("fp8", ds)], pooled[("bf16", ds)], m, "v2", "v2", a.n_boot)} for m in metrics}
        if ds == "c9":
            for m in metrics:
                if m in b9.SENSITIVITY_METRICS:
                    res["paired_pooled"][ds][m]["subject_cluster"] = paired_cluster(pooled[("fp8", ds)], pooled[("bf16", ds)], m, cases["c9"], a.n_boot)
        for rep in REPS:
            res["paired_by_rep"].setdefault(ds, {})[f"r{rep}"] = {m: p5c.paired(rows[("fp8", rep, ds)], rows[("bf16", rep, ds)], m, "v2", "v2", a.n_boot)
                                                                  for m in tuple(PRIMARY) if rows[("fp8", rep, ds)] and rows[("bf16", rep, ds)]}
        for i, j in ((1, 2), (1, 3), (2, 3)):
            res["bf16_noise"].setdefault(ds, {})[f"r{i}-vs-r{j}"] = {m: p5c.paired(rows[("bf16", i, ds)], rows[("bf16", j, ds)], m, "v2", "v2", a.n_boot)
                                                                     for m in tuple(PRIMARY) if rows[("bf16", i, ds)] and rows[("bf16", j, ds)]}
    res["by_launch"] = {f"{arm}-r{rep}": {ds: {m: p5c.block(rows[(arm, rep, ds)], m, "v2", a.n_boot) for m in tuple(PRIMARY) + ("abstention", "risk_underrate")}
                                           for ds in ("c9", "real50")} for arm in ARMS for rep in REPS}
    for rep in REPS:
        res["identity"][f"fp8-r{rep}-vs-bf16-r{rep}"] = {ds: reply_identity(a.raw, f"fp8-r{rep}", f"bf16-r{rep}", ds) for ds in ("c9", "real50dev", "real50held")}
    for i, j in ((1, 2), (1, 3), (2, 3)):
        res["identity"][f"bf16-r{i}-vs-bf16-r{j}"] = {"c9": reply_identity(a.raw, f"bf16-r{i}", f"bf16-r{j}", "c9")}
    for arm in ARMS:
        for rep in REPS:
            res["traces"][f"{arm}-r{rep}"] = trace_summary(a.raw, f"{arm}-r{rep}")
    # prompt sizes of c9 (from the replies' usage), arm independent
    pt = [r["usage"]["prompt_tokens"] for rep in (1,) for r in json.loads((a.raw / "bf16-r1-c9.json").read_text())["responses"] if (r.get("usage") or {}).get("prompt_tokens")] \
        if (a.raw / "bf16-r1-c9.json").exists() else []
    if pt:
        pt.sort()
        res["c9_prompt_tokens"] = {"n": len(pt), "min": pt[0], "median": statistics.median(pt), "p90": pt[int(0.9 * len(pt)) - 1], "max": pt[-1], "n_le_48": sum(1 for x in pt if x <= 48)}
    # decision (pre-registered): every primary metric must satisfy its margin under BOTH the case-cluster and the subject-cluster interval
    dec: dict = {"margins": PRIMARY, "metrics": {}}
    ok = not res["missing"]
    for m, spec in PRIMARY.items():
        d = res["paired_pooled"]["c9"][m]
        row = {}
        for k in ("case_cluster", "subject_cluster"):
            x = d.get(k)
            if x is None or x.get("mean_diff") is None:
                row[k] = {"pass": False, "why": "missing"}
                continue
            bound = x["ci_low"] if spec["kind"] == "lower" else x["ci_high"]
            row[k] = {"mean_diff": x["mean_diff"], "bound": bound, "pass": (bound >= spec["margin"]) if spec["kind"] == "lower" else (bound <= spec["margin"])}
        row["pass"] = all(row[k]["pass"] for k in ("case_cluster", "subject_cluster"))
        dec["metrics"][m] = row
        ok = ok and row["pass"]
    dec["non_inferiority_shown"] = ok
    res["decision"] = dec
    a.out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"missing": res["missing"], "decision": dec}, indent=1))
    return 0
if __name__ == "__main__":
    sys.exit(main())
