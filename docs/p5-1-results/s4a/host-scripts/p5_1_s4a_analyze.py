#!/usr/bin/env python3
"""P5.1 Stage 4a analysis (offline). Protocol: Granite docs/p5-1-protocols/s4a-drift-PROTOCOL-2026-11-29.md.
  p5_1_s4a_analyze.py RAW_DIR OUT.json --w8 W8_RAW_DIR --p50 P50_RAW_DIR --b9 B9_G_C9.json
RAW_DIR holds the Stage 4a launches <label>-c9.json (labels e1..e10, see LAUNCHES) and <label>.err. --w8 holds the Stage 3c bf16-r1..3 launches (same build and flags),
--p50 the P5.0 P810live run, --b9 the stored frozen B9 run (read only). Scoring: p5c_accuracy.score_run (frozen golden_eval.score_case + b6_summary.call_values, verifier v2).
Intervals: 95% percentile bootstrap, 10,000 resamples, seed 20261128 (benchlib.cluster_bootstrap); the unit is the case, the c9 risk templates (19) are the second cluster."""
from __future__ import annotations
import argparse
import json
import re
import statistics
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
# label: (order, flags, passes). order: file | seed index 1..3 (seeds 20261201..3); flags: reuse | reprefill | sampling
LAUNCHES = {"e1": ("file", "reuse", 1), "e2": ("s1", "reprefill", 1), "e3": ("s2", "reuse", 1), "e4": ("file", "reuse", 3), "e5": ("s2", "reprefill", 1),
            "e6": ("s1", "reuse", 1), "e7": ("file", "reprefill", 1), "e8": ("s3", "reprefill", 1), "e9": ("file", "sampling", 1), "e10": ("s1", "reprefill", 1),
            # addendum (window W7a2): file order, reuse, 1 pass; g1/g6 production binary v5zd4, g2 Stage 3c build without the stack flags, g3 to g5 one stack flag each
            "g1": ("file", "reuse", 1), "g2": ("file", "reuse", 1), "g3": ("file", "reuse", 1), "g4": ("file", "reuse", 1), "g5": ("file", "reuse", 1), "g6": ("file", "reuse", 1)}
METRICS = ("risk_accuracy", "contradiction_fp_rate", "contradiction_recall", "recall", "abstention", "schema_first_try")
# identity pairs: (name, a, b); a unit is "label" or "label:pN" (pass N of a multi-pass launch) or w8:bf16-rK, p50:pN, b9:pN
IDENT = [
    ("rerun-order2-vs-W8", "e3", "w8:bf16-r2"), ("rerun-order1-vs-W8", "e6", "w8:bf16-r1"), ("file-fresh-vs-pass0-of-e4", "e1", "e4:p0"),
    ("e4-pass1-vs-pass0", "e4:p1", "e4:p0"), ("e4-pass2-vs-pass0", "e4:p2", "e4:p0"), ("e4-pass2-vs-pass1", "e4:p2", "e4:p1"),
    ("sampling-ctl-vs-file-fresh", "e9", "e1"), ("file-fresh-vs-P5.0-live-pass0", "e1", "p50:p0"),
    ("reuse-order1-vs-order2", "w8:bf16-r1", "w8:bf16-r2"), ("reuse-order1-vs-order3", "w8:bf16-r1", "w8:bf16-r3"), ("reuse-order2-vs-order3", "w8:bf16-r2", "w8:bf16-r3"),
    ("reuse-order1-vs-file", "e6", "e1"), ("reuse-order2-vs-file", "e3", "e1"),
    ("reprefill-order1-vs-order2", "e2", "e5"), ("reprefill-order1-vs-order3", "e2", "e8"), ("reprefill-order2-vs-order3", "e5", "e8"),
    ("reprefill-order1-vs-file", "e2", "e7"), ("reprefill-order2-vs-file", "e5", "e7"), ("reprefill-order3-vs-file", "e8", "e7"),
    ("reprefill-order1-rerun", "e2", "e10"),
    ("reprefill-vs-reuse-file", "e7", "e1"), ("reprefill-vs-reuse-order1", "e2", "e6"), ("reprefill-vs-reuse-order2", "e5", "e3"),
    ("b9-pass1-vs-pass0", "b9:p1", "b9:p0"), ("b9-pass2-vs-pass0", "b9:p2", "b9:p0"), ("p50-pass1-vs-pass0", "p50:p1", "p50:p0"), ("p50-pass2-vs-pass0", "p50:p2", "p50:p0"),
    ("b9-pass0-vs-P5.0-live-pass0", "b9:p0", "p50:p0"),
    # addendum
    ("prod-binary-vs-P5.0-live-pass0", "g1", "p50:p0"), ("prod-binary-rerun", "g6", "g1"), ("s3c3-nostack-vs-prod-binary", "g2", "g1"), ("s3c3-stack-vs-nostack", "e1", "g2"),
    ("s3c3-attnvec-vs-nostack", "g3", "g2"), ("s3c3-bm128-vs-nostack", "g4", "g2"), ("s3c3-alias-vs-nostack", "g5", "g2"), ("s3c3-stack-vs-prod-binary", "e1", "g1"),
]
PAIRED = [("reprefill-minus-reuse-file", "e7", "e1"), ("reprefill-minus-reuse-order1", "e2", "e6"), ("reprefill-minus-reuse-order2", "e5", "e3"),
          ("reuse-order2-minus-order1-W8", "w8:bf16-r2", "w8:bf16-r1"), ("reuse-order3-minus-order1-W8", "w8:bf16-r3", "w8:bf16-r1"),
          ("rerun-order2-minus-W8", "e3", "w8:bf16-r2"), ("rerun-order1-minus-W8", "e6", "w8:bf16-r1"),
          ("reuse-file-minus-order1", "e1", "e6"), ("reuse-file-minus-order2", "e1", "e3"),
          ("reprefill-order2-minus-order1", "e5", "e2"), ("reprefill-order3-minus-order1", "e8", "e2"), ("reprefill-file-minus-order1", "e7", "e2"),
          ("b9-pass0-minus-P5.0-live-pass0", "b9:p0", "p50:p0"), ("e4-pass0-minus-P5.0-live-pass0", "e4:p0", "p50:p0"), ("e4-pass2-minus-pass0", "e4:p2", "e4:p0"),
          ("sampling-ctl-minus-file-fresh", "e9", "e1"),
          ("prod-binary-minus-P5.0-live-pass0", "g1", "p50:p0"), ("s3c3-nostack-minus-prod-binary", "g2", "g1"), ("s3c3-stack-minus-nostack", "e1", "g2"),
          ("s3c3-attnvec-minus-nostack", "g3", "g2"), ("s3c3-bm128-minus-nostack", "g4", "g2"), ("s3c3-alias-minus-nostack", "g5", "g2")]
def load_responses(path: Path) -> list[dict]:
    return json.loads(path.read_text())["responses"]
def rows_of(responses: list[dict], cases) -> list[dict]:
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
        json.dump({"responses": responses}, f)
    try:
        return p5c.score_run([Path(f.name)], cases)
    finally:
        Path(f.name).unlink()
def collect(raw: Path, w8: Path | None, p50: Path | None, b9: Path | None) -> dict[str, list[dict]]:
    """unit name -> responses (one call per case)."""
    units: dict[str, list[dict]] = {}
    def add_passes(name: str, resp: list[dict], n: int) -> None:
        for k in range(n):
            part = [r for r in resp if r.get("repeat", 0) == k]
            if part:
                units[f"{name}:p{k}"] = part
    for label, (_, _, passes) in LAUNCHES.items():
        f = raw / f"{label}-c9.json"
        if not f.exists():
            continue
        resp = load_responses(f)
        if passes > 1:
            add_passes(label, resp, passes)
        else:
            units[label] = resp
    if w8:
        for k in (1, 2, 3):
            f = w8 / f"bf16-r{k}-c9.json"
            if f.exists():
                units[f"w8:bf16-r{k}"] = load_responses(f)
    if p50 and (p50 / "P810live-c9.json").exists():
        add_passes("p50", load_responses(p50 / "P810live-c9.json"), 3)
    if b9 and b9.exists():
        add_passes("b9", load_responses(b9), 3)
    return units
def identity(ra: list[dict], rb: list[dict], risk_ids: set[str]) -> dict | None:
    a, b = {r["case_id"]: r["content"] for r in ra}, {r["case_id"]: r["content"] for r in rb}
    ids = sorted(set(a) & set(b))
    if not ids:
        return None
    same = [i for i in ids if a[i] == b[i]]
    rk = [i for i in ids if i in risk_ids]
    return {"n": len(ids), "identical": len(same), "fraction": len(same) / len(ids), "n_risk": len(rk), "identical_risk": sum(1 for i in rk if a[i] == b[i])}
def trace_summary(path: Path) -> dict | None:
    if not path.exists():
        return None
    pm, n = [], 0
    for line in path.read_text(errors="replace").splitlines():
        m = re.search(r"granite4: req (\{.*\})", line)
        if not m:
            continue
        try:
            d = json.loads(m.group(1))
        except ValueError:
            continue
        n += 1
        if d.get("prompt_tokens", 0) > 100:
            pm.append(d.get("target_prefix_matched", 0))
    return {"n_requests": n, "n_c9_like": len(pm), "n_prefix_zero": sum(1 for x in pm if x == 0), "median_prefix_matched": statistics.median(pm) if pm else None,
            "n_prefix_97": sum(1 for x in pm if x == 97)}
def prefix_effect(units_resp: dict[str, list[dict]], raw: Path, w8: Path | None, cases) -> dict:
    """EXPLORATORY (not in the registered protocol): per risk call, the engine's prefix-match length for that request (G4_REQ_TRACE joined by request sequence), bucketed,
    against correctness. Joins are checked: the trace's prompt_tokens must equal the reply's usage.prompt_tokens for at least 99% of the joined calls, else the launch is skipped."""
    def traces(err: Path) -> list[dict]:
        out = []
        for line in err.read_text(errors="replace").splitlines():
            m = re.search(r"granite4: req (\{.*\})", line)
            if m:
                try:
                    out.append(json.loads(m.group(1)))
                except ValueError:
                    pass
        return out
    launches = []  # (name, err path, [responses in request order])
    for lab, (_, flags, passes) in LAUNCHES.items():
        f, err = raw / f"{lab}-c9.json", raw / f"{lab}.err"
        if f.exists() and err.exists():
            resp = load_responses(f)
            s9 = raw / f"{lab}-s9.json"
            pre = load_responses(s9) if s9.exists() else []
            launches.append((lab, flags, err, 1 + len(pre), resp))
    if w8:
        for k in (1, 2, 3):
            f, err = w8 / f"bf16-r{k}-c9.json", w8 / f"bf16-r{k}.err"
            if f.exists() and err.exists():
                launches.append((f"w8:bf16-r{k}", "reuse", err, 1, load_responses(f)))
    buckets = {"reprefill": {}, "reuse": {}}
    skipped = []
    for lab, flags, err, skip, resp in launches:
        tr = traces(err)[skip:skip + len(resp)]
        ok = sum(1 for t, r in zip(tr, resp) if (r.get("usage") or {}).get("prompt_tokens") == t.get("prompt_tokens"))
        if len(tr) != len(resp) or ok < 0.99 * len(resp):
            skipped.append({"launch": lab, "traces": len(tr), "calls": len(resp), "prompt_tokens_equal": ok})
            continue
        for t, r in zip(tr, resp):
            c = cases.get(r["case_id"])
            if c is None or c["operation"] != "classify-change-risk":
                continue
            row = rows_of([r], cases)[0]
            pm = t.get("target_prefix_matched", 0)
            b = "0" if pm == 0 else ("1-200" if pm <= 200 else "201+")
            key = "reprefill" if flags == "reprefill" else "reuse"
            e = buckets[key].setdefault(b, [0, 0])
            e[0] += int(row["v2"]["risk_accuracy"])
            e[1] += 1
    return {"buckets_prefix_matched_tokens": {k: {b: {"correct": v[0], "n": v[1], "accuracy": v[0] / v[1]} for b, v in d.items()} for k, d in buckets.items()}, "skipped": skipped,
            "note": "risk calls pooled over launches; calls are not independent (same cases, 19 templates); descriptive and exploratory"}
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("raw", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--w8", type=Path)
    ap.add_argument("--p50", type=Path)
    ap.add_argument("--b9", type=Path)
    ap.add_argument("--n-boot", type=int, default=p5c.N_BOOT)
    a = ap.parse_args()
    cases = p5c.load_cases()["c9"]
    risk_ids = {i for i, c in cases.items() if c["operation"] == "classify-change-risk"}
    units = collect(a.raw, a.w8, a.p50, a.b9)
    rows = {u: rows_of(r, cases) for u, r in units.items()}
    res: dict = {"schema": "granite.p5-1.s4a.v1", "n_boot": a.n_boot, "seed": p5c.SEED, "units": {}, "identity": {}, "paired": {}, "groups": {}, "traces": {}, "rules": {}}
    for u, rr in rows.items():
        m = {k: p5c.block(rr, k, "v2", a.n_boot) for k in METRICS}
        res["units"][u] = {"n_calls": len(rr), "n_cases": len({x["case_id"] for x in rr}), "http_not_200": sum(1 for x in rr if x["http"] != 200),
                           "mean_completion_tokens": statistics.mean(x["completion_tokens"] for x in rr if x["completion_tokens"] is not None),
                           "metrics": m}
    for name, x, y in IDENT:
        if x in units and y in units:
            res["identity"][name] = {"a": x, "b": y, **identity(units[x], units[y], risk_ids)}
    for name, x, y in PAIRED:
        if x in rows and y in rows:
            d = {m: p5c.paired(rows[x], rows[y], m, "v2", "v2", a.n_boot) for m in ("risk_accuracy", "contradiction_fp_rate")}
            d["risk_accuracy_template_cluster"] = q3.paired_cluster(rows[x], rows[y], "risk_accuracy", cases, a.n_boot)
            res["paired"][name] = {"a": x, "b": y, **d}
    # groups: risk accuracy spread among launches that differ in the named factor only
    def risk(u: str) -> float | None:
        return res["units"][u]["metrics"]["risk_accuracy"]["value"] if u in res["units"] else None
    groups = {"reuse_shuffled_orders": ["w8:bf16-r1", "w8:bf16-r2", "w8:bf16-r3", "e3", "e6"], "reuse_file_order": ["e1", "e4:p0", "e4:p1", "e4:p2", "p50:p0", "p50:p1", "p50:p2"],
              "reprefill_all_orders": ["e2", "e5", "e8", "e7", "e10"], "b9_passes": ["b9:p0", "b9:p1", "b9:p2"]}
    for g, us in groups.items():
        v = {u: risk(u) for u in us if risk(u) is not None}
        res["groups"][g] = {"risk_accuracy": v, "min": min(v.values()) if v else None, "max": max(v.values()) if v else None, "range": (max(v.values()) - min(v.values())) if v else None}
    for lab in LAUNCHES:
        t = trace_summary(a.raw / f"{lab}.err")
        if t:
            res["traces"][lab] = t
    ident = res["identity"]
    def frac(n: str) -> float | None:
        return ident[n]["fraction"] if n in ident else None
    def all_ge(names: list[str], thr: float) -> bool | None:
        v = [frac(n) for n in names]
        return None if any(x is None for x in v) else all(x >= thr for x in v)
    r = res["rules"]
    r["R1_launch_determinism"] = {"names": ["rerun-order2-vs-W8", "rerun-order1-vs-W8", "file-fresh-vs-pass0-of-e4", "reprefill-order1-rerun"], "threshold": 0.99,
                                  "fractions": {n: frac(n) for n in ["rerun-order2-vs-W8", "rerun-order1-vs-W8", "file-fresh-vs-pass0-of-e4", "reprefill-order1-rerun"]},
                                  "holds": all_ge(["rerun-order2-vs-W8", "rerun-order1-vs-W8", "file-fresh-vs-pass0-of-e4", "reprefill-order1-rerun"], 0.99)}
    ro = ["reprefill-order1-vs-order2", "reprefill-order1-vs-order3", "reprefill-order2-vs-order3", "reprefill-order1-vs-file", "reprefill-order2-vs-file", "reprefill-order3-vs-file"]
    r["R2a_reprefill_order_independent"] = {"names": ro, "threshold": 0.99, "fractions": {n: frac(n) for n in ro}, "holds": all_ge(ro, 0.99)}
    ru = ["reuse-order1-vs-order2", "reuse-order1-vs-order3", "reuse-order2-vs-order3", "reuse-order1-vs-file", "reuse-order2-vs-file"]
    r["R2b_reuse_order_dependent"] = {"names": ru, "threshold": 0.90, "fractions": {n: frac(n) for n in ru},
                                      "holds": None if any(frac(n) is None for n in ru) else any(frac(n) < 0.90 for n in ru)}
    r["R3_long_lived_state"] = {"names": ["e4-pass1-vs-pass0", "e4-pass2-vs-pass0"], "threshold": 0.99, "fractions": {n: frac(n) for n in ["e4-pass1-vs-pass0", "e4-pass2-vs-pass0"]},
                                "holds_no_effect": all_ge(["e4-pass1-vs-pass0", "e4-pass2-vs-pass0"], 0.99)}
    r["R4_sampling_ignored"] = {"name": "sampling-ctl-vs-file-fresh", "threshold": 0.99, "fraction": frac("sampling-ctl-vs-file-fresh"), "holds": None if frac("sampling-ctl-vs-file-fresh") is None else frac("sampling-ctl-vs-file-fresh") >= 0.99}
    rp, ru_ = res["groups"]["reprefill_all_orders"], res["groups"]["reuse_shuffled_orders"]
    r["R5_risk_spread"] = {"reprefill_range": rp["range"], "reuse_shuffled_range": ru_["range"], "reprefill_range_max": 0.03, "reuse_range_min": 0.10,
                           "holds": None if rp["range"] is None or ru_["range"] is None else (rp["range"] <= 0.03 and ru_["range"] >= 0.10)}
    a1 = ["prod-binary-vs-P5.0-live-pass0", "prod-binary-rerun"]
    r["A1_harness_reproduces_production"] = {"names": a1, "threshold": 0.99, "fractions": {n: frac(n) for n in a1}, "holds": all_ge(a1, 0.99)}
    a2 = ["s3c3-stack-vs-nostack", "s3c3-attnvec-vs-nostack", "s3c3-bm128-vs-nostack", "s3c3-alias-vs-nostack"]
    r["A2_stack_flags_bit_identical_on_c9"] = {"names": a2, "threshold": 0.99, "fractions": {n: frac(n) for n in a2}, "holds": all_ge(a2, 0.99)}
    r["A3_build_default_equals_production"] = {"name": "s3c3-nostack-vs-prod-binary", "threshold": 0.99, "fraction": frac("s3c3-nostack-vs-prod-binary"),
                                               "holds": None if frac("s3c3-nostack-vs-prod-binary") is None else frac("s3c3-nostack-vs-prod-binary") >= 0.99}
    res["prefix_effect_exploratory"] = prefix_effect(units, a.raw, a.w8, cases)
    a.out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in res["rules"].items()}, indent=1))
    return 0
if __name__ == "__main__":
    sys.exit(main())
