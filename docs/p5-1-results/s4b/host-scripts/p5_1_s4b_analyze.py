#!/usr/bin/env python3
"""P5.1 Stage 4b analysis (offline). Protocol: Granite docs/p5-1-protocols/s4b-kv-format-PROTOCOL-2026-11-29.md.
  p5_1_s4b_analyze.py FIT_DIR ACC_DIR OUT.json [--fit2 FIT2_DIR] [--n-boot N]
FIT_DIR (window W7b): fit-results.tsv (format, pool, launch, reserve MiB, non-200 requests, document tokens), chosen.txt, fit-<fmt>-<pool>-<x>.err and .config.json.
ACC_DIR (window W7c): <fmt>-r<k>-{c9,real50dev,real50held}.json (fmt k5v4|int8|bf16, k = 1..3), optional <fmt>-rp-c9.json (cache-off arms), gpu-<label>.csv or .csv.gz (nvidia-smi sampler),
<label>.config.json. Scoring: p5c_accuracy.score_run (frozen scorer, verifier v2). Unit: the case (mean over its 3 calls, one per replicate); intervals: 95% percentile bootstrap,
10,000 resamples, seed 20261128, resampling cases and, second, the shared source behind a case (19 risk templates, 93 contradiction clusters)."""
from __future__ import annotations
import argparse
import csv
import gzip
import json
import re
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "benchmarks/p5-0"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p5c_accuracy as p5c  # noqa: E402
import p5_1_s3c_quality_analyze as q3  # noqa: E402
FORMATS = ("k5v4", "int8", "bf16")
REPS = (1, 2, 3)
METRICS = ("risk_accuracy", "contradiction_fp_rate", "contradiction_recall", "recall", "abstention", "schema_first_try", "risk_underrate", "fabricated_rate", "validated_rate")
TOTAL_MIB = 16376
R6_POOL = 139264
def reserve_of(path: Path) -> int | None:
    if not path.exists() and path.with_suffix(path.suffix + ".gz").exists():
        path = path.with_suffix(path.suffix + ".gz")
    if not path.exists():
        return None
    op = gzip.open if path.suffix == ".gz" else open
    best = 0
    with op(path, "rt") as f:
        next(f, None)
        for line in f:
            m = re.findall(r"\d+", line.split(",")[-1])
            if m:
                best = max(best, int(m[0]))
    return TOTAL_MIB - best if best else None
def selfcheck_reserve(err: Path) -> float | None:
    if not err.exists():
        return None
    for line in err.read_text(errors="replace").splitlines():
        if "granite4: selfcheck" in line:
            m = re.search(r'"reserve_mib":\s*([\d.]+)', line)
            if m:
                return float(m.group(1))
    return None
def fit_section(fit: Path, fit2: Path | None) -> dict:
    out: dict = {"launches": [], "chosen": {}, "chosen_w7b": {}, "per_format": {}}
    for window, d in (("W7b", fit), ("W7b2", fit2)):
        tsv = d / "fit-results.tsv" if d else None
        if tsv and tsv.exists():
            for row in csv.reader(tsv.read_text().splitlines(), delimiter="\t"):
                fmt, pool, rep, res, bad, dt = row
                lab = f"fit-{fmt}-{pool}-{rep}"
                out["launches"].append({"window": window, "format": fmt, "pool": int(pool), "launch": rep, "reserve_mib": int(res), "non200": int(bad), "doc_tokens": int(dt),
                                        "selfcheck_reserve_mib": selfcheck_reserve(d / f"{lab}.err"), "pass": int(res) >= 512 and int(bad) == 0})
    for key, ch in (("chosen_w7b", fit / "chosen.txt"), ("chosen", (fit2 / "chosen-ext.txt") if fit2 else None)):
        if ch is not None and ch.exists():
            for line in ch.read_text().split("\n"):
                if line.strip():
                    f, p = line.split()
                    out[key][f] = None if p == "none" else int(p)
    if not out["chosen"]:
        out["chosen"] = dict(out["chosen_w7b"])
    for fmt in ("int8", "bf16"):
        ls = [x for x in out["launches"] if x["format"] == fmt]
        pools = sorted({x["pool"] for x in ls})
        rungs = {p: {"reserves": [x["reserve_mib"] for x in ls if x["pool"] == p], "passes": all(x["pass"] for x in ls if x["pool"] == p)} for p in pools}
        slope = None
        if len(pools) >= 2:
            lo, hi = pools[0], pools[-1]
            r_lo, r_hi = min(rungs[lo]["reserves"]), min(rungs[hi]["reserves"])
            slope = (r_lo - r_hi) * 1024 / (hi - lo)  # KiB of reserve lost per added position
        out["per_format"][fmt] = {"rungs": rungs, "reserve_loss_kib_per_position": slope}
    return out
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("fit", type=Path)
    ap.add_argument("acc", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--w8", type=Path, help="Stage 3c W8 raw directory (production-shape bf16-r1..3 streams) for the shape-identity check")
    ap.add_argument("--e7", type=Path, help="Stage 4a e7-c9.json (cache off, file order, production shape) for the shape-identity check")
    ap.add_argument("--fit2", type=Path, help="W7b2 extension directory (pool caps lifted, addendum)")
    ap.add_argument("--n-boot", type=int, default=p5c.N_BOOT)
    a = ap.parse_args()
    cases = p5c.load_cases()
    res: dict = {"schema": "granite.p5-1.s4b.v1", "n_boot": a.n_boot, "seed": p5c.SEED, "fit": fit_section(a.fit, a.fit2), "shapes": {}, "arms": {}, "paired": {}, "by_rep": {}, "rules": {}, "missing": []}
    rows: dict = {}
    for fmt in FORMATS:
        for r in REPS:
            for ds, files in (("c9", [f"{fmt}-r{r}-c9.json"]), ("real50", [f"{fmt}-r{r}-real50dev.json", f"{fmt}-r{r}-real50held.json"])):
                ps = [a.acc / f for f in files]
                if all(p.exists() for p in ps):
                    rows[(fmt, r, ds)] = p5c.score_run(ps, cases[ds])
                else:
                    res["missing"].append(f"{fmt}-r{r}-{ds}")
        if (a.acc / f"{fmt}-rp-c9.json").exists():
            rows[(fmt, "rp", "c9")] = p5c.score_run([a.acc / f"{fmt}-rp-c9.json"], cases["c9"])
    for fmt in FORMATS:
        cfg = None
        for r in REPS:
            f = a.acc / f"{fmt}-r{r}.config.json"
            if f.exists():
                cfg = {e.split("=", 1)[0]: e.split("=", 1)[1] for e in json.loads(f.read_text())["env"] if "=" in e}
                break
        pool = int(cfg["GRANITE4_KV_POOL_TOKENS"]) if cfg else None
        mc = int(cfg["GRANITE4_MAX_CONTEXT"]) if cfg else None
        reserves = [x for x in (reserve_of(a.acc / f"gpu-{fmt}-r{r}.csv") for r in REPS) if x is not None]
        res["shapes"][fmt] = {"sessions": int(cfg["GRANITE4_SESSIONS"]) if cfg else None, "pool": pool, "max_context": mc, "kv8_env": cfg.get("G4_KV8") if cfg else None,
                              "pool_vs_R6_pct": (100.0 * pool / R6_POOL) if pool else None, "full_length_conversations": (pool / mc) if pool and mc else None,
                              "reserve_c9_workload_mib": {"min": min(reserves), "max": max(reserves), "n": len(reserves)} if reserves else None,
                              "reserve_fit_mib": None}
        if fmt == "k5v4":
            res["shapes"][fmt]["reserve_fit_note"] = "Stage 1 R6 (docs/p5-1-results/s1/analysis/memory.json), 32K worst workload; not re-fitted here"
        else:
            ls = [x for x in res["fit"]["launches"] if x["format"] == fmt and x["pool"] == res["fit"]["chosen"].get(fmt)]
            res["shapes"][fmt]["reserve_fit_mib"] = {"min": min(x["reserve_mib"] for x in ls), "max": max(x["reserve_mib"] for x in ls), "n": len(ls)} if ls else None
        pooled = {ds: [x for r in REPS for x in rows.get((fmt, r, ds), [])] for ds in ("c9", "real50")}
        res["arms"][fmt] = {ds: {"n_calls": len(pooled[ds]), "n_cases": len({x["case_id"] for x in pooled[ds]}), "http_not_200": sum(1 for x in pooled[ds] if x["http"] != 200),
                                 "metrics": {m: p5c.block(pooled[ds], m, "v2", a.n_boot) for m in METRICS}} for ds in ("c9", "real50") if pooled[ds]}
        res["arms"][fmt]["by_replicate_c9"] = {f"r{r}": {m: p5c.block(rows[(fmt, r, "c9")], m, "v2", a.n_boot) for m in ("risk_accuracy", "contradiction_fp_rate")}
                                               for r in REPS if (fmt, r, "c9") in rows}
        rv = [res["arms"][fmt]["by_replicate_c9"][f"r{r}"]["risk_accuracy"]["value"] for r in REPS if f"r{r}" in res["arms"][fmt]["by_replicate_c9"]]
        res["arms"][fmt]["risk_replicate_range"] = (max(rv) - min(rv)) if rv else None
        if (fmt, "rp", "c9") in rows:
            res["arms"][fmt]["cache_off_c9"] = {m: p5c.block(rows[(fmt, "rp", "c9")], m, "v2", a.n_boot) for m in ("risk_accuracy", "contradiction_fp_rate", "contradiction_recall")}
    pools = {f: [x for r in REPS for x in rows.get((f, r, "c9"), [])] for f in FORMATS}
    def contrast(x: str, y: str) -> dict:
        d = {}
        for m in ("risk_accuracy", "contradiction_fp_rate"):
            d[m] = {"case_cluster": p5c.paired(pools[x], pools[y], m, "v2", "v2", a.n_boot), "source_cluster": q3.paired_cluster(pools[x], pools[y], m, cases["c9"], a.n_boot)}
        d["by_replicate_risk"] = {f"r{r}": p5c.paired(rows[(x, r, "c9")], rows[(y, r, "c9")], "risk_accuracy", "v2", "v2", a.n_boot) for r in REPS if (x, r, "c9") in rows and (y, r, "c9") in rows}
        if (x, "rp", "c9") in rows and (y, "rp", "c9") in rows:
            d["cache_off"] = {"risk_accuracy": {"case_cluster": p5c.paired(rows[(x, "rp", "c9")], rows[(y, "rp", "c9")], "risk_accuracy", "v2", "v2", a.n_boot),
                                                "source_cluster": q3.paired_cluster(rows[(x, "rp", "c9")], rows[(y, "rp", "c9")], "risk_accuracy", cases["c9"], a.n_boot)},
                              "contradiction_fp_rate": {"case_cluster": p5c.paired(rows[(x, "rp", "c9")], rows[(y, "rp", "c9")], "contradiction_fp_rate", "v2", "v2", a.n_boot)}}
        return d
    for x, y in (("int8", "k5v4"), ("bf16", "k5v4"), ("bf16", "int8")):
        if pools[x] and pools[y]:
            res["paired"][f"{x}-minus-{y}"] = contrast(x, y)
    for fmt in ("int8", "bf16"):
        c = res["paired"].get(f"{fmt}-minus-k5v4")
        if not c:
            continue
        ra = c["risk_accuracy"]
        reps = [v["mean_diff"] for v in c["by_replicate_risk"].values()]
        fp = c["contradiction_fp_rate"]
        res["rules"][f"B1_{fmt}"] = {"lower_bound_case": ra["case_cluster"]["ci_low"], "lower_bound_template": ra["source_cluster"]["ci_low"], "replicate_diffs": reps,
                                     "shown": ra["case_cluster"]["ci_low"] > 0 and ra["source_cluster"]["ci_low"] > 0 and len(reps) == 3 and all(x > 0 for x in reps),
                                     "k5v4_replicate_range": res["arms"]["k5v4"]["risk_replicate_range"],
                                     "cache_off_lower_bound_case": c.get("cache_off", {}).get("risk_accuracy", {}).get("case_cluster", {}).get("ci_low")}
        res["rules"][f"B2_{fmt}"] = {"fp_diff": fp["case_cluster"]["mean_diff"], "case_interval": [fp["case_cluster"]["ci_low"], fp["case_cluster"]["ci_high"]],
                                     "source_interval": [fp["source_cluster"]["ci_low"], fp["source_cluster"]["ci_high"]],
                                     "no_change_claimable": all(abs(v) <= 0.05 for v in (fp["case_cluster"]["ci_low"], fp["case_cluster"]["ci_high"], fp["source_cluster"]["ci_low"], fp["source_cluster"]["ci_high"]))}
    def reply_map(path: Path) -> dict:
        return {r["case_id"]: r["content"] for r in json.loads(path.read_text())["responses"]}
    def ident(x: Path, y: Path) -> dict | None:
        if not (x.exists() and y.exists()):
            return None
        mx, my = reply_map(x), reply_map(y)
        ids = sorted(set(mx) & set(my))
        return {"n": len(ids), "identical": sum(1 for i in ids if mx[i] == my[i]), "fraction": sum(1 for i in ids if mx[i] == my[i]) / len(ids)}
    res["identity"] = {}
    if a.w8:
        for r in REPS:
            res["identity"][f"k5v4-R6-r{r}-vs-production-shape-r{r}"] = ident(a.acc / f"k5v4-r{r}-c9.json", a.w8 / f"bf16-r{r}-c9.json")
    if a.e7:
        res["identity"]["k5v4-cache-off-vs-production-shape-cache-off"] = ident(a.acc / "k5v4-rp-c9.json", a.e7)
    for f in ("int8", "bf16"):
        res["identity"][f"{f}-cache-off-vs-k5v4-cache-off"] = ident(a.acc / f"{f}-rp-c9.json", a.acc / "k5v4-rp-c9.json")
    for f in FORMATS:
        for r in REPS:
            res["identity"][f"{f}-r{r}-vs-{f}-cache-off"] = ident(a.acc / f"{f}-r{r}-c9.json", a.acc / f"{f}-rp-c9.json")
    res["identity"] = {k: v for k, v in res["identity"].items() if v}
    a.out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"missing": res["missing"], "chosen": res["fit"]["chosen"], "rules": res["rules"]}, indent=1))
    return 0
if __name__ == "__main__":
    sys.exit(main())
