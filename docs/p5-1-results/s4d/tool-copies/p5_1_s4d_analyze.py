#!/usr/bin/env python3
"""P5.1 Stage 4d analysis (offline, no GPU): the deterministic evidence post-filter (scripts/p5_1_evidence_filter.py) applied to stored replies, scored with the frozen scorer.
Protocol: Granite docs/p5-1-protocols/s4d-evidence-filter-PROTOCOL-2026-11-29.md.
  p5_1_s4d_analyze.py MANIFEST.json OUT.json [--split SPLIT.json] [--n-boot N]
MANIFEST: {"runs": [{"label", "dataset": "c9"|"real50", "paths": [...]}]}   paths are raw run files (relative paths resolve against the Bonsai root unless --base is given).
The frozen scorer decides what counts as a contradiction flag: a valid reply with at least one finding. The filtered flag is the same test after the filter removed findings
(filter levels 0, 1, 2); everything else (scorer, verifier, cases, labels) is unchanged. Unit: the case (mean over its calls); intervals: 95% percentile bootstrap,
10,000 resamples, seed 20261128, resampling cases and, second, the shared source behind a case (b9_summary.cluster_key)."""
from __future__ import annotations
import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Any
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "benchmarks/p5-0"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchlib  # noqa: E402
import b6_summary as b6  # noqa: E402
import golden_eval as ge  # noqa: E402
import p5c_accuracy as p5c  # noqa: E402
import p5_1_evidence_filter as ef  # noqa: E402
import p5_1_s3c_quality_analyze as q3  # noqa: E402
LEVELS = (0, 1, 2)
def rows_for(paths: list[Path], cases: dict[str, dict[str, Any]]) -> dict[str, list[dict]]:
    """{'raw': rows, 'f0': rows, 'f1': rows, 'f2': rows}; the f-rows differ from the raw rows only in the two contradiction metrics of find-contradictions replies."""
    out: dict[str, list[dict]] = {"raw": [], "f0": [], "f1": [], "f2": []}
    drops: dict[str, dict[str, int]] = {f"f{lv}": {} for lv in LEVELS}
    for p in paths:
        for resp in json.loads(p.read_text())["responses"]:
            case = cases.get(resp["case_id"])
            if case is None:
                continue
            v2 = b6.call_values(case, resp, 2)["values"]
            base = {"case_id": case["id"], "repeat": resp.get("repeat", 0), "http": resp.get("http"), "variant": case.get("variant"), "operation": case["operation"],
                    "finish_reason": resp.get("finish_reason"), "v2": v2}
            out["raw"].append(base)
            parsed = ge.parse_outcome(resp.get("content", ""), {e["id"] for e in case["evidence"]})
            for lv in LEVELS:
                row = copy.deepcopy(base)
                if case["operation"] == "find-contradictions" and parsed["kind"] == "valid":
                    r = ef.filter_reply(case, {"findings": parsed["findings"]}, lv)
                    flagged = 1.0 if r["kept"] else 0.0
                    if "contradiction_fp_rate" in v2:
                        row["v2"]["contradiction_fp_rate"] = flagged
                    if "contradiction_recall" in v2:
                        row["v2"]["contradiction_recall"] = flagged
                    for _, why in r["dropped"]:
                        drops[f"f{lv}"][why] = drops[f"f{lv}"].get(why, 0) + 1
                out[f"f{lv}"].append(row)
    out["_drops"] = drops  # type: ignore[assignment]
    return out
def sub(rows: list[dict], variant: str | None = None, metric: str | None = None, clusters: set[str] | None = None, cases=None) -> list[dict]:
    return [r for r in rows if (variant is None or r["variant"] == variant) and (metric is None or metric in r["v2"])
            and (clusters is None or p5c.b9.cluster_key("contradiction_fp_rate", cases[r["case_id"]]) in clusters)]
def paired_pair(a: list[dict], b: list[dict], metric: str, cases, n_boot: int) -> dict:
    d = {"case_cluster": p5c.paired(a, b, metric, "v2", "v2", n_boot)}
    d["source_cluster"] = q3.paired_cluster(a, b, metric, cases, n_boot) if a and b and cases is not None and metric in p5c.b9.SENSITIVITY_METRICS else None
    return d
def summarize(rows: dict[str, list[dict]], cases, n_boot: int, clusters: set[str] | None, c9: bool) -> dict:
    res: dict[str, Any] = {"n_calls": len(rows["raw"])}
    for metric, key in (("contradiction_fp_rate", "fp"), ("contradiction_recall", "recall")):
        sel = lambda rs, v=None: sub(rs, v, metric, clusters, cases) if c9 else sub(rs, v, metric)  # noqa: E731
        res[key] = {"n_cases": len({r["case_id"] for r in sel(rows["raw"])})}
        for name in ("raw", "f0", "f1", "f2"):
            res[key][name] = p5c.block(sel(rows[name]), metric, "v2", n_boot)
            if c9 and key == "fp":
                res[key][name + "_by_variant"] = {v: p5c.block(sel(rows[name], v), metric, "v2", n_boot) for v in ("conv", "equal", "diffsubj")}
        for lv in LEVELS:
            res[key][f"diff_f{lv}"] = paired_pair(sel(rows[f"f{lv}"]), sel(rows["raw"]), metric, cases if c9 else None, n_boot)
            if c9 and key == "fp":
                res[key][f"diff_f{lv}_conv"] = paired_pair(sel(rows[f"f{lv}"], "conv"), sel(rows["raw"], "conv"), metric, cases, n_boot)
    return res
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("manifest", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--split", type=Path, help="4c split file: adds dev / heldout cluster results for c9")
    ap.add_argument("--base", type=Path, default=ROOT)
    ap.add_argument("--n-boot", type=int, default=p5c.N_BOOT)
    a = ap.parse_args()
    man = json.loads(a.manifest.read_text())
    allc = p5c.load_cases()
    split = json.loads(a.split.read_text()) if a.split else None
    res: dict[str, Any] = {"schema": "granite.p5-1.s4d.v1", "n_boot": a.n_boot, "seed": p5c.SEED, "levels": {"f0": "two distinct existing anchors + verifier clean", "f1": "f0 + equal-after-conversion drop",
                           "f2": "f1 + shared setting word (exploratory)"}, "runs": {}, "pooled": {}, "missing": []}
    per_run: dict[str, dict[str, list[dict]]] = {}
    for r in man["runs"]:
        ps = [Path(x) if Path(x).is_absolute() else a.base / x for x in r["paths"]]
        if not all(p.exists() for p in ps):
            res["missing"].append(r["label"])
            continue
        rows = rows_for(ps, allc[r["dataset"]])
        res["runs"][r["label"]] = {"dataset": r["dataset"], "drops": rows.pop("_drops"), "summary": summarize(rows, allc[r["dataset"]], a.n_boot, None, r["dataset"] == "c9")}
        per_run[r["label"]] = {"dataset": r["dataset"], **rows}
    for ds in ("c9", "real50"):
        labs = [k for k, v in per_run.items() if v["dataset"] == ds]
        if not labs:
            continue
        pooled = {name: [x for k in labs for x in per_run[k][name]] for name in ("raw", "f0", "f1", "f2")}
        entry = {"runs": labs, "all_clusters": summarize(pooled, allc[ds], a.n_boot, None, ds == "c9")}
        if ds == "c9" and split:
            ids = {side: set(split[side]) for side in ("dev", "heldout")}
            cl = {side: {p5c.b9.cluster_key("contradiction_fp_rate", allc["c9"][i]) for i in ids[side]} for side in ids}
            for side in ("dev", "heldout"):
                entry[side] = summarize(pooled, allc["c9"], a.n_boot, cl[side], True)
        res["pooled"][ds] = entry
    a.out.write_text(json.dumps(res, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"missing": res["missing"], "runs": list(res["runs"])}, indent=1))
    return 0
if __name__ == "__main__":
    sys.exit(main())
