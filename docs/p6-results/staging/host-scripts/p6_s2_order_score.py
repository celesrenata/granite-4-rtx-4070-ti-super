#!/usr/bin/env python3
"""P6 stage 2 R2: risk accuracy of the order-sensitivity launches (frozen scorer via benchmarks/p5-0/p5c_accuracy.score_run, verifier v2 / v1 equal for risk_accuracy).
  p6_s2_order_score.py RAW_W3_DIR OUT.json
Per run: risk accuracy with the case-level cluster bootstrap interval (10,000 resamples, seed 20261128, the B9 convention). Pairs: O2-O1 (cache on, two orders),
O4-O3 (cache off, two orders), O1-O3 and O2-O4 (cache on minus cache off, same order): paired mean difference with interval and byte-identical reply counts."""
from __future__ import annotations
import json
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "benchmarks" / "p5-0"))
import p5c_accuracy as p5c  # noqa: E402
PAIRS = [("order2-minus-order1_cache_on", "O2", "O1"), ("order2-minus-order1_cache_off", "O4", "O3"),
         ("cache_on-minus-off_file_order", "O1", "O3"), ("cache_on-minus-off_seed_order", "O2", "O4")]
def main() -> int:
    raw, out = Path(sys.argv[1]), Path(sys.argv[2])
    cases = p5c.load_cases()["c9"]
    rows, text, wall = {}, {}, {}
    for lab in ("O1", "O2", "O3", "O4"):
        f = raw / f"{lab}-c9.json"
        if f.exists():
            d = json.loads(f.read_text())
            rows[lab] = p5c.score_run([f], cases)
            text[lab] = {r["case_id"]: r.get("content") for r in d["responses"]}
            wall[lab] = {"wall_s": d["wall_s"], "calls": len(d["responses"]), "order_spec": d["order_spec"],
                         "calls_per_gpu_hour": round(len(d["responses"]) / d["wall_s"] * 3600, 1),
                         "median_call_s": sorted(r["wall_s"] for r in d["responses"])[len(d["responses"]) // 2], "http": sorted({str(r.get("http")) for r in d["responses"]})}
    res = {"schema": "p6.stage2.order.v1", "metric": "risk_accuracy (200 risk cases)", "runs": {}, "pairs": {}}
    for lab, r in rows.items():
        res["runs"][lab] = {"risk_accuracy": p5c.block(r, "risk_accuracy"), "risk_underrate": p5c.block(r, "risk_underrate"), **wall[lab]}
    for name, a, b in PAIRS:
        if a in rows and b in rows:
            ids = sorted(set(text[a]) & set(text[b]))
            res["pairs"][name] = {"a": a, "b": b, "paired_risk_accuracy": p5c.paired(rows[a], rows[b], "risk_accuracy"),
                                  "byte_identical_replies": sum(text[a][i] == text[b][i] for i in ids), "of": len(ids)}
    out.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps({"runs": {k: [v["risk_accuracy"]["value"], v["risk_accuracy"].get("ci_low"), v["risk_accuracy"].get("ci_high"), v["calls_per_gpu_hour"]] for k, v in res["runs"].items()},
                      "pairs": {k: [v["paired_risk_accuracy"].get("mean_diff"), v["paired_risk_accuracy"].get("ci_low"), v["paired_risk_accuracy"].get("ci_high"), v["byte_identical_replies"], v["of"]] for k, v in res["pairs"].items()}}, indent=1))
    return 0
if __name__ == "__main__":
    sys.exit(main())
