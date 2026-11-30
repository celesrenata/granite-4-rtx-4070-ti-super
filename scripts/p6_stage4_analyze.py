#!/usr/bin/env python3
"""P6 stage 4 analysis (stdlib only): the activated shipped shape against the generation 810 baseline on the same harness.
  p6_stage4_analyze.py compare ACT_RAW_DIR BASELINE_WORST.json OUT.json
ACT_RAW_DIR holds AV1.jsonl .. AV5.jsonl (worst workload, fresh process each) and gpu-AV*.csv; BASELINE_WORST.json is
docs/p6-results/live-diagnosis/worst-baseline.json (BL1..BL5 on gen 810). Ranges are min to max over n runs; no interval is claimed
on n = 5. Reserve = 16,376 MiB minus the peak nvidia-smi memory.used of the arm."""
from __future__ import annotations
import csv
import gzip
import json
import statistics
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p6_stage3_analyze as s3  # noqa: E402
TOTAL_MIB = 16376
LABELS = tuple(f"AV{i}" for i in range(1, 6))
def peak_used(path: Path) -> int | None:
    opener = gzip.open if path.suffix == ".gz" else open
    mx = None
    with opener(path, "rt") as f:
        for row in csv.reader(f):
            try:
                v = int(row[4].split()[0])
            except (IndexError, ValueError):
                continue
            mx = v if mx is None else max(mx, v)
    return mx
def ratio(new: dict, old: dict) -> float | None:
    return round(new["median"] / old["median"], 3) if new.get("n") and old.get("n") and old["median"] else None
def compare(act: Path, base_path: Path, out: Path) -> dict:
    base = json.loads(base_path.read_text())["live_gen810_baseline"]
    runs = {lab: s3.worst_run(act / f"{lab}.jsonl") for lab in LABELS if (act / f"{lab}.jsonl").exists()}
    grp = s3._group(runs, LABELS)
    reserve = {}
    for lab in LABELS:
        for name in (f"gpu-{lab}.csv", f"gpu-{lab}.csv.gz"):
            if (act / name).exists():
                pk = peak_used(act / name)
                reserve[lab] = {"peak_used_MiB": pk, "reserve_MiB": None if pk is None else TOTAL_MIB - pk}
                break
    metrics = ["cold3_wall_s", "cached3_wall_s", "cold3b_wall_s", "cold1_wall_s", "reader_tasks_per_gpu_hour"]
    cmp_ = {m: {"gen810_median": base[m]["median"], "gen810_min": base[m]["min"], "gen810_max": base[m]["max"], "p6_median": grp[m]["median"],
                "p6_min": grp[m]["min"], "p6_max": grp[m]["max"], "ratio_p6_over_810": ratio(grp[m], base[m]),
                "ranges_overlap": not (grp[m]["max"] < base[m]["min"] or grp[m]["min"] > base[m]["max"])} for m in metrics}
    cmp_["sweep_walls_s"] = {k: {"gen810_median": base["sweep_walls_s"][k]["median"], "gen810_min": base["sweep_walls_s"][k]["min"], "gen810_max": base["sweep_walls_s"][k]["max"],
                                 "p6_median": grp["sweep_walls_s"][k]["median"], "p6_min": grp["sweep_walls_s"][k]["min"], "p6_max": grp["sweep_walls_s"][k]["max"]} for k in ("4", "16", "64", "256")}
    ident = {}
    keys = sorted(runs[LABELS[0]]["replies"]) if LABELS[0] in runs else []
    for k in keys:
        ident[k] = len({runs[lab]["replies"].get(k) for lab in runs}) == 1
    res = {"schema": "p6.stage4.worst.v1", "p6_runs": runs, "p6_group": grp, "reserve": reserve,
           "reserve_min_MiB": min((v["reserve_MiB"] for v in reserve.values() if v["reserve_MiB"] is not None), default=None),
           "compare_with_gen810": cmp_, "replies_identical_across_p6_runs": {"all": all(ident.values()) if ident else None, "per_slot": ident},
           "gen810_group": base, "median_note": "n = 5 each; min to max shown, no interval"}
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res
def main(argv: list[str]) -> int:
    if len(argv) == 5 and argv[1] == "compare":
        r = compare(Path(argv[2]), Path(argv[3]), Path(argv[4]))
        print(json.dumps({k: r[k] for k in ("reserve", "reserve_min_MiB", "compare_with_gen810", "replies_identical_across_p6_runs")}, indent=1)[:4000])
        return 0
    print(__doc__)
    return 2
if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
