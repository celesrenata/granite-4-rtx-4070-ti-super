#!/usr/bin/env python3
"""P6 stage 3 analysis helpers (stdlib only). Protocol: docs/p6-protocols/live-diagnosis-PROTOCOL-2026-11-30.md.
  p6_stage3_analyze.py envdiff A.json B.json OUT.json     differences between two {"env": {NAME: value}, "argv": {...}} snapshots
  p6_stage3_analyze.py worst DIR OUT.json                 worst-workload baseline: DIR/<LABEL>.jsonl for BL1.. (live) and XW1, XW2 (exact-copy staging)
  p6_stage3_analyze.py baseline DIAG.json WORST.json OUT.json  the generation-810 baseline record for FEAT-004 and FEAT-007
  p6_stage3_analyze.py peers PEERS.log OUT.json           non-local peers seen on :2701 by the window sampler
Accuracy arms (c9, frozen scorer) are scored by Bonsai benchmarks/p6/p6_s3_diag_analyze.py, which needs the scorer."""
from __future__ import annotations
import json
import re
import statistics
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import p6_stage2_analyze as s2  # noqa: E402
LIVE_LABELS = tuple(f"BL{i}" for i in range(1, 6))
STAGE_LABELS = ("XW1", "XW2")
def envdiff(a: dict, b: dict) -> dict:
    """Compare two snapshots. Each has `env` (name -> value) and optionally other flat dict sections (argv, unit, ...). Every name is classified; nothing is dropped."""
    out: dict = {}
    for section in sorted(set(a) | set(b)):
        x, y = a.get(section), b.get(section)
        if not isinstance(x, dict) or not isinstance(y, dict):
            out[section] = {"equal": x == y, "a": x, "b": y}
            continue
        names = sorted(set(x) | set(y))
        out[section] = {"only_a": {k: x[k] for k in names if k in x and k not in y}, "only_b": {k: y[k] for k in names if k in y and k not in x},
                        "changed": {k: {"a": x[k], "b": y[k]} for k in names if k in x and k in y and x[k] != y[k]},
                        "same": [k for k in names if k in x and k in y and x[k] == y[k]]}
    return out
def _range(v: list[float]) -> dict:
    return {"n": len(v), "median": round(statistics.median(v), 3), "min": round(min(v), 3), "max": round(max(v), 3)} if v else {"n": 0}
def worst_run(path: Path) -> dict:
    recs = s2._read_jsonl(path)
    pw = s2._phase_wall(recs)
    rec: dict = {"phase_wall": pw, "requests": sum(1 for r in recs if "wall_s" in r), "non_200": [r.get("status") for r in recs if "wall_s" in r and r.get("status") != 200]}
    if "cold3" in pw and "cached3" in pw:
        rec["reader_tasks_per_gpu_hour"] = round(3 / (pw["cold3"]["wall_s"] + pw["cached3"]["wall_s"]) * 3600, 2)
    rec["sweep_walls_s"] = {str(r.get("sweep_max_tokens")): round(r["wall_s"], 3) for r in recs if r.get("phase") == "sweep"}
    rec["replies"] = {f'{r["phase"]}/{r.get("reader", r.get("sweep_max_tokens", ""))}': r["reply_sha256"] for r in recs if "reply_sha256" in r}
    return rec
def _group(runs: dict[str, dict], labels: tuple[str, ...]) -> dict:
    rs = [runs[x] for x in labels if x in runs]
    sweep = {m: _range([r["sweep_walls_s"][m] for r in rs if m in r["sweep_walls_s"]]) for m in ("4", "16", "64", "256")}
    return {"labels": [x for x in labels if x in runs], "cold3_wall_s": _range([r["phase_wall"]["cold3"]["wall_s"] for r in rs if "cold3" in r["phase_wall"]]),
            "cached3_wall_s": _range([r["phase_wall"]["cached3"]["wall_s"] for r in rs if "cached3" in r["phase_wall"]]),
            "cold3b_wall_s": _range([r["phase_wall"]["cold3b"]["wall_s"] for r in rs if "cold3b" in r["phase_wall"]]),
            "cold1_wall_s": _range([r["phase_wall"]["cold1"]["wall_s"] for r in rs if "cold1" in r["phase_wall"]]),
            "reader_tasks_per_gpu_hour": _range([r["reader_tasks_per_gpu_hour"] for r in rs if "reader_tasks_per_gpu_hour" in r]), "sweep_walls_s": sweep,
            "non_200_total": sum(len(r["non_200"]) for r in rs)}
def worst(d: Path, out: Path) -> dict:
    runs = {lab: worst_run(d / f"{lab}.jsonl") for lab in LIVE_LABELS + STAGE_LABELS if (d / f"{lab}.jsonl").exists()}
    res = {"schema": "p6.stage3.worst.v1", "runs": runs, "live_gen810_baseline": _group(runs, LIVE_LABELS),
           "exact_copy_cache_on": _group(runs, ("XW1",)), "exact_copy_cache_off_diagnostic": _group(runs, ("XW2",))}
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res
def peers(log: Path, out: Path) -> dict:
    """Sampler lines: '<utc> <peer addr:port> ...' or '<utc> none'. A peer is local when its address is 127.x or ::1."""
    seen: dict[str, int] = {}
    samples = 0
    for line in log.read_text(errors="replace").splitlines():
        parts = line.split()
        if len(parts) < 2:
            continue
        samples += 1
        for tok in parts[1:]:
            m = re.match(r"^\[?([0-9a-fA-F:.]+?)\]?:\d+$", tok)
            if m and not (m.group(1).startswith("127.") or m.group(1) in ("::1", "::ffff:127.0.0.1")):
                seen[m.group(1)] = seen.get(m.group(1), 0) + 1
    res = {"schema": "p6.stage3.peers.v1", "samples": samples, "non_local_peers": seen, "contaminated": bool(seen)}
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res
def baseline(diag: dict, worst_doc: dict) -> dict:
    """Generation-810 baseline (protocol section 5): c9 risk accuracy of the live arms L2 (file order) and the seed-order live arms L3, L3r with intervals, and the live worst-workload group."""
    acc = {}
    for lab in ("L2", "L3", "L3r"):
        u = diag["units"].get(lab)
        if u:
            acc[lab] = {m: {k: u[m].get(k) for k in ("value", "ci_low", "ci_high", "n_cases")} for m in ("risk_accuracy", "contradiction_fp_rate", "validated_rate")}
    return {"schema": "p6.stage3.baseline.v1", "unit": "live granite4-rtx, NixOS generation 810, sessions 1, pool 147456, K5:V4, EAGLE r15long k4, prefix cache on",
            "c9_accuracy_live_fresh_process": acc, "worst_workload_live": worst_doc["live_gen810_baseline"],
            "note": "L3 and L3r are the same order (seed:20261202) and differ from each other; see README. Worst-workload ranges are min to max over n runs, no interval."}
def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "envdiff" and len(argv) == 5:
        r = envdiff(json.loads(Path(argv[2]).read_text()), json.loads(Path(argv[3]).read_text()))
        Path(argv[4]).write_text(json.dumps(r, indent=1) + "\n")
    elif cmd == "baseline" and len(argv) == 5:
        r = baseline(json.loads(Path(argv[2]).read_text()), json.loads(Path(argv[3]).read_text()))
        Path(argv[4]).write_text(json.dumps(r, indent=1) + "\n")
    elif cmd == "worst" and len(argv) == 4:
        r = worst(Path(argv[2]), Path(argv[3]))
    elif cmd == "peers" and len(argv) == 4:
        r = peers(Path(argv[2]), Path(argv[3]))
    else:
        print(__doc__)
        return 2
    print(json.dumps({k: v for k, v in r.items() if k != "runs"}, indent=1)[:3000])
    return 0
if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
