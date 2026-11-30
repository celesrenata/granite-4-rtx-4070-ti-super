#!/usr/bin/env python3
"""P5.1 Stage 3a: compact summary of ncu `--page raw --csv` exports of one prefill_attention_q_kernel launch each (descriptive, no decision).
usage: p5_1_s3a_ncu_summary.py OUT.json LABEL=RAW.csv [LABEL=RAW.csv ...]   (label like base-c28: arm and chunk index)"""
from __future__ import annotations
import csv
import json
import re
import sys

COLS = {
    "duration_ms": "gpu__time_duration.sum", "registers_per_thread": "launch__registers_per_thread",
    "grid_blocks": "launch__grid_size", "block_threads": "launch__block_size",
    "warps_active_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "tensor_pipe_active_pct": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
    "tensor_pipe_active_max_sm_pct": "sm__pipe_tensor_cycles_active.max.pct_of_peak_sustained_elapsed",
    "tensor_pipe_active_min_sm_pct": "sm__pipe_tensor_cycles_active.min.pct_of_peak_sustained_elapsed",
    "issue_active_pct": "sm__issue_active.avg.pct_of_peak_sustained_elapsed", "l2_hit_pct": "lts__t_sector_hit_rate.pct",
    "l1_hit_pct": "l1tex__t_sector_hit_rate.pct", "sm_clock_ghz": "sm__cycles_elapsed.avg.per_second",
    "occupancy_limit_registers_blocks": "launch__occupancy_limit_registers", "occupancy_limit_smem_blocks": "launch__occupancy_limit_shared_mem",
}
STALLS = ["long_scoreboard", "math_pipe_throttle", "wait", "barrier", "mio_throttle", "short_scoreboard", "branch_resolving", "not_selected"]
Hq, D = 32, 128


def num(x: str) -> float | None:
    try:
        return float(x.replace(",", ""))
    except ValueError:
        return None


def main(argv: list[str]) -> int:
    out = {"schema": "p5-1.s3a.ncu.v1", "tool": "ncu 2025.2.1.3 (CUDA 12.9) --set full --clock-control none, one layer of one chunk per file, through granite4-prefill-attn-bench --layers 1",
           "chunks": {}}
    for spec in argv[2:]:
        label, path = spec.split("=")
        arm, chunk = label.rsplit("-c", 1)
        c = int(chunk)
        rows = list(csv.reader(open(path)))
        h, units, data = rows[0], rows[1], rows[2:]
        ix = {n: i for i, n in enumerate(h)}
        assert len(data) == 1, f"{path}: {len(data)} kernels"
        r = data[0]
        d = {"arm": arm, "chunk": c, "kernel": re.sub(r"\(const.*", "", r[ix["Kernel Name"]]).replace("void unnamed>::", "")}
        for k, col in COLS.items():
            d[k] = num(r[ix[col]]) if col in ix else None
        unit = units[ix["gpu__time_duration.sum"]]
        d["duration_ms"] = d["duration_ms"] / {"us": 1000.0, "ms": 1.0, "ns": 1e6, "s": 1e-3}.get(unit, 1.0)
        d["sm_clock_ghz"] = d["sm_clock_ghz"] if d["sm_clock_ghz"] is None or d["sm_clock_ghz"] < 100 else d["sm_clock_ghz"] / 1e9
        rows_c, base = min(512, 29651 - c * 512), c * 512
        flop = 4.0 * Hq * D * (rows_c * base + rows_c * (rows_c + 1) / 2.0)
        d["nominal_tflops"] = round(flop / (d["duration_ms"] / 1e3) / 1e12, 2)
        d["stalls_per_issue"] = {s: num(r[ix[f"smsp__average_warps_issue_stalled_{s}_per_issue_active.ratio"]]) for s in STALLS}
        out["chunks"][label] = d
    json.dump(out, open(argv[1], "w"), indent=1)
    for lab, d in out["chunks"].items():
        print(lab, d["duration_ms"], d["nominal_tflops"], d["grid_blocks"], d["block_threads"], d["registers_per_thread"], d["warps_active_pct"], d["tensor_pipe_active_pct"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
