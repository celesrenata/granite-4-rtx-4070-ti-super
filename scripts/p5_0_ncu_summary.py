#!/usr/bin/env python3
"""P5.0 window B: compact per-kernel summary of ncu --page raw CSV exports (one layer of one chunk each).
usage: p5_0_ncu_summary.py OUT.json LABEL=RAW.csv [LABEL=RAW.csv ...]
FLOPs are nominal (2*M*N*K, attention causal key count); M and c0 come from the label (chunk index, 512 rows per chunk, 29651 tokens)."""
import csv, json, re, sys
H, I, HQ, HK, D = 4096, 12800, 32, 8, 128
COLS = {
 "duration_ms": "gpu__time_duration.sum", "regs": "launch__registers_per_thread", "sm_clock_ghz": "sm__cycles_elapsed.avg.per_second",
 "sm_throughput_pct": "sm__throughput.avg.pct_of_peak_sustained_elapsed", "tensor_pipe_active_pct": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
 "hmma_issue_pct_of_peak": "sm__inst_executed_pipe_tensor_op_hmma.sum.pct_of_peak_sustained_active",
 "imma_issue_pct_of_peak": "sm__inst_executed_pipe_tensor_op_imma.sum.pct_of_peak_sustained_active",
 "dram_throughput_pct": "dram__throughput.avg.pct_of_peak_sustained_elapsed", "issue_active_pct": "sm__issue_active.avg.pct_of_peak_sustained_active",
 "alu_pipe_pct": "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active", "fma_pipe_pct": "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
 "warps_active_pct": "sm__warps_active.avg.pct_of_peak_sustained_active", "l2_hit_pct": "lts__t_sector_hit_rate.pct",
 "dyn_smem_bytes_per_block": "launch__shared_mem_per_block_dynamic", "static_smem_bytes_per_block": "launch__shared_mem_per_block_static",
}
def f(x):
    try: return float(x.replace(",", ""))
    except Exception: return None
out = {"schema": "p5-0.window-b.ncu-summary.v1", "tool": "ncu 2025.2.1.0 (CUDA 12.9), --set full, --clock-control none, default cache control (L2 flushed before each kernel), one layer per chunk", "chunks": {}}
for spec in sys.argv[2:]:
    label, path = spec.split("=")
    chunk = int(re.search(r"(\d+)", label).group(1))
    M = min(512, 29651 - chunk * 512); c0 = chunk * 512
    rows = list(csv.reader(open(path)))
    h, units, data = rows[0], rows[1], rows[2:]
    ix = {n: i for i, n in enumerate(h)}
    ks = []
    for r in data:
        name = r[ix["Kernel Name"]]
        g = r[ix["Grid Size"]]
        d = {"kernel": re.sub(r"\(const.*", "", name).replace("void unnamed>::", "").replace("void ", ""), "grid": g}
        for k, col in COLS.items():
            d[k] = f(r[ix[col]]) if col in ix else None
        unit = units[ix["gpu__time_duration.sum"]]
        d["duration_ms"] = d["duration_ms"] / (1000.0 if unit == "us" else 1.0) if unit in ("us", "ms") else d["duration_ms"]
        gx = [int(x) for x in re.findall(r"\d+", g)]
        flop = None; role = None
        if "gemm_fp8w_kernel<0" in d["kernel"]: role, flop = "qkv", 2.0 * M * (HQ + 2 * HK) * D * H
        elif "gemm_fp8w_kernel<1" in d["kernel"]: role, flop = "gate+up", 2.0 * M * 2 * I * H
        elif "gemm_fp8w_kernel<2" in d["kernel"]:
            role, flop = (("down", 2.0 * M * H * I) if gx[1] == 32 and gx[0] == 8 and len(ks) in (0,) or "<2" in d["kernel"] and gx[1] == 32 and d["duration_ms"] > 0.4 else ("o_proj", 2.0 * M * H * HQ * D))
        elif "prefill_attention_q_kernel" in d["kernel"]: role, flop = "attention", 4.0 * HQ * D * (M * c0 + M * (M + 1) / 2.0)
        elif "silu_mul" in d["kernel"]: role = "silu*up"
        elif "rmsnorm" in d["kernel"]: role = "rmsnorm"
        elif "rope_split" in d["kernel"]: role = "rope+append"
        d["role"] = role; d["rows_M"] = M
        d["nominal_gflop"] = round(flop / 1e9, 2) if flop else None
        d["achieved_tflops_ncu"] = round(flop / (d["duration_ms"] / 1e3) / 1e12, 1) if flop and d["duration_ms"] else None
        ks.append(d)
    out["chunks"][label] = ks
json.dump(out, open(sys.argv[1], "w"), indent=1)
for lab, ks in out["chunks"].items():
    print(lab)
    for d in ks: print(" ", d["role"], d["grid"], d["duration_ms"], d["achieved_tflops_ncu"], "tensor%", d["tensor_pipe_active_pct"], "issue%", d["issue_active_pct"], "alu%", d["alu_pipe_pct"], "fma%", d["fma_pipe_pct"], "dram%", d["dram_throughput_pct"], "clk", d["sm_clock_ghz"])
