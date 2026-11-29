#!/usr/bin/env python3
"""P5.0 window B: kernel-level breakdown of one cold 32K prefill from an nsys cuda_gpu_trace CSV.

usage: p5_0_prefill_breakdown.py TRACE.csv PEAK_RUNS.jsonl ENGINE_STDERR OUT.json

The trace holds three embed phases: embed #0 = serve warm-up, #1..58 = request 1, #59..116 = request 2 (cold, 29,651 tokens,
58 chunks of 512 rows, the last one 467). Only request 2 is analysed. Roles inside a target chunk follow the call order in
forward_prefill (engine/src/forward_gpu.cu): rmsnorm, gemm(kBf16)=qkv, rope+append, attention, gemm(kResidual)=o_proj, rmsnorm,
gemm(kF32)=gate+up, silu_mul, gemm(kResidual)=down. Everything after the last target chunk's lm-head is the EAGLE drafter catch-up
plus the 8-token decode. FLOPs are nominal (2*M*N*K for GEMMs, 4*Hq*d*causal key count for attention); peaks come from the
microbenchmark file (median over the five processes).
"""
import csv, gzip, json, re, statistics, sys

H, I, HQ, HK, D, L, CHUNK = 4096, 12800, 32, 8, 128, 40, 512
trace, peak_path, err_path, out_path = sys.argv[1:5]

peaks = {}
for line in open(peak_path):
    line = line.strip()
    if line.startswith("{") and '"summary"' in line:
        j = json.loads(line)
        peaks.setdefault(j["kind"], []).append(j["tflops_median"])
bf16_peak = statistics.median(peaks["bf16_f32acc"])
fp8_peak = statistics.median(peaks["fp8_e4m3_f32acc"])

rows = [r for r in csv.DictReader(gzip.open(trace, "rt") if trace.endswith(".gz") else open(trace)) if r["GrdX"]]
for r in rows:
    r["s"], r["d"] = int(r["Start (ns)"]), int(r["Duration (ns)"])
rows.sort(key=lambda r: r["s"])
emb = [i for i, r in enumerate(rows) if "embed_rows" in r["Name"]]
assert len(emb) == 117, len(emb)
req = rows[emb[59]:]
# The drafter (EAGLE head) catch-up is interleaved: every 4 target chunks (and at the end) 4 groups of 19 kernels start at a
# concat_v8 kernel (concat, input_norm, 10 gemm/splitk/bias/rope/attn kernels, 1 layer MLP, rmsnorm). Mark those as drafter.
GROUP = 19
mark, left = [], 0
for r in req:
    if "concat_v8" in r["Name"]: left = GROUP
    mark.append(left > 0)
    if left > 0: left -= 1
lm_idx = max(i for i, r in enumerate(req) if "skinny" in r["Name"] and not mark[i] and i < len(req)) if False else None
# target region = non-drafter kernels up to and including the last chunk's lm head (the first skinny kernel after the last chunk's rmsnorm)
last_embed = max(i for i, r in enumerate(req) if "embed_rows" in r["Name"])
lm_idx = next(i for i in range(last_embed, len(req)) if "skinny" in req[i]["Name"])
target = [r for i, r in enumerate(req) if i <= lm_idx and not mark[i]]
tail = [r for i, r in enumerate(req) if i > lm_idx or mark[i]]
def gemm_out(name):
    m = re.search(r"GemmOut\)(\d)", name)
    return int(m.group(1)) if m else None

def role(name, prev):
    if "embed_rows" in name: return "embed"
    if "rmsnorm_kernel" in name: return "norm (rmsnorm)"
    if "gemm_fp8w_kernel" in name:
        o = gemm_out(name)
        if o == 0: return "gemm qkv (kBf16)"
        if o == 1: return "gemm gate+up (kF32)"
        return "gemm o_proj (kResidual)" if prev == "attention" else "gemm down (kResidual)"
    if "rope_split_append" in name: return "rope split + KV append"
    if "prefill_attention_q_kernel" in name: return "attention"
    if "silu_mul_rows" in name: return "silu*up (fp32 gu -> bf16)"
    if "skinny" in name or "argmax" in name: return "lm head + argmax (last chunk)"
    return "other: " + re.sub(r"\(.*", "", name)[-40:]

# walk the target region chunk by chunk
chunks, cur = [], None
prev_core = None
by_role = {}
per_chunk_attn = []
for r in target:
    if "embed_rows" in r["Name"]:
        cur = {"idx": len(chunks), "attn_ns": 0}
        chunks.append(cur)
    ro = role(r["Name"], prev_core)
    if ro in ("attention", "gemm qkv (kBf16)", "gemm gate+up (kF32)", "silu*up (fp32 gu -> bf16)", "gemm o_proj (kResidual)", "gemm down (kResidual)", "rope split + KV append"):
        prev_core = ro if ro in ("attention",) else "other"
    if ro == "attention": cur["attn_ns"] += r["d"]
    # chunk geometry
    c = len(chunks) - 1
    M = min(CHUNK, 29651 - c * CHUNK)
    c0 = c * CHUNK
    g = by_role.setdefault(ro, {"calls": 0, "ns": 0, "flop": 0.0})
    g["calls"] += 1
    g["ns"] += r["d"]
    if ro == "gemm qkv (kBf16)": g["flop"] += 2.0 * M * (HQ + 2 * HK) * D * H
    elif ro == "gemm o_proj (kResidual)": g["flop"] += 2.0 * M * H * (HQ * D)
    elif ro == "gemm gate+up (kF32)": g["flop"] += 2.0 * M * 2 * I * H
    elif ro == "gemm down (kResidual)": g["flop"] += 2.0 * M * H * I
    elif ro == "attention": g["flop"] += 4.0 * HQ * D * (M * c0 + M * (M + 1) / 2.0)

tgt_ns = sum(r["d"] for r in target)
span_ns = target[-1]["s"] + target[-1]["d"] - target[0]["s"]
catch = [r for i, r in enumerate(req) if mark[i]]
decode = [r for i, r in enumerate(req) if i > lm_idx and not mark[i]]
catch_by = {}
for r in catch:
    k = ("drafter attention" if "prefill_attention_q" in r["Name"] else "drafter gemm" if "gemm_fp8w" in r["Name"] else
         "drafter " + re.sub(r"\(.*", "", r["Name"]).split("::")[-1])
    catch_by.setdefault(k, {"calls": 0, "ns": 0})
    catch_by[k]["calls"] += 1; catch_by[k]["ns"] += r["d"]

# wall figures from the engine trace line of request 2
walls = [json.loads(l.split("granite4: req ", 1)[1]) for l in open(err_path) if "granite4: req " in l]
w2 = walls[1]

def fam(ns, flop):
    t = ns / 1e9
    tf = flop / t / 1e12 if flop else None
    return {"time_ms": round(ns / 1e6, 1), "pct_of_target_kernel_time": round(100.0 * ns / tgt_ns, 1),
            "nominal_tflop": round(flop / 1e12, 2) if flop else None,
            "achieved_tflops": round(tf, 1) if tf else None,
            "pct_of_bf16_peak": round(100.0 * tf / bf16_peak, 1) if tf else None,
            "pct_of_fp8_peak": round(100.0 * tf / fp8_peak, 1) if tf else None}

families = {}
for k, g in sorted(by_role.items(), key=lambda kv: -kv[1]["ns"]):
    f = fam(g["ns"], g["flop"]); f["calls"] = g["calls"]; f["mean_us"] = round(g["ns"] / g["calls"] / 1e3, 1)
    families[k] = f
gemm_ns = sum(g["ns"] for k, g in by_role.items() if k.startswith("gemm"))
gemm_flop = sum(g["flop"] for k, g in by_role.items() if k.startswith("gemm"))
out = {
    "schema": "p5-0.window-b.prefill-breakdown.v1",
    "source": {"trace": trace, "method": "nsys 2026.5.2 --trace=cuda, request 2 (cold) of a staging engine, production shape, EAGLE on, max_tokens 8; ncu used only for per-kernel counters (see ncu/)"},
    "peaks_tflops": {"bf16_f32acc_median_of_processes": bf16_peak, "fp8_e4m3_f32acc_median_of_processes": fp8_peak},
    "prompt_tokens": 29651, "chunks": len(chunks),
    "engine_trace_request2": {k: w2.get(k) for k in ("prompt_tokens", "target_prefill_ms", "eagle_catchup_ms", "decode_ms")},
    "target_region": {
        "kernel_count": len(target), "kernel_time_ms": round(tgt_ns / 1e6, 1), "first_to_last_span_ms": round(span_ns / 1e6, 1),
        "kernel_time_over_engine_target_prefill_ms": round(tgt_ns / 1e6 / w2["target_prefill_ms"], 4),
        "span_over_engine_target_prefill_ms": round(span_ns / 1e6 / w2["target_prefill_ms"], 4),
        "unaccounted_ms_vs_engine_wall": round(w2["target_prefill_ms"] - tgt_ns / 1e6, 1),
    },
    "gemm_total": {"time_ms": round(gemm_ns / 1e6, 1), "pct_of_target_kernel_time": round(100.0 * gemm_ns / tgt_ns, 1),
                   "nominal_tflop": round(gemm_flop / 1e12, 2), "achieved_tflops": round(gemm_flop / (gemm_ns / 1e9) / 1e12, 1),
                   "pct_of_bf16_peak": round(100.0 * gemm_flop / (gemm_ns / 1e9) / 1e12 / bf16_peak, 1)},
    "target_families": families,
    "drafter_catchup": {"kernel_time_ms": round(sum(g["ns"] for g in catch_by.values()) / 1e6, 1),
                        "engine_eagle_catchup_ms": w2.get("eagle_catchup_ms"),
                        "by_family": {k: {"calls": v["calls"], "time_ms": round(v["ns"] / 1e6, 1)} for k, v in catch_by.items()}},
    "decode_and_other_after_prefill": {"kernel_count": len(decode), "kernel_time_ms": round(sum(r["d"] for r in decode) / 1e6, 1)},
    "attention_time_by_chunk_ms": {"chunk_0": round(chunks[0]["attn_ns"] / 1e6, 1), "chunk_28": round(chunks[28]["attn_ns"] / 1e6, 1),
                                   "chunk_57": round(chunks[57]["attn_ns"] / 1e6, 1)},
    "notes": ["FLOPs are nominal; attention uses causal key counts and runs on int4/int8 KV tensor-core kernels, so its TFLOP/s is not comparable to the BF16 mma peak",
              "GEMM weights are stored FP8 (gemm_fp8w_kernel) and dequantized in-kernel to BF16 mma operands; production does not use FP8 mma today"],
}
json.dump(out, open(out_path, "w"), indent=1)
print(json.dumps(out, indent=1))
