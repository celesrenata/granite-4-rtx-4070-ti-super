#!/usr/bin/env python3
"""P5.0 window B: per-stage VRAM and reserve per launch. usage: p5_0_mem_summary.py MEMDIR OUT.json
Reads MEMDIR/{M1,M2,M3}.err (G4_MEM_LOG lines, cudaMemGetInfo used MiB), gpu-M*.csv (nvidia-smi memory.used at 200 ms) and raw/*.jsonl
(client request windows). reserve = 16376 MiB (nvidia-smi total) - peak nvidia-smi memory.used over the whole launch."""
import csv, datetime as dt, glob, gzip, json, os, re, sys
TOTAL = 16376
mem, out = sys.argv[1:3]
LAUNCH = {
 "M1": "production shape: sessions 1, pool 147456, max-context 147456, EAGLE on",
 "M4": "production shape again, heavier workload: B5 ctx cells (541/4096/16384/32768 +256 tokens), same-doc questions, cached-25K reply-length sweep up to 256 tokens",
 "M2": "reader profile (TESTED ONLY): sessions 3, pool 114688, max-context 65536, EAGLE on",
 "M3": "reader profile (TESTED ONLY): sessions 3, pool 114688, max-context 65536, EAGLE off",
}
def ts(s): return dt.datetime.strptime(s, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc).timestamp()
res = {"schema": "p5-0.window-b.memory.v1", "total_mib": TOTAL, "rule_min_reserve_mib": 512, "launches": {}}
for L, desc in sorted(LAUNCH.items()):
    stages = []
    for line in open(f"{mem}/{L}.err"):
        m = re.search(r"granite4: mem (.+?)\s+used\s+([\d.]+) MiB\s+delta\s+([+-][\d.]+) MiB", line)
        if m: stages.append({"stage": m.group(1).strip(), "used_mib": float(m.group(2)), "delta_mib": float(m.group(3))})
    samples = []
    for r in list(csv.reader(gzip.open(f"{mem}/gpu-{L}.csv.gz", "rt")))[1:]:
        try: samples.append((ts(r[0]), int(r[4].replace("MiB", "").strip())))
        except Exception: pass
    steps = {}
    for f in sorted(glob.glob(f"{mem}/raw/{L}-*.jsonl")):
        step = os.path.basename(f)[len(L) + 1:-6]
        recs = [r for r in (json.loads(x) for x in open(f) if x.strip()) if "epoch_start" in r and "wall_s" in r]
        a, b = min(r["epoch_start"] for r in recs), max(r["epoch_end"] for r in recs)
        win = [v for t, v in samples if a - 0.2 <= t <= b + 0.5]
        steps[step] = {"requests": len(recs), "wall_s_each": [round(r["wall_s"], 2) for r in recs],
                       "prompt_tokens": sorted({r["usage"]["prompt_tokens"] for r in recs if r.get("usage")}),
                       "completion_tokens": sorted({r["usage"]["completion_tokens"] for r in recs if r.get("usage")}),
                       "statuses": sorted({r["status"] for r in recs}), "peak_mib_nvidia_smi": max(win) if win else None,
                       "reserve_mib": TOTAL - max(win) if win else None}
    # the sampler of M1/M2 kept running after the engine stopped (a pkill in the launch wrapper killed its shell), so the whole-launch
    # window is cut to [first engine log line, last client request end + 2 s]
    t_first = float(open(f"{mem}/{L}.err").readline().split()[0])
    t_last = max(json.loads(x)["epoch_end"] for f in glob.glob(f"{mem}/raw/{L}-*.jsonl") for x in open(f) if '"epoch_end"' in x)
    samples = [(t, v) for t, v in samples if t_first - 1 <= t <= t_last + 2]
    peak = max(v for _, v in samples)
    ready = next(s for s in stages if s["stage"].startswith("warm-up"))
    res["launches"][L] = {"shape": desc, "stages": stages, "nvidia_smi_peak_mib_whole_launch": peak, "reserve_mib_whole_launch": TOTAL - peak,
                          "meets_512_rule": TOTAL - peak >= 512, "steps": steps,
                          "mem_log_last_used_mib": stages[-1]["used_mib"], "mem_log_last_reserve_mib": round(TOTAL - stages[-1]["used_mib"], 1)}
json.dump(res, open(out, "w"), indent=1)
for L, d in res["launches"].items():
    print(L, d["shape"]); print("  peak", d["nvidia_smi_peak_mib_whole_launch"], "reserve", d["reserve_mib_whole_launch"], "rule", d["meets_512_rule"])
    for k, s in d["steps"].items(): print("   ", k, s["peak_mib_nvidia_smi"], s["reserve_mib"], s["statuses"], s["prompt_tokens"], s["completion_tokens"])
