#!/usr/bin/env python3
"""P5.1 Stage 3b raw-result analysis (stdlib only). Protocol: docs/p5-1-protocols/s3b-prefill-gemm-PROTOCOL-2026-11-29.md
  p5_1_s3b_analyze.py micro BENCH.jsonl OUT.json [REF]    paired GEMM micro A/B of granite4-prefill-gemm-bench output (sections 2, 3)
  p5_1_s3b_analyze.py e2e   RAW_DIR OUT.json [REF]        paired end-to-end A/B of r<round>-<arm>.json launch records (sections 2, 3)
  p5_1_s3b_analyze.py breakdown BENCH.jsonl OUT.json [REF] descriptive per-GEMM-group times (--breakdown run)
  p5_1_s3b_analyze.py task  RAW_DIR OUT.json [REF]        measured 32K task (32,768-token prompt + 256 tokens) wall time and tasks/GPU-h
  p5_1_s3b_analyze.py mem   RAW_DIR OUT.json [REF]        self-check reserve per arm from m<n>-<arm>.json records (section 6)
  p5_1_s3b_analyze.py ncu   OUT.json LABEL=RAW.csv ...    descriptive ncu summary of the prefill GEMM kernels (one csv per arm)
  p5_1_s3b_analyze.py dev|p4|p4s1|parity ...              as Stage 3a (scripts/p5_1_s3a_analyze.py)
The statistics are those of Stage 3a (imp = 1 - B/A of paired totals, 95% percentile bootstrap of the median over rounds, 10,000 resamples,
seed 20261130). The decision rules differ: bit-identity is reported separately from the keep rule (protocol section 3)."""
from __future__ import annotations
import csv
import json
import re
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import p5_1_s3a_analyze as s3a  # noqa: E402

PEAK_TFLOPS = s3a.PEAK_TFLOPS
TARGET_PCT = 80.0
H, I, HQ, HK, D, LAYERS = 4096, 12800, 32, 8, 128, 40
SCREEN_MIN, KEEP_MIN = s3a.SCREEN_MIN, s3a.KEEP_MIN


def prefill_row_bytes(alias: bool, h: int = H, i: int = I, hq: int = HQ, hk: int = HK, d: int = D) -> int:
    """forward_gpu.cu prefill_row_bytes: bf16 elements (hidden, normed, qkv, q_rot, attn, act) + the f32 gate|up block."""
    bf16 = 2 * h + (hq + 2 * hk) * d + 2 * hq * d + (0 if alias else i)
    return bf16 * 2 + 2 * i * 4


def scratch_mib(chunk: int, alias: bool) -> float:
    ws = 8 * 64 * 2 * I * 4 // 4  # prefill_gemm_workspace_bytes(64, 2I) / 4
    return (prefill_row_bytes(alias) * chunk + 256 + ws) / 1048576.0


def micro_summary(path: Path, ref: str = "base") -> dict:
    cfg, passes, hashes = s3a.read_micro(path)
    breakdown = {}
    for line in path.read_text().splitlines():
        if line.startswith("{"):
            d = json.loads(line)
            if d["kind"] == "breakdown":
                breakdown[d["arm"]] = {k: v for k, v in d.items() if k not in ("kind", "arm")}
    by: dict[str, dict[int, dict]] = {}
    for p in passes:
        by.setdefault(p["arm"], {})[p["round"]] = p
    arms = {a["name"]: a for a in cfg["arms"]}
    rounds = sorted(by[ref])
    flops = cfg["gemm_flops"]
    out = {"schema": "p5-1.s3b.micro.v1", "source": str(path), "config": cfg, "ref": ref, "hashes": hashes, "arms": {}, "breakdown_ms": breakdown}
    ref_chunk = arms[ref]["chunk"]
    for name, meta in arms.items():
        rs = [r for r in rounds if r in by.get(name, {})]
        tot = [by[name][r]["total_ms"] for r in rs]
        e = {"chunk": meta["chunk"], "fuse": meta.get("fuse", 0), "bm": meta.get("bm", 0), "stages": meta.get("stages", 0), "rounds": len(rs),
             "median_total_ms": statistics.median(tot), "min_total_ms": min(tot), "max_total_ms": max(tot)}
        e["median_tflops"] = flops / (e["median_total_ms"] / 1e3) / 1e12
        e["median_pct_of_bf16_peak"] = 100.0 * e["median_tflops"] / PEAK_TFLOPS
        e["reaches_80pct_target"] = bool(e["median_pct_of_bf16_peak"] >= TARGET_PCT)
        if name != ref:
            e["total"] = s3a.imp_stats([1.0 - by[name][r]["total_ms"] / by[ref][r]["total_ms"] for r in rs])
        # hash: identical to ref for arms of the ref's chunk size; for other chunk sizes it is compared with the first arm of that size
        peers = [n for n, m in arms.items() if m["chunk"] == meta["chunk"]]
        anchor = ref if meta["chunk"] == ref_chunk else peers[0]
        e["hash_anchor"] = anchor
        e["hash_equal_anchor"] = hashes.get(name) == hashes.get(anchor)
        out["arms"][name] = e
    aa = out["arms"].get("base2", {}).get("total")
    out["aa_noise_half_width"] = aa["half_width"] if aa else None
    out["screen_threshold"] = max(SCREEN_MIN, 2 * aa["half_width"]) if aa else None
    for n, e in out["arms"].items():
        if "total" in e and out["screen_threshold"] is not None and n != "base2":
            t = e["total"]
            e["screen_pass"] = bool(t["median_imp"] >= out["screen_threshold"] and t["ci_lo"] > 0)
    out["hash_ok_same_chunk_as_ref"] = bool(all(e["hash_equal_anchor"] for n, e in out["arms"].items() if e["chunk"] == ref_chunk))
    return out


def e2e_summary(raw: Path, ref: str = "base") -> dict:
    out = s3a.e2e_summary(raw, ref)
    out["schema"] = "p5-1.s3b.e2e.v1"
    for a, e in out["arms"].items():
        e["bit_identical_tokens"] = bool(e["tokens_equal_all_rounds"])
        if "imp" in e and a != "base2":
            i = e["imp"]
            # the keep rule on the time alone; bit-identity is classified separately (section 3)
            e["keep_rule_pass"] = bool(i["median_imp"] >= out["keep_threshold"] and i["ci_lo"] > 0 and not e["invalid_prefix_matched"])
            e.pop("keep_pass", None)
    # 3a + 3b in one window: how much faster the reference (3a stack) is than the unflagged engine
    recs = s3a.read_e2e(raw)
    rounds = sorted({r for r, _ in recs})
    if "default3a" in out["arms"]:
        rs = [r for r in rounds if (r, "default3a") in recs and (r, ref) in recs and s3a.launch_prefill(recs[(r, "default3a")]) and s3a.launch_prefill(recs[(r, ref)])]
        if rs:
            out["ref_vs_default3a"] = s3a.imp_stats([1.0 - s3a.launch_prefill(recs[(r, ref)]) / s3a.launch_prefill(recs[(r, "default3a")]) for r in rs])
    return out


def breakdown_summary(path: Path, ref: str = "base") -> dict:
    """Descriptive per-group GPU time of one pass (an event pair around every GEMM group; perturbs timing, not an A/B)."""
    arms = {}
    for line in path.read_text().splitlines():
        if line.startswith("{"):
            d = json.loads(line)
            if d["kind"] == "breakdown":
                arms[d["arm"]] = {k: v for k, v in d.items() if k.endswith("_ms")}
    out = {"schema": "p5-1.s3b.breakdown.v1", "source": str(path), "ref": ref, "arms": {}}
    for a, g in arms.items():
        e = {"groups_ms": g, "total_ms": sum(g.values())}
        if a != ref and ref in arms:
            e["group_imp_pct_vs_ref"] = {k: 100.0 * (1.0 - v / arms[ref][k]) for k, v in g.items()}
        out["arms"][a] = e
    return out


def task_summary(raw: Path, ref: str = "base") -> dict:
    """Measured 32K task (cold 32,768-token prompt + 256 generated tokens, EAGLE k4): per launch the median wall time of the three requests; per arm the
    median over rounds, tasks/GPU-h = 3600 / median wall, paired improvement against the reference arm."""
    recs: dict[tuple[int, str], dict] = {}
    for f in sorted(raw.glob("t*-*.json")):
        if f.name.endswith(".config.json"):
            continue
        d = json.loads(f.read_text())
        recs[(d["round"], d["arm"])] = d
    arms = sorted({a for _, a in recs})
    rounds = sorted({r for r, _ in recs})

    def wall(rec: dict) -> float | None:
        v = [q["wall_s"] for q in rec["requests"] if q["idx"] != 0]
        return statistics.median(v) if v else None

    def field(rec: dict, key: str) -> float | None:
        v = [q[key] for q in rec["requests"] if q["idx"] != 0 and q.get(key) is not None]
        return statistics.median(v) if v else None

    out = {"schema": "p5-1.s3b.task.v1", "source": str(raw), "ref": ref, "arms": {}}
    base_tokens = next(([q["generated"] for q in recs[(r, ref)]["requests"]] for r in rounds if (r, ref) in recs), None)
    for a in arms:
        rs = [r for r in rounds if (r, a) in recs]
        w = [wall(recs[(r, a)]) for r in rs]
        e = {"rounds": len(rs), "median_wall_s": statistics.median(w), "wall_s_by_round": dict(zip(map(str, rs), w)),
             "median_prefill_ms": statistics.median(field(recs[(r, a)], "target_prefill_ms") for r in rs),
             "median_decode_ms": statistics.median(field(recs[(r, a)], "decode_ms") for r in rs),
             "tasks_per_gpu_hour": 3600.0 / statistics.median(w),
             "tokens_equal_ref": all([q["generated"] for q in recs[(r, a)]["requests"]] == base_tokens for r in rs),
             "engine_rc": sorted({recs[(r, a)].get("rc") for r in rs}, key=str)}
        if a != ref:
            both = [r for r in rs if (r, ref) in recs]
            e["imp"] = s3a.imp_stats([1.0 - wall(recs[(r, a)]) / wall(recs[(r, ref)]) for r in both])
            e["tasks_per_gpu_hour_gain_pct"] = 100.0 * (e["tasks_per_gpu_hour"] / (3600.0 / statistics.median(wall(recs[(r, ref)]) for r in both)) - 1.0)
        out["arms"][a] = e
    return out


def mem_summary(raw: Path, ref: str = "base") -> dict:
    by: dict[str, list[dict]] = {}
    for f in sorted(raw.glob("m*-*.json")):
        if f.name.endswith(".config.json"):
            continue
        d = json.loads(f.read_text())
        by.setdefault(d["arm"], []).append(d)
    out = {"schema": "p5-1.s3b.mem.v1", "source": str(raw), "ref": ref, "arms": {}}
    for arm, recs in by.items():
        sc = [r["ready"]["selfcheck"] for r in recs if r.get("ready") and r["ready"].get("selfcheck")]
        env = recs[0]["env"]
        chunk = int(env.get("G4_PREFILL_CHUNK", 512))
        alias = env.get("G4_PREFILL_ALIAS") == "1"
        res = [s["reserve_mib"] for s in sc]
        smi = [r["smi_used_mib_after_ready"] for r in recs if r.get("smi_used_mib_after_ready") is not None]
        out["arms"][arm] = {"launches": len(recs), "ready_ok": sum(1 for r in recs if r.get("ready") and r["ready"].get("ready")),
                            "prefill_ok": all(s["prefill_ok"] for s in sc) if sc else None, "reserve_mib": res,
                            "reserve_median_mib": statistics.median(res) if res else None,
                            "reserve_min_mib": min(res) if res else None, "reserve_max_mib": max(res) if res else None,
                            "smi_used_mib_after_ready": smi, "chunk": chunk, "alias": alias,
                            "scratch_mib_arithmetic": scratch_mib(chunk, alias)}
    r0 = out["arms"].get(ref)
    for arm, e in out["arms"].items():
        e["scratch_delta_mib_vs_ref"] = e["scratch_mib_arithmetic"] - r0["scratch_mib_arithmetic"] if r0 else None
        if r0 and e["reserve_median_mib"] is not None and r0["reserve_median_mib"] is not None:
            e["reserve_delta_median_mib_vs_ref"] = e["reserve_median_mib"] - r0["reserve_median_mib"]
            if e["alias"] and e["chunk"] == 512:
                saving = -e["scratch_delta_mib_vs_ref"]
                e["alias_saving_arithmetic_mib"] = saving
                e["alias_meets_80pct_of_saving"] = bool(e["reserve_delta_median_mib_vs_ref"] >= 0.8 * saving)
    return out


NCU_COLS = {"duration_us": "gpu__time_duration.sum", "registers_per_thread": "launch__registers_per_thread", "grid_blocks": "launch__grid_size",
            "smem_per_block_bytes": "launch__shared_mem_per_block_dynamic", "warps_active_pct": "sm__warps_active.avg.pct_of_peak_sustained_active",
            "tensor_pipe_active_pct": "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed",
            "issue_active_pct": "sm__issue_active.avg.pct_of_peak_sustained_elapsed", "dram_throughput_pct": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
            "l2_hit_pct": "lts__t_sector_hit_rate.pct", "occupancy_limit_registers_blocks": "launch__occupancy_limit_registers",
            "occupancy_limit_smem_blocks": "launch__occupancy_limit_shared_mem"}
GEMM_ORDER = ["qkv", "o", "gate_up", "down"]  # launch order of one layer in the bench (silu is not matched by the -k filter)


def ncu_summary(specs: list[str]) -> dict:
    out = {"schema": "p5-1.s3b.ncu.v1", "tool": "ncu --set full --clock-control none, one layer at M = 512 through granite4-prefill-gemm-bench", "arms": {}}
    for spec in specs:
        label, path = spec.split("=")
        rows = list(csv.reader(open(path)))
        h, units, data = rows[0], rows[1], rows[2:]
        ix = {n: i for i, n in enumerate(h)}
        assert len(data) == len(GEMM_ORDER), f"{path}: {len(data)} kernels"
        ent = {}
        for name, r in zip(GEMM_ORDER, data):
            d = {"kernel": re.sub(r"\(const.*", "", r[ix["Kernel Name"]]).replace("void unnamed>::", "")}
            for k, col in NCU_COLS.items():
                v = r[ix[col]] if col in ix else None
                try:
                    d[k] = float(v.replace(",", "")) if v is not None else None
                except ValueError:
                    d[k] = None
            u = units[ix["gpu__time_duration.sum"]]
            d["duration_us"] = d["duration_us"] * {"us": 1.0, "ms": 1000.0, "ns": 1e-3, "s": 1e6}.get(u, 1.0)
            ent[name] = d
        out["arms"][label] = ent
    return out


def main(argv: list[str]) -> int:
    if len(argv) < 3 or argv[1] not in ("micro", "breakdown", "e2e", "task", "mem", "ncu", "dev", "p4", "p4s1", "parity"):
        print(__doc__)
        return 2
    mode = argv[1]
    if mode == "ncu":
        res, dst = ncu_summary(argv[3:]), Path(argv[2])
    else:
        src, dst = Path(argv[2]), Path(argv[3])
        ref = argv[4] if len(argv) > 4 else "base"
        res = {"micro": lambda: micro_summary(src, ref), "e2e": lambda: e2e_summary(src, ref), "mem": lambda: mem_summary(src, ref), "task": lambda: task_summary(src, ref), "breakdown": lambda: breakdown_summary(src, ref),
               "dev": lambda: s3a.dev_summary(src), "p4": lambda: s3a.p4_summary(src), "parity": lambda: s3a.parity_summary(src),
               "p4s1": lambda: s3a.p4_vs_stage1(src, Path(argv[4]))}[mode]()
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_text(json.dumps(res, indent=1) + "\n")
    print(f"wrote {dst}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
