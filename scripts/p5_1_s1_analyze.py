#!/usr/bin/env python3
"""P5.1 Stage 1 raw-result analysis (stdlib only).
  p5_1_s1_analyze.py iso RAW_ISO_DIR OUT.json     greedy-output comparison of the isolation arms (protocol section 2)
  p5_1_s1_analyze.py mem STAGE_DIR OUT.json       reserve per launch and per shape under the worst workload (protocol section 3)
  p5_1_s1_analyze.py fc RAW_FC_DIR OUT.json       fail-closed and self-check device tests (protocol section 4)
  p5_1_s1_analyze.py audit MEMORY.json SITES.txt OUT.json   post-ready growth and the self-check offset (exploratory, section 4 audit)
RAW_ISO_DIR holds LABEL.out (engine stdout, one JSON line per request), LABEL.exit.json. STAGE_DIR holds logs/LABEL.{err,config.json},
raw/mem/LABEL.jsonl and raw/mem/gpu-LABEL.csv (nvidia-smi 200 ms, memory.used column last)."""
from __future__ import annotations
import csv
import datetime as dt
import gzip
import json
import math
import re
import sys
from pathlib import Path

TOTAL_MIB = 16376
RULE_MIB = 512
SELFCHECK_TOL_MIB = 64


def upper95(k: int, n: int) -> float:
    """One-sided 95% upper bound on a rate from k events in n (Clopper-Pearson via bisection; k=0 gives 1-0.05^(1/n), about 3/n)."""
    if n <= 0:
        return 1.0
    if k >= n:
        return 1.0

    def cdf(p: float) -> float:  # P(X <= k | p)
        return sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))

    lo, hi = 0.0, 1.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if cdf(mid) > 0.05:
            lo = mid
        else:
            hi = mid
    return hi


def read_arm(path: Path) -> dict[int, list[int] | str]:
    """id -> generated token ids, or an error string."""
    out: dict[int, list[int] | str] = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            rec = json.loads(line)
        except ValueError:
            continue
        if "id" not in rec:
            continue
        if "generated" in rec:
            out[int(rec["id"])] = [int(x) for x in rec["generated"]]
        else:
            out[int(rec["id"])] = "error: " + str(rec.get("error", rec))[:120]
    return out


def first_diff(a: list[int], b: list[int]) -> int | None:
    for i in range(min(len(a), len(b))):
        if a[i] != b[i]:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def compare(arm: dict, ref: dict, lengths: dict[int, int]) -> dict:
    ids = sorted(set(arm) & set(ref))
    diverged, errors, first = [], [], {}
    for i in ids:
        a, r = arm[i], ref[i]
        if isinstance(a, str) or isinstance(r, str):
            errors.append(i)
            continue
        d = first_diff(a, r)
        if d is not None:
            diverged.append(i)
            first[str(i)] = d
    n = len(ids) - len(errors)
    by_len: dict[str, list[int]] = {}
    for i in ids:
        if i in errors:
            continue
        s = by_len.setdefault(str(lengths.get(i, 0)), [0, 0])
        s[1] += 1
        s[0] += 1 if i in diverged else 0
    return {"compared": n, "diverged": len(diverged), "errors": len(errors), "equal": n - len(diverged),
            "upper95_divergence_rate": round(upper95(len(diverged), n), 4) if n else None,
            "first_diff_min": min(first.values()) if first else None,
            "first_diff_median": sorted(first.values())[len(first) // 2] if first else None,
            "first_diff_max": max(first.values()) if first else None,
            "diverged_ids": diverged, "first_diff_token_index": first,
            "by_length": {k: {"diverged": v[0], "n": v[1]} for k, v in sorted(by_len.items(), key=lambda kv: int(kv[0]))}}


PAIRS = [  # (arm, reference): protocol section 2
    ("NEG-E", "REF-E"), ("MECH-E", "REF-E"), ("PIN-E", "REF-E"), ("MECH-E", "PIN-E"), ("PIN3-E", "REF-E"), ("REF3-E", "REF-E"),
    ("DEF-E", "REF-E"),
    ("NEG-P", "REF-P"), ("MECH-P", "REF-P"), ("PIN-P", "REF-P"), ("MECH-P", "PIN-P"), ("PIN3-P", "REF-P"), ("REF3-P", "REF-P"),
    ("REF-E", "REF-P"), ("NEG-E", "NEG-P"), ("PIN-E", "PIN-P"), ("MECH-E", "MECH-P"), ("PIN3-E", "PIN3-P"), ("REF3-E", "REF3-P"),
]


def iso(raw: Path, out: Path, manifest: Path | None = None) -> dict:
    lengths: dict[int, int] = {}
    if manifest is not None and manifest.exists():
        lengths = {p["idx"]: p["length"] for p in json.loads(manifest.read_text())["prompts"]}
    arms, meta = {}, {}
    for f in sorted(raw.glob("*.out")):
        label = f.stem
        arms[label] = read_arm(f)
        ex = raw / f"{label}.exit.json"
        meta[label] = {"requests_answered": len(arms[label]), "errors": sum(isinstance(v, str) for v in arms[label].values()),
                       **(json.loads(ex.read_text()) if ex.exists() else {})}
    res = {"schema": "p5-1.s1.iso.v1", "arms": meta, "compare": {}}
    for a, r in PAIRS:
        if a in arms and r in arms:
            res["compare"][f"{a}_vs_{r}"] = compare(arms[a], arms[r], lengths)
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def ts(s: str) -> float:
    return dt.datetime.strptime(s, "%Y/%m/%d %H:%M:%S.%f").replace(tzinfo=dt.timezone.utc).timestamp()


def read_csv(path: Path) -> list[tuple[float, int]]:
    rows = []
    gz = path.with_name(path.name + ".gz")
    text = path.read_text() if path.exists() else gzip.open(gz, "rt").read()
    for r in list(csv.reader(text.splitlines()))[1:]:
        try:
            rows.append((ts(r[0]), int(r[-1].replace("MiB", "").strip())))
        except (ValueError, IndexError):
            pass
    return rows


def mem_launch(stage: Path, label: str) -> dict:
    err_lines = (stage / "logs" / f"{label}.err").read_text(errors="replace").splitlines()
    cfg = json.loads((stage / "logs" / f"{label}.config.json").read_text())
    env = dict(e.split("=", 1) for e in cfg["env"] if "=" in e)
    rec: dict = {"sessions": int(env.get("GRANITE4_SESSIONS", 0)), "pool": int(env.get("GRANITE4_KV_POOL_TOKENS", 0)),
                 "max_context": int(env.get("GRANITE4_MAX_CONTEXT", 0)), "split_tps": int(env.get("G4_ATTN_SPLIT_TPS", 0)),
                 "engine_sha256": cfg.get("engine_sha256")}
    stages, selfcheck, ready_t, refused = [], None, None, None
    for line in err_lines:
        m = re.match(r"(\d+\.\d+) (.*)", line)
        if not m:
            continue
        t, body = float(m.group(1)), m.group(2)
        mm = re.search(r"granite4: mem (.+?)\s+used\s+([\d.]+) MiB\s+delta\s+([+-][\d.]+) MiB", body)
        if mm:
            stages.append({"stage": mm.group(1).strip(), "used_mib": float(mm.group(2))})
        sc = re.search(r"granite4: selfcheck (\{.*\})", body)
        if sc:
            selfcheck = json.loads(sc.group(1))
        if "serve ready" in body:
            ready_t = t
        if re.search(r"error|refus|does not fit|below G4_MIN_RESERVE", body, re.I) and ready_t is None and "mem " not in body:
            refused = body.strip()[:240]
    rec["stages"] = stages
    rec["selfcheck"] = selfcheck
    jl = stage / "raw" / "mem" / f"{label}.jsonl"
    recs = [json.loads(x) for x in jl.read_text().splitlines() if x.strip()] if jl.exists() else []
    reqs = [r for r in recs if "wall_s" in r]
    rec["requests"] = len(reqs)
    rec["statuses"] = sorted({str(r["status"]) for r in reqs})
    rec["refused_or_failed_start"] = refused if (not reqs and ready_t is None) else None
    if not reqs:
        rec["reserve_mib"] = None
        return rec
    samples = read_csv(stage / "raw" / "mem" / f"gpu-{label}.csv")
    t_first = float(err_lines[0].split()[0])
    t_last = max(r["epoch_end"] for r in recs if "epoch_end" in r)
    win = [(t, v) for t, v in samples if t_first - 1 <= t <= t_last + 2]
    peak = max(v for _, v in win)
    rec["nvidia_smi_peak_mib"] = peak
    rec["reserve_mib"] = TOTAL_MIB - peak
    rec["meets_512"] = TOTAL_MIB - peak >= RULE_MIB
    if ready_t is not None:
        after = [(t, v) for t, v in win if t >= ready_t]
        at_ready = [v for t, v in win if ready_t - 1 <= t <= ready_t + 1]
        rec["used_at_ready_mib"] = max(at_ready) if at_ready else None
        rec["growth_after_ready_mib"] = (max(v for _, v in after) - max(at_ready)) if after and at_ready else None
        rec["reserve_at_ready_mib"] = TOTAL_MIB - max(at_ready) if at_ready else None
    phases: dict[str, dict] = {}
    for r in reqs:
        if "phase" in r:
            p = phases.setdefault(r["phase"], {"a": r["epoch_start"], "b": r["epoch_end"], "n": 0})
            p["a"], p["b"], p["n"] = min(p["a"], r["epoch_start"]), max(p["b"], r["epoch_end"]), p["n"] + 1
    rec["phases"] = {}
    for k, p in phases.items():
        v = [x for t, x in win if p["a"] - 0.2 <= t <= p["b"] + 0.5]
        rec["phases"][k] = {"requests": p["n"], "peak_mib": max(v) if v else None, "reserve_mib": TOTAL_MIB - max(v) if v else None}
    rec["prompt_tokens"] = sorted({r["usage"]["prompt_tokens"] for r in reqs if r.get("usage") and r["usage"].get("prompt_tokens")})
    if selfcheck and selfcheck.get("reserve_mib") is not None:
        rec["selfcheck_minus_worst_mib"] = round(selfcheck["reserve_mib"] - rec["reserve_mib"], 1)
        # exploratory (not a pre-registered criterion): cudaMemGetInfo excludes part of the card's 16,376 MiB, so its "free" is
        # not in nvidia-smi units; this is the offset between the two views at the moment the engine reported ready
        if rec.get("reserve_at_ready_mib") is not None:
            rec["nvsmi_reserve_at_ready_minus_selfcheck_mib"] = round(rec["reserve_at_ready_mib"] - selfcheck["reserve_mib"], 1)
    return rec


def mem(stage: Path, out: Path) -> dict:
    launches = {}
    for f in sorted((stage / "logs").glob("*.config.json")):
        label = f.name[: -len(".config.json")]
        if (stage / "raw" / "mem" / f"gpu-{label}.csv").exists() or (stage / "raw" / "mem" / f"gpu-{label}.csv.gz").exists():
            launches[label] = mem_launch(stage, label)
    shapes: dict[str, dict] = {}
    for label, r in launches.items():
        shape = label.rsplit("-", 1)[0]
        s = shapes.setdefault(shape, {"sessions": r["sessions"], "pool": r["pool"], "max_context": r["max_context"],
                                      "split_tps": r["split_tps"], "launches": [], "reserves": [], "selfcheck_reserves": []})
        s["launches"].append(label)
        if r.get("reserve_mib") is not None:
            s["reserves"].append(r["reserve_mib"])
        if r.get("selfcheck") and r["selfcheck"].get("reserve_mib") is not None:
            s["selfcheck_reserves"].append(r["selfcheck"]["reserve_mib"])
    for s in shapes.values():
        s["n_launches"] = len(s["launches"])
        s["n_served"] = len(s["reserves"])
        s["reserve_min_mib"] = min(s["reserves"]) if s["reserves"] else None
        s["reserve_max_mib"] = max(s["reserves"]) if s["reserves"] else None
        s["passes"] = bool(s["reserves"]) and s["n_served"] == s["n_launches"] and s["n_served"] >= 3 and s["reserve_min_mib"] >= RULE_MIB
        gaps = [sc - rs for sc, rs in zip(s["selfcheck_reserves"], s["reserves"])]
        s["selfcheck_gap_max_mib"] = max(gaps) if gaps else None
        s["selfcheck_within_tol"] = bool(gaps) and max(gaps) <= SELFCHECK_TOL_MIB and min(gaps) >= 0
    res = {"schema": "p5-1.s1.memory.v1", "total_mib": TOTAL_MIB, "rule_min_reserve_mib": RULE_MIB,
           "selfcheck_tolerance_mib": SELFCHECK_TOL_MIB, "launches": launches, "shapes": shapes}
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def parse_fc(raw: Path, label: str) -> dict:
    txt = (raw / f"{label}.txt").read_text()
    out = (raw / f"{label}.stdout").read_text().splitlines()
    err = (raw / f"{label}.stderr").read_text(errors="replace").splitlines()
    rec: dict = {"exit_code": int(re.search(r"exit_code: (\d+)", txt).group(1)), "wall_s": int(re.search(r"wall_s: (\d+)", txt).group(1))}
    ready = next((l for l in out if l.startswith('{"ready"')), None)
    rec["ready_line_printed"] = ready is not None
    rec["ready_line"] = ready
    rec["ready_has_selfcheck"] = bool(ready and '"selfcheck"' in ready)
    gen = next((json.loads(l) for l in out if l.startswith('{"generated"')), None)
    rec["generated"] = gen["generated"] if gen else None
    sc = next((json.loads(m.group(1)) for l in err for m in [re.search(r"granite4: selfcheck (\{.*\})", l)] if m), None)
    rec["selfcheck"] = sc
    rec["refusal_message"] = next((l for l in err if l.startswith(("startup self-check", "prefill scratch does not fit", "G4_MIN_RESERVE_MIB needs"))), None)
    rec["warning_printed"] = any("WARNING: prefill scratch" in l for l in err)
    return rec


def failclosed(raw: Path, out: Path) -> dict:
    labels = sorted(p.stem for p in raw.glob("*.txt"))
    res = {"schema": "p5-1.s1.failclosed.v1", "tests": {l: parse_fc(raw, l) for l in labels}}
    t = res["tests"]
    res["checks"] = {
        "fc7_ready_line_equals_old_build": t["fc7-flags-unset"]["ready_line"] == t["fc7b-flags-unset-old-build"]["ready_line"],
        "fc7_generated_equals_old_build": t["fc7-flags-unset"]["generated"] == t["fc7b-flags-unset-old-build"]["generated"],
        "fc7_no_selfcheck_key": not t["fc7-flags-unset"]["ready_has_selfcheck"],
        "fc5_generated_equals_fc7": t["fc5-recommended-512"]["generated"] == t["fc7-flags-unset"]["generated"],
    }
    # one session each; fc3 runs the per-position fallback without EAGLE, fc9 the batched path with EAGLE (a different, not a matched, comparison)
    res["checks"]["fc3_selfcheck_ms_over_fc9_selfcheck_ms"] = round(t["fc3-selfcheck-unset-pool162000"]["selfcheck"]["ms"] /
                                                                    t["fc9-production-shape-min256"]["selfcheck"]["ms"], 1)
    api = raw.parent / "api"
    if (api / "req1.http").exists():
        codes = [int(re.search(r"http=(\d+)", (api / f"req{i}.http").read_text()).group(1)) for i in (1, 2)]
        health = [json.loads((api / f"health{i}.json").read_text()) for i in (1, 2)]
        eng = (api / "engine.err").read_text(errors="replace").splitlines()
        res["api_refusal"] = {"request_http_codes": codes, "request_error_codes": [json.loads((api / f"req{i}.json").read_text())["error"]["code"] for i in (1, 2)],
                              "health_status": [h["status"] for h in health], "health_inference": [h["inference"] for h in health],
                              "engine_refusals_logged": sum("startup self-check: reserve" in l for l in eng),
                              "engine_selfchecks_logged": sum("granite4: selfcheck" in l for l in eng)}
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def audit(mem_json: Path, sites: Path, out: Path) -> dict:
    m = json.loads(mem_json.read_text())
    growth = {k: v["growth_after_ready_mib"] for k, v in m["launches"].items() if v.get("growth_after_ready_mib") is not None}
    offs = {k: v["nvsmi_reserve_at_ready_minus_selfcheck_mib"] for k, v in m["launches"].items() if "nvsmi_reserve_at_ready_minus_selfcheck_mib" in v}
    main = {k: v for k, v in growth.items() if not k.startswith("DIAG")}
    r6 = {k: v for k, v in growth.items() if k.startswith("R6-")}
    diag = {k: v for k, v in growth.items() if k.startswith("DIAG")}
    gaps = {k: m["launches"][k]["selfcheck_minus_worst_mib"] for k in main if "selfcheck_minus_worst_mib" in m["launches"][k]}
    # exploratory: the smallest self-check value (cudaMemGetInfo free, MiB) that still leaves 512 MiB at the worst workload in every launch
    need = {k: RULE_MIB - (-gaps[k]) for k in gaps}  # worst = selfcheck - gap(negative) -> selfcheck >= 512 + gap
    lines = [l for l in sites.read_text().splitlines() if l.strip()]
    res = {"schema": "p5-1.s1.audit.v1", "growth_after_ready_mib": growth, "growth_min_mib": min(main.values()), "growth_max_mib": max(main.values()),
           "growth_r6_min_mib": min(r6.values()), "growth_r6_max_mib": max(r6.values()),
           "diag_eager_growth_min_mib": min(diag.values()) if diag else None, "diag_eager_growth_max_mib": max(diag.values()) if diag else None,
           "nvsmi_reserve_at_ready_minus_selfcheck_mib": offs, "offset_min_mib": min(offs.values()), "offset_max_mib": max(offs.values()),
           "selfcheck_minus_worst_mib": gaps, "selfcheck_minus_worst_min_mib": min(gaps.values()), "selfcheck_minus_worst_max_mib": max(gaps.values()),
           "min_selfcheck_for_512_worst_mib": max(need.values()), "cudamalloc_sites_listed": len(lines)}
    out.write_text(json.dumps(res, indent=1) + "\n")
    return res


def main(argv: list[str]) -> int:
    cmd = argv[1] if len(argv) > 1 else ""
    if cmd == "iso" and len(argv) >= 4:
        r = iso(Path(argv[2]), Path(argv[3]), Path(argv[4]) if len(argv) > 4 else None)
        for k, v in r["compare"].items():
            print(f"{k}: compared {v['compared']} diverged {v['diverged']} errors {v['errors']}")
    elif cmd == "mem" and len(argv) >= 4:
        r = mem(Path(argv[2]), Path(argv[3]))
        for k, v in r["shapes"].items():
            print(k, v["sessions"], v["pool"], v["max_context"], "reserves", v["reserves"], "passes", v["passes"])
    elif cmd == "fc" and len(argv) >= 4:
        r = failclosed(Path(argv[2]), Path(argv[3]))
        for k, v in r["tests"].items():
            print(k, "exit", v["exit_code"], "ready", v["ready_line_printed"])
        print(r["checks"])
    elif cmd == "audit" and len(argv) >= 5:
        r = audit(Path(argv[2]), Path(argv[3]), Path(argv[4]))
        print({k: v for k, v in r.items() if not isinstance(v, dict)})
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
