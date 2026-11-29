"""P5.1 stage 1 tooling: isolation comparison, reserve analysis and the rule-of-three bound on canned inputs."""
from __future__ import annotations
import json
from pathlib import Path
from scripts import p5_1_s1_analyze as an


def test_upper95_rule_of_three():
    assert abs(an.upper95(0, 60) - 0.0487) < 0.001  # about 3/60
    assert an.upper95(60, 60) == 1.0
    assert an.upper95(1, 60) > an.upper95(0, 60)


def test_first_diff():
    assert an.first_diff([1, 2, 3], [1, 2, 3]) is None
    assert an.first_diff([1, 2, 3], [1, 9, 3]) == 1
    assert an.first_diff([1, 2], [1, 2, 3]) == 2


def _write_arm(d: Path, label: str, rows: dict[int, list[int] | str]) -> None:
    lines = ['{"ready":true}']
    for i, v in rows.items():
        lines.append(json.dumps({"id": i, "generated": v} if isinstance(v, list) else {"id": i, "error": v}))
    (d / f"{label}.out").write_text("\n".join(lines) + "\n")
    (d / f"{label}.exit.json").write_text('{"exit_code": 0, "wall_s": 1}')


def test_iso_compare_counts_divergence_and_errors(tmp_path):
    _write_arm(tmp_path, "REF-E", {0: [1, 2], 1: [3, 4], 2: [5, 6]})
    _write_arm(tmp_path, "NEG-E", {0: [1, 2], 1: [3, 9], 2: "boom"})
    _write_arm(tmp_path, "PIN-E", {0: [1, 2], 1: [3, 4], 2: [5, 6]})
    man = tmp_path / "m.json"
    man.write_text(json.dumps({"prompts": [{"idx": i, "length": 1024 * (i + 1)} for i in range(3)]}))
    r = an.iso(tmp_path, tmp_path / "o.json", man)
    neg = r["compare"]["NEG-E_vs_REF-E"]
    assert (neg["compared"], neg["diverged"], neg["errors"]) == (2, 1, 1)
    assert neg["first_diff_token_index"] == {"1": 1}
    assert neg["by_length"]["2048"] == {"diverged": 1, "n": 1}
    pin = r["compare"]["PIN-E_vs_REF-E"]
    assert pin["diverged"] == 0 and pin["compared"] == 3 and pin["upper95_divergence_rate"] > 0.5


def test_mem_reserve_and_shape_pass(tmp_path):
    (tmp_path / "logs").mkdir()
    (tmp_path / "raw" / "mem").mkdir(parents=True)
    for label, peak in (("S-a", 15500), ("S-b", 15800), ("S-c", 15900)):
        cfg = {"env": ["GRANITE4_SESSIONS=3", "GRANITE4_KV_POOL_TOKENS=114688", "GRANITE4_MAX_CONTEXT=65536"], "engine_sha256": "x"}
        (tmp_path / "logs" / f"{label}.config.json").write_text(json.dumps(cfg))
        (tmp_path / "logs" / f"{label}.err").write_text(
            '100.0 granite4: mem warm-up 0  used 15000.0 MiB  delta +1.0 MiB\n'
            '100.5 granite4: selfcheck {"prefill_ok":true,"reserve_mib":900}\n'
            '101.0 granite4: serve ready: 3 session(s)\n')
        rec = {"epoch_start": 105.0, "epoch_end": 110.0, "wall_s": 5.0, "status": 200, "phase": "cold3", "usage": {"prompt_tokens": 29651}}
        (tmp_path / "raw" / "mem" / f"{label}.jsonl").write_text(json.dumps(rec) + "\n")
        rows = ["timestamp, clocks.sm [MHz], temperature.gpu, power.draw [W], memory.used [MiB]"]
        for i, v in enumerate((15000, peak, 15000)):
            rows.append(f"1970/01/01 00:01:{45 + i * 3:02d}.000, 2800 MHz, 50, 200 W, {v} MiB")
        (tmp_path / "raw" / "mem" / f"gpu-{label}.csv").write_text("\n".join(rows) + "\n")
    r = an.mem(tmp_path, tmp_path / "o.json")
    s = r["shapes"]["S"]
    assert s["reserves"] == [876, 576, 476]
    assert s["reserve_min_mib"] == 476 and s["passes"] is False
    assert s["launches"] == ["S-a", "S-b", "S-c"]
    assert r["launches"]["S-a"]["selfcheck_minus_worst_mib"] == 24
    assert r["launches"]["S-a"]["phases"]["cold3"]["reserve_mib"] == 876


def test_failclosed_parse(tmp_path):
    def w(label, exit_code, out, err):
        (tmp_path / f"{label}.txt").write_text(f"env: x\nargs: y\nexit_code: {exit_code}\nwall_s: 3\n")
        (tmp_path / f"{label}.stdout").write_text(out)
        (tmp_path / f"{label}.stderr").write_text(err)
    ready = '{"ready":true,"max_context":1,"sessions":1,"kv_pool_tokens":2,"eagle":true}\n{"generated":[1,2]}\n'
    sc = '{"prefill_ok":true,"tokens":2049,"sessions":1,"eagle":true,"reserve_mib":528,"card_total_mib":15995,"min_reserve_mib":0,"ms":1500}'
    for lab in ("fc7-flags-unset", "fc7b-flags-unset-old-build"):
        w(lab, 0, ready, "")
    w("fc5-recommended-512", 0, ready.replace('"eagle":true}', '"eagle":true,"selfcheck":' + sc + "}"), "granite4: selfcheck " + sc + "\n")
    w("fc3-selfcheck-unset-pool162000", 0, ready, "granite4: selfcheck " + sc.replace("1500", "30000") + "\n")
    w("fc9-production-shape-min256", 1, "", "granite4: selfcheck " + sc.replace("1500", "1500") + "\n")
    r = an.failclosed(tmp_path, tmp_path / "o.json")
    assert r["tests"]["fc5-recommended-512"]["ready_has_selfcheck"] and r["tests"]["fc5-recommended-512"]["selfcheck"]["reserve_mib"] == 528
    assert r["checks"]["fc7_ready_line_equals_old_build"] and r["checks"]["fc7_no_selfcheck_key"]
    assert r["checks"]["fc5_generated_equals_fc7"] and r["checks"]["fc3_selfcheck_ms_over_fc9_selfcheck_ms"] == 20.0


def test_audit_offsets(tmp_path):
    m = {"launches": {"R6-a": {"growth_after_ready_mib": 100, "nvsmi_reserve_at_ready_minus_selfcheck_mib": 377, "selfcheck_minus_worst_mib": -275},
                      "R6-b": {"growth_after_ready_mib": 74, "nvsmi_reserve_at_ready_minus_selfcheck_mib": 375, "selfcheck_minus_worst_mib": -303},
                      "DIAG-eager-a": {"growth_after_ready_mib": 98}}}
    (tmp_path / "m.json").write_text(json.dumps(m))
    (tmp_path / "s.txt").write_text("a\nb\n")
    r = an.audit(tmp_path / "m.json", tmp_path / "s.txt", tmp_path / "o.json")
    assert (r["growth_min_mib"], r["growth_max_mib"]) == (74, 100)
    assert r["min_selfcheck_for_512_worst_mib"] == 512 - 275 and r["cudamalloc_sites_listed"] == 2
    assert r["diag_eager_growth_max_mib"] == 98


# ---- Stage 2 (scheduler) -------------------------------------------------------------------------
from scripts import p5_1_stage2 as s2  # noqa: E402


def _sched(ev, t, ids=None, id_=None):
    d = {"ev": ev, "t_us": int(t * 1e6)}
    if id_ is not None:
        d["id"] = id_
    if ids is not None:
        d["ids"] = ids
    return "123.0 granite4: sched " + json.dumps(d)


def test_parse_sched_and_stall_trial():
    lines = [_sched("dec", 10.0, [1, 2]), _sched("dec", 10.1, [1, 2]), _sched("dec", 10.2, [1, 2]),
             _sched("pf", 10.3, id_=3), _sched("dec", 11.2, [1, 2]), _sched("pf", 11.3, id_=3), _sched("dec", 11.4, [1, 2]),
             "garbage", _sched("pfdone", 11.5, id_=3), _sched("dec", 11.6, [1])]
    ev = s2.parse_sched(lines)
    assert [e["ev"] for e in ev].count("dec") == 6
    r = s2.stall_trial(ev, t_submit=10.25, t_done=11.5)
    assert r["decoders"].keys() == {1, 2}  # both advanced in the second before the submit
    assert abs(r["max_gap_s"] - 1.0) < 1e-6  # 10.2 -> 11.2
    assert r["pf_steps"] == 2
    assert s2.stall_trial(ev, 10.25, 11.5, decoders=[2])["decoders"][2]["finished_before_done"] is True


def test_percentile_and_ratio_intervals():
    assert s2.percentile([1, 2, 3, 4, 5, 6, 7, 8, 9, 10], 0.95) == 10
    assert s2.percentile([5.0], 0.95) == 5.0 and s2.percentile([], 0.5) is None
    r = s2.t_ratio_interval([110, 121, 99, 105, 115, 108], [100, 100, 100, 100, 100, 100])
    assert 1.0 < r["ratio"] < 1.15 and r["lo"] < r["ratio"] < r["hi"] and r["n"] == 6
    same = s2.t_ratio_interval([1.0, 1.0, 1.0], [1.0, 1.0, 1.0])
    assert same["ratio"] == 1.0 and same["lo"] == same["hi"] == 1.0
    a = [[10.0, 12.0], [11.0, 13.0], [10.5, 12.5]]
    b = [[10.0, 12.0], [11.0, 13.0], [10.5, 12.5]]
    p = s2.boot_p95_ratio(a, b, n_boot=500)
    assert p["ratio"] == 1.0 and p["lo"] <= 1.0 <= p["hi"]
    slow = s2.boot_p95_ratio([[x * 2 for x in r] for r in a], b, n_boot=500)
    assert 1.9 < slow["lo"] and slow["hi"] < 2.1


def _rec(arm_key, status=200, sha="x", lat=5.0, rnd=0):
    return {"scenario": "matrix", "key": arm_key, "pass_": 1, "round": rnd, "warmup": False, "readers": 1, "mode": "sync", "reader": 0,
            "status": status, "finish_reason": "stop", "reply_sha256": sha, "wall_s": lat, "epoch_start": 0.0, "epoch_end": lat}


def test_matrix_validation_and_ratios(tmp_path):
    def arm(name, sha_ok, lat):
        recs = []
        for rnd in range(3):
            recs.append(_rec(f"k{rnd}", sha="good" if sha_ok else "bad", lat=lat, rnd=rnd))
            recs.append({"scenario": "matrix", "kind": "round", "pass_": 1, "round": rnd, "warmup": False, "readers": 1, "mode": "sync",
                         "epoch_start": 100.0, "epoch_end": 100.0 + lat})
        (tmp_path / f"{name}-matrix-p1.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    arm("P0", True, 10.0)
    arm("S3", True, 10.0)
    arm("C3", False, 10.0)  # reply differs from the P0 reference: not validated
    res = s2.matrix(tmp_path, tmp_path / "o.json", [("S3", "P0"), ("C3", "P0")])
    assert res["cells"]["S3|n1|sync"]["validated"] == 3 and res["cells"]["C3|n1|sync"]["validated"] == 0
    assert abs(res["cells"]["S3|n1|sync"]["tasks_per_gpu_h_mean"] - 360.0) < 1e-6
    assert res["ratios"]["S3/P0|n1|sync"]["throughput"]["ratio"] == 1.0
    v = s2.verdicts_c({"ratios": {"C3/S3|n2|sync": {"p95": {"hi": 1.05}, "throughput": {"lo": 0.99}},
                                  "C3/P0|n1|sync": {"p95": {"hi": 1.08}, "throughput": {"lo": 1.0}}}})
    assert v["M1 p95 C3/S3 n2 sync"]["pass"] and v["M3 thr C3/S3 n2 sync"]["pass"] and not v["M2 p95 C3/P0 n1 sync"]["pass"]
    assert v["all_pass"] is False
