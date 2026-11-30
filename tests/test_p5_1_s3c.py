"""P5.1 stage 3c tooling: continue/kill decision of the FP8 W8A8 microbenchmark analysis."""
from __future__ import annotations
import json
from pathlib import Path
from scripts import p5_1_s3c_analyze as an
def _bench(tmp: Path, times: dict[str, float], validity: dict[int, tuple[float, float]], err: float = 0.04) -> Path:
    lines = [json.dumps({"kind": "config", "mlp_gemm_flops": 3.7e14, "arms": list(times)})]
    for pr, (g, d) in validity.items():
        lines.append(json.dumps({"kind": "validity", "promo": pr, "gate_up_rel_rms": g, "down_rel_rms": d, "limit": 1e-3}))
        for dist in ("D1", "D2"):
            lines.append(json.dumps({"kind": "error", "promo": pr, "dist": dist, "gate_up_rel_rms": 0.02, "down_rel_rms": 0.02,
                                     "chained_mlp_rel_rms": err}))
    for r in range(20):
        for name, t in times.items():
            lines.append(json.dumps({"kind": "pass", "round": r, "arm": name, "total_ms": t * (1 + 0.001 * (r % 3))}))
    p = tmp / "b.jsonl"
    p.write_text("\n".join(lines) + "\n")
    return p
def test_continue_when_fast_valid_and_accurate(tmp_path):
    t = {"bf16_default": 4200.0, "bf16_bm128": 3900.0, "fp8p1_bm128_st2": 2400.0, "fp8p1_bm128_st3": 2600.0,
         "fp8p2_bm128_st2": 2900.0}
    s = an.micro_summary(_bench(tmp_path, t, {1: (5e-4, 6e-4), 2: (1e-4, 1e-4)}))
    assert s["best_bf16_arm"] == "bf16_bm128" and s["decision_rung"] == 1
    assert s["decision"] == "CONTINUE" and s["per_rung"]["1"]["best_fp8_arm"] == "fp8p1_bm128_st2"
    assert abs(s["per_rung"]["1"]["S_median"] - 3900.0 / 2400.0) < 1e-9
def test_ladder_moves_to_p2_when_p1_fails_validity(tmp_path):
    t = {"bf16_bm128": 3900.0, "fp8p1_bm128_st2": 2400.0, "fp8p2_bm128_st2": 2500.0}
    s = an.micro_summary(_bench(tmp_path, t, {1: (2e-3, 2e-3), 2: (1e-4, 1e-4)}))
    assert s["decision_rung"] == 2 and s["decision"] == "CONTINUE"
def test_kill_on_speed_on_error_and_on_validity(tmp_path):
    slow = {"bf16_bm128": 3900.0, "fp8p1_bm128_st2": 3000.0}  # S = 1.3
    assert an.micro_summary(_bench(tmp_path, slow, {1: (1e-4, 1e-4)}))["decision"] == "KILL"
    fast = {"bf16_bm128": 3900.0, "fp8p1_bm128_st2": 2000.0}
    s = an.micro_summary(_bench(tmp_path, fast, {1: (1e-4, 1e-4)}, err=0.08))
    assert s["decision"] == "KILL" and "error gate" in s["reason"]
    s = an.micro_summary(_bench(tmp_path, fast, {1: (3e-3, 1e-4), 2: (3e-3, 1e-4)}))
    assert s["decision"] == "KILL" and s["decision_rung"] is None
def test_run1_file_without_promotion_is_judged_on_p0(tmp_path):
    t = {"bf16_bm128": 3900.0, "fp8_bm128_st2": 2300.0}
    s = an.micro_summary(_bench(tmp_path, t, {0: (1.2e-3, 3.4e-3)}))
    assert s["decision"] == "KILL" and s["per_rung"]["0"]["S_ge_1_5"] is True and s["per_rung"]["0"]["validity_gate_pass"] is False
