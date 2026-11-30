"""Tests for scripts/p6_stage3_analyze.py (P6 stage 3 helpers)."""
from __future__ import annotations
import json
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import p6_stage3_analyze as s3  # noqa: E402
def test_envdiff_classifies_every_name() -> None:
    a = {"env": {"A": "1", "B": "2", "C": "3"}, "argv": ["x"]}
    b = {"env": {"A": "1", "B": "9", "D": "4"}, "argv": ["x", "y"]}
    d = s3.envdiff(a, b)
    assert d["env"]["same"] == ["A"]
    assert d["env"]["changed"] == {"B": {"a": "2", "b": "9"}}
    assert d["env"]["only_a"] == {"C": "3"} and d["env"]["only_b"] == {"D": "4"}
    assert d["argv"]["equal"] is False
def _write_worst(path: Path, cold: float, cached: float) -> None:
    rows = []
    t = 100.0
    for phase, wall in (("cold3", cold), ("cached3", cached), ("cold3b", cold), ("cold1", 10.0)):
        for i in range(3 if phase != "cold1" else 1):
            rows.append({"phase": phase, "reader": i, "wall_s": wall, "epoch_start": t, "epoch_end": t + wall, "status": 200, "reply_sha256": f"{phase}{i}"})
        t += wall
    for mt in (4, 16):
        rows.append({"phase": "sweep", "sweep_max_tokens": mt, "wall_s": 0.5, "epoch_start": t, "epoch_end": t + 0.5, "status": 200, "reply_sha256": f"s{mt}"})
        t += 0.5
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
def test_worst_baseline_ranges(tmp_path: Path) -> None:
    _write_worst(tmp_path / "BL1.jsonl", 40.0, 6.0)
    _write_worst(tmp_path / "BL2.jsonl", 42.0, 8.0)
    _write_worst(tmp_path / "XW1.jsonl", 38.0, 6.0)
    r = s3.worst(tmp_path, tmp_path / "out.json")
    base = r["live_gen810_baseline"]
    assert base["labels"] == ["BL1", "BL2"]
    assert base["cold3_wall_s"] == {"n": 2, "median": 41.0, "min": 40.0, "max": 42.0}
    assert base["reader_tasks_per_gpu_hour"]["min"] == round(3 / 50.0 * 3600, 2)
    assert base["non_200_total"] == 0
    assert r["exact_copy_cache_on"]["labels"] == ["XW1"]
    assert r["exact_copy_cache_off_diagnostic"]["labels"] == []
    assert json.loads((tmp_path / "out.json").read_text())["schema"] == "p6.stage3.worst.v1"
def test_peers_flags_only_non_local(tmp_path: Path) -> None:
    log = tmp_path / "peers.log"
    log.write_text("t1 none\nt2 127.0.0.1:50000 [::1]:4000\nt3 10.1.1.7:51111\nt4 [::ffff:10.1.1.8]:2222\n")
    r = s3.peers(log, tmp_path / "o.json")
    assert r["samples"] == 4
    assert r["non_local_peers"] == {"10.1.1.7": 1, "::ffff:10.1.1.8": 1}
    assert r["contaminated"] is True
    log.write_text("t1 none\nt2 127.0.0.1:50000\n")
    assert s3.peers(log, tmp_path / "o.json")["contaminated"] is False

def test_baseline_picks_live_arms_only() -> None:
    blk = {"value": 0.7, "ci_low": 0.6, "ci_high": 0.8, "n_cases": 200, "extra": 1}
    unit = {m: dict(blk) for m in ("risk_accuracy", "contradiction_fp_rate", "validated_rate")}
    diag = {"units": {"L2": unit, "X1": unit}}
    r = s3.baseline(diag, {"live_gen810_baseline": {"labels": ["BL1"]}})
    assert list(r["c9_accuracy_live_fresh_process"]) == ["L2"]
    assert r["c9_accuracy_live_fresh_process"]["L2"]["risk_accuracy"] == {"value": 0.7, "ci_low": 0.6, "ci_high": 0.8, "n_cases": 200}
    assert r["worst_workload_live"] == {"labels": ["BL1"]}
