"""P6 stage 5 analysis helpers (scripts/p6_s5_analyze.py)."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

_spec = importlib.util.spec_from_file_location("p6_s5_analyze", Path(__file__).resolve().parent.parent / "scripts" / "p6_s5_analyze.py")
m = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(m)


def doc(t2, pos, rc=0):
    return {"engine_rc": rc, "turn1": {k: [1] for k in t2}, "turn2": t2,
            "traces": {k: {"t1": {}, "t2": {"eagle_resume_position": pos[k], "eagle_written_before": pos[k], "target_prefix_matched": 9}}
                       for k in t2}}


def test_diff_prompts_counts_errors_and_missing():
    a = doc({"0": [1, 2], "1": [3], "2": "error: x"}, {"0": 5, "1": 5, "2": 5})
    b = doc({"0": [1, 2], "1": [4], "2": [1]}, {"0": 5, "1": 5, "2": 5})
    assert m.diff_prompts(a, b, "turn2") == [1, 2]
    assert m.diff_prompts(a, {"turn2": {}}, "turn2") == [0, 1, 2]


def test_relation_table():
    a = doc({"0": [1], "1": [2], "2": [3]}, {"0": 10, "1": 10, "2": 10})
    b = doc({"0": [1], "1": [9], "2": [3]}, {"0": 10, "1": 7, "2": 8})
    r = m.relation(a, b)
    assert r["table"] == {"differ_and_position_differs": 1, "differ_and_position_equal": 0,
                          "equal_and_position_differs": 1, "equal_and_position_equal": 1}


def test_cmd_rc_runs(tmp_path):
    for name in ("S3-ser-E", "C1024-ser-E"):
        (tmp_path / f"{name}.json").write_text(json.dumps(doc({"0": [1]}, {"0": 4})))
    out = tmp_path / "o.json"
    m.cmd_rc(tmp_path, out)
    d = json.loads(out.read_text())
    assert d["comparisons"]["R1 D S3-ser vs C1024-ser E"]["n_differ"] == 0
