"""P5.1 Stage 4d evidence post-filter: number check, two-span rule, verifier reuse, pass-through, no label access."""
import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import p5_1_evidence_filter as ef  # noqa: E402
def case(a: str, b: str, op: str = "find-contradictions") -> dict:
    # deliberately no `expect` and no `meta`: the filter may read only operation and evidence
    return {"id": "t", "operation": op, "evidence": [{"id": "p1", "path": "src/a.ts", "text": a}, {"id": "p2", "path": "docs/a.md", "text": b}]}
def finding(claim: str = "A: 3000 ms; B: 3 s. Same value.", anchors=("p1", "p2")) -> dict:
    return {"claim": claim, "anchorIds": list(anchors)}
def run(a: str, b: str, level: int = 1, **kw) -> dict:
    return ef.filter_reply(case(a, b), {"findings": [finding(**kw)], "unknowns": []}, level)
def test_unit_conversion_equal_is_dropped():
    r = run("By default the resume timeout is 3000ms.", "const RESUME_TIMEOUT_SECONDS = 3 // seconds")
    assert not r["kept"] and r["dropped"][0][1] == "F1:equal-after-unit-conversion"
def test_unit_conversion_equal_variants():
    for a, b in (("Set the min checkpoint timeout to 30 seconds.", "MIN_CHECKPOINT_TIMEOUT_MS = 30000  // milliseconds"),
                 ("MAX_CHECKPOINT_TIMEOUT_MINUTES: 10  # minutes", "By default the max checkpoint timeout is 600 seconds."),
                 ("Max size 2 MiB.", "MAX_BYTES = 2097152 // bytes"), ("Idle: 2 hours.", "idle is 120 minutes")):
        assert not run(a, b)["kept"], (a, b)
def test_different_values_are_kept():
    for a, b in (("The max wait is 1000ms.", "MAX_WAIT_SECONDS: 10  # seconds"), ("Filename digest: 512 bytes.", "Filename digest: 1024 bytes."),
                 ("Max 10 MiB.", "Max 50 MiB."), ("By default the max is 10 attempts.", "By default the max is 5 attempts.")):
        assert len(run(a, b)["kept"]) == 1, (a, b)
def test_same_value_same_unit_is_dropped_too():
    assert not run("Default max output: 512 bytes.", "By default the default max output is 512 bytes.")["kept"]
def test_incomparable_units_are_kept():
    assert len(run("Timeout is 5 seconds.", "Retries: 5 retries.")["kept"]) == 1
def test_mixed_quantities_keep_when_any_pair_differs():
    r = run("Timeout 30 seconds and 3 retries.", "Timeout 60 seconds and 3 retries.")
    assert len(r["kept"]) == 1
    r = run("Timeout 3000 ms and 3 retries.", "Timeout 3 seconds and 3 retries.")
    assert not r["kept"]
def test_non_numeric_is_kept_when_two_spans_cite():
    assert len(run("Supports OAuth login.", "Supports API-key login.", claim="A supports OAuth, B supports API-key.")["kept"]) == 1
def test_needs_two_distinct_existing_anchors():
    a, b = "Timeout is 3 s.", "Timeout is 5 s."
    assert not run(a, b, anchors=("p1",))["kept"]
    assert not run(a, b, anchors=("p1", "p1"))["kept"]
    assert not run(a, b, anchors=("p1", "zz"))["kept"]
    assert not run(a, b, anchors=())["kept"]
    assert len(run(a, b, anchors=("p2", "p1"))["kept"]) == 1
def test_verifier_problems_drop_the_finding():
    r = run("Timeout is 3 s.", "Timeout is 5 s.", claim="Different values in `getTimeout` (symbol not in the evidence).")
    assert not r["kept"] and r["dropped"][0][1].startswith("F0:verifier:symbol")
    r = run("Timeout is 3 s.", "Timeout is 5 s.", claim="See src/other.ts: different.")
    assert not r["kept"] and r["dropped"][0][1].startswith("F0:verifier:path")
def test_level_zero_does_not_apply_the_number_check():
    assert len(run("Timeout is 3000ms.", "TIMEOUT_SECONDS = 3 // seconds", level=0)["kept"]) == 1
def test_other_operations_and_non_replies_pass_through():
    f = {"findings": [finding()], "unknowns": []}
    c = case("x", "y", op="classify-change-risk")
    assert ef.filter_reply(c, f)["kept"] == f["findings"] and ef.filter_reply(c, f)["applied"] is False
    assert ef.filter_reply(case("a", "b"), None) == {"kept": [], "dropped": [], "applied": False}
def test_empty_findings_stay_empty():
    r = ef.filter_reply(case("a 3 s", "b 5 s"), {"findings": [], "unknowns": []})
    assert r["kept"] == [] and r["dropped"] == []
def test_f2_same_setting_word():
    a, b = "The request timeout is 50ms.", "Set the followup auto approve timeout to 100ms."
    assert len(run(a, b, level=1)["kept"]) == 1
    assert not run(a, b, level=2)["kept"]
    assert len(run("Max window: 1 hours.", "MAX_WINDOW_HOURS = 4  // hours", level=2)["kept"]) == 1
