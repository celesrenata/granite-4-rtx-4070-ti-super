"""Evidence post-filter (frontend/evidence_filter.py): the Stage 4d prototype tests on the vendored copy, plus the API wiring (default off)."""
from __future__ import annotations
import json
import pytest
from frontend import config, engine_service, evidence_filter as ef
from tests.test_serving import _FakeTokenizer, _StubEngine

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


# ---------------------------------------------------------------------------
# API wiring
# ---------------------------------------------------------------------------
PROMPT = ("OPERATION: find-contradictions\nSCHEMA_VERSION: 1\nTASK: x\n"
          "<<<EVIDENCE id=p1 path=src/a.ts lines=1-1>>>\nBy default the resume timeout is 3000ms.\n<<<END p1>>>\n"
          "<<<EVIDENCE id=p2 path=docs/a.md lines=1-1>>>\nconst RESUME_TIMEOUT_SECONDS = 3 // seconds\n<<<END p2>>>")
MESSAGES = [{"role": "system", "content": "s"}, {"role": "user", "content": PROMPT}]
FALSE_POSITIVE = '{"findings":[{"claim":"A: 3000 ms; B: 3 s. Different.","anchorIds":["p1","p2"]}],"unknowns":["u"]}'


def test_case_from_messages_parses_operation_and_evidence():
    c = ef.case_from_messages(MESSAGES)
    assert c["operation"] == "find-contradictions"
    assert [(e["id"], e["path"]) for e in c["evidence"]] == [("p1", "src/a.ts"), ("p2", "docs/a.md")]
    assert c["evidence"][0]["text"] == "By default the resume timeout is 3000ms."
    assert ef.case_from_messages([{"role": "user", "content": "hello"}]) is None
    assert ef.case_from_messages("nope") is None


def test_apply_drops_false_positive_and_keeps_other_fields():
    out = json.loads(ef.apply_to_content(MESSAGES, FALSE_POSITIVE, 1))
    assert out == {"findings": [], "unknowns": ["u"]}


def test_apply_returns_same_string_when_nothing_dropped_or_not_applicable():
    keep = '{"findings":[{"claim":"A: 3000 ms; B: 5 s. Different.","anchorIds":["p1","p2"]}],"unknowns":[]}'
    differ = [{"role": "user", "content": PROMPT.replace("= 3 //", "= 5 //")}]
    assert ef.apply_to_content(differ, keep, 1) is keep
    for text in ("not json", '{"findings":"x"}', '{"findings":[]}'):
        assert ef.apply_to_content(MESSAGES, text, 1) is text
    other = [{"role": "user", "content": "OPERATION: summarize\n"}]
    assert ef.apply_to_content(other, FALSE_POSITIVE, 1) is FALSE_POSITIVE


def test_filter_failure_leaves_reply_unchanged(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("filter bug")
    monkeypatch.setattr(ef, "filter_reply", boom)
    assert ef.apply_to_content(MESSAGES, FALSE_POSITIVE, 1) is FALSE_POSITIVE


@pytest.mark.parametrize("value,level", [("", None), ("0", None), ("off", None), ("garbage", None),
                                         ("f0", 0), ("f1", 1), ("1", 1), ("ON", 1)])
def test_config_flag(monkeypatch, value, level):
    monkeypatch.setenv("GRANITE4_EVIDENCE_FILTER", value)
    assert config.evidence_filter_level() == level
    monkeypatch.delenv("GRANITE4_EVIDENCE_FILTER")
    assert config.evidence_filter_level() is None


class _TextTok(_FakeTokenizer):
    def decode(self, ids, *, skip_special_tokens: bool = False) -> str:
        return FALSE_POSITIVE


def _completion(monkeypatch, flag):
    gate = engine_service.GateStatus(passed=True, checkpoint="/tmp/ckpt", checkpoint_sha="x", engine="/tmp/bin", prompt="p",
                                     max_tokens=24, min_match=1.0, matched=24, rate=1.0, utc="t", raw={})
    eng = _StubEngine(gate, [7, 8, 9])
    eng._tok = _TextTok()
    if flag is None:
        monkeypatch.delenv("GRANITE4_EVIDENCE_FILTER", raising=False)
    else:
        monkeypatch.setenv("GRANITE4_EVIDENCE_FILTER", flag)
    body = {"model": "granite-4.2-8b", "messages": MESSAGES}
    return eng.chat_completions(body, "cmpl-local")


def test_default_off_reply_is_byte_identical(monkeypatch):
    resp = _completion(monkeypatch, None)
    assert resp["choices"][0]["message"]["content"] == FALSE_POSITIVE
    assert _completion(monkeypatch, "off")["choices"][0]["message"]["content"] == FALSE_POSITIVE


def test_flag_on_applies_the_filter(monkeypatch):
    content = _completion(monkeypatch, "f1")["choices"][0]["message"]["content"]
    assert json.loads(content) == {"findings": [], "unknowns": ["u"]}
