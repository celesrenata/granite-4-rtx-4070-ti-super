"""P5.0 tooling: trace-line parser and stall-gap math on canned lines."""
from __future__ import annotations

import json

from scripts import p5_0_stall, p5_0_trace

ROUND1 = 'granite4: round {"id":7,"round":1,"proposed":8,"depth":4,"accepted":2,"committed":3}'
ROUND2 = 'granite4: round {"id":7,"round":2,"proposed":8,"depth":4,"accepted":4,"committed":5}'
REQ = ('Nov 28 host granite4-infer[1]: granite4: req {"id":7,"prompt_tokens":100,'
       '"eagle_rounds":2,"eagle_proposed":16,"eagle_accepted":6,"eagle_committed":8}')


def test_join_requests_attaches_rounds_and_ratios():
    recs = p5_0_trace.join_requests(["noise", ROUND1, ROUND2, REQ, "granite4: mem x"])
    assert len(recs) == 1
    r = recs[0]
    assert [x["accepted"] for x in r["rounds"]] == [2, 4]
    assert r["accept_per_draft_token"] == 6 / 16
    assert r["accept_per_round"] == 3.0
    assert r["committed_per_round"] == 4.0


def test_request_without_rounds_has_no_ratios():
    line = 'granite4: req {"id":1,"eagle_rounds":0,"eagle_proposed":0,"eagle_accepted":0}'
    (r,) = p5_0_trace.join_requests([line])
    assert r["accept_per_round"] is None and r["accept_per_draft_token"] is None


def test_bad_json_is_skipped():
    assert p5_0_trace.join_requests(['granite4: req {"id":'] ) == []
    json.dumps(p5_0_trace.join_requests([REQ]))


def test_stall_gaps_bucketed():
    times = [0.0, 0.1, 0.2, 5.2, 5.3]
    assert [round(g, 1) for g in p5_0_stall.gaps(times)] == [0.1, 0.1, 5.0, 0.1]
    s = p5_0_stall.summarize(times, t_submit=0.15, t_done=5.2)
    assert s["before"]["n"] == 1 and s["during"]["n"] == 2 and s["after"]["n"] == 1
    assert round(s["during"]["max"], 1) == 5.0
