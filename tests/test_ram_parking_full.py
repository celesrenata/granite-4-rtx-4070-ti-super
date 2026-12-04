"""Host tests for the full-size (131,072-position) RAM-parking E2E phases: prompt shapes and the queue-timeout analysis."""
from __future__ import annotations

import importlib.util
from pathlib import Path

SPEC = importlib.util.spec_from_file_location(
    "e2e_two_session", Path(__file__).resolve().parent.parent / "scripts" / "ram_parking" / "e2e_two_session.py")
e2e = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(e2e)


def _corpus() -> list[int]:
    return [1000 + (i * 31) % 5000 for i in range(4 * e2e.F_BODY)]


def test_full_prompts_hit_exact_lengths_and_fit_context() -> None:
    convs = e2e.make_full(_corpus())
    outs = [[7] * e2e.F_MAX_TOKENS for _ in range(3)]
    for name in "AB":
        lens = [len(convs[name].prompt(t, outs)) for t in (1, 2, 3)]
        assert lens == list(e2e.F_LENS)
        assert lens[-1] >= 131_000 - e2e.F_MAX_TOKENS
        assert lens[-1] + e2e.F_MAX_TOKENS <= e2e.MAX_CTX
    for name in "CD":
        assert len(convs[name].prompt(1, [])) == e2e.F_LENS[0]


def test_full_prompt_turns_extend_the_previous_prompt_and_tags_differ() -> None:
    convs = e2e.make_full(_corpus())
    outs = [[9] * 40, [8] * 48]          # shorter outputs: the new-token chunk grows to keep the target length
    a1, a2, a3 = (convs["A"].prompt(t, outs) for t in (1, 2, 3))
    assert a2[: len(a1)] == a1 and a2[len(a1): len(a1) + 40] == outs[0]
    assert a3[: len(a2)] == a2 and len(a3) == e2e.F_LENS[2]
    tags = {tuple(c.first[: e2e.TAG_LEN]) for c in convs.values()}
    assert len(tags) == 4


def test_queue_timeout_analysis() -> None:
    ok = e2e.queue_timeout_analysis([100.0, 130.0], 135.0, 900.0, 1.1)
    assert ok["cold_128k_requests_covered"] == 6 and ok["adequate_for_two_sessions"]
    short = e2e.queue_timeout_analysis([500.0, 520.0], 530.0, 900.0)
    assert short["cold_128k_requests_covered"] == 1 and not short["adequate_for_two_sessions"]
