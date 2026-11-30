"""P5.1 stage 3a tooling: paired improvement statistics, screen/keep rules and the micro/e2e/dev readers on canned inputs."""
from __future__ import annotations
import json
from pathlib import Path
from scripts import p5_1_s3a_analyze as an


def test_boot_median_ci_is_deterministic_and_brackets_median():
    v = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07]
    lo, hi = an.boot_median_ci(v)
    assert (lo, hi) == an.boot_median_ci(v)
    assert lo <= 0.04 <= hi
    s = an.imp_stats(v)
    assert s["n"] == 7 and abs(s["median_imp"] - 0.04) < 1e-12 and s["half_width"] > 0


def test_causal_flops_matches_hand_count():
    # 4 * Hq * d * T(T+1)/2 * layers
    assert an.causal_flops(2, 1, hq=1, d=1) == 4.0 * 3
    assert an.causal_flops(512, 40) == 4.0 * 32 * 128 * (512 * 513 / 2) * 40


def _micro_file(tmp: Path, same_hash: bool = True) -> Path:
    arms = [{"name": n} for n in ("base", "base2", "fast")]
    lines = [json.dumps({"kind": "config", "tokens": 1024, "chunk": 512, "layers": 2, "chunks": 2, "arms": arms})]
    for r in range(15):
        wob = 1.0 + 0.001 * (r % 3)
        for pos, (name, f) in enumerate((("base", 1.0), ("base2", 1.0), ("fast", 0.9))):
            ms = [10.0 * f * wob, 20.0 * f * wob]
            lines.append(json.dumps({"kind": "pass", "round": r, "pos": pos, "arm": name, "chunk_ms": ms, "total_ms": sum(ms)}))
    for n in ("base", "base2", "fast"):
        lines.append(json.dumps({"kind": "hash", "arm": n, "fnv1a": "aa" if (same_hash or n != "fast") else "bb"}))
    p = tmp / "m.jsonl"
    p.write_text("\n".join(lines) + "\n")
    return p


def test_micro_summary_screens_a_real_gain_and_not_the_aa_arm(tmp_path):
    s = an.micro_summary(_micro_file(tmp_path))
    assert s["hash_equal_all_arms"] is True
    assert abs(s["arms"]["fast"]["total"]["median_imp"] - 0.1) < 1e-9
    assert s["arms"]["fast"]["screen_pass"] is True
    assert "screen_pass" not in s["arms"]["base2"]
    assert abs(s["arms"]["base2"]["total"]["median_imp"]) < 1e-9


def test_micro_summary_flags_a_hash_difference(tmp_path):
    s = an.micro_summary(_micro_file(tmp_path, same_hash=False))
    assert s["hash_equal_all_arms"] is False and s["arms"]["fast"]["hash_equal_ref"] is False


def _e2e_dir(tmp: Path, tokens_fast=(1, 2, 3)) -> Path:
    for r in range(7):
        for name, f, tok in (("base", 1.0, (1, 2, 3)), ("base2", 1.0, (1, 2, 3)), ("fast", 0.95, tokens_fast)):
            reqs = [{"idx": 0, "generated": [9], "target_prefill_ms": 5.0, "target_prefix_matched": 0}]
            for i, idx in enumerate((40, 41, 42)):
                reqs.append({"idx": idx, "generated": [tok[i]], "target_prefill_ms": 10000.0 * f * (1 + 0.002 * (r % 2)),
                             "target_prefix_matched": 0})
            (tmp / f"r{r}-{name}.json").write_text(json.dumps({"round": r, "arm": name, "requests": reqs, "rc": 0}))
    return tmp


def test_e2e_keep_rule_needs_threshold_ci_and_equal_tokens(tmp_path):
    s = an.e2e_summary(_e2e_dir(tmp_path))
    assert abs(s["arms"]["fast"]["imp"]["median_imp"] - 0.05) < 1e-9
    assert s["arms"]["fast"]["keep_pass"] is True


def test_e2e_token_difference_blocks_keep(tmp_path):
    s = an.e2e_summary(_e2e_dir(tmp_path, tokens_fast=(1, 2, 4)))
    assert s["arms"]["fast"]["tokens_equal_all_rounds"] is False
    assert s["arms"]["fast"]["keep_pass"] is False


def test_dev_summary_reads_bit_identical_lines(tmp_path):
    (tmp_path / "granite4-kernel-test.exit").write_text("rc=0\n")
    (tmp_path / "granite4-kernel-test.out").write_text("  prefill attention variant [x] v: bit-identical\n" * 3)
    s = an.dev_summary(tmp_path)
    assert s["p1_pass"] is True
    (tmp_path / "granite4-kernel-test.out").write_text("variant: DIFFERS\n")
    assert an.dev_summary(tmp_path)["p1_pass"] is False


def test_e2e_fills_a_raced_trace_from_the_err_log(tmp_path):
    _e2e_dir(tmp_path)
    f = tmp_path / "r0-fast.json"
    d = json.loads(f.read_text())
    d["requests"][1].update({"id": 2, "target_prefill_ms": None, "target_prefix_matched": None})
    f.write_text(json.dumps(d))
    rid = 2
    (tmp_path / "r0-fast.err.log").write_text(
        '1.0 granite4: req {"id":%d,"target_prefill_ms":9500.0,"prompt_tokens":32768,"target_prefix_matched":0}\n' % rid)
    recs = an.read_e2e(tmp_path)
    q = recs[(0, "fast")]["requests"][1]
    assert q["target_prefill_ms"] == 9500.0 and q["target_prefix_matched"] == 0 and q["trace_from_err_log"] is True


def test_p4_and_parity_summaries(tmp_path):
    runs = {k: {"generated": {"30": [1, 2], "40": [3]}} for k in ("default/eagle", "default/plain", "stack/eagle", "stack/plain")}
    (tmp_path / "p4.json").write_text(json.dumps({"runs": runs, "pass": True}))
    s = an.p4_summary(tmp_path)
    assert s["all_equal"] == 1 and s["runs"] == 4 and s["tokens_per_prompt"] == {"30": 2, "40": 1}
    runs["stack/plain"]["generated"]["40"] = [4]
    (tmp_path / "p4.json").write_text(json.dumps({"runs": runs, "pass": False}))
    s = an.p4_summary(tmp_path)
    assert s["all_equal"] == 0 and s["differing_runs"] == ["stack/plain"]
    rep = {"n_ref": 24, "matched": 24, "exact": 21, "misses": [], "ref": [1]}
    for a in ("default", "stack"):
        (tmp_path / f"report-{a}.json").write_text(json.dumps(rep))
        (tmp_path / f"{a}.exit").write_text("rc=0\n")
    p = an.parity_summary(tmp_path)
    assert p["reports_equal"] == 1 and p["arms"]["stack"]["matched"] == 24


def test_p4_vs_stage1(tmp_path):
    (tmp_path / "p4.json").write_text(json.dumps({"runs": {"default/eagle": {"generated": {"30": [1, 2], "40": [3]}}}, "pass": True}))
    iso = tmp_path / "iso"
    iso.mkdir()
    for lab, tok in (("REF-E", [1, 2]), ("REF-P", [1, 9])):
        (iso / f"{lab}.out").write_text('{"ready":true}\n' + json.dumps({"id": 30, "generated": tok}) + "\n" + json.dumps({"id": 40, "generated": [3]}) + "\n")
    r = an.p4_vs_stage1(tmp_path, iso)
    assert r["compared"] == 2 and r["equal"] == 1
