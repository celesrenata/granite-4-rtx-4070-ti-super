"""P5.1 stage 3b tooling: GEMM micro summary (hash groups by chunk size), e2e keep rule vs bit-identity, memory summary and the scratch arithmetic."""
from __future__ import annotations

import json
from pathlib import Path

from scripts import p5_1_s3b_analyze as an


def _micro(tmp: Path, hashes: dict[str, str]) -> Path:
    arms = [{"name": n, "chunk": c, "fuse": f, "bm": 0, "stages": 0}
            for n, c, f in (("base", 512, 0), ("base2", 512, 0), ("fuse", 512, 1), ("c1024", 1024, 0))]
    lines = [json.dumps({"kind": "config", "tokens": 1024, "layers": 2, "gemm_flops": 1.0e12, "arms": arms})]
    for r in range(15):
        wob = 1.0 + 0.001 * (r % 3)
        for pos, (name, f) in enumerate((("base", 1.0), ("base2", 1.0), ("fuse", 0.9), ("c1024", 0.97))):
            lines.append(json.dumps({"kind": "pass", "round": r, "pos": pos, "arm": name, "chunk_ms": [1.0], "total_ms": 100.0 * f * wob}))
    lines.append(json.dumps({"kind": "breakdown", "arm": "base", "qkv_ms": 1.0, "o_ms": 2.0, "gate_up_silu_ms": 3.0, "down_ms": 4.0}))
    for n, h in hashes.items():
        lines.append(json.dumps({"kind": "hash", "arm": n, "chunk": 512, "fnv1a": h}))
    p = tmp / "m.jsonl"
    p.write_text("\n".join(lines) + "\n")
    return p


def test_micro_screen_efficiency_and_hash_groups(tmp_path):
    same = {"base": "aa", "base2": "aa", "fuse": "aa", "c1024": "cc"}  # another chunk size may hash differently
    s = an.micro_summary(_micro(tmp_path, same))
    assert s["hash_ok_same_chunk_as_ref"] is True
    assert s["arms"]["c1024"]["hash_equal_anchor"] is True and s["arms"]["c1024"]["hash_anchor"] == "c1024"
    assert abs(s["arms"]["fuse"]["total"]["median_imp"] - 0.1) < 1e-9 and s["arms"]["fuse"]["screen_pass"] is True
    assert s["arms"]["fuse"]["median_tflops"] > s["arms"]["base"]["median_tflops"]
    assert abs(s["arms"]["base"]["median_tflops"] - 1.0e12 / (100.0 / 1e3) / 1e12) < 0.2  # ~10 TFLOP/s
    assert s["arms"]["base"]["reaches_80pct_target"] is False
    assert s["breakdown_ms"]["base"]["gate_up_silu_ms"] == 3.0


def test_micro_flags_a_hash_difference_inside_the_reference_chunk(tmp_path):
    s = an.micro_summary(_micro(tmp_path, {"base": "aa", "base2": "aa", "fuse": "bb", "c1024": "cc"}))
    assert s["hash_ok_same_chunk_as_ref"] is False and s["arms"]["fuse"]["hash_equal_anchor"] is False


def _e2e_dir(tmp: Path, tokens_c=(1, 2, 3)) -> Path:
    for r in range(7):
        for name, f, tok in (("default3a", 1.06, (1, 2, 3)), ("base", 1.0, (1, 2, 3)), ("base2", 1.0, (1, 2, 3)), ("c1024", 0.95, tokens_c)):
            reqs = [{"idx": 0, "generated": [9], "target_prefill_ms": 5.0, "target_prefix_matched": 0}]
            for i, idx in enumerate((40, 41, 42)):
                reqs.append({"idx": idx, "generated": [tok[i]], "target_prefill_ms": 10000.0 * f * (1 + 0.002 * (r % 2)), "target_prefix_matched": 0})
            (tmp / f"r{r}-{name}.json").write_text(json.dumps({"round": r, "arm": name, "requests": reqs, "rc": 0}))
    return tmp


def test_e2e_keep_rule_is_separate_from_bit_identity(tmp_path):
    s = an.e2e_summary(_e2e_dir(tmp_path, tokens_c=(1, 2, 4)))
    a = s["arms"]["c1024"]
    assert abs(a["imp"]["median_imp"] - 0.05) < 1e-9
    assert a["keep_rule_pass"] is True and a["bit_identical_tokens"] is False
    assert "keep_pass" not in a
    # the 3a stack against the unflagged engine in the same window
    assert abs(s["ref_vs_default3a"]["median_imp"] - (1 - 1.0 / 1.06)) < 1e-9


def test_scratch_arithmetic_matches_the_engine_row_bytes():
    # (2H + (Hq + 2Hk) d + 2 Hq d + I) bf16 + 2I f32 per row at H 4096, I 12800
    assert an.prefill_row_bytes(False) == (2 * 4096 + 6144 + 8192 + 12800) * 2 + 2 * 12800 * 4
    assert an.prefill_row_bytes(True) == an.prefill_row_bytes(False) - 12800 * 2
    assert abs((an.scratch_mib(512, False) - an.scratch_mib(512, True)) - 512 * 12800 * 2 / 1048576.0) < 1e-9
    # +84.5 MiB per 512 rows over the 12.5 MiB split-K workspace and padding
    assert abs((an.scratch_mib(1024, False) - an.scratch_mib(512, False)) - 84.5) < 0.01
    assert abs((an.scratch_mib(2048, False) - an.scratch_mib(512, False)) - 253.5) < 0.01


def _mem_dir(tmp: Path) -> Path:
    for n in range(3):
        for arm, env, res in (("base", {}, 400 + n), ("alias", {"G4_PREFILL_ALIAS": "1"}, 412 + n)):
            rec = {"launch": n, "arm": arm, "env": env, "smi_used_mib_after_ready": 15000,
                   "ready": {"ready": True, "selfcheck": {"prefill_ok": True, "reserve_mib": res}}}
            (tmp / f"m{n}-{arm}.json").write_text(json.dumps(rec))
    return tmp


def test_mem_summary_checks_the_alias_saving(tmp_path):
    s = an.mem_summary(_mem_dir(tmp_path))
    a = s["arms"]["alias"]
    assert a["reserve_delta_median_mib_vs_ref"] == 12 and a["alias_meets_80pct_of_saving"] is True  # saving 12.5 MiB
    assert s["arms"]["base"]["launches"] == 3 and s["arms"]["base"]["prefill_ok"] is True


def test_ncu_summary_reads_four_gemms(tmp_path):
    hdr = ["Kernel Name", "gpu__time_duration.sum", "launch__registers_per_thread", "launch__grid_size"]
    rows = [hdr, ["", "us", "", ""]] + [[f"void gemm_fp8w_kernel<{k}>(const x)", "100", "128", "512"] for k in range(4)]
    p = tmp_path / "base.csv"
    p.write_text("\n".join(",".join(f'"{c}"' for c in r) for r in rows) + "\n")
    s = an.ncu_summary([f"base={p}"])
    assert list(s["arms"]["base"]) == ["qkv", "o", "gate_up", "down"]
    assert s["arms"]["base"]["gate_up"]["duration_us"] == 100.0


def test_task_summary_wall_and_tasks_per_gpu_hour(tmp_path):
    for r in range(5):
        for name, wall in (("base", 15.0), ("stack", 14.0)):
            reqs = [{"idx": 0, "generated": [9], "wall_s": 3.0, "target_prefill_ms": 190.0, "decode_ms": 10.0}]
            for i, idx in enumerate((40, 41, 42)):
                reqs.append({"idx": idx, "generated": [i], "wall_s": wall + 0.01 * i, "target_prefill_ms": 10000.0, "decode_ms": 4000.0})
            (tmp_path / f"t{r}-{name}.json").write_text(json.dumps({"round": r, "arm": name, "requests": reqs, "rc": 0}))
    s = an.task_summary(tmp_path)
    assert abs(s["arms"]["base"]["tasks_per_gpu_hour"] - 3600 / 15.01) < 1e-6
    assert abs(s["arms"]["stack"]["imp"]["median_imp"] - (1 - 14.01 / 15.01)) < 1e-9
    assert s["arms"]["stack"]["tokens_equal_ref"] is True and s["arms"]["stack"]["tasks_per_gpu_hour_gain_pct"] > 7
