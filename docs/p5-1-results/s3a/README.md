# P5.1 Stage 3a results: prefill attention
Protocol (committed before any measurement, commit 7e89a0f): `docs/p5-1-protocols/s3a-prefill-attention-PROTOCOL-2026-11-29.md`. Report: `docs/p5-1.md`, Stage 3a. Analysis code: `scripts/p5_1_s3a_analyze.py`, `scripts/p5_1_s3a_ncu_summary.py` (tests `tests/test_p5_1_s3a.py`). Host-side drivers and window scripts: `host-scripts/`.
Engine sources: commit 19ebc74 for build `build-s3a` (engine files identical to 90ba2cd, the commit the protocol names; `git diff 90ba2cd 19ebc74 -- engine` is empty) and commit 39aee10 for `build-s3a-final` (contiguous-page fast path and the 16-warp / short-long dispatch removed). Binary sha256 in `raw/binaries.sha256` and `raw/final/binaries.sha256`. Host gremlin-1, NixOS generation 810, RTX 4070 Ti SUPER. Staging dirs only (`/root/p5-1-stage`).
Window W4 (UTC, 2026-11-29): Granite stopped about 11:46 by `host_gpu_session.sh begin` (restore-guard timer armed), restored by `end` at 13:17:21: `/health` ok, `granite4-rtx` active, no `granite-restore-guard` unit or timer. Nothing under `/etc/nixos` touched. Production activation was not done.
## What was run
| part | raw | analysis |
| --- | --- | --- |
| P1 device tests on `build-s3a` (kernel test with the variant bit-identity cases, verify-gemv, skinny) | `raw/dev/` | `analysis/dev.json` |
| micro A/B, identity page table, 15 rounds x 14 arms (A/A `base2`, C1, C2, C3 sweep) | `raw/micro/identity.jsonl` | `analysis/micro-identity.json` |
| micro A/B, shuffled page table, 7 rounds x 7 arms (secondary) | `raw/micro/shuffled.jsonl` | `analysis/micro-shuffled.json` |
| micro marginal stack, 15 rounds x 5 arms (`vec`, `vec` + C3 best arm, `vec` + 16 warps) | `raw/micro/stack.jsonl` | `analysis/micro-stack.json` |
| e2e A/B on `build-s3a`, 7 rounds x 4 arms (`base`, `base2`, `vec`, `c3` = the C3 best arm), 3 cold 32,768-token prompts per launch | `raw/e2e/` (`rN-ARM.json`, `.err.log`) | `analysis/e2e.json` |
| P4 (speculative == plain, default vs stack) and P5 (parity gate, default and stack) on `build-s3a` | `raw/p4/`, `raw/parity/` | `analysis/p4-prerevert.json`, `parity-prerevert.json` |
| ncu, one layer of chunks 14, 28, 57, `base` and the pre-revert `stack` (= `vec` + `c3`) | `raw/ncu/*.csv` | `analysis/ncu.json` |
| FINAL build (`build-s3a-final`): P1 device tests, micro (15 rounds x `base`, `base2`, `vec`), e2e (7 rounds x `base`, `base2`, `vec`), P4, P5, ncu (`base`, `vec`) | `raw/final/` | `analysis/final-*.json` |
`.ncu-rep` files, binaries, weights and prompt token lists are not committed.
## Results (details and tables in `docs/p5-1.md`)
- C1 (contiguous-page fast path): micro -0.02%, fails the screen, reverted. C3 (16-warp blocks and short/long dispatch): best arm +3.99% alone, but -2.1 points on top of C2 and +2.06% end to end (keep threshold 3%), reverted. C2 (16-byte loads, `G4_PREFILL_ATTN_VEC=1`): micro +10.35%, end to end +5.08% of `target_prefill_ms`, kept (flag stays off by default). C4 (K5 repack): not built (rule in protocol section 6).
- Every parity check passed (P1 to P5, P2 hashes, P3 tokens), and the default and `vec` outputs also equal the Stage 1 reference outputs (`analysis/final-p4s1.json`).
## Deviations from the protocol and incidents
1. `host_gpu_session.sh status` and the state part of `begin` failed because `python3` is not on the host PATH (`PY` unset). `begin` still stopped Granite and armed the guard. `host-state-before-w4.json` is therefore written by hand from the read-only check made just before the window (it says so); no `host-state-w4-begin.json` exists. `end` was run with `PY` set and produced `host-state-after-w4.json`.
2. Phase 2 ran twice. Its first run (`raw/raw-w4-phase2-first.log`) did the micro stack run and then failed the e2e step because `python3` was not on the PATH (rc 127, nothing measured); the micro file is from that run. The e2e step was re-run alone with the same commands and a fixed interpreter path (`p5_1_s3a_w4b.sh e2e`, `raw/raw-w4-phase2b.log`). No e2e data from the failed run exists.
3. Trace race: in the driver the first request's per-request trace line had not yet been written when it was read, so `target_prefill_ms` is `null` in the launch record for `r1-c3` request 2. The analysis fills such values from the launch's `.err.log` (the engine's own stderr, written after the engine exits); the record is marked `trace_from_err_log`. This affects only that arm-round and `c3`, which was reverted.
4. The protocol's micro arm list was run exactly. The extra micro arm `vecw16` in the stack run is descriptive. The pre-revert `stack` micro and ncu arm is `vec` + `w16s8@4096` (the C3 arm chosen by the protocol's rule on top of the kept micro stack).
5. After the reverts, the final code was rebuilt, and P1, micro, e2e, P4 and P5 were re-run on it in the same window (`raw/final/`). The pre-revert P4/P5 results (`raw/p4`, `raw/parity`) stay as extra evidence.
6. The e2e 32K prompt is the 32,768-token isolation prompt (idx 40 to 42), not P5.0's 29,651-token document. Absolute times are therefore not comparable with P5.0's 10.02 s kernel time; the micro bench uses 29,651 tokens.
7. The 32K task time and tasks/GPU-h figures in `docs/p5-1.md` are derived by arithmetic from P5.0's measured 32K task, not measured here.
