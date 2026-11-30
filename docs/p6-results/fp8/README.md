# P6 Stage 6: FP8 W8A8 prefill (`G4_PREFILL_FP8`) on long reader prompts
Protocol `docs/p6-protocols/fp8-quality-PROTOCOL-2026-11-30.md` (35b3971, committed before any measurement) and addendum `fp8-quality-ADDENDUM-2026-11-30.md` (086cce3, committed after the host reset and before any fp8 reply was scored). Engine: Granite commit 8e9d307 (P5.1 51015b0 cherry-picked as 7df46f4, plus the three mitigation variants), `git archive` at `/opt/granite4-rtx-4070-ti-super/staging-p6s6-8e9d307` on gremlin-1, `granite4-infer` sha256 c88a27dc...e96c (`raw/w0/binaries.sha256`). Tooling: Bonsai p6-tooling f0250c0, 916b508, d2cd9a8. FP8 was never enabled in production; `/etc/nixos` and the `granite4-rtx` unit were not touched; NixOS generation 811 throughout.

## Result
| item | result |
|---|---|
| Verdict | **Non-inferiority NOT shown (inconclusive).** Under the unchanged rule, 2 of 5 metrics are non-inferior and 3 are "not shown"; none is "inferior". No ship recommendation. |
| Prefill gain, cold 32,768-token prompt (W0, uncapped, 5 rounds x 3 prompts) | 16.3% shorter (16.2 to 16.4): 10,600 ms to 8,871 ms; A/A control -0.01% (-0.09 to +0.06) |
| Prefill gain on the quality requests (266 jobs, 16K to 32K, job-paired engine traces; fp8 under the 250 W cap, bf16 uncapped) | 16.5% shorter (16.3 to 16.7): median 7,027 ms to 5,839 ms |
| Mitigations (kernel gate passed, quality not run per the addendum) | cold 32K gain: PROMOTE=32 12.5% (12.4 to 12.6), DOWN=bf16 11.4% (11.3 to 11.5), GROUP=1 9.5% (9.3 to 9.5) |
| Code | left on branch **p6-fp8**; removed from p6 by revert, so the reviewed merge does not include it |

Quality, fp8 minus bf16 on the same 266 jobs (one call per job, prefix cache off, greedy, `max_tokens` 400; case-cluster 95% interval, and the shared-source interval where it applies; `analysis/quality-sub.json`):

| metric | n | bf16 | fp8 | difference [case interval] | source-cluster interval | margin | verdict |
|---|---|---|---|---|---|---|---|
| contradiction false-positive rate | 73 cases / 104 calls | 0.183 | 0.192 | -0.014 [-0.110, +0.082] | [-0.106, +0.076] | upper ≤ +0.05 | not shown |
| contradiction recall | 49 / 49 | 0.673 | 0.735 | +0.061 [-0.061, +0.184] | [-0.064, +0.200] | lower ≥ -0.05 | not shown |
| risk accuracy | 91 / 113 | 0.265 | 0.327 | +0.059 [-0.035, +0.154] | [-0.034, +0.163] | lower ≥ -0.05 | non-inferior |
| schema first try | 213 / 266 | 0.929 | 0.951 | +0.016 [-0.021, +0.056] | | lower ≥ -0.02 | not shown |
| validated rate | 213 / 266 | 0.549 | 0.560 | +0.013 [-0.045, +0.073] | | lower ≥ -0.05 | non-inferior |

Secondary (no decision, reported as registered): fabricated rate 0.053 to 0.117, difference **+0.067 [+0.020, +0.113]** (case interval excludes 0: more replies with a claim the verifier marks as fabricated under FP8); risk underrate 0.195 to 0.159, -0.055 [-0.159, +0.055]. Byte-identical replies fp8 vs bf16: 72 of 266 (0.27). HTTP errors 0 in both arms; `finish_reason` length 15 (bf16) and 13 (fp8). The point estimates of the main metrics favour fp8 slightly, but the intervals are wider than the margins, as the addendum predicted (section 2). The fabricated-rate increase is the one interval that excludes 0, and it is a secondary metric with no multiplicity correction; it is a reason not to read the main metrics as reassurance.

## Is a longer run justified?
Only if the user wants FP8 for production. The full pre-registered design (1,280 jobs, about 2.7 h of fp8 GPU time at full load) would give interval half-widths of about 0.04 on the false-positive rate and risk accuracy (power 0.70 and 0.64 at the 0.05 margin) and would settle the fabricated-rate signal, which should then be a pre-registered endpoint with its own margin. Given the host reset during the first fp8 attempt, such a run should use the same capped, short-window duty cycle (about 9 windows with cool-downs). Without that, FP8 stays experimental and off.

## Validity and checks
- Kernel validity gate (W0, 16:14 to 16:42 UTC): `granite4-kernel-test` rc 0, 57 bit-identical lines, 0 DIFFERS (flag-off paths unchanged); FP8 and Stage 6 variant GEMM cases at most 3.08e-4 relative RMS against the double-precision host reference (gate 1e-3), quantization tests pass; `granite4-verify-gemv-test` and `granite4-skinny-test` rc 0 (`raw/w0/dev/`). P4: speculative == plain for every arm (none, stack, fp8, fp8-down, fp8-p32, fp8-grp); stack == none (flags off bit-identical); `p4.json` "pass" false only because the FP8 arms differ from the no-flag arm by design. Parity gate with flags off: PASS, 24/24 within 2 ULP, exact top-1 21/24 (`raw/w0/parity/`). The gate's 5-token prompt does not exercise FP8.
- Engagement: the FP8 banner is in all three fp8 parts and absent in bf16. Prompt tokens 16,287 to 32,744 (median 24,526), equal across arms per job; trace-to-record pairing: 0 prompt-token mismatches over 1,280 (bf16) and 349 (fp8) traces.
- Determinism with the cache off: bf16b (132 jobs, another order) equal to bf16 on 132 of 132.
- Prefill-gain caveat: the quality-run gain compares fp8 at a 250 W limit with bf16 at 295 W, so it is a conservative comparison; the uncapped figure is the W0 one.

## Windows (each idle-gated, ended with `granite4-rtx` active, `/health` ok, 0 restore-guard timers)
| window | UTC | content |
|---|---|---|
| W0 | 16:14 to 16:42 | device tests, P4, parity gate, cold 32K e2e (`raw/w0`) |
| W1 | 16:48 to 19:19 | bf16 part 0 (1,012 calls) |
| W2 | 19:23 to 20:37 | bf16 part 1 (to 1,280), bf16b (132), fp8 part 0 (96 calls); **host reset at 20:37** (kernel panic, cause undetermined, `host-stability-2026-11-30.md`); production came back on boot |
| W3 | 21:39 to 21:57 | fp8 part 1, power limit 250 W (restored to 295 W), 129 calls |
| W4 | 22:09 to 22:27 | fp8 part 2, 250 W (restored), subset complete |

Between W3 and W4: 12 minutes of cool-down with production serving. Under the cap: GPU at most 64.2 C, at most 260 W instantaneous (403 samples, `raw/q/gpu-samples.csv`); throttle reason codes 0x4 (software power cap, 333 samples), 0x400 (60, not decoded here), 0x404 (7), idle (2). Kernel log scans after W3 and W4: no Xid, NVRM, MCE, oops or panic (`raw/q/hw-scan-*.txt` empty); none since the reboot.

## Deviations
- The fp8 arm was cut from 1,280 to 266 jobs (addendum): reduced power, one replicate, mitigation and confirmation arms not run. Of the 96 fp8 calls recorded before the reset, the 13 in the subset are used and the other 83 are not analysed.
- Power limit 250 W during W3 and W4 (addendum section 3).
- The full-design analysis (`p6_s6_analyze.py` over all 1,280 jobs) was not run, because the fp8 arm is incomplete.

## Files
`analysis/quality-sub.json` (decision), `analysis/e2e.json` (W0 cold 32K), `analysis/power.json` (section 6 power), `jobs-manifest.json`, `host-stability-2026-11-30.md`, `raw/w0`, `raw/q` (all replies, engine stderr per part, window and power logs), `raw/hostcheck`.
