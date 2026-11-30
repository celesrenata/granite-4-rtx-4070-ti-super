# Addendum to the P6 Stage 6 FP8 quality protocol: shortened fp8 arm after the host reset (registered 2026-11-30 UTC)
Committed before any further measurement. It is written after the `bf16` arm (1,280 calls) and the `bf16b` replicate were complete and after the `fp8` arm had recorded 96 calls, but before any fp8 reply was scored or compared with bf16 (no fp8 quality number has been computed). The reason is in `docs/p6-results/fp8/host-stability-2026-11-30.md`: the host reset at 20:37 UTC during the `fp8` arm (kernel panic, cause undetermined). User decision of 2026-11-30: a much shorter fp8 run with a gentler duty cycle. The margins, the intervals and the verdict rule of protocol section 5 are UNCHANGED.

## 1. Reduced request set (fixed by a hash rule)
- Subset: the jobs of `jobs-manifest.json` with `int(sha256("case_id:repeat")[:8], 16) % 5 == 0`: 266 jobs (no contradiction 104 calls over 73 cases, risk 113 calls over 91 cases, contradiction 49 calls over 49 cases), all at 16K, 24K or 32K tokens. The rule was chosen for its duration (about 33 minutes of fp8 time, estimated from the bf16 elapsed times); other moduli considered were 4 (307 jobs, 37.5 min) and 6 (209 jobs, 26 min). No reply was looked at to choose it.
- The fp8 arm runs only these jobs (`p6_s6_run.py --subset-mod 5`, seed 20261201). The 13 subset jobs among the 96 fp8 calls recorded before the reset are kept (the driver skips recorded jobs); their replies are not changed by the power limit (the engine's numerics do not depend on clocks) and were not inspected. The other 83 recorded fp8 calls are outside the subset and are not analysed.
- Comparison: the same 266 jobs from the complete `bf16` arm (paired by job). The order differs from bf16 (the subset is shuffled on its own); with the prefix cache off this does not change replies (bf16b vs bf16: 132 of 132 identical in another order). One replicate. Analysis: Bonsai `benchmarks/p6/p6_s6_sub_analyze.py` (p6-tooling d2cd9a8), which calls the unchanged decision code of `p6_s6_analyze.py`. Prefill gain: job-paired engine `target_prefill_ms`, same rule as section 5 (candidate only with a lower bound of at least 5%).
- Mitigation arms and the confirmation set of protocol section 7 are not run (time box replaced by this addendum).

## 2. Expected precision (same sd as section 6, smaller n)
| metric | calls | SE | interval half-width | power at true diff 0 vs margin | min margin, 80% power |
|---|---|---|---|---|---|
| contradiction false-positive rate | 104 | 0.043 | 0.084 | 0.21 | 0.121 |
| risk accuracy | 113 | 0.050 | 0.098 | 0.17 | 0.139 |
| contradiction recall | 49 | 0.025 | 0.049 | 0.52 | 0.069 |
| schema first try | 266 | 0.011 | 0.022 | 0.45 | 0.031 |
| validated rate | 266 | 0.025 | 0.049 | 0.52 | 0.070 |

With these n the intervals are wider than the margins for the two main metrics. The honest outcomes are therefore: a clear fail ("inferior": the interval lies beyond a margin), or INCONCLUSIVE ("not shown" on at least one metric), which gives no ship recommendation. "Non-inferior" on all five metrics is possible but unlikely even if FP8 has no effect. The margins are not loosened. The report also states whether a full-length run is justified given the result.

## 3. Duty cycle and host safety (deviation from protocol section 4)
- GPU power limit 250 W (85% of the 295 W default) during each fp8 part: the original limit is read and recorded (`raw/q/power.log`), set with `nvidia-smi -pl`, and restored by a trap on every exit path before the window ends (`p6_s6_capped.sh`). Temperature, power, clocks and throttle reasons are sampled every 5 s (`raw/q/gpu-samples.csv`). The quality endpoints do not depend on timing. The prefill gain under the cap is reported as measured under the cap (both relative to an uncapped bf16 arm, so it is a lower-power comparison and is labelled as such; the W0 gain was measured uncapped).
- Windows of at most 17 minutes of calls (CAP_S 1,000 s) plus launch and restore, at least 10 minutes of cool-down with production restored between windows (`/health` ok on :2701, no restore-guard timer), the usual idle gate, no other GPU work or benchmark in parallel.
- Stop rule: on any reset, or any Xid, NVRM error, MCE, kernel oops or panic in the kernel log of a part (`hw-scan-*.txt`, `STOP-hw`), FP8 stops immediately, it is not retried, and FP8 is reported as "not evaluated beyond the partial data". The host is never rebooted by this stage.
