# P5.0 scope 6: crossed accuracy evaluation (Granite)

Question: why did the frozen B9 confirmatory set (c9, 720 cases, verifier v2) give contradiction false-positive rate 0.408 and risk accuracy 0.777 while the historical Granite golden set reported false positives 0% and risk 100%?

All numbers below come from `analysis/crossed.json` (per-call rows in `analysis/rows-*.jsonl`, raw replies in `raw/`). Scorer = frozen `golden_eval.score_case` + `b6_summary.call_values`; intervals = case-level cluster bootstrap, 10,000 resamples, seed 20261128 (B9 convention). Tooling: Bonsai `benchmarks/p5-0/p5c_accuracy.py`, `p5c_compose.py`, `p5c_tables.py`, `p5c_launch.sh`, `run_window_c.sh`. Nothing was tuned; c9 was used with `--final --protocol` (frozen files verified), the real50 held-out part with `--final --protocol benchmarks/b6/protocol.json`.

## Datasets
- **c9**: frozen B9 confirmatory set, 720 cases (200 contradiction, 120 no-contradiction, 200 risk, 100 abstention, 100 requirement recall). Case-level n for FP = 120 (variants equal 40, diffsubj 40, conv 40), for risk = 200. The shared-source clusters are in `crossed.json` (`subject_cluster_v2`: 93 clusters for FP, 19 risk templates).
- **real50**: the 50 real Menagerie cases (`benchmarks/b4/golden-cases.json`, same prompts as `analysis-template-10`, export-check 0 diffs). 3 no-contradiction cases (ct-3, ct-7, ct-8), 5 true-contradiction cases, 10 risk cases (5 high, 4 low, 1 medium). One case is one cluster.
- **historical golden set**: this IS the real50 cases, but the historical run (Menagerie `granite-analysis-quality.md`, K5:V4 run: FP 0%, risk 100%) is not recoverable per case. The raw replies were never stored in Granite or Bonsai; Menagerie ran its own executor (pairwise votes, validator, risk floor). **Unproven/blocked**: re-running that pipeline needs Menagerie's executor (read-only here). What is reproduced is the same 50 cases and prompts through the Bonsai scorer on today's engines.

## Configurations run (greedy replies from the API, `max_tokens` 400, concurrency 1)
| label | stack | KV | settings | where |
|---|---|---|---|---|
| B9-G / B6-G | production as run on 2026-11-28 (stored raw) | K5:V4 | sessions 1, EAGLE r15long | stored in Bonsai `benchmarks/b9/raw`, `b6/raw` |
| P810live | gen 810 (host reports 810, not 801), live :2701 | K5:V4 | sessions 1, pool 147456 | rerun here, Granite NOT stopped |
| S810ctl | gen 810 engine `v5zd4...`, staging :2711 | K5:V4 | sessions 1, pool 32768 | staging control for the KV change |
| S810bf16 | same, `G4_KV8` unset | bf16 | same | one change vs S810ctl |
| S810int8 | same, `G4_KV8=1` | int8 | same | one change vs S810ctl |
| S801 | gen 801 API + engine `dxrn3...` | K5:V4 | deployed: sessions 3, pool 147456, ctx 131072, r15long | staging |
| S793 | gen 793 API + engine `96vr3...` | K5:V4 | deployed: sessions 3, pool 114688, ctx 65536, EAGLE head r12 | staging (the K5:V4 historical deployment) |

Calls: c9 x3 repeats for P810live and B9, x1 for the staging runs; real50 x6 repeats (B6: x5). n is stated per row. **Repeats are not independent**: with the same request order the reply of a case is a deterministic function of the preceding requests (P810live repeats are identical across the 3 repeats; real50 B6 and P810live replies were byte-identical for all 150 shared (case, repeat) pairs), so the case is the unit and repeats only add calls.

Granite was stopped 2026-11-29T01:22:59Z to 02:42Z (about 80 min, window C) for the five staging configs; restored via `host_gpu_session.sh end`, health ok, restore-guard timer removed (count 0), `system-810-link` unchanged, no `/etc/nixos` change. The script could not write the before/after JSON itself (no `python3` on the host PATH); `host-state-after-c.json` was written afterwards with the store python, and the before-state is the pre-window production state recorded in `logs/window-c.log` and `../a/systemctl-cat-before.txt` (unit unchanged, sessions 1).

## Results

### Per run (v2; value [95% case-level cluster bootstrap]); n = cases / calls

| run | cases | calls | contradiction_fp_rate | contradiction_recall | risk_accuracy | recall | schema_first_try | validated_rate | fabricated_rate |
|---|---|---|---|---|---|---|---|---|---|
| B9-G-c9 | 720 | 2160 | 0.408 [0.325, 0.497] | 0.975 [0.950, 0.995] | 0.777 [0.730, 0.822] | 0.970 [0.930, 1.000] | 0.990 [0.983, 0.996] | 0.842 [0.817, 0.865] | 0.017 [0.009, 0.026] |
| B6-G-real50 | 50 | 250 | 0.000 [0.000, 0.000] | 0.800 [0.400, 1.000] | 0.800 [0.500, 1.000] | 0.879 [0.787, 0.963] | 1.000 [1.000, 1.000] | 0.820 [0.700, 0.920] | 0.000 [0.000, 0.000] |
| P810live-c9 | 720 | 2160 | 0.425 [0.333, 0.517] | 0.980 [0.960, 0.995] | 0.610 [0.545, 0.680] | 0.960 [0.920, 0.990] | 0.988 [0.979, 0.994] | 0.775 [0.744, 0.804] | 0.031 [0.018, 0.043] |
| P810live-real50 | 50 | 300 | 0.000 [0.000, 0.000] | 0.800 [0.400, 1.000] | 0.800 [0.500, 1.000] | 0.879 [0.787, 0.963] | 1.000 [1.000, 1.000] | 0.820 [0.700, 0.920] | 0.000 [0.000, 0.000] |
| S810ctl-c9 | 720 | 720 | 0.417 [0.325, 0.508] | 0.980 [0.960, 0.995] | 0.620 [0.550, 0.685] | 0.990 [0.970, 1.000] | 0.989 [0.981, 0.996] | 0.778 [0.747, 0.807] | 0.042 [0.028, 0.057] |
| S810ctl-real50 | 50 | 300 | 0.000 [0.000, 0.000] | 0.800 [0.400, 1.000] | 0.700 [0.400, 1.000] | 0.842 [0.729, 0.938] | 0.980 [0.940, 1.000] | 0.800 [0.680, 0.900] | 0.000 [0.000, 0.000] |
| S810bf16-c9 | 720 | 720 | 0.408 [0.325, 0.500] | 0.985 [0.965, 1.000] | 0.800 [0.745, 0.855] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.865 [0.840, 0.889] | 0.007 [0.001, 0.014] |
| S810bf16-real50 | 50 | 300 | 0.000 [0.000, 0.000] | 0.800 [0.400, 1.000] | 1.000 [1.000, 1.000] | 0.867 [0.762, 0.954] | 0.980 [0.940, 1.000] | 0.880 [0.780, 0.960] | 0.000 [0.000, 0.000] |
| S810int8-c9 | 720 | 720 | 0.408 [0.325, 0.500] | 0.990 [0.975, 1.000] | 0.835 [0.780, 0.885] | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.878 [0.853, 0.901] | 0.006 [0.001, 0.011] |
| S810int8-real50 | 50 | 300 | 0.000 [0.000, 0.000] | 0.800 [0.400, 1.000] | 0.900 [0.700, 1.000] | 0.892 [0.800, 0.967] | 1.000 [1.000, 1.000] | 0.880 [0.780, 0.960] | 0.000 [0.000, 0.000] |
| S801-c9 | 720 | 720 | 0.433 [0.342, 0.525] | 0.975 [0.950, 0.995] | 0.605 [0.535, 0.670] | 0.960 [0.920, 0.990] | 0.989 [0.981, 0.996] | 0.771 [0.740, 0.801] | 0.031 [0.018, 0.043] |
| S801-real50 | 50 | 300 | 0.000 [0.000, 0.000] | 0.800 [0.400, 1.000] | 0.800 [0.500, 1.000] | 0.879 [0.787, 0.963] | 1.000 [1.000, 1.000] | 0.820 [0.700, 0.920] | 0.000 [0.000, 0.000] |
| S793-c9 | 720 | 720 | 0.517 [0.425, 0.608] | 0.990 [0.975, 1.000] | 0.725 [0.665, 0.785] | 0.910 [0.850, 0.960] | 0.976 [0.964, 0.988] | 0.806 [0.776, 0.835] | 0.011 [0.004, 0.019] |
| S793-real50 | 50 | 300 | 0.000 [0.000, 0.000] | 1.000 [1.000, 1.000] | 0.500 [0.200, 0.800] | 0.892 [0.800, 0.975] | 0.980 [0.940, 1.000] | 0.740 [0.620, 0.860] | 0.040 [0.000, 0.100] |

### Verifier v1 vs v2 on the same replies (paired, per call)

| run | claims flagged v1 | claims flagged v2 | calls whose fabricated flag changed | validated_rate v1 | v2 |
|---|---|---|---|---|---|
| B9-G-c9 | 54 | 54 | 0 | 0.842 | 0.842 |
| B6-G-real50 | 0 | 0 | 0 | 0.820 | 0.820 |
| P810live-c9 | 123 | 123 | 0 | 0.775 | 0.775 |
| P810live-real50 | 0 | 0 | 0 | 0.820 | 0.820 |
| S810ctl-c9 | 54 | 54 | 0 | 0.778 | 0.778 |
| S810ctl-real50 | 0 | 0 | 0 | 0.800 | 0.800 |
| S810bf16-c9 | 7 | 7 | 0 | 0.865 | 0.865 |
| S810bf16-real50 | 6 | 0 | 6 | 0.860 | 0.880 |
| S810int8-c9 | 5 | 5 | 0 | 0.878 | 0.878 |
| S810int8-real50 | 6 | 0 | 6 | 0.860 | 0.880 |
| S801-c9 | 41 | 41 | 0 | 0.771 | 0.771 |
| S801-real50 | 0 | 0 | 0 | 0.820 | 0.820 |
| S793-c9 | 15 | 15 | 0 | 0.806 | 0.806 |
| S793-real50 | 18 | 12 | 6 | 0.720 | 0.740 |

### Paired differences a minus b over shared cases (mean of per-case differences; bootstrap over cases)

| comparison | shared cases | contradiction_fp_rate | contradiction_recall | risk_accuracy | recall | validated_rate |
|---|---|---|---|---|---|---|
| retest_c9: P810live minus B-era stored | 200 (FP n=120, risk n=200) | +0.017 [-0.047, +0.078] | +0.005 [-0.010, +0.020] | -0.167 [-0.235, -0.097] | -0.010 [-0.060, +0.040] | -0.067 [-0.094, -0.040] |
| staging_control_c9: S810ctl minus P810live (pool/sessions/launch) | 200 (FP n=120, risk n=200) | -0.008 [-0.042, +0.025] | +0.000 [-0.015, +0.015] | +0.010 [-0.055, +0.075] | +0.030 [-0.010, +0.080] | +0.003 [-0.018, +0.025] |
| kv_c9: bf16 minus K5:V4 (S810) | 200 (FP n=120, risk n=200) | -0.008 [-0.050, +0.033] | +0.005 [+0.000, +0.015] | +0.180 [+0.110, +0.250] | +0.010 [+0.000, +0.030] | +0.087 [+0.062, +0.114] |
| kv_c9: int8 minus K5:V4 (S810) | 200 (FP n=120, risk n=200) | -0.008 [-0.050, +0.033] | +0.010 [+0.000, +0.025] | +0.215 [+0.140, +0.290] | +0.010 [+0.000, +0.030] | +0.100 [+0.074, +0.126] |
| kv_c9: bf16 minus int8 (S810) | 200 (FP n=120, risk n=200) | +0.000 [+0.000, +0.000] | -0.005 [-0.015, +0.000] | -0.035 [-0.065, -0.010] | +0.000 [+0.000, +0.000] | -0.013 [-0.022, -0.004] |
| engine_c9: gen801 minus gen810 (deployed settings) | 200 (FP n=120, risk n=200) | +0.008 [-0.025, +0.042] | -0.005 [-0.015, +0.000] | -0.005 [-0.025, +0.015] | +0.000 [+0.000, +0.000] | -0.004 [-0.014, +0.004] |
| engine_c9: gen793 minus gen810 (deployed settings) | 200 (FP n=120, risk n=200) | +0.092 [+0.008, +0.175] | +0.010 [+0.000, +0.025] | +0.115 [+0.030, +0.200] | -0.050 [-0.120, +0.020] | +0.031 [-0.003, +0.062] |
| engine_c9: gen793 minus gen801 | 200 (FP n=120, risk n=200) | +0.083 [+0.008, +0.167] | +0.015 [+0.000, +0.035] | +0.120 [+0.035, +0.205] | -0.050 [-0.120, +0.020] | +0.035 [+0.003, +0.067] |
| retest_real50: P810live minus B-era stored | 10 (FP n=3, risk n=10) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| staging_control_real50: S810ctl minus P810live (pool/sessions/launch) | 10 (FP n=3, risk n=10) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | -0.100 [-0.400, +0.200] | -0.037 [-0.113, +0.025] | -0.020 [-0.100, +0.060] |
| kv_real50: bf16 minus K5:V4 (S810) | 10 (FP n=3, risk n=10) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.300 [+0.000, +0.600] | +0.025 [-0.058, +0.117] | +0.080 [-0.020, +0.180] |
| kv_real50: int8 minus K5:V4 (S810) | 10 (FP n=3, risk n=10) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.200 [-0.200, +0.600] | +0.050 [-0.008, +0.125] | +0.080 [-0.020, +0.200] |
| kv_real50: bf16 minus int8 (S810) | 10 (FP n=3, risk n=10) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.100 [+0.000, +0.300] | -0.025 [-0.075, +0.000] | +0.000 [-0.060, +0.060] |
| engine_real50: gen801 minus gen810 (deployed settings) | 10 (FP n=3, risk n=10) | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| engine_real50: gen793 minus gen810 (deployed settings) | 10 (FP n=3, risk n=10) | +0.000 [+0.000, +0.000] | +0.200 [+0.000, +0.600] | -0.300 [-0.800, +0.200] | +0.013 [-0.062, +0.092] | -0.080 [-0.220, +0.040] |
| engine_real50: gen793 minus gen801 | 10 (FP n=3, risk n=10) | +0.000 [+0.000, +0.000] | +0.200 [+0.000, +0.600] | -0.300 [-0.800, +0.200] | +0.013 [-0.062, +0.092] | -0.080 [-0.220, +0.040] |

### Dataset effect, same configuration (c9 minus real50; independent case-level bootstrap)

| configuration | cases c9 / real50 (FP) | contradiction_fp_rate | contradiction_recall | risk_accuracy | recall | validated_rate |
|---|---|---|---|---|---|---|
| dataset: c9 minus real50 (P810live) | 120 / 3 | +0.425 [+0.342, +0.508] | +0.180 [-0.035, +0.585] | -0.190 [-0.415, +0.085] | +0.081 [-0.008, +0.184] | -0.045 [-0.150, +0.072] |
| dataset: c9 minus real50 (S810ctl) | 120 / 3 | +0.417 [+0.333, +0.500] | +0.180 [-0.035, +0.585] | -0.080 [-0.355, +0.230] | +0.148 [+0.050, +0.262] | -0.022 [-0.129, +0.101] |
| dataset: c9 minus real50 (S810bf16) | 120 / 3 | +0.408 [+0.317, +0.500] | +0.185 [-0.030, +0.590] | -0.200 [-0.255, -0.145] | +0.133 [+0.046, +0.238] | -0.015 [-0.102, +0.085] |
| dataset: c9 minus real50 (S810int8) | 120 / 3 | +0.408 [+0.317, +0.500] | +0.190 [-0.020, +0.595] | -0.065 [-0.205, +0.150] | +0.108 [+0.033, +0.200] | -0.002 [-0.088, +0.097] |
| dataset: c9 minus real50 (S801) | 120 / 3 | +0.433 [+0.342, +0.517] | +0.175 [-0.040, +0.580] | -0.195 [-0.420, +0.085] | +0.081 [-0.008, +0.184] | -0.049 [-0.153, +0.068] |
| dataset: c9 minus real50 (S793) | 120 / 3 | +0.517 [+0.425, +0.608] | -0.010 [-0.025, +0.000] | +0.225 [-0.090, +0.545] | +0.018 [-0.082, +0.128] | +0.066 [-0.055, +0.194] |

## Findings by factor (what the numbers above support)

**Reproduction first.** Rescoring the stored B9 replies (`B9-G-c9`) gives schema 0.990, contradiction recall 0.975, FP 0.408, risk 0.777, recall 0.970, validated 0.842, as published.

**Verifier version (v1 vs v2): does not explain the gap.** Contradiction FP, contradiction recall, risk accuracy, recall and schema do not read the verifier (asserted per call in `p5c_accuracy.py`); only `fabricated_rate` and `validated_rate` do. On the same stored replies v1 and v2 flag the same claims in every c9 run (0 calls change; 54 claims in B9, 123 in P810live, 41 in S801). They differ only on 6 claims in each of S810bf16-real50, S810int8-real50 and S793-real50 (validated 0.86 vs 0.88, 0.86 vs 0.88, 0.72 vs 0.74). Flagged claims in the new runs (123 in P810live vs 54 in B9) are not adjudicated; the B9 adjudication does not cover them.

**Dataset: explains the false-positive gap, supported.** On every configuration the real50 FP is 0 of 3 cases (18 calls) and c9 FP is 0.408 to 0.517; c9 minus real50 = +0.408 to +0.517, lower bounds +0.32 to +0.43 (independent case-level bootstrap, 120 vs 3 cases; the real50 interval is degenerate because 3 cases never flag, so read the next line). In c9 the FP is concentrated in variants real50 does not contain: unit-conversion-equal pairs (`conv`: 0.825 to 1.000), then different-subject pairs (`diffsubj`: 0.225 to 0.45), equal pairs (`equal`: 0 to 0.275). The real50 negatives (ct-3, ct-7, ct-8) are different-subject statements. If they were drawn from c9 `diffsubj`, three never-flagged cases would be expected with probability 0.47 (P810live; `compose-*.json`), so 0% on 3 cases is not evidence of a low FP rate. Menagerie's own record says the prompt (template-10, pairwise) was tuned against these same 50 cases (FP 55.6% to 0%, `granite-analysis-quality.md`), so the real50 FP is in-sample; c9 is the frozen out-of-sample set. That tuning claim is documented there, not retested here.

**Risk accuracy gap: three separable contributions, one unexplained.**
- *KV format, supported (c9, n=200 risk cases, 19 templates):* bf16 minus K5:V4 +0.180 [+0.110, +0.250], int8 minus K5:V4 +0.215 [+0.140, +0.290] on the same engine, pool and launch (S810). On real50 (10 risk cases): bf16 1.000, int8 0.900, K5:V4 0.700 (bf16 minus K5:V4 +0.30 [0.00, +0.60]). bf16 reproduces the historical 100% on real50; K5:V4 does not. Contradiction FP does not move with KV format (bf16 minus K5:V4 -0.008 [-0.050, +0.033]). bf16 vs int8: -0.035 [-0.065, -0.010], small.
- *Dataset composition, consistent:* c9 risk by label under K5:V4 is high 0.69, low 0.67, medium 0.48; re-weighted to the real50 label mix (5 high, 4 low, 1 medium) it is 0.658 [0.58, 0.73] (P810live) against 0.80 observed on the 10 real50 risk cases (interval 0.5 to 1.0). Under bf16 the re-weighted value is 0.934 against 1.0 observed. Descriptive, post-hoc.
- *Unexplained run-to-run drift, unproven:* the same K5:V4 gen-810 stack scored risk 0.777 in B9 (stored) and 0.610 in the P5.0 rerun (paired -0.167 [-0.235, -0.097], 200 cases, validated -0.067 [-0.094, -0.040]), while S810ctl (staging, 1 repeat) agrees with the rerun (+0.010 [-0.055, +0.075]). FP and contradiction recall did not move (+0.017 [-0.047, +0.078], +0.005 [-0.010, +0.020]). I could not recreate the B9-time state, so the cause is not identified. This drift is as large as the KV effect, so a single run of one configuration should not be quoted as that configuration's accuracy.

**Engine generation: no difference between 801 and 810; 793 is a bundle, not isolated.** gen 801 minus gen 810 (deployed settings, c9): FP +0.008 [-0.025, +0.042], risk -0.005 [-0.025, +0.015], recall 0.000. gen 793 minus gen 810: FP +0.092 [+0.008, +0.175], risk +0.115 [+0.030, +0.200], schema 0.976 vs 0.988, recall -0.050 [-0.120, +0.020]. The 793 run also changes the API build, the EAGLE head (r12 vs r15long), sessions (3) and pool, so the binary alone is not separated (unproven which part moves it). It did not reproduce the historical K5:V4 result on real50 either: FP 0 of 3, risk 0.50 [0.20, 0.80] on 10 cases. The historical 100% was measured through Menagerie's executor (risk floor, validator, retry) and could not be re-run (blocked, Menagerie read-only).

**Prompt: not varied in this step.** Every run uses the same exported `analysis-template-10` messages, so no prompt effect is measured. The only evidence is Menagerie's documented template-8 to 10 change (above). Whether a pairwise 3-vote prompt on c9 would also give low FP is untested.

## Not reproducible / blocked
- Historical per-call replies of the K5:V4 golden run (Menagerie harness): not stored; the Menagerie executor pipeline (pairwise votes, risk floor, validator) was not re-run (Menagerie is read-only). Only same cases, same template, Bonsai scorer.
- Earlier generation "801" as production: the host runs 810; the 801 stack was run from the store (S801, deployed 801 settings) and matches 810.
- bf16/int8 KV at the production pool (147456 positions) does not fit 16 GiB; they were run at pool 32768 against a K5:V4 control at the same pool (S810ctl, within +/-0.03 FP and +0.01 risk of the live run).
- B9-time engine state (cause of the 0.777 vs 0.610 risk difference): unproven.
- Staging c9 runs have 1 repeat (n=720 calls); live reruns have 3. Real50 has 3 FP cases and 10 risk cases, so its intervals are wide or degenerate; no universal accuracy is claimed.
