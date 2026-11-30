# P5.1 Stage 4c results: prompt variants against unit-conversion false positives (DEV split only)
Protocol (committed before the window): `docs/p5-1-protocols/s4c-unit-conversion-PROTOCOL-2026-11-29.md`, split `s4c-split-2026-11-29.json` (sha256 in the protocol). Report: `docs/p5-1.md`, Stage 4c. Analysis: Bonsai `benchmarks/p5-1/p5_1_s4c_analyze.py dev raw-dev analysis/dev.json` (commit 2b284a6 plus the commit that names it in the git log of this directory); host scripts in `host-scripts/`.
Host gremlin-1, generation 810, Stage 3c build `build-s3c3` with the kept stack flags at the production shape (1 session, pool 147,456, K5:V4, EAGLE r15long k4). Window W8a 2026-11-30 03:21 to 04:12 UTC (`raw-dev`): three fresh launches, five variants each over the 223 DEV `find-contradictions` cases (3,345 calls, 0 http errors). After the window `:2701/health` returned ok, `granite4-rtx` was active, the guard-timer count was 0. Nothing under `/etc/nixos` was touched. The HELD-OUT ids were never copied to the host and no HELD-OUT case was run.
## Result
No variant met the registered DEV bar, so no variant was selected and the HELD-OUT confirmation window (W8b) was **not run**. The held-out split is untouched.
| variant | `conv` false-positive rate (27 cases) | all no-contradiction (85 cases) | `diffsubj` (29) | `equal` (29) | contradiction recall (138) | first-try schema |
| --- | --- | --- | --- | --- | --- | --- |
| V0 frozen prompt | 0.877 [0.741, 0.988] | 0.400 | 0.287 | 0.069 | 0.966 | 0.991 |
| V1 rule sentence | 0.938 [0.840, 1.000] | 0.455 | 0.437 | 0.023 | 0.973 | 0.994 |
| V2 two examples | 0.938 [0.889, 0.988] | 0.361 | 0.172 | 0.011 | 0.978 | 0.994 |
| V3 V1 + V2 | 0.926 [0.815, 1.000] | 0.404 | 0.322 | 0.000 | 0.978 | 0.991 |
| V4 decision-first | 0.975 [0.926, 1.000] | 0.565 | 0.747 | 0.000 | 0.981 | 0.991 |
Paired difference to V0 on the `conv` false-positive rate (case interval; the source-cluster interval is the same because each `conv` case has its own cluster): V1 +0.062 [-0.049, +0.185], V2 +0.062 [-0.062, +0.210], V3 +0.049 [-0.074, +0.185], V4 +0.099 [-0.025, +0.247]. The registered bar was a reduction of at least 0.15 in every replicate; every variant is above V0 on this metric, none below. Over all no-contradiction cases V4 is worse (+0.165 [+0.075, +0.259]); V2 is lower (-0.039 [-0.106, +0.027], interval includes 0). Recall and schema validity did not move outside +-0.02 (V3 recall +0.012 [-0.024, +0.051]).
n and clustering: DEV 223 cases in 77 source clusters; no-contradiction cases 85 (`conv` 27 in 27 clusters, `diffsubj` 29, `equal` 29), 3 calls per case and variant. The three replicates (three fresh launches, three request orders) are not independent samples of the cases, and the `conv` cases are 27, so the intervals are wide: a reduction smaller than about 0.1 could not be excluded or shown.
## Reading
The prompt changes tried here do not remove the unit-conversion false positives of this model on this set. They did not make the model stop writing a finding when it has just written that the two values are the same; V4's step-by-step wording increased findings on different-subject pairs (0.287 to 0.747). The only favourable signal, V2's lower false-positive rate over all no-contradiction cases (driven by `diffsubj`, 0.287 to 0.172), has an interval that includes 0, was not the registered target, and was not chosen on any rule; it is not a result.
## Deviations and notes
- None for the window. The selection rule was applied by `p5_1_s4c_analyze.py` as registered (`analysis/dev.json`, `selection`).
- The analyzer's `finish_length` count (replies cut at 400 tokens): V0 53, V1 17, V2 62, V3 0, V4 13 of 669 (`variants.*.finish_length`); descriptive.
## Not measured, not proven
- Any effect on HELD-OUT cases (not run, by rule).
- Other prompt forms (a different output schema, an explicit pre-computation field, few-shot with the full c9 pair format), other models, and whether the reply content would be correct if the finding were suppressed (that is the Stage 4d post-filter).
- Whether the post-hoc ranking V2 < V0 on all no-contradiction cases would hold on HELD-OUT.
