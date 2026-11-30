# P5.1 Stage 4b results: KV format against risk accuracy at pools that fit
Protocol (committed before each window): `docs/p5-1-protocols/s4b-kv-format-PROTOCOL-2026-11-29.md`, addendum `s4b-kv-format-ADDENDUM-2026-11-30.md` (pool caps lifted). Report: `docs/p5-1.md`, Stage 4b. Analysis: Bonsai `benchmarks/p5-1/p5_1_s4b_analyze.py` (commit fe17c27): `p5_1_s4b_analyze.py raw-fit raw-acc analysis/kv-format.json --fit2 raw-fit2 --w8 ../s3c/raw-w8 --e7 ../s4a/raw/e7-c9.json`; output `analysis/kv-format.json`. Host scripts in `host-scripts/` (Bonsai `benchmarks/p5-1/`).
Host gremlin-1, NixOS generation 810, RTX 4070 Ti SUPER, Stage 3c build `build-s3c3` (sha256 in `raw-*/binaries.sha256`) with the kept stack flags, `G4_ATTN_SPLIT_TPS=9`, `G4_REQUIRE_PREFILL_SCRATCH=1`, `G4_SELFCHECK_PREFILL=1`, EAGLE r15long k4, `G4_DRAFT_KV=4`, 3 sessions. Windows: W7b 00:41 to 00:56 UTC (`raw-fit`), W7b2 00:56 to 01:12 (`raw-fit2`), W7c 01:13 to 03:20 (`raw-acc`), 2026-11-30. After each window `:2701/health` returned ok, `granite4-rtx` was active and the guard-timer count was 0 (`health-after.json`, `guard-timer-count.txt`); host state JSON files are in each raw directory. Nothing under `/etc/nixos` was touched. Not committed: weights, engine binaries.
## Memory fit (registered ladder, then the addendum)
Reserve = 16,376 MiB minus the nvidia-smi peak over a launch (200 ms sampler); pass = reserve at least 512 MiB under the scaled worst workload and every request HTTP 200. Documents are cut to `floor((pool/3 - 700)/512)*512` tokens (3 concurrent readers + 256 reply tokens must fit the pool), so the workload is lighter than Stage 1's 32K workload for the same pool and the reserves are not comparable with the Stage 1 table.
| format | pool | max-context | launches | reserve (MiB) | result |
| --- | ---: | ---: | ---: | --- | --- |
| int8 | 57,344 | 57,344 | 1 | 2,741 | pass |
| int8 | 61,440 | 61,440 | 1 | 2,407 | pass |
| int8 | 65,536 (registered cap) | 65,536 | 3 | 2,079, 2,083, 2,087 | pass |
| int8 | 69,632 / 73,728 / 77,824 | 65,536 | 1 each | 1,759 / 1,403 / 1,103 | pass |
| int8 | **81,920** | 65,536 | 3 | 763, 751, 751 | **pass, largest** |
| int8 | 86,016 | 65,536 | 1 | 411 | fail |
| bf16 | 28,672 / 32,768 / 36,864 | = pool | 1 each | 2,955 / 2,321 / 1,657 | pass |
| bf16 | **40,960** (registered cap) | 40,960 | 3 | 995, 983, 999 | **pass, largest** |
| bf16 | 45,056 | 45,056 | 1 | 385 | fail |
The registered ladders stopped at the caps (int8 65,536, bf16 40,960) and chose them. The first int8 rungs showed that the cap, not memory, decided the pool, so the addendum was registered (after seeing three int8 rungs) and the caps were lifted; the extended pools (int8 81,920, bf16 stays at 40,960 because 45,056 fails) are what W7c ran. Per-position reserve loss over the ladder: int8 83.2 KiB, bf16 160.6 KiB (`analysis/kv-format.json`, `fit.per_format`). The K5:V4 shape is Stage 1's R6, not re-fitted (reserve 803 to 831 MiB under the 32K workload).
## Accuracy (c9, 720 cases, 3 launches per format in the three Stage 3c orders, one call per case per launch; value [95% interval, resampling cases])
| format | sessions | pool | max-context | pool vs R6 | conversations of max-context held | reserve, c9 workload (3 launches) | risk accuracy (200 cases) | contradiction false-positive rate (120 cases) | risk accuracy per replicate |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | --- | --- |
| K5:V4 | 3 | 139,264 | 65,536 | 100% | 2.1 | 911 MiB | 0.695 [0.648, 0.742] | 0.417 [0.336, 0.497] | 0.735, 0.575, 0.775 |
| int8 | 3 | 81,920 | 65,536 | 58.8% | 1.25 | 831 MiB | 0.820 [0.767, 0.870] | 0.417 [0.331, 0.506] | 0.815, 0.825, 0.820 |
| bf16 | 3 | 40,960 | 40,960 | 29.4% | 1.0 | 1,103 MiB | 0.817 [0.762, 0.868] | 0.411 [0.325, 0.500] | 0.820, 0.810, 0.820 |
Paired differences against K5:V4 (cases shared, mean of the case means over 3 calls): risk accuracy int8 +0.125 (case interval 0.070 to 0.178, 19-template interval 0.020 to 0.223), bf16 +0.122 (0.070 to 0.175; 0.021 to 0.220); every replicate positive (int8 +0.080, +0.250, +0.045; bf16 +0.085, +0.235, +0.045). **Rule B1 is met for both formats.** False-positive rate: int8 +0.000, bf16 -0.006, intervals within +-0.05 under both clusterings (B2: no change claimable).
**Within-format spread (the drift reference).** K5:V4 risk accuracy moves by 0.200 across the three orders (0.575 to 0.775); int8 and bf16 move by 0.010. The three orders give the same K5:V4 values as the production shape of Stage 3c (0.735, 0.575, 0.775) and byte-identical replies (720/720 in each order): the R6 shape (3 sessions, max-context 65,536, pinned split width) reproduces the production-shape replies on these prompts.
**Cache-off contrast (conditional arms, registered because Stage 4a rule R2a held).** One deterministic stream per format in file order with `G4_FORCE_REPREFILL=1`: K5:V4 0.785, int8 0.810, bf16 0.805. Differences: int8 +0.025 [-0.035, +0.090], bf16 +0.020 [-0.035, +0.080] (template intervals -0.072 to +0.121 and -0.069 to +0.112); n = 200 cases, one stream. The registered reading rule (a cache-off lower bound above 0 supports a format effect) is not met. Reply identity cache on against cache off in the same format and file order: K5:V4 185 to 242 of 720, int8 601 to 607, bf16 668 to 675.
So: with the prefix cache on (as deployed), bf16 and int8 score +0.12 above K5:V4 and are not sensitive to request order. With the cache off, the three formats are within about 0.02 to 0.03 of each other on the one stream measured, and the intervals include 0. The data are consistent with most of the P5.0 format difference being the K5:V4 sensitivity to the resumed prefix KV, but they do not separate a small remaining format effect from none.
real50 (50 cases; prompt tuned on them; 10 risk cases, 3 no-contradiction cases): risk accuracy K5:V4 0.933, int8 0.900, bf16 0.900 over 3 launches; false positives 0 of 3 in all. Uninformative.
## Deviations and notes
- The registered caps bound the first ladder; the addendum (registered after seeing three int8 rungs) lifted them. W7b results are kept as registered.
- The self-check reserve in the fit launches (engine units, `fit.launches[].selfcheck_reserve_mib`) is below the nvidia-smi reserve, as in Stage 1.
- Reserve in the fit windows is under a lighter workload than Stage 1's; the K5:V4 value comes from Stage 1.
- One launch per rung above the registered caps, three at the final rung: ranges, not intervals.
## Not measured, not proven
- Workloads heavier than the scaled one (three 65,536-token requests at once) on the int8 and bf16 shapes; the reserve is workload dependent.
- Whether a small format effect remains with the cache off (the interval allows -0.035 to +0.09).
- Any speed difference between the formats (not measured here; P5.0 measured int8 slightly slower than bf16 in prefill).
- Anything beyond c9 and real50, greedy decoding, this prompt family.
