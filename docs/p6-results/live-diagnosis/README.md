# P6 Stage 3 results: live-versus-staging diagnosis and the generation-810 baseline
Protocol (committed before the first window): `docs/p6-protocols/live-diagnosis-PROTOCOL-2026-11-30.md` (Granite commit 5ad89c3). Addendum (committed after windows LW and SW, before the repeats; it lists what had been seen): `docs/p6-protocols/live-diagnosis-ADDENDUM-2026-11-30.md` (1b83f47). Host gremlin-1, NixOS generation 810 (`/run/current-system` unchanged in every window), RTX 4070 Ti SUPER. All runs 2026-11-30 UTC, 06:34 to 09:35. Engine for every arm: the production binary `/nix/store/v5zd4...-granite4-engine-cuda-0.0.1/bin/granite4-infer`, sha256 `1d2b15f3...ae8ff97` (`raw/*/binaries.sha256`, `raw/sw/X*.engine-exe.sha256`). Tooling: Bonsai branch p6-tooling, `benchmarks/p6/p6_s3_*` (copies run from `/root/p6-stage` on the host); analysis `scripts/p6_stage3_analyze.py` (this repo) and `p6_s3_diag_analyze.py`, `p6_s3_divergence.py` (Bonsai, they need the frozen scorer).

## Answer
- **Today the live unit and an exact copy of it give the same replies in file order, and in seed order up to a point where the live unit is perturbed.** With the prefix cache on, file order: live L2 and exact copy X1 are byte-identical on 720 of 720 replies, risk accuracy 0.755 (0.695 to 0.815), and identical to the P5.1 staging launch e1. Neither reproduces the P5.0 live rerun (0.610, identity 0.261) or B9 pass 0 (0.810, identity 0.718). So the live-versus-staging difference seen in P5.1 (identity 0.26) **was not reproduced**; the P5.0 live stream is not reproducible today by anything run here.
- **Request order moves risk accuracy through the prefix cache, as before, and it does so on the exact copy too.** Exact copy, cache on, seed order `20261202` (X3, repeated as X3r, identical to each other on 720 of 720 and to the P5.1 launch e3): 0.575 (0.505 to 0.645), against 0.755 in file order: paired -0.180 (-0.255 to -0.100), 68 of 200 risk cases flipped. Cache off (`G4_FORCE_REPREFILL=1`, diagnostic): 0.785 in both orders, 720 of 720 identical.
- **The live unit does not reproduce itself with the cache on in seed order.** L3 (0.645) and its repeat L3r (0.575) agree on 561 of 720 replies. Both match the exact copy up to one position and then diverge there: L3 from request 493, L3r from request 689 (X3 against X3r never diverges). L1 pass 0 shows the same pattern at a small scale (4 changed replies, requests 136 to 140). In L1 the sampler saw one connection from outside (10.1.1.14) at 06:39:19, the same second that request 134 took 1.92 s instead of about 0.7 s. At request 493 of L3 the call took 3.19 s, at request 688 of L3r 1.57 s. The best-fitting explanation is an outside request reaching the live unit, which has one session and so one resident prefix, and changing its cache state. This is **inferred, not shown**: the API journal does not log requests, the peer sampler runs every 20 s, and it saw outside peers once (L1) and never in L3 or L3r.
- **Gap statement (registered rule).** Rule A is supported for the size of the gap and the gap statement is "order effect explains the size class, not the specific values": live L3 minus L2 is -0.110 (-0.185 to -0.035), which is not within 0.05 of the 0.167 gap. Clean pairs are closer: exact copy X3 minus X1 -0.180, and live L3r minus L2 -0.180 (-0.255 to -0.100, post hoc). The values 0.777 (B9) and 0.610 (P5.0 live) are **not** reproduced by any arm and their cause stays unexplained (rule D).
- **Cache on versus off.** Shipped: cache on. Order sensitivity measured on the live unit shape: risk accuracy 0.755 and 0.575 for two orders with the cache on (exact copy), 0.785 for both with the cache off. Cache off costs no extra time at sessions 1 on this workload (below); at the R6 shape of Stage 2 it did (cached follow-up 38.1 s against 6.3 s).

## Differences list (`envdiff/`, protocol section 1)
Live unit against the Stage 2 staging launch O1 (`diff-live-vs-p6-stage-O1.json`) and against the P5.1 Stage 4a production-binary launch g1 (`diff-live-vs-p51-g1.json`). Live: user `granite4-rtx`, sandbox (`ProtectSystem=strict`, `ProtectHome`, `PrivateTmp`, `NoNewPrivileges`, empty capability set, `DevicePolicy=closed`), `ExecStartPre` parity gate then the production API `granite4-api-0.0.1` (python env `a1ix6...`) on 0.0.0.0:2701, engine `v5zd4...` with `--sessions 1 --kv-pool-tokens 147456 --max-context 147456 --eagle ... --eagle-k 4`, environment `G4_DRAFT_KV=4 G4_KV8=5 GRANITE4_EAGLE_HEAD GRANITE4_EAGLE_K=4 GRANITE4_GATE GRANITE4_KV_POOL_TOKENS=147456 GRANITE4_MAX_CONTEXT=147456 GRANITE4_SESSIONS=1`, `Restart=on-failure`. P5.1 g1 differs in: `G4_REQ_TRACE=1`, a gate file under `/root/p5-1-stage`, the staged P5.1 frontend instead of the production one, root user without the sandbox, no parity-gate step, a warm "Say hi." request before the cases, port 2711. Stage 2 O1 differs in the full flag stack, sessions 3 / pool 139,264 / max-context 65,536 and a different engine build (sha256 `691a35ef...`). The exact copy of this stage (SW) removes every difference except the gate path (private `/var/lib/granite4-diag`), bind address (127.0.0.1), port (2711), `Restart=no`, and being started by `systemd-run` (`raw/sw/X*.diag-env.txt`; the environment differs from the live unit's `Environment=` in `GRANITE4_GATE` only). Live and exact copy gave identical file-order replies, so none of these differences changes file-order replies.

## Arms (c9, 720 cases, risk accuracy over 200 risk cases, 95% case-level cluster bootstrap)
| arm | what | risk accuracy | contradiction FP | validated |
| --- | --- | --- | --- | --- |
| L1 p0, p1, p2 | live, process as found (fresh since Stage 2, no earlier requests), s9 shakedown then 3 passes, file order | 0.755 (0.695 to 0.815) each | 0.417 | 0.835 |
| L2 | live, fresh restart, file order | 0.755 (0.695 to 0.815) | 0.417 (0.333 to 0.508) | 0.835 (0.807 to 0.861) |
| L3 | live, fresh restart, seed order | 0.645 (0.575 to 0.710) | 0.417 | 0.794 |
| L3r | live, fresh restart, seed order (repeat) | 0.575 (0.505 to 0.645) | 0.425 | 0.769 |
| X1 | exact copy, cache on, file order | 0.755 (0.695 to 0.815) | 0.417 | 0.835 |
| X3, X3r | exact copy, cache on, seed order (two launches) | 0.575 (0.505 to 0.645) | 0.425 | 0.767 |
| X2 | exact copy, cache off (diagnostic), file order | 0.785 (0.730 to 0.840) | 0.417 | 0.814 |
| X4 | exact copy, cache off (diagnostic), seed order | 0.785 (0.725 to 0.840) | 0.417 | 0.814 |
| stored P5.0 live pass 0 / B9 pass 0 | reference, read only | 0.610 / 0.810 | 0.425 / 0.417 | 0.775 / 0.853 |
Wall time per single-pass arm 12.3 to 13.3 minutes (738.8 to 794.7 s; L1 three passes 39 minutes). Full tables, paired differences and identity counts: `diag.json` (`units`, `pairs`).

## Registered rules (`diag.json`, `rules`)
| rule | outcome |
| --- | --- |
| A, cache and request order | supported for the size of the gap: L3 against L2 identity 0.336, risk -0.110 (-0.185 to -0.035), cache-off X4 against X2 identity 1.000 |
| B, flags, build, systemd environment, main protocol | read as "supported" on the single pair L3 against X3 (identity 0.746), while L2 against X1 is 1.000 |
| B, final after the addendum | **not supported**: the live unit does not reproduce itself (L3r against L3 identity 0.779), so L3 against X3 is within run-to-run variation of the live unit; X3r against X3 identity 1.000. L3r against X3r 0.967 (696 of 720) |
| C, process state | rejected: L1 pass 0 against L2 identity 0.994 (716 of 720); passes 1 and 2 against pass 0 0.994 and 1.000; L2 against L1 pass 1 1.000 |
| D, stored values | not reproduced: L2 against B9 pass 0 identity 0.718, against P5.0 live pass 0 0.261 |
| gap statement | order effect explains the size class, not the specific values |
Exploratory (not registered): exact copy against the stored P5.1 Stage 4a launches, same build and order: X1 against e1 720 of 720, X3 against e3 720 of 720, X3r against e3 720 of 720; live L2 against e1 720 of 720, L3 against e3 0.746, L3r against e3 0.967. Divergence positions: `divergence.json`.

## Generation-810 baseline on the shared harness (`baseline-gen810.json`, `worst-baseline.json`)
Live unit, sessions 1, pool 147,456, prefix cache on, five fresh restarts BL1 to BL5, the Stage 1 worst workload (3 concurrent readers of a 32,001-token document, `max_tokens` 256; all 14 requests HTTP 200 in all five), 200 ms nvidia-smi sampler (`raw/lw/gpu-BL*.csv.gz`). Medians with min to max, n = 5, no interval claimed beyond the range:
| metric | live gen 810 (BL1 to BL5) | exact copy cache on (XW1, n=1) | exact copy cache off (XW2, n=1, diagnostic) |
| --- | --- | --- | --- |
| cold 3 readers wall, s | 46.86 (46.82 to 46.90) | 46.91 | 46.91 |
| cached follow-up, 3 readers, wall, s | 45.73 (34.17 to 45.74) | 45.75 | 45.79 |
| cold again, 3 readers, wall, s | 47.72 (47.71 to 47.76) | 47.73 | 47.76 |
| one cold request, s | 15.51 (15.50 to 15.52) | 15.54 | 15.52 |
| reader tasks per GPU-hour | 116.6 (116.6 to 133.4) | 116.6 | 116.5 |
| cached reply of 4 tokens, s | 11.88 (0.35 to 11.90) | 0.35 | 11.91 |
| 16 / 64 / 256 tokens, s | 0.38 / 0.98 / 3.61 | 0.35 / 0.97 / 3.60 | 12.03 / 12.84 / 16.20 |
With one session and three readers the cached follow-up does not get a prefix hit most of the time: 3 of 5 live runs took 45.7 s (about the cold time), 2 of 5 took 34.2 and 34.6 s (reader tasks per GPU-hour 133.4 and 132.7); the 4-token reply was a hit in 1 of 5 live runs. Why the 2 of 5 differ is not investigated. The cache-off exact copy matches the cache-on one on the 3-reader phases because the cache gives nothing there. FEAT-004 and FEAT-007 compare against these numbers (the shipped shape has 3 sessions, so the comparison is the cached follow-up and reader tasks per GPU-hour). Accuracy baseline: L2 0.755 (0.695 to 0.815) in file order; for seed order the live unit gave 0.645 and 0.575 in two runs, so the exact copy's 0.575 (identical in two launches) is the reference.

## Hygiene
LW, LW2, SW, SW2: idle gate passed before each (0 connections, no request line for 60 s: `raw/*/idle-gate.txt`); after each, `/health` ok, `granite4-rtx` active, 0 `granite-restore-guard` timers, no `p6-diag-*` unit, `/var/lib/granite4-diag` removed (`raw/*/health-after.json`, `guard-timer-count.txt`); checkpoint shards cache equals disk before and after LW and SW (`ckpt-*.txt`, hashes equal the Stage 2 baseline). The unit was restarted with `systemctl restart` between live arms (7 restarts in LW, 1 in LW2); its configuration and `/etc/nixos` were not touched; nothing else on the host changed. The window sampler of LW and LW2 (`peers.log`) saw one non-local peer sample in 250 + 43 samples (`peers-lw.json`, `peers-lw2.json`).

## Deviations and limits
1. The addendum (repeats L3r, X3r and rule B final) was written after the first two windows and after seeing L3 and X3; it lists what had been seen. The main-protocol reading of rule B ("supported") was superseded by the addendum rule, which is reported above.
2. Outside clients: L1 saw one outside peer sample; L3 and L3r saw none, yet L3 and L3r are not self-reproducing. The sampler interval (20 s) cannot see a short request, and the API does not log requests, so the outside-request explanation is an inference from timing, not an observation. The divergence analysis (`p6_s3_divergence.py`) was run after the data and is not registered.
3. No restart-free live run was made (every arm after L1 follows a restart), and no live run with a longer idle history. Process age beyond the 40 minutes of L1 is not tested.
4. The exact copy runs `Restart=no`, bind 127.0.0.1, a private gate path; none of these was tested alone.
5. SW had no peer sampler (the live unit was stopped; nothing could connect to :2701).
6. FP rate and validated rate move little across all arms (0.417 to 0.425, 0.767 to 0.853) and were not part of the decision rules.
7. B9 and P5.0 values are read from the stored files; their original run conditions cannot be recreated. One card, one day, each seed-order arm n = 1 or 2.
8. Cache ON ships (user decision). Cache off is one environment variable, `G4_FORCE_REPREFILL=1`; its arms here are diagnostics.

## For the next stages
- FEAT-004: the live unit is as found (gen 810, healthy). Baseline numbers above; compare the activated shape with the same scripts (`p6_stage3_analyze.py worst`, `p6_s3_diag_analyze.py`).
- Do not quote a single cache-on accuracy run of a configuration. Order moves risk accuracy by up to 0.18 here with the cache on; with the cache off the replies did not depend on order (X2 and X4, 720 of 720 identical; P5.1 Stage 4a: 4 orders).
- An outside client may be using the live unit; its requests change a one-session cache state. Account for that if live accuracy is measured again, or measure in an exact-copy launch.
- Host tooling and raw copies remain at `/root/p6-stage` (`p6_s3_*`, `raw/s3lw`, `raw/s3lw2`, `raw/s3sw`, `raw/s3sw2`).
