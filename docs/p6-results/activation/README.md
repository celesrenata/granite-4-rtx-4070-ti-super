# P6 Stage 4 results: production activation on gremlin-1
Host gremlin-1, RTX 4070 Ti SUPER (16,376 MiB). Activated 2026-11-30 09:53 UTC: NixOS generation 810 to 811, service `granite4-rtx` on port 2701. Prefix cache ON as shipped (`G4_FORCE_REPREFILL` not set). Driver: Bonsai `benchmarks/p6/p6_act.sh` (copy run from `/root/p6-stage`); analysis `scripts/p6_stage4_analyze.py` (this repo) and Bonsai `benchmarks/p6/p6_s4_analyze.py` (needs the frozen scorer). The Stage 3 baseline arms on generation 810 are `docs/p6-results/live-diagnosis/` (BL1 to BL5 worst workload; L2, L3, L3r accuracy), same harness (`p5_1_worst.py`, `p5_1_s4_run.py c9`), same host.

## Result
Generation 811 is live and verified. No rollback was needed for the shipped shape. A first switch attempt was rolled back automatically (below), which also tested the rollback path.

| Check | Result | Evidence |
|---|---|---|
| Prior state recorded before any change | gen 810, engine `v5zd4...`, lock pin `9b0371c`, health ok, only granite4-infer on the GPU, 0 connections, 0 guard timers, 0 Xid | `prior-state.txt` |
| Backups | `flake.nix`, `flake.lock`, `hosts/gremlin-1/granite4-rtx.nix` copied to `*.bak-p6act-20261130-094544` | host `/etc/nixos` |
| Build from `git archive` of c5ca3ab, explicit sm_89, via Nix | built (`nixos-rebuild build`, about 2 min, non-GPU ctest suites run by the derivation); new engine `bnhrcjz4...`, sha256 `07454d2b...c7b5b`; closure diff: only `granite4-api`, `granite4-engine`, `granite4-engine-cuda` | `pre-switch-checks.txt`, `engine-src-MANIFEST.sha256` |
| Unit diff against the live unit | exactly the intended lines (start limit 5 per 600 s, 7 flags, sessions 3, pool 139,264, max-context 65,536, new api and engine paths) | `pre-switch-checks.txt` |
| Rollback dry-check | `switch-to-configuration dry-activate` on gen 810 ran; gen 810 closure valid | `pre-switch-checks.txt` |
| Idle gate | 0 connections, no request line in the journal for 60 s before the window; only local peers (127.0.0.1) during the window | `raw/act/idle-gate.txt`, `raw/act/peers.log` |
| `/health` | `{"status":"ok","inference":"available",...}` after the switch and after the window | `raw/act/verify.txt`, `raw/act/health-after.json` |
| Parity gate | PASS, 24/24 within 2 ULP, exact top-1 21/24 (same as gen 810), min-match 100%, new engine; `scripts/parity_gate.py` is the gate the unit runs in `ExecStartPre` | `raw/act/verify.txt` |
| Smoke request | "Paris", finish_reason stop | `raw/act/smoke.json` |
| Reserve at the worst workload (32K task, 3-reader mix) | 811, 831, 827, 839, 847 MiB (AV1 to AV5), limit 512; 915 MiB in the two accuracy arms | `raw/act/reserve.txt`, `worst-compare.json` |
| Xid | 0 in `journalctl -k` from the switch to the end | `raw/act/xid-count-final.txt` |
| Window end | unit active, health ok, 0 `granite-restore-guard` timers, profile `system-811-link`, checkpoint shard hashes unchanged | `raw/act/health-after.json`, `guard-timer-count.txt`, `ckpt-*.txt` |

## Gains against generation 810 (same harness, five fresh-process runs each; min to max, no interval on n = 5)
Worst workload = three concurrent 32K readers cold, the same three cached, three cold again, a 4/16/64/256-token sweep, one cold (Stage 1 workload). Walls in seconds for the three-request phase.

| Metric | gen 810 median (min to max) | gen 811 median (min to max) | ratio |
|---|---|---|---|
| cold 3 readers, wall | 46.86 (46.82 to 46.90) | 38.29 (38.21 to 38.51) | 0.82 |
| cached 3 readers, wall | 45.73 (34.17 to 45.74) | 6.27 (6.24 to 16.42) | 0.14 |
| cold 3 readers again | 47.72 (47.71 to 47.76) | 38.30 (38.22 to 38.35) | 0.80 |
| cold single reader | 15.51 (15.50 to 15.52) | 14.52 (14.51 to 14.53) | 0.94 |
| reader tasks per GPU-hour | 116.6 (116.6 to 133.4) | 242.4 (196.6 to 242.9) | 2.08 |
| 4-token reply after the cold phases | 11.88 (0.352 to 11.895) | 0.341 (0.333 to 0.353) | |
| 256-token reply | 3.61 (3.60 to 3.62) | 3.60 (3.59 to 3.60) | 1.00 |

The ranges of gen 810 and gen 811 do not overlap on any row of the first five. One of five gen 811 runs (AV4) had a cached 3-reader phase of 16.4 s instead of 6.2 s, and its first cached reply is byte-identical to the gen 810 reply instead of the other four runs. That is consistent with a prefix-cache miss in the first slot, but no log was captured (the window journals are empty) and the cause was not investigated. Gen 810 also had a range inside the cached phase (34.2 to 45.7 s). The 14 reply slots are byte-identical across the five gen 811 runs except that slot (`worst-compare.json`).

## Accuracy and order sensitivity with the cache on (shipped), c9 frozen scorer, 720 calls, 200 risk cases
| Arm | order | risk accuracy (95% case-level interval) | contradiction FP rate | validated rate | HTTP |
|---|---|---|---|---|---|
| gen 810 L2 | file | 0.755 (0.695 to 0.815) | 0.417 | 0.835 | all 200 |
| **gen 811 AC1** | file | **0.755 (0.695 to 0.815)** | 0.417 | 0.835 | all 200 |
| gen 810 L3 / L3r | seed 20261202 | 0.645 (0.575 to 0.710) / 0.575 (0.505 to 0.645) | 0.417 / 0.425 | 0.794 / 0.769 | all 200 |
| **gen 811 AC2** | seed 20261202 | **0.575 (0.505 to 0.645)** | 0.425 | 0.767 | all 200 |

- File order: gen 811 replies are byte-identical to gen 810 on 720 of 720 calls (risk difference 0.000), so the shipped shape does not change answers for the file order.
- Seed order: gen 811 equals the repeat on gen 810 (L3r) on 696 of 720 calls (risk difference 0.000), and differs from L3 on 183 calls (-0.07, -0.12 to -0.02); gen 810 does not reproduce itself in this order either (L3 against L3r, Stage 3).
- **Order sensitivity of the shipped configuration:** risk accuracy 0.755 in file order against 0.575 in seed order, a difference of -0.18 (-0.255 to -0.10), 28 of 200 risk replies identical. This is the cache-on effect measured in P5.1 Stage 4a and in Stage 3, and it is present in production. With the cache off, Stage 3 measured 0.785 in both orders and Stage 2 measured identical replies on 200 of 200 risk cases between the two request orders (diagnostic arms, not shipped). Cache-off costs latency: cached 32K follow-up 38.13 s against 6.27 s, reader tasks per GPU-hour 139.9 against 242.2 (Stage 2, n = 1 against n = 3).
- The user decision stands: cache on. Cache-off is the one-line option in `docs/deployment.md`. The live shipped unit was not run cache-off.

## Raw evidence and commands
- `raw/act/`: window log, switch log, verification, smoke, per-arm raw replies (`AV*.jsonl`, `AC*-c9.json`), 200 ms GPU samples (`gpu-*.csv.gz`), reserve, idle gate, peer sampler, host state, checkpoint hashes. `raw/act-attempt1/`: the first switch attempt, rolled back (below). Window journals are empty (`AV*.journal`, `AC*.journal`); the unit journal was not captured per arm.
- Analyses: `worst-compare.json`, `accuracy-compare.json`. Host commit: `host-commit-bdac5cf.diff`. Pre-switch record: `prior-state.txt`, `pre-switch-checks.txt`.
- Commands: `nix flake update granite4` (host); `nixos-rebuild build --flake /etc/nixos#gremlin-1`; `switch-to-configuration dry-activate` (new and gen 810); `p6_act.sh` (idle gate, guard timer, `nixos-rebuild switch --flake /etc/nixos#gremlin-1`, verification, arms AV1 to AV5, AC1, AC2, guard removed in the exit trap); `python3 scripts/p6_stage4_analyze.py compare ...`; `python3 benchmarks/p6/p6_s4_analyze.py ...`.

## Deviations and things later stages need
- **First switch attempt rolled back.** `nixos-rebuild switch` returned 4 at 09:50:33 because `prometheus-nut-exporter.service` is failed (it fails the same way on gen 810: `flag 'nut.vars_enable' cannot be repeated`, failed since boot on 2026-11-25). Granite had started with the new config and its parity gate PASS, but the script treated rc 4 as a failure and rolled back within 12 s: profile back to 810, the three files restored from the backups, health ok. That tested the rollback path for real. The script then accepted rc 4 only when that unit is the only failed one, the three edits were re-applied, and the second switch is the one verified above. The first switch had created generation 811; the second `nixos-rebuild` reused it (same toplevel `drxgbp10...`), so there is no 812.
- **Unrelated pending change deployed by the same switch:** `/etc/nixos` already contained commit c57b224 (curl added to the PATH of `arcforge-audio-model-fetch.service`, a one-shot idempotent fetch). The unit restarted and is active. Nothing else in the closure changed (`pre-switch-checks.txt`).
- The extra Granite module option `extraEnvironment` (default empty) is new in c5ca3ab; there is no other source difference against the Stage 2 staging commit besides what Stages 1 to 3 committed. The shipped engine binary differs from the staging binary (`691a35ef...`) because it was rebuilt through Nix from c5ca3ab; its parity gate PASS is above, but the device tests (`granite4-kernel-test`) were not re-run on this binary.
- `/health` is 200 while the engine loads (about 20 s after a unit start, FEAT-002 observation); not re-measured here.
- The host commit is local on branch `dev` of `/etc/nixos`; the origin push is the user's decision. The local clone `nixos-k3s-configs` was not touched.
- Gen 810 and its closure remain on the host; no garbage collection ran.
