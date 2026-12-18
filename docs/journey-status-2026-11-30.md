# Granite journey: status update, 2026-11-30

A status note that continues `journey.md` (its narrative recap ends at generation 801 on 2026-11-10; the file also carries dated addenda through generation 811). It covers what happened from the Bonsai comparison through the P6 production shape, and what is still open. Numbers here are quoted from the reports named beside them (`p5-0.md`, `p5-1.md`, `p6.md` and their `*-results/` folders). Nothing in this note is a new measurement.

## Where we are

- **Live on gremlin-1:** NixOS generation 813, the P6 reader shape, built from Granite commit `030cb67` (tag `granite-gen813-models-ctx`). (Superseded: generation 816 is live as of 2026-12-04 with a different session/pool shape — see `deployment.md` and `ram-parking.md`.) The host flake pins that commit through `github:` (host commit `c163818`, pushed), so the build no longer depends on a local `path:` copy. Generation 812 (`c5ca3ab`, tag `granite-gen812-p6`) is the rollback target.
- **Generation 813 contents:** a frontend-only change that makes `/v1/models` and `/metrics` report the served 65,536-token window (`max_model_len` and `context_length` 65,536; `native_context_length` and the architecture block keep the checkpoint's 131,072). The switch restarted `granite4-rtx` and `polkit`, and rebuilt the CUDA engine even though `engine/` did not change, because the engine derivation's source is the whole flake. Read-only check after the release: `/health` ok, `/v1/models` shows 65,536, no failed units.
- **Granite is the reader.** Bonsai 2.5 27B was evaluated against it and not promoted (see the next section).

## Why Granite stayed the reader

Bonsai 2.5 27B (PrismML llama.cpp `43f31f4`, PTQ1_0, SM89) was built, validated and measured on the same card with the same API-level harness. Fresh single-stream medians, Granite against Bonsai plain:

| Cell | Granite | Bonsai 27B plain |
|---|---|---|
| Short decode | 1.56 s | 3.31 s |
| 17K document, 256 out | 8.17 s | 13.64 s |
| 32K document, 256 out | 15.67 s | 22.61 s |
| 32K prefill only | 11.71 s | 18.65 s |
| 32K prompt + 128 out | 13.56 s | 20.60 s |

- Bonsai used less VRAM (10.3 against 15.9 GiB) and its accuracy was on par or better on recall and risk. Throughput did not scale with concurrency (about 330 validated tasks per GPU-hour at 1 to 8 clients, against Granite's 584 to 634).
- Prefill profile: the ternary matmul kernel was 62% of 32K kernel time at 0.38 of the int8 peak. The best parity-clean 32K prefill was 17.68 s against a pre-registered 13.47 s bar.
- A Bonsai 2 9B control was about 2 to 3 times faster than the 27B but too weak on schema compliance (0.895) and false positives (0.553).
- The Bonsai verdict stays a preliminary NO-GO under the pre-registered rule, and the Bonsai repo keeps the backend, gate and harness for a re-test.

## What we learned about Granite (P5.0)

- Production ran `--sessions 1` and was a serial queue. Batched decode exists and works at more sessions (about 3.5x aggregate plain, 3.8x with EAGLE, single trials).
- Prefill is synchronous in the scheduler. A cold 32K prefill stalls every other session's decode for about 11.7 s.
- The cached-25K request taking about 2.1 s was decode time (a 128-token reply), not a cache miss. The EAGLE watermark theory was refuted. The historical 0.66 to 0.99 s figure is unproven.
- The BF16 tensor-core peak on this card is about 176 TFLOP/s (measured 191) and FP8 about 382. The old "76% of peak" line in `journey.md` was wrong: 67 TFLOP/s is about 35% of the BF16 peak.
- At 32K, prefill kernel time splits into attention 47.6% (at 31.6% of BF16 peak) and the GEMMs 48.5% (at 50.9%).
- The production memory reserve was 417 to 485 MiB, below the 512 MiB rule.
- The contradiction false-positive rate of 0.408 on the generated confirmatory set is a dataset effect (unit-conversion pairs), not the verifier or the engine generation. KV format moves risk accuracy (bf16 and int8 above K5:V4) but they do not fit the production pool.

## What we changed (P5.1 and P6)

Merged, bit-identical, default behaviour unchanged unless noted:

- **Output dependence on max-context found and fixed.** The split-KV width came from `--max-context`. Pinning `G4_ATTN_SPLIT_TPS=9` makes outputs at 65,536 equal to 147,456 on 60 of 60 prompts.
- **Fail-closed readiness.** `G4_REQUIRE_PREFILL_SCRATCH=1` makes the engine refuse to start instead of serving 52 s requests. A startup self-check and a fail-closed API (`/health` 503 or process exit 3, systemd restart) went in with it.
- **Prefill attention** with 16-byte loads (`G4_PREFILL_ATTN_VEC`): +5.08% on a cold 32K prefill.
- **GEMM tile** BM=128 (`G4_PREFILL_GEMM_BM`): +3.95%. Scratch aliasing (`G4_PREFILL_ALIAS`): +12 MiB of reserve.
- Together the two kernel changes shorten a cold 32K task from 15.48 s to 14.45 s (+7.15% tasks per GPU-hour). The 80%-of-peak GEMM target was not reached (about 50%).

Tried and kept off, or reverted:

- **Chunked prefill** (`G4_PREFILL_BUDGET`) was fixed and qualified: bit-identical, the longest decoder stall fell from 10.6 s to 0.49 s. It costs 5 to 10% throughput at 2 to 3 readers, so it is an opt-in and stays off.
- **FP8 prefill** (`G4_PREFILL_FP8`) is 16.3% faster on cold 32K prefill but did not show non-inferiority on a 266-job paired subset (2 of 5 metrics non-inferior, none inferior, intervals wide). The fabricated-evidence rate rose from 0.053 to 0.117 (+0.067, interval +0.020 to +0.113), a secondary signal. The code is on the local branch `p6-fp8` and was never enabled on the host.
- A fused SiLU epilogue, a 3-stage tile, contiguous-page and wider-block attention variants, chunk sizes other than 512, and four prompt variants for unit-conversion false positives were tried and reverted or dropped.
- The evidence post-filter cut c9 false positives from 0.418 to 0.087 at unchanged recall by construction on c9's one-quantity evidence. It is wired behind `GRANITE4_EVIDENCE_FILTER` and off.

## What shipped (generation 811, then 812)

Shape: 3 sessions, KV pool 139,264 positions (K5:V4), max context 65,536, prefix cache ON, flags above, reserve 811 to 847 MiB in the worst workload. Against generation 810 on the same harness (3 readers of a 32,001-token document, 256 new tokens, 5 fresh restarts each):

| Metric | Gen 811 | Gen 810 |
|---|---|---|
| Reader tasks per GPU-hour | 242.4 | 116.6 |
| Cached follow-up, 3 readers | 6.27 s | 45.73 s |
| Cold, 3 readers | 38.29 s | 46.86 s |
| One cold reader | 14.52 s | 15.51 s |

The gain comes mostly from 3 sessions and the cache on multi-reader traffic. Cold single-reader latency barely moved.

## Known risks and open items

- **Prefix cache and accuracy.** With the cache on, request order moves K5:V4 risk accuracy from 0.755 (file order) to 0.575 (seed order). Cache off gives 0.785 in both orders but a cached 32K follow-up takes 38.13 s instead of 6.27 s (one staging run). The cache is on, by choice. Cache off is one env line (`G4_FORCE_REPREFILL=1`).
- **The 0.777 against 0.610 risk gap** between the B9 run and the rerun is explained in size by order and not in value.
- **Host stability.** gremlin-1 took a kernel panic at 20:37 UTC on 2026-11-30 during an FP8 quality run (EFI pstore: double fault on CPU 14 in `k3s-server`, no NVIDIA frame; earlier oopses on 2026-09-20 and 2026-10-09). The cause is undetermined. A page-cache copy of a checkpoint shard was found corrupted during P5.1 and repaired. A full offline RAM test has not been run. Later GPU windows used a power cap of about 85%, short windows and cool-downs.
- **The nut exporter bug** (`nut.vars_enable` passed twice) made `switch-to-configuration` return rc 4 and caused the first P6 switch to roll back. Fixed in generation 812.
- **Rebuild scope.** Any repo change rebuilds the CUDA engine and restarts `polkit` (its restart trigger comes from `system-path`, which contains the Granite packages), because the engine derivation takes the whole flake source. Generation 813 showed it: the CUDA build peaked near load 27 on 22 cores and one ssh session timed out, even at `nice 19`, one job. Restricting the engine source to `engine/` and its build inputs (for example with `lib.fileset`) would let frontend-only releases skip CUDA. Not done yet.
- **Not re-run:** device tests on the Nix-built binary of generation 811 (only the parity gate ran there).
- **Not measured:** the real Menagerie prefix-cache hit rate, and the 4-session shape under the worst workload.

## Routing: OmniRoute and Menagerie

- OmniRoute now registers Granite with connection `maxConcurrent` 3, reader combo `concurrencyPerModel` 3, `vllm/granite-4.2-8b` context 65,536 and max output 8,192. The bare alias `granite-4.2-8b` points at the local Granite (it pointed at OpenRouter before). Snapshots for rollback are kept outside git.
- Read-only findings for Menagerie (nothing changed there yet):
  - the static reader lease pool is still 8 (`src/core/task/routeCapacityMap.ts:47`)
  - its reader route windows are still 147,456 (`src/api/providers/omniroute.ts:189-192`)
  - the `pool/tier1/reader` combo may still carry `maxInputTokens` 524,288
  - `fleet/fleet.kdl` models an old Ollama reader, not Granite
- Recommended, not applied: reader pool 8 to 3, the four 147,456 windows to 65,536, `maxInputTokens` 57,344 and a longer `targetTimeoutMs` on `pool/tier1/reader`, and no OmniRoute queue beyond 3.

## Decisions waiting

1. Apply the Menagerie and OmniRoute values above.
2. Cache on or off for production, now that the order effect is measured.
3. Chunked prefill for chat hosts (opt-in).
4. FP8 prefill: run the longer pre-registered evaluation with the fabricated rate as a registered endpoint, or drop it.
5. Evidence post-filter: enable only after accepting its re-serialised JSON reply form.
6. An offline RAM test and a look at the kernel panics on gremlin-1.
7. Whether to restrict the engine derivation's source so frontend releases do not recompile CUDA.

## Releases and rollback

| Tag | Commit | Contents |
|---|---|---|
| `granite-gen812-p6` | `c5ca3ab` | the live P6 build, pinned on the host in `/etc/nixos` commit `3009929` |
| `granite-gen813-models-ctx` | `030cb67` | `/v1/models` and `/metrics` served-window fix, live as generation 813 (host commit `c163818`) |

Rollback: `nixos-rebuild switch --rollback` returns to generation 812; then restore `/root/nixos-backup-20261130-151715/flake.nix` and `flake.lock` into `/etc/nixos` (or `git revert c163818`). Generations 811 and 810 are kept, and `deployment.md` has the commands and the env-flag fallbacks.
