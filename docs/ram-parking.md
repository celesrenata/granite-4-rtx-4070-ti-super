# RAM parking: two 128K sessions on a one-session pool

Status: implemented and tested on the `ram-parking` branch, **prepared, not applied** to the live unit (generation 816 still runs maxContext 65,536). Opt-in and default-off: with no new flag the engine command line, wire protocol and `prepare()` path are unchanged.

Labels: **measured** = taken from a run on gremlin-1 (RTX 4070 Ti SUPER, PCIe Gen 4 x8), results file named. **estimate** = arithmetic or extrapolation, not measured. All results live under `docs/ram-parking-results/` (`RES/` below).

## Problem

The live unit has 2 sessions, maxContext 65,536 and a 131,072-position KV pool (K5:V4, 47.5 KiB per position, 6,080 MiB). Two sessions that each hold 128K positions need 2 x 6,080 MiB, which does not fit in 16 GB next to the weights. Before this feature the engine dropped an idle session's cache when the other session needed the pages, so the dropped conversation re-prefilled from scratch (100+ s at 100K positions) on its next turn.

RAM parking keeps the pool at 131,072 positions (one full window). An idle session's pages are copied to pinned host RAM and copied back when it resumes. A request that cannot be served at once waits in a bounded queue and is answered 503 only on timeout or overflow.

## Decisions

| Item | Decision | Value | Source |
| --- | --- | --- | --- |
| VRAM pool | `kvPoolTokens = 131072` (2,048 pages, 6,080 MiB), unchanged from the live unit | 2,048 pages | arithmetic |
| maxContext | 131,072 | 131,072 | user request |
| Reserve at maxContext 131,072 | self-check with 131,056-token prefill x 2 sessions, EAGLE, K5:V4: `reserve_mib` 858 (rule: at least 256). Same 858 with the default 2,049-token self-check. nvidia-smi after ready: 15,137 / 16,376 MiB used | 858 MiB | measured, `RES/e2e/M.json`, `RES/e2e/P.engine.err`. Peak nvidia-smi over a full run with two 131,048-position sessions and a 128K cold prefill: 15,175 / 16,376 MiB, `RES/window5-full131k/e2e-full/FP.json` |
| Buffer growth from maxContext 65,536 to 131,072 | about +78 MiB (RoPE tables, split-KV scratch, per-session scratch) | +78 MiB | estimate (plan arithmetic); the measured end result is the 858 MiB line above |
| Draft (EAGLE) KV | parked in the same page record as the main KV | 68 KiB per page | measured size: `RES/pcie-bench.jsonl` |
| Page record | 3,112,960 B main + 69,632 B draft = 3,182,592 B (3,108 KiB, 4 KiB aligned) per 64 positions | 3,108 KiB | measured, `RES/pcie-bench.jsonl` |
| Host store | `--kv-park-mib 12432` = 4,096 records = sessions x 2,048 pages, allocated once at startup with `cudaHostAlloc` in 64-record chunks | 12,432 MiB | arithmetic; alloc time measured 2,817 ms (phase P) and 2,879 ms (phase M), `RES/e2e/P.engine.err`, `RES/e2e/M.engine.err` |
| Host RAM used by the engine process | RSS 22,781,548 KiB (22.8 GB) at ready, peak 22,830,660 KiB (22.8 GB) over the full 131K run, parking on, maxContext 131,072. Parking off: peak 10.1 GB | 22.8 GB | measured, `RES/e2e/M.json`, `RES/window5-full131k/e2e-full/FP.json` |
| Copy mechanism | one `cudaMemcpy2DAsync` per buffer per page on `cudaStreamPerThread`, one sync per batch. Gate: strided rate at least 0.8 x contiguous pinned rate. Passed, so the gather-staging variant was not built | strided / contiguous 0.968 (H2D), 0.973 (D2H) | measured, `RES/pcie-bench-window2.jsonl` |
| Copy rates | contiguous pinned: H2D 12.38-12.46 GB/s, D2H 13.17-13.19 GB/s. Strided page copy, main + draft: D2H 12.55-12.58, H2D 11.63-11.70 GB/s. Link stayed Gen 4 x8 (max x16) under load | see left | measured, `RES/pcie-bench.jsonl`, `RES/pcie-bench-window2.jsonl`, `RES/pcie-link-under-load.txt` |
| Swap time per 100K positions (1,563 pages, main + draft) | park 395.5 ms, restore 425.3 ms (microbench); 394 / 425 ms scaled from the engine events in the E2E run | about 0.4 s each way | measured, `RES/pcie-bench-window2.jsonl`, `RES/e2e/P.json`, `RES/latency-per-100k.md` |
| Swap time at 131,072 positions (2,048 pages) | park 518.3 ms, restore 557.5 ms; full swap about 1.08 s (sum) | about 1.1 s | measured, `RES/pcie-bench-window2.jsonl` |
| Full swap in the E2E (one parks, the other restores) | 0.71-0.76 s per turn at 87K-93K parked positions | 0.71-0.76 s | measured, `RES/e2e/P.json` |
| Parking granularity | 64-position pages, tail first, only as many pages as the requester is short. On resume only the pages covering the resume point are restored; the parked rest is discarded without a copy | | design (`plan_prepare`, host-tested in `engine/tests/test_kv_park.cc`) |
| Prefix cache / shared pages | only exclusive pages are parked (`ref_count == 1`, not in the hash cache). A session with a shared page is dropped instead. `hist`, `serve_decide` and `G4_FORCE_REPREFILL` are untouched | | design; serving creates no shared pages today |
| Queue order | strict FIFO by arrival at the engine. A request that does not fit is never overtaken | | design |
| Queue wait bound | `GRANITE4_QUEUE_TIMEOUT_S` default 900 s, measured from submission to the engine's `admitted` ack. Expiry: 503 `queue_timeout`, `Retry-After: 30`, engine keeps running | 900 s | measured behaviour with a 5 s timeout: 503 after 5.003 s, engine alive, running request finished, later request ok (`RES/e2e/S2.json`). The 900 s default is justified by the 128K measurement below; for reference, prefill of 100K / 118K took 68.3 s / 91.5 s in `RES/e2e/P.json`; a 128K cold prefill measured 105.1 s (A1, B1) and the second of a simultaneous pair waited 106.6 s, so 900 s covers about 8 cold 128K requests; adequate, unchanged (see Full-size run) |
| Queue depth bound | `GRANITE4_QUEUE_MAX` default 32 waiting requests; the next gets 503 `queue_full` at once, `Retry-After: 30`, and is not sent to the engine | 32 | design; a pending line carries the whole prompt as JSON (about 0.8 MB at 128K tokens, estimate), so 32 is about 26 MB (estimate) |
| Wait seen by the user | simultaneous 100K+ requests for both sessions: the second waited 4,380 ms in the engine queue; the other 12.7 ms | 4.4 s | measured, `RES/e2e/P.json` (`pair_queue_ms`) |
| Resumed turn | 3.7-4.3 s client time with parking on (resume at 100,063-120,191 positions, no re-prefill) against 3.0-3.6 s with parking off and one conversation per engine | +0.7 s | measured, `RES/e2e/P.json`, `RES/e2e/R.json` |
| Output equality | per-turn output ids with parking equal the parking-off reference for A1..A4 and B1..B4 (EAGLE on). Pool 65,536 with parking on versus off: equal, no parking events | equal | measured, `RES/e2e/P.json`, `RES/e2e/S3.json` |
| Default behaviour | no flag: command line identical to main (`test_command_is_unchanged_when_parking_env_is_unset`); `serve_oversub_check.py` with parking off: PASS, 34 deferred admissions, both requests identical to sequential | | measured, `RES/e2e/O.json` |

## Session states

```
resident --(another session needs pages)--> partially parked --(tail pages copied to host)--> fully parked
   ^                                              |                                              |
   |                                              +---------- resume: restore needed prefix -----+
   +--- resume point reached, pages copied back ---+
resident / partially parked / fully parked --(host store full, or a shared page)--> dropped (re-prefill on next turn)
```

- **Resident**: all pages in the VRAM pool.
- **Partially parked**: a prefix stays resident, the tail is in the host store. `hist`, the written watermark and the EAGLE watermark are kept, so the next turn resumes from the cache.
- **Fully parked**: the whole cache is in host RAM. Same bookkeeping kept.
- **Dropped**: the pre-existing behaviour. Pages freed, `hist` cleared, the next turn re-prefills.

Order inside `prepare()`: discard parked pages beyond the resume point (host only), park victim tails, allocate, restore the prefix, map rows.

## Failure behaviour

| Condition | Behaviour |
| --- | --- |
| Host store full or smaller than the bound (alloc chunk failed, `hostMiB` low) | the victim is dropped instead of parked and counted in `drops`. Never an error |
| `cudaHostAlloc` fails at chunk c | capacity reached so far is kept and a warning is logged |
| Victim has a shared page | dropped |
| Copy error | `kv_park_failed` / `kv_restore_failed` returned for that request |
| Queue wait longer than `GRANITE4_QUEUE_TIMEOUT_S` | 503 `queue_timeout`, `Retry-After: 30`, engine not killed |
| More than `GRANITE4_QUEUE_MAX` waiting | 503 `queue_full`, `Retry-After: 30` |
| `/health` while requests queue | stays 200 `ok`; adds a small `kv_parking` summary when enabled |

## Flags and environment

| Layer | Name | Meaning |
| --- | --- | --- |
| Engine CLI | `--kv-park-mib N` | pinned host store size in MiB (clamped to sessions x ceil(maxContext/64) records); N > 0 turns parking on |
| Engine CLI | `--queue-control` | engine acks `{"id":N,"admitted":true}` when a request leaves the pending queue and honours `{"cancel":N}` for pending requests |
| Environment | `GRANITE4_KV_PARK_MIB` | when above 0 the frontend appends `--kv-park-mib N --queue-control` |
| Environment | `GRANITE4_QUEUE_TIMEOUT_S` (default 900) | queue wait bound |
| Environment | `GRANITE4_QUEUE_MAX` (default 32) | queue depth bound; enforced only when queue control is on |
| NixOS | `services.granite4-rtx.kvPark.{hostMiB,queueTimeoutSeconds,queueMax}` | the three above; env is set only when `hostMiB != null` |

Assertions in `flake.nix`: `kvPark` needs a checkpoint (GPU engine) and `kvPoolTokens >= maxContext`.

## Observability

- `GET /metrics`: `kv_parking` (enabled, `host_mib_configured`, host capacity and used MiB, parked pages, parks, restores, drops, park and restore ms totals, last park / restore ms and GB/s, per-session resident and parked pages) and `queue` (waiting, inflight, timeouts, rejected_full, queue_timeout_s, queue_max). Present only with parking on.
- Engine stderr: `kvpark park|restore|drop` lines with pages, ms and GB/s; stdout: unsolicited `{"engine_stats":{...}}` lines after the ready line.

## Full-size run (measured, window 5)
Two sessions at maxContext 131,072, pool 131,072, `--kv-park-mib 12432`, K5:V4, EAGLE k4. Full table and raw files: `RES/full131k.md`.
| Item | Value |
| --- | --- |
| Cold 128,000-token prefill | A1 104.6 s, B1 105.1 s (99.8 s target prefill, 2.85 s EAGLE catch-up); parking off: 104.2 s |
| Turns | A1 B1 A2 B2 A3 B3 at 128,000 / 129,500 / 131,000-token prompts, 131,048 positions after turn 3; then two cold 128K prompts submitted together |
| Resumed turn | 5.4-5.5 s (parking off, one conversation per engine: 3.9 s) |
| Park / restore | park 529-588 ms (1,955-2,048 pages), restore 598-618 ms (1,955-2,025 pages); A parked in full at 131,048 positions: 2,048 pages, 588.0 ms |
| Simultaneous cold pair | second request waited 106.6 s, pair done in 211.3 s |
| Outputs | all 8 turns' output ids equal the parking-off reference (7 parks, 4 restores, 0 drops) |
| VRAM peak / reserve | 15,175 of 16,376 MiB / 858 MiB |
| Host RSS peak | 22.8 GB (parking off: 10.1 GB) |
| Queue timeout 900 s | adequate: covers about 8 cold 128K requests; default unchanged |
## Limits

- Two 128K sessions never run their long prefill or decode together on the pool: one is resident while the other is parked. A request that needs the pool while the other session is generating waits (measured wait 4.4 s for a pair of 100K+ requests; longer when the running request is a long generation).
- The 12,432 MiB store is the worst case for 2 x 131,072 (4,096 records live at the peak of a swap). Chunked swap pipelining could halve it; not built.
- The engine process held 22.8 GB RSS with parking on (measured). The host had 63 GiB available (`free -g`) before the full-size run on 2026-12-04, with the live service still running; the window stops it, so there is more.
- Prefill of a request that has to wait is not started until it is admitted; the engine loop blocks for the whole prefill, which is why the queue bound is a Python timer.
- Not measured: a third session or a client mix other than the two-session patterns in the E2E and the full-size run; a conversation that grows past 131,048 positions is refused by the context limit, not parked.
- Not run: any `nixos-rebuild`. The module was syntax-checked (`nix-instantiate --parse`) and evaluated with `nix eval` for the defaults, the deploy values and the live-816 values, plus two assertion-failure configs (`RES/nix-eval.md`); it was never instantiated by a rebuild.
