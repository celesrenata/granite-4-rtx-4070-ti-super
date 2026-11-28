# P5.0 GPU window A: raw results and findings

Host gremlin-1, RTX 4070 Ti SUPER (16,376 MiB, power limit 295 W), NixOS generation **810** (the brief said 801; the host
was on 810 throughout, `host-state-before-a.json`). Window: 2026-11-28 21:59 to 23:36 UTC. Granite was stopped with
`host_gpu_session.sh begin` (guard timer armed), restored with `end`, and the guard timer is gone
(`host-state-after-a.json`). Nothing under /etc/nixos was touched; all engines ran from `/root/p5-0-stage/`.

Everything below is computed from the raw files in `raw/` and `logs/` by `benchmarks/p5-0/p5_analyze.py` (Bonsai worktree)
into `analysis/*.json`. Harness: `benchmarks/p5-0/{build_engine.sh,launch_stage.sh,seq.sh,p5_run.py,p5_summarize.py,p5_analyze.py,window_a_*.sh}`
in the Bonsai worktree plus `scripts/bench_api.py` (one added option, `--cap-long`, default unchanged).

## Method

- Client: the B5 non-stream API client (`benchlib.chat`, temperature 0) on the host, against the production `granite4-api`
  frontend (port 2711) in front of a staging engine. Prompts come from the B5 corpus (`doc-sizes.json`, same bytes as B5).
  Each cold request starts with a unique nonce line, so no prefix cache applies.
- Timing: client wall time of a complete reply (all tokens read back, so GPU work is finished). Engine trace
  (`G4_REQ_TRACE`, commit 0effbe5) uses `cudaStreamSynchronize` before its end timestamps, only when the flag is on.
  Every cell has a discarded warm-up request. L2 cache was not flushed: each request streams at least 8 GB of weights,
  so L2 holds whatever the previous request left; "cold" means cold prefix cache, not cold L2.
- Power and clocks: nvidia-smi at 200 ms (`raw/gpu-window-a.csv.gz`), board power only (not wall power), joined on request
  windows. Busy SM clock median about 2790 MHz, max 2865 MHz, peak power sample 308 W (`analysis/memory.json`).
- One controlled change per launch (`logs/*.config.json` lists env and engine sha256):
  L0 production shape, trace off (baselines); L1 = L0 + `G4_REQ_TRACE=2 G4_MEM_LOG=1`; L2 = L1 without EAGLE head;
  L3 sessions 3, pool 114,688, max-context 65,536 (reader profile), EAGLE; L4 = L3 without EAGLE; L5/L6 = L1/L2 with
  `G4_FORCE_REPREFILL=1`; L8/L9 sessions 4, pool 147,456, max-context 65,536, EAGLE / plain; X1 = L1 with max-context 65,536;
  X2 = L1 with sessions 3; X3 = pool 114,688 with max-context 147,456 (invalid: the engine refuses pool < max-context, all
  requests returned 500, kept as evidence and excluded).
- Engine: instrumented commit 0effbe5 (binary sha256 a231527d...). Token identity against main 9b0371c (sha d04a8b2e...)
  for a 640-token and a 5,587-token prompt, 256 greedy tokens each: reply hashes identical, and the trace-off run printed
  zero `granite4: req` lines (`build-info.json`, `raw/idcheck-*.jsonl`). The production store binary
  (sha 1d2b15f3...) has no recorded source commit: unproven.

## Item 1: baselines (`analysis/baseline.json`, `raw/granite-p5a-baseline-L0.jsonl`)

n = 5 per cell, including the three 32K cells (B5 used 3). No failed requests. Medians against the B5 medians:
short 1.60 s (+2.5%), 5K 3.85 s (+3.3%), 17K 8.19 s (+0.2%), 32K+256 15.81 s (+0.9%), prefill 32K 11.70 s (-0.1%),
task 32K+128 13.78 s, cold 25K 8.27 s. All inside the 15% bound. Decode rates (generation-length difference method):
162 tok/s short, 99 at 5K, 82 at 17K, 63 at 32K.

## Item 7: rates, energy, acceptance

- Prompt tokens/s end to end (prefill-only request, `prefill1`/`prefill_32k`): 4,430 at 5.7K tokens, 3,450 at 17.5K,
  2,720 to 2,740 at 32K. Source bytes/s: 12,030, 10,470, 8,350 to 8,410.
- Tokens per kWh (GPU board energy over the request window, `processed_tokens_per_kwh` = prompt + completion tokens):
  prefill-only 32K: 34.8 M; 32K+256 decode: 26.6 M; 17K+256: 28.0 M. Completion tokens per kWh (decode requests only):
  211 k at 32K+256, 404 k at 17K+256, 868 k at 5K+256. The `completion_tokens_per_kwh` of 1-token requests is meaningless.
- EAGLE acceptance definitions (`analysis/acceptance.json`): production runs the tree mode; per **tree node** =
  accepted / proposed (nodes verified); per **draft token** = accepted / sum of draft depth (K=4 path length);
  per **round** = accepted / rounds (mean accepted path length); **committed per round** = accepted + 1 target token.
  By prompt tokens (L1, 256 greedy tokens, 3 requests per bucket, the 541/4K/16K/32K targets landed at 640/4,235/14,723/29,651
  tokens because of the chat template and byte-based cuts):

| prompt tokens | node | draft token | round | committed / round |
| ---: | ---: | ---: | ---: | ---: |
| 640 | 0.145 | 0.473 | 1.88 | 2.88 |
| 4,235 | 0.085 | 0.276 | 1.10 | 2.10 |
| 14,723 | 0.076 | 0.246 | 0.98 | 1.98 |
| 29,651 | 0.079 | 0.256 | 1.01 | 2.01 |

  The 14,723 bucket has 508 committed of 768 generated: in one request the policy yielded to plain decode, and plain tokens
  are not counted as rounds.

## Item 2: concurrency (`analysis/concurrency.json`, `stall.json`, `exactness.json`)

Production is **one session**: unit env `GRANITE4_SESSIONS=1`, engine `--sessions 1`. `admit()` returns false when no session
is idle, so a second request waits in `pending` until the first one finishes (code: `infer_main.cc` admit, first lines).
The B10 harness ran against that production unit, so B10 is one session.

Tasks per hour = readers / round wall, 128 output tokens, 3 measured rounds, every round 100% HTTP 200:

| config | doc | 1 | 2 | 3 | 4 |
| --- | --- | ---: | ---: | ---: | ---: |
| S1 production, EAGLE (L1) | 17K | 535 | 535 | 524 | not run |
| S1 production, plain (L2) | 17K | 501 | 503 | 503 | not run |
| S3 reader profile, EAGLE (L3) | 17K | 523 | 596 | 625 | |
| S3 reader profile, plain (L4) | 17K | 506 | 580 | 613 | |
| S4, EAGLE (L8) / plain (L9) | 17K | | | | 637 / 627 |
| S1 EAGLE (L1) / plain (L2) | 32K | 267 / 255 | 266 / 255 | 262 / 255 | not run |
| S3 EAGLE (L3) / plain (L4) | 32K | 254 / 259 | 280 / 277 | 284 / 284 | |
| S4 EAGLE (L8) / plain (L9) | 32K | | | | 285 / 286 |

Latency p50 at S1 is 6.7, 10.3, 13.5 s (17K) for 1, 2, 3 readers: the last reader waits for all earlier ones.

**Confirmed:**
1. Production (S1) serves requests serially. Throughput is flat from 1 to 3 readers (535, 535, 524 tasks/h) and p50 latency
   grows linearly. This is the B10 curve: B10 Granite W16 p50 5.65, 11.16, 16.64, 22.19 s and 584, 616, 634, 634 validated/GPU-h
   (`benchmarks/b10/summary.json`) is the same serial queue (reading the small rise as client-side idle gaps closing is an inference).
2. Batched multi-session decode (`gpu_decode_multi`) and EAGLE batched verify work when sessions > 1. Four 2,500-token decoders
   with short prompts: plain 41.7 s each vs 36.8 s for one (L9), 3.5x aggregate tokens/s; EAGLE 22.5 to 23.0 s each vs 21.6 s
   for one (L8), 3.8x aggregate (`stall.json` controls).
3. **Prefill of an admitted request blocks decode of the others.** While decoders ran, a cold 32K prompt arrived 4 s later.
   EAGLE S3 (L3): the decoder's largest gap between EAGLE rounds was 11,650 ms (median gap 19 ms), starting 0.22 s after
   submit; the big request's `target_prefill_ms` 11,312 plus `eagle_catchup_ms` 331. Decoder wall 21.5 s -> 33.2 s (+11.7 s).
   Plain S3 (L4): decoder wall 37.4 s -> 48.8 s (+11.4 to +11.5 s) against `target_prefill_ms` 11,301. At S1 (L1, L2) the decoder
   is not disturbed (wall within 19 ms of the control) but the big request queues behind it (`queue_ms` 17,637 and 34,618). Mechanism: `admit()`
   runs the prefill synchronously on the scheduler thread, before the loop advances any job.
4. Why batching helps decode and prefill-heavy tasks little: tasks are prefill-dominated (17K prefill 5.1 s of 6.7 s), prefill
   is serialized, only the 128 decode tokens batch. S3/S4 gain 17 to 22% at 17K (535 at S1 EAGLE -> 625 at S3, 637 at S4) and 6 to 7% at 32K (267 -> 284/285).
5. Greedy output is the same across sessions 1, 3, 4, with and without EAGLE, and across reader counts, when `--max-context` is the same
   (`exactness.json`: L1, L2, X2 are byte-identical; L3, L4, L8, L9, X1 are byte-identical). **Refuted expectation:** replies differ between
   max-context 147,456 and 65,536 (X1 vs L1 differ at character 36 to 217 of 128-token replies). Sessions (X2) and pool size (L8 vs L3) do not
   change the output. Candidate mechanism: `gqa_fusable` ("fused GQA fits per-block shared memory at max_pos", `forward_gpu.cu:1419`); not
   isolated: unproven.
6. Memory with 4 sessions: S4 EAGLE (pool 147,456) peaked at 15,993 MiB (reserve 383 MiB, under the 512 MiB rule); S3 reader profile
   14,769 MiB (reserve 1,607 MiB). Production shape peaked 15,959 MiB (L0, reserve 417 MiB) and 15,991 MiB (L1, trace and mem log on).

## Item 3: cached 25K (`analysis/cached25k.json`, `sweep.json`, `root-cause.md`)

See `root-cause.md`.

## Items not measurable here

- Item 2 asked for 16K-32K only through doc_17k (17.5K tokens) and doc_32k (32.0K tokens), not an exact 16K.
- Inter-token gaps for plain decode are not logged by the engine (non-stream API, one reply per request). Plain stalls are measured as
  decoder wall inflation against a no-arrival control, EAGLE stalls from timestamped round lines.
- The 800+ vs 810 generation question: unproven which store binary generation 801 used.
