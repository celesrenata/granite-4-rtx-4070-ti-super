# Granite 4.2 8B on one RTX 4070 Ti SUPER: from bf16 to K5:V4, tensor-core attention and a 128K window

A recap of the serving engine's path from the first scaffold (2026-10-22) to the production build as of 2026-11-10
(NixOS generation 801 on gremlin-1); later phases (P5.0, P5.1, P6, RAM parking) are in the addenda below,
`journey-status-2026-11-30.md`, `p6.md` and `deployment.md`. Every number here was measured on gremlin-1 (RTX 4070 Ti SUPER,
16 GB, sm_89, 632 GB/s measured read bandwidth) unless marked otherwise. Detailed tables and reproduction commands
live in `phases.md`, `memory.md`, `deployment.md` and `kv-k5v4.md`; Menagerie-side quality runs live in Menagerie
`docs/performance/`.

Note on "FP16": the starting point was a **bf16** KV cache (and a bf16 checkpoint packed to FP8 e4m3 weights at
load). The engine never used fp16 storage.

## The short version

| Milestone | Single-stream decode | Best aggregate | KV pool | Notes |
| --- | ---: | ---: | ---: | --- |
| First GPU forward (P4 start) | 55.7 ms/token (18 tok/s) | - | bf16, ~32K max | O(cols²) RMSNorm |
| Kernel fixes + CUDA graph | 13.95 ms/token (**72 tok/s**) | - | bf16 | ~95% of the weight-stream floor |
| EAGLE head r3 | 105.6 tok/s (k=3, 6 prompts) | - | bf16 | output == greedy |
| KV8 int8 KV | same decode | - | 64K | 82.5 KiB/pos |
| Concurrent sessions + skinny GEMM | 68 tok/s plain | 141 tok/s (2 clients) | KV8 64K | |
| Tree drafting + r10/r11 heads | 126.8 tok/s live API | 233.8 tok/s (2 clients) | KV8 | |
| KV4 3 x 64K oversubscribed | 126 tok/s | 311.6 tok/s (3 slots) | int4 120K | capacity, but lossy |
| **K5:V4** | ~120 tok/s live | 211 tok/s (3 clients, live) | 114,688 | int8-level accuracy |
| **Tensor-core attention** | unchanged at short ctx | - | 114,688 | 16K verify step 38.8 → 23.9 ms |
| **Code-tile prefill attention** | unchanged | - | 114,688 | 32K prefill 22.1 → 13.4 s |
| **VRAM diet** (embedding to host, shared scratch/RoPE, pieced catch-up) | unchanged | - | **147,456 at 98K ctx** | −1.7 GiB outside the pool |
| **r15long head** (long-context training data) | 32K decode 49.7 → 67.5 tok/s | serving 139 tok/s | 147,456 | long-record acceptance +27% offline |
| **Full checkpoint window** | unchanged | - | 147,456, **128K per request** | 124K-token needle correct, 15.9 GiB peak |

Start to finish, on the same card:

| Measure | First GPU build | Today |
| --- | ---: | ---: |
| Decode step, short context | 55.7 ms (18 tok/s) | 13.95 ms plain (72 tok/s); ~120-135 tok/s with EAGLE |
| Prefill, 2K tokens | 78 s | 0.5 s |
| Prefill, 32K tokens | - | 13.4 s (22.1 s on the first K5:V4 build) |
| Longest request | ~32K (bf16 KV, 1 session) | 128K (one session; see the P5.0 correction below) |
| KV positions on the card | ~32K | 147,456 |
| Aggregate, 3 concurrent chats | - | 211 tok/s live |
| Decode at 32K context | 39 tok/s (KV8, round 4) | 67.5 tok/s |
| Long repeated prefix (56K) | full re-prefill, 58 s | 0.6 s (prompt cache) |

Two rules held the whole way: speculative output must equal plain greedy token for token, and every speed claim
must come from a same-harness A/B.

## 1. Making a single stream fast (P0-P4, 2026-10-22 to 10-29)

The 8B model streams 8.38 GB of FP8 weights per token, so the floor is 632 GB/s / 8.38 GB ≈ 75 tok/s.

| Fix | Step time |
| --- | ---: |
| First working GPU forward | 55.7 ms |
| RMSNorm one block per row (was O(cols²), re-read the row per element) | 24.5 ms |
| Branchless e4m3 decode | 21.7 ms |
| 16-byte GEMV loads, 128-thread blocks, fused QKV, residual in epilogue, fused rope/append, fused GQA, direct-cache GQA, warp-tree RMSNorm, parallel softmax | 15.2 ms |
| Hardware FP8 convert, CUDA-graph decode with on-device argmax, split-KV attention, f32 RMSNorm | **13.95 ms (72 tok/s)** |

Prefill moved to tensor-core GEMMs with FP8 weight tiles decoded in shared memory: 2000 tokens went from 78 s to
0.5 s (~67 TFLOPS; P5.0 measured the BF16 peak at 190.96<!-- p5:peak:bf16.tflops_median --> TFLOP/s, so this is about 35% of peak, not 76%; see `p5-0.md`). Load time went from 131 s to 7.4 s by packing weights straight from the shards.

Learnings:
- After the fixes, decode GEMVs ran at 590-630 GB/s, so **single-stream speed is bandwidth-bound**. More speed means
  fewer bytes per token or more tokens per weight pass.
- **INT4 weights were rejected:** 83.6% top-1 agreement with FP8 (int8 control: 97.2%). Weight precision is a quality
  decision, not a free speed lever.
- Several "speedups" turned out to be measurement bugs: unsynchronized timers, a driver that ate the `ready` line,
  dirty L2 lines billed to GEMMs. Bench harnesses got syncs and L2 eviction because of this.

## 2. More tokens per weight pass: drafting (P4 rounds 3-6, 11-03 to 11-08)

- **Exact wide verify.** The verify GEMVs reproduce the decode arithmetic, so a verify row is bit-identical to a
  decode step. Rows 2-8 cost about 0.4 ms each instead of 3.5 ms.
- **Prompt-lookup drafting:** up to 1.65x on copy-heavy replies, but a small loss on novel text.
- **EAGLE head (r3):** 68.3 → 105.6 tok/s at k=3, with output identical to greedy.
- **Adaptive policy:** EAGLE accepted 75-81% of drafts on trained styles but ~8% on novel prose, so a per-request
  probe now picks draft or plain.
- **Skinny tensor-core GEMM for 1-16 rows:** a step costs 16.3 ms at 1 row and 16.6 ms at 16 rows, so verify width
  is nearly free.
- **Tree drafting:** 7 nodes when batched, 13 nodes solo. Each tree row is bit-identical to a decode of its path.
  Chat at 2 in flight went 205 → 226 tok/s.
- **Heads r8 → r12** were self-distilled on chat the model generated itself. Offline tokens/round went from about
  1.7 to 2.19 on chat. The live API went from 80.7 / 141.2 tok/s (1 / 2 clients) to 126.8 / 233.8.

Learnings:
- **Acceptance depends on the text**, and it falls with context length: 0.128 at 541 tokens, 0.079 at 16K and
  0.056 at 32K.
- The highest-yield lever was more self-distilled data. A multi-layer EAGLE-3-style head gave only +0.2% and was
  not adopted.

## 3. Fitting more context: KV formats (11-04 to 11-09)

| Format | KiB/position | Pool in ~5 GiB | Decode vs bf16 | Prefill vs bf16 | Quality |
| --- | ---: | ---: | ---: | ---: | --- |
| bf16 | 160 | ~32K | 1.00 | 1.00 | reference |
| KV8 (int8) | 82.5 | ~64K | 0.96-0.98 | 0.88-0.96 | KL 0.0019, 1% top-1 flips |
| KV4 (int4) | 42.5 | ~123K | ≈ int8 | 0.80-0.94 | KL 0.29, **14.6% flips** |
| **K5:V4** | **47.5** | **~110K (114,688 deployed)** | ≈ int4 | ≈ int4 | KL 0.084, 7.1% flips (sim); int8-level on tasks |

- **KV8 was nearly free.** It halved the KV for about 2-4% decode, and greedy output differs from bf16 only on
  near-ties.
- **KV4 was a pure capacity play.** It enabled 3 x 64K slots on a 120K pool, with two ~55K agents resident and
  311.6 tok/s aggregate on short chats.
- **But KV4 was the accuracy problem.** On the Menagerie golden set, int4 scored recall 80.3%, contradiction
  recall 63% and effective risk accuracy 91.7%. int8 scored 87.8%, 80% and 100%.
- **The simulator showed K carries the damage.** With K at int4 and V at int8 (4:8), the error is as bad as full
  int4. With K at int8 and V at int4 (8:4), 95% of the damage goes away. Spend bits on K first.
- **K5:V4 is the answer for this card.** K uses 5-bit codes, stored as int4 nibbles plus a high-bit plane; V stays
  int4. It still holds two ~55K agents.
  - Golden set: recall 86.9%, contradiction recall 100%, false positives 0%, risk accuracy 100%.
  - Needle-in-haystack at 7K/21K/55.7K: 9 of 9 correct.
  - Deployed as generation 793.
- **The live int4-vs-K5 gap was mostly the harness, not the format.**
  - Plain decode is equal (68.9 vs 68.8 tok/s at 512).
  - On held-out families, EAGLE is −1.6% / +0.7% / +3.4%.
  - Serving-style was −9%, but that set holds only 9 distinct prompts, so it is per-content variance.
- Measuring it surfaced a determinism finding: int4 rounding noise hurt answers, but forcing zero noise
  (re-prefill) also hurt, because retries and votes need some variation.

## 4. Heads on K5 features (11-09): nothing left to win

| Head | chat (K5 eval) | serving (K5 eval) |
| --- | ---: | ---: |
| r12 (int8 features, deployed) | **2.186** | **2.455** |
| r13k5 (3 of 5 sets, K5 features) | 2.154 | 2.389 |
| r14k5 (full mix, K5 features) | 2.182 | 2.431 |

- K5 features had to be dumped on the 4070 with the production binary. Dumps from the 5090 diverge (cosine 0.984).
- Training ran on the 5090 under its GPU lock, about 57 min per run. The Qwen3 runner was stopped for training and
  restarted automatically.
- r12 loses only ~1% when moved from int8 to K5 features, so a matched head has little room. Future head gains need
  more data, a bigger head, or different trees.

## 5. Verify attention on tensor cores (11-09, generation 795)

`granite4-attn-bench` showed the remaining engine lever. On the scalar kernels, a 14-row verify ran at 11% of the
K5:V4 bytes floor, and it took the same time in every format, so it was compute-bound. The weight GEMMs were already
at ~91% of roofline.

`attn_mma_kernel` is one `mma.m16n8k16` kernel for decode, chain verify, multi-session rows and tree rows. How it
works:
- Quantized tiles hold the raw integer codes. The K scale is applied to the logits and the V scale is folded into P.
- V fragments are loaded with `ldmatrix.trans`.
- The next tile's loads are pipelined behind the current one, and page-table rows are staged in shared memory.

| K5:V4, ms per 40 layers | 4K | 16K | 32K | 55K |
| --- | ---: | ---: | ---: | ---: |
| Tree verify, scalar → MMA | 5.56 → 2.36 | 22.96 → 8.54 | 46.12 → 17.63 | 77.67 → 30.15 |
| Decode, scalar → MMA | 0.87 → 0.80 | 3.35 → 3.21 | 7.33 → 7.11 | 11.96 → 11.50 |

| Live verify step (r12 tree, 14 rows) | 541 | 4K | 16K | 32K |
| --- | ---: | ---: | ---: | ---: |
| Attention, ms | 1.50 → 1.66 | 6.38 → 2.63 | 22.21 → 7.31 | – → 14.77 |
| Whole step, ms | 17.0 → 17.2 | 22.2 → 18.5 | 38.8 → 23.9 | – → 31.1 |

- The long-prompt family (10-13K-token prompts) went from 30.8 to 34.2 tok/s. Short chats are unchanged because
  they are weight-bound.
- Correctness checks:
  - The bit-identity device tests pass in all four formats.
  - Speculative output equals plain on every request.
  - The parity gate passes for K5 and bf16, with MMA on and off.
- Greedy text differs from the scalar build, because the arithmetic changed and K is no longer rounded to bf16
  after scaling. Error against the original values went down slightly.
- Things tried and kept or dropped:
  - More splits: no help; 256 stays.
  - Unrolled combine: no gain; reverted.
  - Masking instead of save/restore for tree rows: kept, since it removed register spills.

## 6. Prefill attention on code tiles (11-09)

The same trick applied to prefill. The quantized prefill kernel used to dequantize every K/V element with a scalar load, a multiply and a bf16 round, for every 32-query block of every 512-row chunk. It now stores raw codes and applies the scales to S and P, with vector loads, `ldmatrix.trans` for V and prefetch.

| K5:V4 prefill (`kv-bench`) | 8K | 16K | 32K |
| --- | ---: | ---: | ---: |
| Before | 2.78 s | 7.39 s | 22.14 s |
| After | 2.26 s | 5.24 s | **13.39 s** |

A real 32K-token request (prefill plus 256 tokens) went from 27.1 to 18.1 s. The long held-out family went from 34.2 to 40.9 tok/s.

Also checked: draft-KV width (int4 / int8 / bf16) at long context changes acceptance by under 0.005. Long-context acceptance is a head and data problem.

## 7. VRAM outside the KV pool: −1.7 GiB (11-10, generation 799)

`G4_MEM_LOG=1` (new) prints device memory at each serve stage. Production shape before → after:

| Item | Before | After | How |
| --- | ---: | ---: | --- |
| Weights | 8,778 MiB | 7,994 MiB | bf16 embedding table (784 MiB) moved to mapped pinned host memory; a token reads one 8 KB row; gathers read 16 B per thread |
| 3 sessions | 336 MiB | 164 MiB | one split-KV attention scratch for every session and head instead of six; one RoPE table copy |
| EAGLE head + forks | 706 MiB | 508 MiB | same sharing |
| First request | +618 MiB | +138 MiB | prompt catch-up in 2048-row pieces: feature buffer 32 MiB instead of `maxContext` rows (512 MiB at 64K, 768 at 98K) |
| **Peak** | **16,003 MiB** | **14,413 MiB** | |

All of it is exact. Outputs, acceptance and proposal counts are byte-identical to the previous build, because the bytes are the same, the shared buffers are used in stream order, and the catch-up pieces sit on the old chunk boundaries.

The space went to the pool: 114,688 → 147,456 positions (+28.6%) at 98K context. 98K had OOMed before, because the feature buffer scaled with the context.

Found on the way: at pool 150,528 the first request's prefill scratch no longer fits. The engine then silently used its per-position fallback, so a 32K prompt took minutes at 100% GPU. That now prints a warning. 147,456 is the largest pool that keeps the fast path.

## 8. A long-context draft head: r15long (11-10, generation 800)

**Cause.** Every earlier head was trained on records of at most 4,096 tokens (RoPE tables of 8,192), but the service drafts at up to 98K. Two checks:
- Draft-KV width did not matter at long context.
- Windowing r12's attention to its last 1,024 entries raised its long-record score from 1.792 to 2.034 tokens/round. The head did better seeing less of a context it had never trained on.

**Data.** 520 agent-style prompts of 3K–48K tokens: related files from one directory under `// File:` headers, plus a task. Sources were Menagerie, Python packages, nixpkgs and this repo, with 40 held out by directory. Replies came from the live model through the API, with no downtime. K5:V4 features were dumped in 7 idle-gated windows of 5–9 min each (8.3M tokens).

**Training.** Fine-tuned from r12 on its full mix plus the long shards, 35 min on the 5090. Long records train from the reply region only, which is exact (≤ 3e-6 vs the full unroll) and makes 48K records fit.

| Depth-6 tokens/round (held out) | r12 | r15long |
| --- | ---: | ---: |
| Long records (3K–48K) | 1.792 | **2.273** (+27%) |
| Long records, 40K+ | 1.598 | **2.291** (+43%) |
| Chat | 2.186 | 2.202 |
| Serving | 2.455 | 2.436 |

| Live decode, real documents | 5.6K | 17K | 19K | 32K |
| --- | ---: | ---: | ---: | ---: |
| r12, tok/s | 113.1 | 76.1 | 78.6 | 49.7 |
| r15long, tok/s | 118.2 | 85.2 | 89.7 | **67.5** (+36%) |

Held-out families live: serving 133.6 → 139.3, long 38.8 → 41.3, chat and novel equal. Output equals plain greedy throughout.

The window became an engine option (`G4_EAGLE_WINDOW`, tested in the split-KV and both prefill kernels). It helps short-trained heads but not r15long, so it is off.

## 9. The full 128K window, and the prompt cache (11-10, generation 801)

`maxContext = 131072`, the checkpoint's own window, with the pool kept at 147,456; the freed VRAM was already in it. One session can hold a 128K conversation, and the other two share the rest of the pool or wait for pages. Running sessions are never evicted.

Live through the API:
- A 124,059-token prompt with a needle at 50% depth was answered correctly in 139.8 s, prefill included.
- GPU peak 15,913 of 16,376 MiB, with no fallback warning.
- A 32K prompt plus 128 tokens takes 16.9 s, unchanged.

The prompt cache (per-session exact-prefix resume) was checked on a fresh 25K-token prompt:

| Request | Time |
| --- | ---: |
| Cold | 11.70 s |
| Identical repeat | 0.99 s |
| Same document, new question | 0.66 s |
| Follow-up turn (turn 1 + reply + question) | 0.81 s |

Limits of the cache:
- It matches token prefixes exactly. A change anywhere earlier (timestamps, reordered tools, a new system prompt) means a full prefill.
- It holds 3 conversations. An idle session can lose its cache when a long one needs pages.
- The hit rate on real Menagerie traffic has not been measured.

## Where the time goes now (16K context, one verify step)

GEMMs 15.2 ms (the weight pass, ~590 GB/s), attention 7.3 ms, lm_head 0.7 ms, norms 0.5 ms, RoPE 0.2 ms.

Remaining levers, roughly in order:
1. **EAGLE acceptance at long context.** r15long lifted it 27% offline and 32K decode 36% live. Next: more long data from real agent traffic, and 64K–128K training records now that the window allows them.
2. **Decode / verify attention at very long context.** It is ~25-30% of the bytes floor with MMA. Running more query rows per block,
   or reading K5 codes directly, could help.
3. **Heads.** Options are more self-distilled data (especially long-context and agent traffic), deeper heads, or
   retuned trees.
4. **Weights.** They are at ~95% of roofline. The only remaining lever is fewer bytes per token, and INT4 weights
   were rejected on quality.

## Production at the time (gremlin-1, generation 801; superseded — see `journey-status-2026-11-30.md` and `deployment.md`)

- Engine 96d3459, flake input on `main`; host config committed to `nixos-k3s-configs` `dev` (2069eee).
- K5:V4 KV (`kv5`), pool 147,456 positions, 3 sessions x 128K (the full checkpoint window; pool oversubscribed). **P5.0 correction:** the host measured in P5.0 was on generation 810 and ran `--sessions 1` (one session, `--max-context 147456`), not 3 sessions. See `p5-0.md`.
- EAGLE r15long (r12 + long-context records), k=4, tree drafting, draft KV int4.
- Tensor-core attention (`G4_ATTN_MMA`), code-tile prefill attention (`G4_PREFILL_ATTN_CODES`), embedding in host memory (`G4_EMBED_HOST`), shared attention scratch and RoPE tables (`G4_SHARE_ATTN_SCRATCH`, `G4_SHARE_ROPE`). Every flag defaults on, and `=0` restores the old path. The parity gate runs at every start.
- Rollback: generation 800 (98K context), 799 (r12 head), or the env flags above.
- Final live numbers (generation 800-801, through the API unless noted):

  | Measure | Result |
  | --- | ---: |
  | Plain decode, short context | 68 tok/s |
  | EAGLE decode, held-out chat / novel / serving | 134.5 / 134.6 / 139.3 tok/s |
  | Decode on real documents at 5.6K / 17K / 32K | 118.2 / 85.2 / 67.5 tok/s |
  | 32K-token prompt + 128 tokens | 16.9 s |
  | 124K-token prompt (needle), end to end | 139.8 s, correct |
  | Prompt-cache hit on 25K tokens | 0.66–0.99 s, vs 11.7 s cold (reply length not recorded; P5.0 measured 2.18<!-- p5:baseline:cached_25k.cached.wall_median_s --> s with a 128-token reply, mostly decode time) |
  | GPU memory peak | 15,913 of 16,376 MiB |

  Earlier live baseline (K5:V4, before the MMA and prefill changes): prefill 3,342 / 2,177 / 987 tok/s at 1K / 16K / 56K, 3-client aggregate 211 tok/s.

## Lessons that generalized

- **Measure the floor first.** The bandwidth roofline (GEMV) and the bytes floor (attention) told us which kernels
  were worth touching. Most wins came from finding a kernel far from its floor.
- **Make exactness structural.** One kernel per arithmetic path, plus per-row independence, means verify equals
  decode by construction. Tests then confirm it instead of chasing ULPs.
- **Quality proxies must reach the task.** int4 KV looked fine in unit tests (1 half-step error) and broke the golden
  set. The cheap simulator found K5:V4 before any kernel was written.
- **Small eval sets lie.** The 9-prompt serving set produced a −9% "regression". Check distinct-prompt counts before
  believing a delta.
- **Hardware topology matters for data.** Features dumped on a different GPU are different features.
- **Train on the traffic you serve.** Four heads trained on short chat could not be fixed by matching the KV format (r13k5, r14k5). Real long-context records fixed long-context drafting in one 35-minute run.
- **Measure memory per stage before cutting it.** The cheapest 1.7 GiB came from buffers sized for the worst case (a feature buffer per `maxContext`, six identical scratches), not from the model.
- **Silent fallbacks hide ceilings.** A pool 2% too big made long prompts minutes slow with no error. Fallbacks should say so loudly.
- **Shared GPUs need a gate.** Stopping a live service under clients was a mistake. Waiting for 30 s with no outside client, and pausing our own generators, made every later window safe.

For a plain-language explanation of the concepts behind these results (tokens, prefill vs decode, KV cache, quantization, speculative decoding, prompt caching), see `how-it-works.md`.

## P5.0 measurements (generation 810)
P5.0 re-measured the production engine and checked earlier claims (`p5-0.md`, raw results in `p5-0-results/`):
- Production runs one session, so concurrent requests queue (throughput flat at 535<!-- p5:concurrency:summary.0.tasks_per_hour_median --> tasks/h on 17K documents for 1 to 3 readers). A cold 32K prefill stalls other sessions' decode when sessions > 1.
- Measured peaks: BF16 190.96<!-- p5:peak:bf16.tflops_median --> and FP8 381.91<!-- p5:peak:fp8.tflops_median --> TFLOP/s (FP32 accumulate). 32K prefill GEMMs run at 50.9<!-- p5:breakdown:gemm_total.pct_of_bf16_peak -->% of the BF16 peak and attention at 31.6<!-- p5:breakdown:target_families.attention.pct_of_bf16_peak -->%.
- Production-shape memory reserve is 417<!-- p5:memory:launches.M4.reserve_mib_whole_launch --> to 485<!-- p5:memory:launches.M1.reserve_mib_whole_launch --> MiB, below the 512 MiB rule.
## P5.1 Stage 2: chunked prefill in the scheduler (built, not shipped)
A flag-gated scheduler change (`G4_PREFILL_BUDGET`, off by default) runs a long prefill in steps between the other sessions' decode rounds (`p5-1.md`, Stage 2):
- A cold 32K request stalled the other decoders for 11.57<!-- p5:s2stall:S3.worst_max_gap_s --> s; with a 1,024-row budget the longest gap was 0.54<!-- p5:s2stall:C1024.worst_max_gap_s --> s. The total decode time did not change.
- It costs 5 to 8% of throughput at 2 and 3 readers (ratio 0.916<!-- p5:s2matrix:ratios.C3/S3|n3|sync.throughput.ratio --> at 3 simultaneous readers), and it failed the pre-registered bit-identity test on resumed EAGLE turns (3<!-- p5:s2ident:resume.E.turn2_diverged --> of 12), so it stays off.
- That test found a pre-existing gap: on a resumed turn, EAGLE and plain greedy replies differ (9 of 9 resumed conversations) in today's engine. Exactness was only ever checked on single turns.
- 4 sessions on the same pool keep four idle 32K conversations cached (second turn 1.17<!-- p5:s2idle:S4b.second_turn_wall_median_s --> s); 3 sessions and production re-prefill every time (12.7 s).
## P5.1 Stage 3: prefill compute (3a, 3b kept; 3c experimental)
One change at a time, same-harness A/B, bit-identity per change (`p5-1.md`, Stages 3a to 3c):
- Kept, all bit-identical and off by default: 16-byte K/V loads in prefill attention (5.08<!-- p5:s3afe2e:arms.vec.imp.median_imp_pct -->% shorter 32K prefill), a 128-row GEMM tile (3.95<!-- p5:s3bfe2e:arms.bm128.imp.median_imp_pct -->% on top), scratch aliasing (no time change, +12 MiB reserve). Together the cold 32K task is 6.67<!-- p5:s3bftask3a:arms.stack.imp.median_imp_pct -->% shorter.
- Reverted on evidence: contiguous-page path, wider blocks, fused gate/up + SiLU (micro +4.13%, end to end +2.34%, below the 3% bar), 3-stage tile (-19.65% micro). The 80%-of-peak GEMM target was not reached.
- FP8 W8A8 prefill: 1.66<!-- p5:s3cmicro2:per_rung.1.S_median -->x faster MLP GEMMs and 16.33<!-- p5:s3ce2e:arms.fp8.imp.median_imp_pct -->% shorter prefill, but its false-positive rate rose and non-inferiority was not shown. The first kernel failed its validity gate and needed accumulator promotion.
Lessons: a micro gain does not carry to end to end (fused epilogue 4.13% to 2.34%); register the keep threshold before the run; a corrupted page cache of a checkpoint shard looks like a code regression until the file is compared.
## P5.1 Stage 4: accuracy (no engine change)
Four pre-registered sub-stages on the frozen c9 set (`p5-1.md`, Stage 4; raw results in `p5-1-results/s4a|s4b|s4c|s4d/`):
- **The same stack gave 0.777 and 0.610 on risk accuracy because of request order, through the prefix cache.** With the cache on, three request orders gave 0.735<!-- p5:s4a:units.w8:bf16-r1.metrics.risk_accuracy.value -->, 0.575<!-- p5:s4a:units.w8:bf16-r2.metrics.risk_accuracy.value --> and 0.775<!-- p5:s4a:units.w8:bf16-r3.metrics.risk_accuracy.value --> (same launch config, deterministic: a rerun reproduced every reply). With the cache off (`G4_FORCE_REPREFILL=1`), four orders gave byte-identical replies and 0.785<!-- p5:s4a:units.e2.metrics.risk_accuracy.value -->. Temperature and seed fields are ignored by the API. What is still unexplained: a staging launch of the production binary in the same order did not reproduce the live service's replies (0.26<!-- p5:s4a:identity.prod-binary-vs-P5.0-live-pass0.fraction --> identical), and the controls tried (build, kept flags, repeated passes, long-request and foreign-traffic history) did not either.
- **bf16 and int8 KV beat K5:V4 on risk accuracy by +0.12<!-- p5:s4b:paired.bf16-minus-k5v4.risk_accuracy.case_cluster.mean_diff --> to +0.13<!-- p5:s4b:paired.int8-minus-k5v4.risk_accuracy.case_cluster.mean_diff --> with the cache on, and are not order sensitive; with the cache off the three formats are within 0.03.** The formats fit at pools of 81,920<!-- p5:s4b:shapes.int8.pool --> (int8) and 40,960<!-- p5:s4b:shapes.bf16.pool --> (bf16) positions against K5:V4's 139,264.
- **Four prompt rewrites did not reduce the unit-conversion false positives on the DEV split** (the model writes that the values are equal and still returns a finding); the held-out confirmation was therefore not run.
- **A deterministic evidence check removes the converted-pair false positives on c9 without losing recall** (0.42<!-- p5:s4d:pooled.c9.all_clusters.fp.raw.value --> to 0.09<!-- p5:s4d:pooled.c9.all_clusters.fp.f1.value -->), which is how c9 was built; it does not remove different-subject pairs and is a prototype only.
Lessons: a single run of one configuration is not its accuracy (the same stack spanned 0.2); stage the control that breaks the suspected mechanism (cache off) before theorising; and say "not isolated" when the controls do not reproduce the original value.
## P6: shipping the reader shape (generation 811)
Final summary and decision list: `p6.md`; raw results in `p6-results/`.
- The reader shape is live on gremlin-1 since 2026-11-30 (sessions 3, pool 139,264, max context 65,536, seven engine flags, fail-closed API). The prefix cache stays on by user decision. Against generation 810 on the same harness: cached 3-reader follow-up 6.27 s against 45.73 s, reader tasks per GPU-hour 242.4 against 116.6, cold 3 readers 38.29 s against 46.86 s (n = 5 each, ranges in `p6.md`).
- The cache-on accuracy order effect is real in production (risk accuracy 0.755 in file order, 0.575 in seed order); cache off gives 0.785 in both orders and costs the cached follow-up gain. The B9 0.777 against rerun 0.610 gap is explained in size by order, not in the specific values.
- Chunked prefill: the one real bug was the budget grid not following the chunk size; the resumed-turn differences come from scheduling-dependent resume positions. It passes identity and stall criteria and fails the throughput and p95 cost criteria, so it stays an opt-in flag.
- FP8 prefill: 16% shorter prefill, non-inferiority not shown, fabricated rate up 0.053 to 0.117 on the subset. Not shipped; code kept on branch `p6-fp8`.
Lessons: write the pre-registered rule before the run and then follow it (chunked prefill stayed off on one failed criterion); a rollback path that was only dry-checked got exercised for real by a pre-existing failed unit, and worked; keep GPU windows short with cool-downs after an unexplained host reset.
