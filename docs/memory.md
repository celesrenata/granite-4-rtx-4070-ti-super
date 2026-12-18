# Memory budget — 16 GB RTX 4070 Ti Super

**Planning figures only.** Nothing below is measured; P2 establishes the
measured baseline (bandwidth micro-benchmark, per-layer residency) and P3
verifies residency with `nvidia-smi`. The card is assumed to expose
~14.9 GiB of usable HBM (16 GB minus driver/CUDA overhead — to be measured).

## Model size (from the spec constants)

Per layer (GQA: 32 Q heads, 8 KV heads, head dim 128 ⇒ KV width 1024):

| Block | Params |
| --- | ---: |
| Q proj 4096×4096 | 16,777,216 |
| K proj 4096×1024 | 4,194,304 |
| V proj 4096×1024 | 4,194,304 |
| O proj 4096×4096 | 16,777,216 |
| gate / up / down (3 × 4096×12800) | 157,286,400 |
| **per layer** | **199,229,440** |
| × 40 layers | 7,969,177,600 |
| token embedding 100352×4096 (tied with LM head, assumed) | 411,041,792 |
| **total (tied)** | **8,380,219,392** |

Untied adds another 411,041,792. **P1 confirms untied:** the checkpoint has
363 tensors with both `model.embed_tokens.weight` and `lm_head.weight`
present, `tie_word_embeddings: false`. Layernorms add
`40 × (4096 + 4096) + 4096 = 331,776` elements the per-layer table above
omits. The measured checkpoint total is **17,583,185,920 bytes**
(= 8,791,592,960 elements × 2; verified byte-for-byte by
`granite4-checkpoint verify`).

## Weights by precision

| Precision | Raw weight bytes | Usable on 16 GB? |
| --- | ---: | --- |
| BF16 | 15.62 GiB | **No** — leaves < ~0.3 GiB for KV + activations |
| FP8 (e4m3) + scales | 7.81 GiB + ~1% scales ≈ **~8.0 GiB** | Yes |
| 4-bit + scales | 3.90 GiB + ~0.1–0.2 GiB | Yes, with headroom |

**Decision (working default): FP8 weights.** BF16 cannot coexist with any
KV cache on this card; 4-bit is the fallback if KV must be large, at the cost
of extra dequant work per token.

## KV cache

Per token, K+V: `2 × 40 layers × 8 KV heads × 128 head dim = 81,920` elements.

| KV precision | Per token | 16K ctx | 32K ctx | full 131072 ctx |
| --- | ---: | ---: | ---: | ---: |
| BF16 | 160 KiB | 2.5 GiB | 5.0 GiB | 20.0 GiB |
| FP8 | 80 KiB | 1.25 GiB | 2.5 GiB | 10.0 GiB |

### Paged KV management (P3)

The runtime allocates KV as a **paged pool** (`engine/src/kv_pool.{h,cc}`,
host-only, no CUDA). A page holds `tokens_per_page` consecutive tokens of KV
for *all* layers and KV heads (FP8 e4m3, one byte per element); a page's bytes
are laid out token-major — `[token][layer][k|v][kv_head][head_dim]` — so a
token's KV is contiguous and a full page is one contiguous region. A
sequence's KV is an ordered block table of page ids; `KvPoolConfig::
from_budget` sizes the pool from the KV byte budget above
(`num_pages = floor(budget / page_bytes)`).

Two sharing rules:

- **Prefix cache** — only *complete* pages are shared. A page is
  content-addressable (a chained hash over its page-aligned token prefix,
  re-checked token-by-token on lookup, so a hash collision can never wrongly
  share pages). A new sequence whose prompt shares a cached page-aligned
  prefix reuses those physical pages (ref-counted) instead of allocating.
- **Eviction** — LRU over the *retained* pages: a page that no live sequence
  references but that is still cached (`ref_count == 0`) is evictable; when
  the free pool is empty the allocator evicts the least-recently-used one. A
  page a live sequence references is never evicted, so an allocation that
  cannot be satisfied fails rather than clobbering. This retains prompts
  across *sequential* requests (the common long-system-prompt case) as well
  as *concurrent* ones.

The GPU writes KV into a (page, token) slot and, at attention time, compacts a
sequence's pages into the contiguous `[Hk, kv_len, d]` layout the P2 attention
kernel consumes; the byte placement it compacts from is exactly the
`KvLayout::offset` layout above.

## Measured KV ceiling (implemented GPU direct-KV, gremlin-1)

The above bf16 layout was the live serve path when these numbers were
measured (one persistent `[L][Hk][max_pos][d]` K and V buffer per session;
weights shared across sessions). Since 2026-11-05 the live path has run
quantized KV — int8 (`G4_KV8=1`), then int4 (`G4_KV8=4`), and since
generation 793 K5:V4 (`G4_KV8=5`, see [kv-k5v4.md](kv-k5v4.md)) — so the
absolute figures below are the bf16 baseline, not the current format.
Measured on the RTX 4070 Ti SUPER (16376 MiB) by launching
`serve --sessions N --max-context C`, waiting for the `ready` line (printed
after weights + all session KV + per-session warm-up), and sampling the
process's `nvidia-smi` `used_memory`:

| sessions | max_context | pool (positions) | used (MiB) |
| ---: | ---: | ---: | ---: |
| 1 | 8192 | 8192 | 10350 |
| 1 | 16384 | 16384 | 11698 |
| 1 | 24576 | 24576 | 13000 |
| 1 | 32768 | 32768 | 14332 |
| 2 | 16384 | 32768 | 14408 |
| 4 | 8192 | 32768 | 14432 |
| 1 | 40960 | 40960 | **OOM** (`gpu_ctx_create failed`) |
| 2 | 24576 | 49152 | **OOM** |
| 5 | 8192 | 40960 | **OOM** |

Findings:

- **Weights + CUDA runtime + fixed per-session scratch ≈ 8.8 GiB** (the
  10350 MiB baseline minus the 8192-position KV and compact buffers). This is
  the floor: even a zero-KV engine holds ~9 GiB. (The live production process
  adds the EAGLE r8 head, ~420 MiB — hence its ~10.8 GiB footprint.)
- **KV + compact costs ~162 MiB per 1000 positions per session** (theoretical
  KV is 160 KiB/position; the extra ~2 KiB is the per-layer compact buffer).
  Each 8192-position block costs ~1.30–1.35 GiB, so the pool grows linearly
  and predictably.
- **Practical ceiling ≈ 32768 pool positions** (~14.3–14.4 GiB, leaving ~2 GiB
  headroom). Anything at a 40960-position pool OOMs at `cudaMalloc`. The
  pool is `sessions × max_context`; the same 32768 positions can be shaped as
  1×32768, 2×16384, or 4×8192 — session count and context trade off one-for-
  one against each other.
- **Max concurrency at 8192 context = 4 sessions** (5 OOMs); at 16384 it is
  2 sessions; single long context tops out at 32768.
- Consequence for the serve loop: `--sessions` is bounded by VRAM, not just by
  the `kMaxSessions = 16` code limit. In this bf16 section, `--sessions N` is
  only safe for `N × max_context ≤ ~32768`. (The frontend always passes
  `--sessions` from `GRANITE4_SESSIONS`; the live deployment has moved on —
  EAGLE now has per-session forked heads (`eagle_fork`), multiple sessions
  run in production (2–3), and the quantized KV formats below raise the
  ceiling. See docs/deployment.md for the current shape.)
- Historical (2026-11-05, bf16 KV): production ran `--sessions 1` with
  `maxContext = 32768` at the measured ceiling: ~14.5–14.9 GiB with the EAGLE
  r8 head (the 32768 rows above are headless; the head adds ~420 MiB),
  leaving ~1.5–2 GiB for the co-resident venv python; the first prefill then
  lazily claims a bounded ~0.8 GiB of activation scratch (one-time, does not
  scale with prompt length — a ~29000-token prompt holds at the same
  ~15.2 GiB), so steady state is ~15.2 GiB for the engine (~0.4 GiB free on
  the card after the co-resident venv python). Verified live: a 14,838-token
  prompt (1.8× the old 8192 limit) and a ~29000-token prompt both served
  end-to-end through the EAGLE path, and the API's
  `context_length_exceeded` error reported the 32768 bound then.

## Reader-tier deployment target (2026-11-04)

Granite 4.2 8B is deployed as a dedicated reader on this card. Context is a
tier, not a capacity: readers are bounded investigations returning short
structured summaries, so slots are sized per job class.

| Reader tier | Context | Parallelism target |
| --- | ---: | ---: |
| `reader/fast` | 32K | 4 slots |
| `reader/standard` | 64K | 2 slots |
| `reader/long` | 128K | 1 slot (escalation only) |

These tiers share one pool: 4×32K, 2×64K, and 1×128K are all 131072 pool
positions (the same 32K-shape trade-off as before, re-expressed). Output
budget per slot: reserve 2–4K tokens for the response. Do not carry the
hybrid-attention Qwen readers' 262K/slot configuration over: Granite's full
attention makes that ~41 GiB at Q4_0 KV.

The working deployment (llama.cpp, outside this engine) baselines on:

- Weights **Q4_K_M** (~5 GiB) with Q5_K_M as the quality benchmark.
- KV **Q4_0** (llama.cpp block storage, 4.25 bits/element + 64-element
  block scales): 5.63 GiB at 128K pool positions, 1.41 GiB at 32K.
- Full-attention reference: 40 layers × 8 KV heads × 128 head dim, 131072
  configured context. llama.cpp table, per sequence: FP16 20 GiB @ 128K,
  Q8_0 10.63 GiB, Q4_0 5.63 GiB.

Reconciliation against *this* engine (measured 8.8 GiB floor, ~14.9 GiB
usable, pool = sessions × context):

| Engine KV format | Bytes/pos | Capacity at FP8 weights |
| --- | ---: | --- |
| BF16 (live path, measured) | 160 KiB | 32768 positions (the ceiling above) |
| int8 Q8_0-style (KV8; `engine/src/kernel_math.h`, device + host tests) | ~82.5 KiB (measured **78.2 KiB/pos** pool, "Measured KV8 A/B") | ~78K ⇒ **64K × 1 / 32K × 2** (measured: slightly better) |
| Q4_0-style (KV4; `G4_KV8=4`, `engine/src/kernel_math.h`, device + host tests) | 42.5 KiB (exact arithmetic: 40 KiB codes + 2.5 KiB scales) | ~156K ⇒ **64K × 2 / 128K × 1 / 32K × 4** |

So in-engine: int8 KV8 unlocks `reader/standard` (64K) today, and the
int4 KV4 path (`G4_KV8=4`, flake option `kv4 = true`) is the one that
unlocks the full 131072-position reader pool on a 16 GiB card — the
capacity arithmetic is exact ("Q4_0-KV (int4) footprint" below) and the
serve-level A/B is measured there: int4 holds ~1.5× more positions than
int8 for the same budget but is slower (prefill penalty grows with
context), so pick it only when the pool must exceed int8's ceiling. A
Q4_K_M *weight* path is
not yet supported by this engine (FP8/BF16 only), so the llama.cpp server
remains the reference deployment until it lands. The FP8 paged pool
(`kv_pool.h`, `kernels_phase3.cu`) stays test-only until the live path
switches to it; the EAGLE draft head keeps its 1-layer BF16 KV (per-session
footprint is negligible; conversion is deferred with the quality evidence).

## Measured KV8 A/B (gremlin-1, 2026-11-05)

`scripts/kv8-ab-bench.sh` runs `kv-bench` per mode (G4_KV8=0 bf16 vs G4_KV8=1
int8 Q8_0; deterministic pseudo-tokens, identical workload, 3 repeats, best
kept; binary at worktree HEAD `bd14c2e`, checkpoint `/home/celes/kv8-bench`):

| max_pos | KV pool delta (int8 smaller) | prefill ms bf16→int8 | decode t/s bf16→int8 |
| ---: | ---: | --- | --- |
| 2305 (2048 ctx + 256 decode) | 184.0 MiB (192,937,984 B) | 523.2 → 542.7 (+3.7%) | 68.4 → 67.1 (−1.9%) |
| 4353 (4096 ctx + 256 decode) | 347.9 MiB (364,904,448 B) | 1064.2 → 1150.2 (+8.1%) | 65.6 → 64.1 (−2.3%) |
| 8321 (8192 ctx + 128 decode) | 664.2 MiB (696,254,464 B) | 2302.9 → 2622.9 (+13.9%) | 60.7 → 58.5 (−3.5%) |

Read:

- **Capacity: int8 pool is ~52% smaller** — the measured bf16−int8 delta is
  ~81.8 KiB per position, i.e. the int8 pool is **~78.2 KiB/pos** vs 160 KiB
  bf16. That is ~4.3 KiB/pos better than the 82.5 KiB planning estimate
  (the Q8_0 per-row scale packs tighter than the estimate assumed), so the
  capacity ceiling is slightly above the ~78K-position figure in the table
  above. This is what unlocks `reader/standard` at 64K × 1 (or 32K × 2);
  64K × 2 (131072 positions, ~9.8 GiB of int8 KV) does not fit and needs KV4.
- **Latency: int8 is slightly slower, not faster** — prefill pays
  quantize-on-append (+3.7…13.9%), decode pays dequant-on-load (−1.9…3.5%
  tok/s). At these contexts the KV traffic is small next to the weights, so
  the halved KV bandwidth does not pay back the quantize/dequant cost. KV8 is
  a *capacity* optimization; do not expect it to speed up serving. The
  prefill gap grows with context (the int8 tile-fill path is the longer
  critical section at 8K ctx).
- The bf16 numbers above are a clean run on the same card and agree with the
  ~60–70 t/s decode band; int8 sits at −2…4% of that.

Quality (teacher-forced, same checkpoint, 24 reference positions): run the
gate prompt as `forward --tokens <prompt+ref[:-1]> --last 24` under
`G4_KV8=0` and `G4_KV8=1` and compare the two logit sets directly (the
confound-free measurement — a reference comparison would mix in the FP8
checkpoint's own drift, ~3 ULP at pos 3 on this export). Result: **argmax
identical at 23/24 positions; every position within 2 ULP** of the bf16 logit
(max 2 ULP, at pos 4). The one argmax flip (pos 13) is a 1-ULP near-tie
(11190 vs 3544), i.e. the int8 round-trip moves the top-1 only when the top
two logits are within rounding of each other. So on this prompt the int8 KV
storage cost is invisible at the token level; the kernel unit tests bound the
per-element round-trip error, and the gate keeps validating the bf16
arithmetic path (it pins G4_KV8=0 — see `docs/deployment.md`).

Caveat: this is one short prompt. The free-running 512-token A/B on the same
prompt does diverge (168/512 tokens from position 340), but that prompt
degenerates into a repetition loop in *both* modes, so it measures chaotic
loop sensitivity, not int8 error — the teacher-forced comparison above is the
honest quality number.
## Q4_0-KV (int4) footprint (exact arithmetic + unit-test bounds + serve A/B, 2026-11-05)

`G4_KV8=4` stores the persistent K/V cache as Q4_0-style int4: two 4-bit
codes per byte + one per-row float scale, dequantized on load (the int4
analogue of the KV8 int8 path; `engine/src/kernel_math.h`, host + device
tests; the int4 split-KV attention test in `engine/tests/test_kernels.cu`).

Per-position cost (GreedyAttention shape: 40 layers, Hk=8 KV heads, d=128;
each 128-dim row packs to 64 code-bytes):

    codes:  2 (K+V) * 8 heads * 64 code-bytes * 40 layers = 40,960 B
    scales: 2 (K+V) * 8 heads * 4 B             * 40 layers =  2,560 B
    total: 43,520 B = 42.5 KiB/pos

vs bf16 160 KiB/pos (~3.8x smaller) and int8 KV8 82.5 KiB/pos (1.9x smaller).
A full 131072-position reader pool is 131072 * 43520 B = 5,704,253,440 B
= **5440 MiB** — exact, no measurement required. Against the card budget
(~14.3–14.9 GiB measured floor + weights/scratch, "Measured KV ceiling"):
5440 MiB KV fits the 16376 MiB card for the *greedy* path with roughly
~4–5 GiB left for weights + scratch + headroom. (The live serve also
carries the EAGLE head + its draft KV, which scales with the pool and is a
separate budget — int4 unlocks 131K for the reader path only. The live
deployment has since moved to K5:V4, 47.5 KiB/pos, 6,080 MiB at 131,072
positions: see "kv-k5v4" and docs/deployment.md.)

Quality bounds (unit tests, gremlin-1 CUDA build, binary at worktree HEAD):

- int4 round-trip: worst device dequant error = **1.0 half-step** (bound
  1.0) on the random 4-bit codes; device dequant is bit-exact against the
  host twin on every code value 0..15.
- int4 vs int8 per-row error: int4 is ~16x the int8 quantization step
  (half-step = scale/8 vs scale/256); the per-row scale makes the absolute
  error proportional to the row magnitude, same contract as KV8.
- int4 split-KV attention: max |delta| vs the bf16 fused-GQA reference on
  the quantized cache = **0.02283** (test_kv4_attn_split_device, Hq=8
  Hk=2 d=128 rows=8). This is within the int4 dequantization noise floor;
  it is the attention-level analogue of the KV8 test_attn_split bound.

Serve-level A/B (gremlin-1, 2026-11-05, card freed from the live serve):
`scripts/kv8-ab-bench.sh 4` — int4 vs bf16, 3 repeats, best kept:

| max_pos | KV pool delta (int4 smaller) | prefill ms bf16→int4 | decode t/s bf16→int4 |
| ---: | ---: | --- | --- |
| 2305 (2048 ctx + 256 decode) | 276.0 MiB (289,406,976 B) | 520.6 → 555.4 (+6.7%) | 68.4 → 67.2 (−1.8%) |
| 4353 (4096 ctx + 256 decode) | 520.2 MiB (545,259,520 B) | 1065.5 → 1203.4 (+12.9%) | 65.6 → 64.2 (−2.1%) |
| 8321 (8192 ctx + 128 decode) | 988.6 MiB (1,035,993,088 B) | 2307.1 → 2879.2 (+24.8%) | 60.7 → 58.8 (−3.1%) |

Read:

- **Capacity: int4 pool is ~122 KiB/pos smaller than bf16** (42.5 KiB/pos
  codes+scales vs 160 KiB bf16; the measured delta is a hair above the
  arithmetic because the bf16 run also reserves per-position scratch the
  quantized runs skip). That is ~1.5× the saving of int8 (~82 KiB/pos)
  — for the same budget int4 fits ~2× the positions, which is what unlocks
  the full 131072-position reader pool where int8 tops out at ~64K × 1.
- **Decode: int4 tracks int8** (−1.8…3.1% t/s) — both are
  dequant-on-load and bandwidth-bound, so the halved-vs-quartered KV
  bandwidth does not pay back the dequant cost; int4 is not faster than
  int8 at decode, it just holds more.
- **Prefill: int4 is slower than int8, and the penalty grows with context**
  (+6.7…24.8% vs bf16; int8's equivalent band is +3.7…13.9%). The int4
  append (pack-2-codes/byte + a per-row amax) and the int4 attention dequant
  do more work per position than the int8 path, and it scales with the
  quantized K/V the attention reads. At 8K ctx int4 prefill is 1.25× bf16 vs
  int8's 1.14×.
- **Net: int4 is a pure capacity play.** Pick int8 when latency matters and
  the pool fits int8 (~64K positions: 64K × 1 or 32K × 2); pick int4 only when the context pool must exceed what int8
  can hold (the 131K reader path), accepting the larger prefill penalty.


## Budget (FP8 weights + FP8 KV), ~14.9 GiB usable

| Item | Budget |
| --- | ---: |
| Weights (FP8 + scales) | ~8.0 GiB |
| Activations / workspace / CUDA runtime | ~1.0–1.5 GiB (measured in P3) |
| Remaining for KV | ~5.4–5.9 GiB |
| ⇒ KV capacity (FP8, 80 KiB/token) | **~71–77K tokens** single sequence |

Consequences:

- **Full 131072 context does not fit at FP8 KV** in Phase P3 with one
  sequence. Options, to be decided with measured numbers in P3/P4: FP8 KV
  with prefix-cache offload, 4-bit KV, or a context budget of ~64K tokens
  per sequence with the remainder via paged eviction.
- Multi-sequence: KV is sliced across sequences by the scheduler;
  ~16–32K tokens × 2–4 sequences fits comfortably.

## Roofline (planning, unverified)

Assumed GDDR6 bandwidth ~670 GB/s (product spec; **measure first in P2**).
Single-sequence decode streams the non-recomputable weights once per token:

- FP8: ~7.8–8.0 GiB/token ⇒ **≈ 80–85 tok/s theoretical ceiling**,
  realistically 40–60% of that with attention + KV reads and kernel
  efficiency. No number is claimed until P4 measures it.

## Verification obligations

| Phase | What must be measured |
| --- | --- |
| P1 | Actual loaded weight residency (`nvidia-smi`), scales overhead |
| P2 | Memory-bandwidth micro-benchmark; per-kernel peak memory |
| P3 | Steady-state residency vs this plan (≤5% drift); KV capacity check at max sequence count |

## P5.0 measured memory contract (generation 810)
Reserve = 16,376 MiB minus the nvidia-smi peak, one launch per shape (`p5-0.md`, `p5-0-results/b/analysis/memory.json`). Production shape (1 session, pool 147,456, EAGLE on): peak 15,891<!-- p5:memory:launches.M1.nvidia_smi_peak_mib_whole_launch --> MiB (reserve 485<!-- p5:memory:launches.M1.reserve_mib_whole_launch --> MiB) and 15,959<!-- p5:memory:launches.M4.nvidia_smi_peak_mib_whole_launch --> MiB (reserve 417<!-- p5:memory:launches.M4.reserve_mib_whole_launch --> MiB) under a heavier workload, both below the 512 MiB rule. Reader profile (3 sessions, pool 114,688, 65,536 per request; tested only, not deployed): peak 14,421<!-- p5:memory:launches.M2.nvidia_smi_peak_mib_whole_launch --> MiB with EAGLE (reserve 1,955<!-- p5:memory:launches.M2.reserve_mib_whole_launch --> MiB) and 13,789<!-- p5:memory:launches.M3.nvidia_smi_peak_mib_whole_launch --> MiB without (reserve 2,587<!-- p5:memory:launches.M3.reserve_mib_whole_launch --> MiB). `G4_REQUIRE_PREFILL_SCRATCH=1` makes the engine refuse to start when the prefill scratch does not fit; unset, it warns and falls back to a slow path at the first long request.
## P5.1 Stage 1 memory contract (generation 810)
Method as in P5.0 (reserve = 16,376 MiB minus the nvidia-smi peak, 200 ms sampler), under the pre-registered worst workload (3 concurrent 32,001-token readers with 256 reply tokens, cached resume, eviction and re-prefill, EAGLE k4), 3 launches per shape (`p5-1.md`, `p5-1-results/s1/analysis/memory.json`). Production shape (1 session, pool 147,456): reserve 473<!-- p5:s1mem:shapes.P0.reserve_min_mib --> MiB, below the 512 MiB rule. The largest 3-session pool at max-context 65,536 that meets the rule is 139,264: reserve 803<!-- p5:s1mem:shapes.R6.reserve_min_mib --> to 831<!-- p5:s1mem:shapes.R6.reserve_max_mib --> MiB. Pool 147,456 at the same settings gives 425<!-- p5:s1mem:shapes.R7.reserve_min_mib --> to 427<!-- p5:s1mem:shapes.R7.reserve_max_mib --> MiB and fails. Used memory keeps growing by 20<!-- p5:s1audit:growth_min_mib --> to 106<!-- p5:s1audit:growth_max_mib --> MiB after the engine reports ready (cause not isolated), and the engine's `cudaMemGetInfo` free is 375<!-- p5:s1audit:offset_min_mib --> to 377<!-- p5:s1audit:offset_max_mib --> MiB below the nvidia-smi reserve at that moment (the call sees a 15,995 MiB card). A max-context 65,536 profile needs `G4_ATTN_SPLIT_TPS=9` or its outputs differ from max-context 147,456 on every prompt tried (60 of 60).
## P5.1 Stage 2 reserve per launch (generation 810)
Same method, one launch each, under Stage 2's cold-read matrix (up to 4 concurrent 17.5K to 32K readers) and idle-conversation workloads (`p5-1-results/s2/analysis/reserve.json`). R6 (3 sessions, pool 139,264): 661<!-- p5:s2res:S3b-p2.reserve_mib --> to 745<!-- p5:s2res:S3-p1.reserve_mib --> MiB. 4 sessions on the same pool: 587<!-- p5:s2res:S4b-p1.reserve_mib --> and 641<!-- p5:s2res:S4b-p2.reserve_mib --> MiB (not yet run under Stage 1's worst workload). Production shape: 445<!-- p5:s2res:P0-p1.reserve_mib --> MiB. The chunked-prefill flag does not change the allocations (same scratch, one prefill at a time): C3 719<!-- p5:s2res:C3-p2.reserve_mib --> to 763<!-- p5:s2res:C3-p1.reserve_mib --> MiB against S3 703<!-- p5:s2res:S3-p2.reserve_mib --> to 745 MiB under the same workload.
## P5.1 Stage 4b: pools that fit for int8 and bf16 KV (generation 810)
Same reserve rule (16,376 MiB minus the nvidia-smi peak, 200 ms sampler, at least 512 MiB), 3 sessions, `G4_ATTN_SPLIT_TPS=9`, under a worst workload scaled to the pool (three concurrent readers plus 256 reply tokens must fit; `p5-1.md` Stage 4b, `p5-1-results/s4b/analysis/kv-format.json`). The reserve falls by 83.2<!-- p5:s4b:fit.per_format.int8.reserve_loss_kib_per_position --> KiB per added pool position with int8 KV and 160.6<!-- p5:s4b:fit.per_format.bf16.reserve_loss_kib_per_position --> KiB with bf16 (K5:V4 about 49 KiB, Stage 1). Largest passing pools: int8 81,920<!-- p5:s4b:shapes.int8.pool --> positions (reserve 751<!-- p5:s4b:shapes.int8.reserve_fit_mib.min --> to 763<!-- p5:s4b:shapes.int8.reserve_fit_mib.max --> MiB over 3 launches; 86,016 gives 411<!-- p5:s4b:fit.per_format.int8.rungs.86016.reserves.0 --> MiB and fails), bf16 40,960<!-- p5:s4b:shapes.bf16.pool --> (983<!-- p5:s4b:shapes.bf16.reserve_fit_mib.min --> to 999<!-- p5:s4b:shapes.bf16.reserve_fit_mib.max --> MiB; 45,056 gives 385<!-- p5:s4b:fit.per_format.bf16.rungs.45056.reserves.0 --> MiB and fails). That is 58.8<!-- p5:s4b:shapes.int8.pool_vs_R6_pct -->% and 29.4<!-- p5:s4b:shapes.bf16.pool_vs_R6_pct -->% of the K5:V4 reader pool (139,264) at max-context 65,536 and 40,960. The scaled workload is lighter than Stage 1's, so these reserves are not comparable with the Stage 1 table.
## P5.1 Stage 3 memory (generation 810)
The kept Stage 3 flags change memory little: `G4_PREFILL_ALIAS=1` adds 12<!-- p5:s3bmem:arms.alias.reserve_delta_median_mib_vs_ref --> MiB of self-check reserve; chunk 1,024 costs 32 MiB (flag kept, not recommended); chunk 2,048 does not fit at the production shape. FP8 prefill reuses the act, gu and attn bytes and adds no scratch. The full stack (R6 plus the three flags) has not been run under the Stage 1 worst workload (`p5-1.md`, Final summary).
## RAM parking (host RAM tier)
Design and numbers: [ram-parking.md](ram-parking.md). Results files are under `docs/ram-parking-results/` (`RES/`). Opt-in; nothing here changes the default memory contract.
- **Page record**: 64 positions = 3,040 KiB main KV (K5:V4) + 68 KiB EAGLE draft KV = 3,108 KiB (3,182,592 B, 4 KiB aligned). Measured, `RES/pcie-bench.jsonl`.
- **Host bound**: sessions x ceil(131,072 / 64) = 2 x 2,048 = 4,096 records = **12,432 MiB** of pinned host RAM (`kvPark.hostMiB`). Arithmetic. Allocation at engine start took 2,817 ms and 2,879 ms (measured, `RES/e2e/P.engine.err`, `RES/e2e/M.engine.err`). Engine process RSS with parking on at maxContext 131,072: 22,781,548 KiB (measured, `RES/e2e/M.json`).
- **VRAM**: the pool stays 131,072 positions (2,048 pages, 6,080 MiB). The host store adds no VRAM.
- **Measured reserve at maxContext 131,072** (2 sessions, EAGLE, K5:V4, `G4_ATTN_SPLIT_TPS=9`, self-check prefill of 131,056 tokens per session): `reserve_mib` 858, against the 256 MiB minimum. nvidia-smi after ready: 15,137 of 16,376 MiB used. `RES/e2e/M.json`. The plan's pre-measurement figure of about 880 MiB was an estimate.
- **Swap cost**: 100K positions (1,563 pages) park 395.5 ms, restore 425.3 ms; 131,072 positions (2,048 pages) park 518.3 ms, restore 557.5 ms. Measured over PCIe Gen 4 x8, `RES/pcie-bench-window2.jsonl`.
