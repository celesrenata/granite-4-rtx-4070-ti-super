# P5.1 Stage 1 protocol (pre-registered 2026-11-29, before any Stage 1 measurement run)

Written and committed before window W1. Nothing below is changed after a result is seen. A deviation is recorded in the stage README under "Deviations", not edited here.
Engine under test: Granite branch p5-1 at commit 09e0ca9 (staging build in `/root/p5-1-stage/build-s1` on gremlin-1). Reference engine for default-unchanged checks: the P5.0 instrumented build `/root/p5-0-stage/build-instr` (0effbe5). Host gremlin-1, NixOS generation 810, RTX 4070 Ti SUPER, 16,376 MiB. Granite is stopped only inside a `host_gpu_session.sh begin ... end` window. Nothing under /etc/nixos is edited. Production activation is not authorized and not done.

## 0. What Stage 1 decides
1. Whether `--max-context` changes greedy output, why, and whether a flag removes the dependence (gates the reader profile).
2. The largest standard-reader shape (3 sessions) whose reserve stays at or above 512 MiB under the worst measured workload.
3. A startup self-check and a fail-closed setting, and whether any silent fallback remains reachable.

## 1. Flags added (all default to today's behaviour)
| flag | default | effect when set |
| --- | --- | --- |
| `G4_ATTN_SPLIT_TPS=N` (N >= 1) | unset | pins the split-KV width (tiles of 64 positions per split) in `attn_split` and in the scratch sizing, so it no longer follows `--max-context` |
| `G4_SELFCHECK_PREFILL=1` | off | after warm-up, one real prefill of `G4_SELFCHECK_TOKENS` (default 2,049) tokens plus 8 generated tokens (EAGLE k4 when a head is loaded) on every session through `gpu_generate`, then the session is emptied; reports `selfcheck` on stderr and in the ready line |
| `G4_SELFCHECK_TOKENS=N` | 2049 | self-check prompt length (must exceed 512; clamped to max-context minus 8) |
| `G4_MIN_RESERVE_MIB=N` | 0 | refuse to start when the free memory after the self-check is below N; N > 0 without the self-check refuses to start |
| `G4_REQUIRE_PREFILL_SCRATCH=1` (existing) | off | now also makes `forward()` return an error instead of the per-position fallback, when a selected batched path is unavailable or fails |

"Not skippable" is read as: with `G4_SELFCHECK_PREFILL=1`, any self-check failure aborts startup (exit 1, no ready line); there is no setting that makes a failed self-check continue. The self-check is not turned on implicitly by `G4_REQUIRE_PREFILL_SCRATCH=1`, because that would change the behaviour of an existing flag.

## 2. Isolation of the max-context output difference
Hypothesis H1: the cause is the split-KV width. `attn_split` derives `tiles_per_split = ceil(ceil(max_len/64) / max_splits)`; `max_len` is the context's `max_pos`, which is `--max-context`. 147,456 gives tps 9, 65,536 gives tps 4, so the softmax-merge summation order differs. The EAGLE head calls `attn_split` with its own `max_pos` under the same rule. Fused GQA is not on the K5:V4 split path and is a control only.

Prompts: 60 prompts built by `p5_1_iso_prompts.py` from the B5 corpus (`benchmarks/b5/corpus.txt`) with the production tokenizer: 12 lengths (1,024, 2,048, 4,096, 6,144, 8,192, 12,288, 16,384, 24,576, 32,768, 40,960, 51,200, 61,440 tokens) x 5 prompts each (distinct start offset and a distinct leading line, so no two prompts share a cacheable prefix beyond the first page). Each ends with a fixed instruction. Request: raw token ids, `max_tokens` 96, greedy. Token lists are not committed; the generator, per-prompt lengths and sha256 are.
Engine run directly (stdin JSON lines, `{"id","tokens","max_tokens","eagle"}`), as in P5.0 `fc.sh`, `G4_DRAFT_KV=4 G4_KV8=5` (production K5:V4), EAGLE head r15long, `eagle` 4 for EAGLE arms and 0 for plain arms. With 3 sessions all 60 lines are written at once (concurrent). Output compared as token-id lists.

Arms (each run for EAGLE and for plain unless noted; REF is the comparison for everything):
| arm | sessions | pool | max-context | env |
| --- | ---: | ---: | ---: | --- |
| REF | 1 | 147,456 | 147,456 | none |
| NEG (negative control) | 1 | 147,456 | 65,536 | none |
| MECH (flag-free equivalent) | 1 | 147,456 | 65,536 | `G4_ATTN_MAX_SPLITS=114` (ceil(1024/114) = 9) |
| PIN | 1 | 147,456 | 65,536 | `G4_ATTN_SPLIT_TPS=9` |
| PIN3 (reader shape) | 3 | 114,688 | 65,536 | `G4_ATTN_SPLIT_TPS=9` |
| REF3 | 3 | 147,456 | 147,456 | none (sessions invariance check at the same max-context) |
| DEF (default unchanged) | 1 | 147,456 | 147,456 | none, run with the P5.0 build 0effbe5 instead of the new build; 12 prompts only (the first prompt of each of the 12 length groups), EAGLE only |

Pre-registered outcomes:
- H1 confirmed: NEG differs from REF on at least 1 of 60 prompts (reproduces the P5.0 divergence) AND PIN and PIN3 equal REF on 60/60 prompts, for EAGLE and for plain, AND MECH equals PIN. Consequence: max-context 65,536 with `G4_ATTN_SPLIT_TPS=9` may be recommended; outputs are then independent of max-context for these two values only (tested at 65,536 vs 147,456, not at other values). Statistical statement: 0/60 divergences gives an upper 95% bound of about 5% on the divergence rate (rule of three), not a proof of exactness.
- NEG equals REF on 60/60: the P5.0 difference did not reproduce under this prompt set; H1 is neither confirmed nor refuted; the reader profile is NOT recommended with a different max-context; the P5.0 API prompts (doc_17k, 128 tokens) are then replayed once through the staging API as a second attempt to reproduce, and the result is reported as is.
- NEG differs and PIN differs from REF on any prompt: H1 is refuted or incomplete. Bisect on the prompts that differed, one switch at a time against the NEG/REF pair, in this order: `G4_ATTN_MMA=0`, `G4_DIRECT_KV=0`, `G4_SPLIT_ATTN=0` (fused GQA; may be rejected by K5:V4, then recorded as not testable), plain arm (EAGLE head `max_pos` excluded), `G4_ATTN_MAX_SPLITS=1024` at both max-contexts. The recommended profile then keeps max-context 147,456. The exact condition found, or "cause not isolated", is documented.
- REF3 differs from REF on any prompt: recorded as a session-count dependence (P5.0 saw none); it blocks recommending 3 sessions until explained.
- DEF differs from REF (same prompts, new build vs 0effbe5): "defaults unchanged" fails; the stage is blocked.

## 3. Memory contract
Reserve = 16,376 MiB minus the maximum of `nvidia-smi memory.used`, sampled every 200 ms over the whole launch (`gpu_sample.sh`), as in P5.0. The sampler window is cut to the engine process lifetime.
Worst workload W (client `p5_1_worst.py`, through the production `granite4-api` on :2711 in front of the staging engine, EAGLE k4, temperature 0), in this order: (1) 3 concurrent cold readers, each a distinct ~29,651-token document, `max_tokens` 256; (2) the same 3 conversations again with a new final question (cached prefix resume), 3 concurrent, `max_tokens` 256; (3) 3 more concurrent cold readers with new nonces (forces idle-session eviction and re-prefill), `max_tokens` 256; (4) one cached reply-length sweep (4, 16, 64, 256 tokens) on one conversation; (5) one cold serial request. "32K" is the 29,651-token document of P5.0. For 1-session shapes the three readers queue.
Each shape runs n = 3 independent launches, with `G4_REQUIRE_PREFILL_SCRATCH=1 G4_SELFCHECK_PREFILL=1 G4_MEM_LOG=1 G4_REQ_TRACE=1` (the recommended settings plus logging), `G4_ATTN_SPLIT_TPS=9` for max-context 65,536 shapes.
Shapes (sessions / pool / max-context):
| id | sessions | pool | max-context | role |
| --- | ---: | ---: | ---: | --- |
| P0 | 1 | 147,456 | 147,456 | production, for comparison (expected below 512) |
| R1 | 3 | 114,688 | 65,536 | P5.0 reader profile |
| R2 | 3 | 122,880 | 65,536 | larger pool |
| R3 | 3 | 98,304 | 65,536 | smaller pool |
| R4 | 2 | 114,688 | 65,536 | two sessions |
Conditional extension: if R2 passes, the next pools (3 sessions, max-context 65,536) 131,072, then 139,264, then 147,456 are run in ascending order until the first one fails; the extension arms stop there. If H1 is not confirmed, the shapes R1-R4 are also run with max-context 147,456 without the pin (the shape names get suffix `-147k`), since the recommended profile then needs the large context.
Pass for a shape: the minimum reserve over its 3 launches is at least 512 MiB. The range is reported. The recommended shape is the passing shape with the largest pool; ties go to the fewest changes from production (sessions, max-context, pool, in that order of preference for staying equal). If only a smaller pool passes, that smaller pool is the recommendation and the capacity loss is stated. If no 3-session shape passes, the recommendation falls back to the best 2-session shape and says so. A recommended shape that needs max-context 65,536 is eligible only when H1 is confirmed (section 2).
The self-check reserve (`cudaMemGetInfo` free, after the prefill, min over sessions) is compared with the nvidia-smi peak reserve of the same launch. Expected relation: self-check reserve >= nvidia-smi worst-workload reserve (it is taken earlier), with the gap reported per shape. The self-check is accepted as a startup predictor if for every passing shape the self-check reserve is within 64 MiB above the worst-workload reserve; a larger gap is reported and the README states that `G4_MIN_RESERVE_MIB=512` alone does not guarantee 512 MiB at the peak, and the margin to configure instead.

## 4. Fail-closed and self-check device tests (engine run directly)
1. Pool 162,000, max-context 147,456, sessions 1, `G4_REQUIRE_PREFILL_SCRATCH=1`: exit code 1, no ready line (reproduces P5.0).
2. Same pool with the flag unset: starts and warns at the first long request (unchanged behaviour).
3. Same with `G4_SELFCHECK_PREFILL=1` and the flag unset: reports a reserve; records whether the self-check prefill ran on the per-position fallback (its `ms` field is compared with run 5).
4. `G4_MIN_RESERVE_MIB=100000` on the chosen shape: exit 1 with the reserve message.
5. Chosen shape with `G4_SELFCHECK_PREFILL=1 G4_MIN_RESERVE_MIB=512`: starts, reports prefill_ok true and the reserve; ready line carries `selfcheck`.
6. `G4_MIN_RESERVE_MIB=512` without the self-check: exit 1 with the config message.
7. Flags unset: startup stdout is the P5.0 ready line byte for byte (no `selfcheck` key).
8. Self-check at `G4_SELFCHECK_TOKENS=29651` on the chosen shape: reserve compared with the 2,049-token self-check.
Silent-fallback audit: source audit (list of every `cudaMalloc`/lazy allocation reachable from a request, with file and line, and every switch to a slower path), plus the worst-workload nvidia-smi trace of the chosen shape: after the ready line, used memory must not rise (growth over 8 MiB is reported as a lazy allocation). Fallbacks that exist only behind an explicit operator setting (`G4_PREFILL_GEMM=0`, `G4_BATCH_VERIFY=0`) are listed, not removed. The strict request-time branch in `forward()` cannot be reached once the startup allocation has succeeded; it is defence in depth and is covered by code reading, not by a device test (no fault-injection hook is added).

## 5. Parity contract for the stage
Default behaviour is unchanged, so the contract is: DEF equals REF; speculative equals plain greedy exactly within each arm family (EAGLE arm output equals the plain arm output of the same configuration on 60/60); host build (CUDA off) + ctest + pytest; device tests built and run on the host (`granite4-kernel-test`, `granite4-verify-gemv-test`, `granite4-skinny-test`); `scripts/parity_gate.py --gpu` teacher-forced pass with the new build. Failures are recorded and block the stage; they are not skipped.

## 6. Keep / revert
- `G4_ATTN_SPLIT_TPS`: kept (flagged, default off) in all cases; recommended only if H1 is confirmed.
- Self-check and `G4_MIN_RESERVE_MIB`: kept if tests 4-7 pass and DEF holds; a failed device test leaves them flagged and reported.
- Strict forward: kept if the worst workload and the self-check run unchanged under it; if it breaks an EAGLE or batched path in production shapes, it is reverted and the finding recorded.
- No acceptance number is changed after the fact. If a run fails for infrastructure reasons (engine crash, host fault) it is recorded as failed and repeated once; both records are kept.

## 7. Window plan and restore
`host_gpu_session.sh status` before (state recorded), `begin`, all runs, `end`; `/health` on :2701 must be ok and `systemctl list-timers` must show no `granite-restore-guard`. Raw outputs, analysis JSON, host-state files before/after, host-side scripts and logs go to `docs/p5-1-results/s1/`. No weights, credentials, engine binaries or token lists are committed.
