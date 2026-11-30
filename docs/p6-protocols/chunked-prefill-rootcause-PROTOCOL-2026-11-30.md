# P6 stage 5 root-cause protocol: resumed EAGLE turns under chunked prefill (pre-registered 2026-11-30, before any root-cause run)
Committed before window RC. Nothing below is changed after a result is seen; a deviation goes in `docs/p6-results/chunked/README.md` under "Deviations". The qualification protocol (`chunked-prefill-PROTOCOL-2026-11-30.md`) is written after this window and before any qualification run, because its criteria for resumed turns depend on what this window shows.
## 0. Question
P5.1 Stage 2 found (a) 3 of 12 resumed second turns differ in EAGLE between the synchronous admit (S3) and chunked prefill (budget 1,024, C1024), and (b) EAGLE and plain second turns differ in 9 of 9 resumed conversations on the synchronous engine. Is either a defect of the chunked path or of the EAGLE resume, or an effect that exists without the flag (a legitimate difference)?
## 1. Build and shape
Granite p6 commit 8b6c0e4 (Stage 2 cherry-picked from p5-1 381d323 plus the chunk-grid fix: the budget grid now follows `G4_PREFILL_CHUNK` instead of a fixed 512), `git archive` on gremlin-1 `/opt/granite4-rtx-4070-ti-super/staging-p6s5-a` (`MANIFEST.sha256`, `COMMIT`), built with the Nix-store toolchain (sm_89). Shape R6 (3 sessions, pool 139,264, max-context 65,536, EAGLE head r15long k4, `G4_KV8=5 G4_DRAFT_KV=4 G4_ATTN_SPLIT_TPS=9`) with the shipped flag stack (`G4_REQUIRE_PREFILL_SCRATCH=1 G4_SELFCHECK_PREFILL=1 G4_MIN_RESERVE_MIB=256 G4_PREFILL_ATTN_VEC=1 G4_PREFILL_GEMM_BM=128 G4_PREFILL_ALIAS=1`), prefix cache ON unless the arm says off, `G4_REQ_TRACE=1 G4_SCHED_TRACE=1`. Engine driven on stdin (`docs/p6-results/chunked/host-scripts/p6_s5_engine.py`), the 12 Stage 1 prompts of lengths 1,024 to 61,440 (first of each length). Turn 1 = the prompt, 96 tokens. Turn 2 = prompt + turn-1 reply + the 16 fixed extra tokens of P5.1, 64 tokens (resumes the cached KV and head). Outputs compared as generated token ids.
## 2. Arms (each a fresh engine launch; mode E = EAGLE k4, mode P = plain)
| arm | scheduler | conversations in flight | cache |
| --- | --- | --- | --- |
| S3-ser, C1024-ser | sync, `G4_PREFILL_BUDGET=1024` | 1 (one conversation, both turns, then the next) | on |
| S3-c3, C1024-c3 | sync, 1,024 | 3 (the P5.1 grouping: three first turns together, then three second turns) | on |
| S3-c3r | sync | 3, a repeat of S3-c3 | on |
| S3-c2 | sync | 2 (groups of two) | on |
| S3-off3, C1024-off3 | sync, 1,024 | 3 | off (`G4_FORCE_REPREFILL=1`, diagnostic) |
Every arm runs in mode E and in mode P: 16 launches. Per conversation the driver records both turns' tokens and the engine request traces (`target_prefix_matched`, `eagle_written_before`, `eagle_resume_position`, tokens recomputed).
## 3. Comparisons and the readings fixed in advance
Let D(X,Y) = the number of the 12 second turns whose tokens differ between arms X and Y (same mode), and the per-prompt set. T1(X,Y) = the same for first turns.
- R0 (sanity): T1 is 0 for S3-c3 vs C1024-c3 in both modes, and S3-c3 vs S3-c3r gives D = 0 (the engine reproduces itself; P5.1 saw this). If not, the arms are not comparable and the finding is reported as such.
- R1 (is the chunked admit sound when nothing else is running): D(S3-ser, C1024-ser) = 0 in mode E and in mode P. D > 0 here is a defect of the chunked path (the same single conversation, no other session) and is investigated and fixed.
- R2 (is it the schedule, not the code): if D(S3-ser, C1024-ser) = 0 and D(S3-c3, C1024-c3) > 0, then the difference needs concurrent conversations. Then D(S3-c3, S3-c2) and D(S3-c3, S3-ser) (synchronous engine against itself with a different number of conversations in flight) are the control: a difference there, of the same kind, shows the effect exists without the flag.
- R3 (the mechanism): for each second turn compare `eagle_resume_position` and `eagle_written_before` between the two arms. Reading: a second turn differs in tokens only if (or: the differing second turns are among those where) these differ between the arms; a turn with equal resume position and watermark is equal in tokens. This is a correlation over 12 turns per pair, not a proof; it is reported with the counts.
- R4 (cache off removes it): D(S3-off3, C1024-off3) = 0 in both modes, and EAGLE equals plain on the second turns of S3-off3 (12 of 12). Cache off sets the resume point to 0 for every turn, so what differs when the cache is on is where the second turn starts.
- R5 (EAGLE vs plain, b): count of second turns where mode E differs from mode P, in S3-ser (the simplest schedule), S3-c3 and S3-off3. Reading: if S3-ser differs and S3-off3 does not, the difference is the resume point (EAGLE resumes at min(prefix, head watermark), plain at the full prefix), not decode.
Outcomes (fixed now):
1. R1 fails: chunked-path defect, fix it (the fix and its unit tests are committed before the qualification protocol is written).
2. R1 holds and R2 to R4 hold: the difference is a legitimate property of resumed turns (the numerics of a resumed turn depend on where it restarts, which depends on how the previous turn's rounds were scheduled). No code change to the chunked path; the qualification protocol states resumed-turn criteria accordingly (identity with cache off, and a bounded divergence control with cache on).
3. Anything else (R3 not showing the relation, R4 failing): report as unexplained and treat resumed-turn identity as not established; the qualification protocol then requires the strict criterion and the flag stays off if it fails.
## 4. Limits
12 prompts per arm, one build, one day. The second-turn comparison is for this prompt family (first prompt of each Stage 1 length, 96 + 16 + 64 tokens). R3 is a correlation. Differences are compared as token ids, not as quality.
## 5. Window handling
One window, `host_gpu_session.sh begin` after `idle_gate.sh` reports idle (no connections on :2701, no request lines in the journal for 60 s); work only in `/root/p6-stage/` and the staging dir; `end` restores Granite, health and zero `granite-restore-guard` timers are checked afterwards. Nothing under `/etc/nixos` is touched. The production unit runs generation 811.
