# Cached-25K discrepancy: 2.10 s now vs 0.66 to 0.99 s in docs/journey.md

Data: `analysis/cached25k.json` (per-request trace table), `analysis/sweep.json`, raw in `raw/L*-replay-*.jsonl`, engine trace in
`logs/L*.err.gz`. Fixture: B5 `doc_25k_cached`, 73,727 bytes, 24,892 to 24,903 prompt tokens, same text as `bench_api.py` cached_25k.

## Statement

**Confirmed for the current number:** the cached phase of the B5 cell takes about 2 s because it asks for 128 output tokens, and decode
of 128 tokens at 25K context takes 1.7 to 2.4 s. The cache resume itself costs 0.09 s. The cache is working; there is no regression
in prefix reuse.

**Unproven for the historical number:** `docs/journey.md` does not record the reply length of the 0.66 s and 0.99 s measurements. The
sweep shows 0.66 s corresponds to a reply of about 38 tokens and 0.99 s to about 58 tokens at today's speed. That is consistent with short
replies; it is not evidence of what they were.

## Evidence

1. Resume works (L1, EAGLE on, `target_prefix_matched` 24,881 of 24,899): target tokens recomputed 18, draft tokens recomputed 18,
   `hq0` = 24,881 (the EAGLE head had written 24,895 positions, so it does not trail the prefix), `target_prefill_ms` 89.9, `eagle_catchup_ms` 1.5.
   Identical repeat: recomputed 1 token, 0.20 s total with a 2-token reply.
2. Decode dominates. Same-doc request, reply length swept (`sweep.json`, 3 repeats each, EAGLE on): max_tokens 4 / 16 / 32 / 64 / 128 / 256 take
   0.22 / 0.32 / 0.50 / 1.08 / 1.98 / 3.80 s. Fit for replies of 64 or more tokens: wall = 0.17 s + tokens / 70.6 tok/s.
   The B5 cached phase (128 tokens) therefore lands at 1.98 s (L1) and 2.18 s median in the baseline run (`baseline.json`, range 2.07 to 2.35).
3. EAGLE off (L2): same resume (prefix 24,881, recompute 18, prefill 89.8 ms), only decode differs: wall = 0.16 s + tokens / 52.2 tok/s, 128 tokens 2.61 s,
   identical repeat 0.33 s (plain decodes in chunks of 8 tokens, so a 2-token reply still costs 154 ms).
   The first EAGLE run after a cold request sometimes yields to plain mid-reply (L1 newq rep0: 5 rounds, 2.68 s; reps 1 and 2: 56 and 62 rounds, 1.98 s and 1.96 s).
4. Cache disabled (`G4_FORCE_REPREFILL=1`, L5 EAGLE, L6 plain): every request recomputes all 24,892 to 24,903 tokens, 8.2 to 8.3 s for a 2-token reply
   and 10.1 to 10.7 s for the 128-token one. This is what a missed cache costs; the 2 s case is not that.
5. Interleaved conversations, production shape (L1 and L2, S1): A cold 8.25 s, B cold 5.13 s, then "A new question" has `target_prefix_matched` 0 and
   takes 9.44 s (full re-prefill of 24,896 tokens, 7.85 s). One session holds one conversation. With sessions 3 (L3 EAGLE, L4 plain) A resumes
   (prefix 24,878, 18 tokens recomputed) and takes 1.20 s (L3) and 1.36 s (L4) for 64 tokens. This is a real production limitation, separate from the 2.1 s.
6. Shared repository prefix, different tail (L1): 21.7K-token request after a 22.1K-token one sharing 17,476 tokens: prefix matched 17,476, recomputed 4,221,
   `target_prefill_ms` 1,672 plus catch-up 48 ms, 1.88 s total (2,520 tokens/s on the recomputed tail).
7. Small-tail cost: 1 recomputed token costs 19.6 ms, 18 to 22 tokens cost 89.6 to 89.9 ms (about 4 ms per extra token). Mechanism not isolated.

## Ruled out

Cache miss or eviction (`evicted_pages` 0 everywhere, prefix matched), EAGLE head trailing the prefix (`eagle_written_before` 24,895 at resume), the EAGLE on/off
choice (differs only in decode rate, as predicted), GPU clock state (busy SM clock median 2760 to 2805 MHz in every launch, `memory.json`).

## Not ruled out

Whether the historical run used a different reply length, a different generation (801) or a 3-session launch. Not testable from this host state.
