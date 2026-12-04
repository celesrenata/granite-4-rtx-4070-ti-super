# Full-size 131,072-position run on gremlin-1 (window 5, 2026-12-04)
Everything below is **measured** unless marked estimate. Raw files: `window5-full131k/e2e-full/` (`FP.json`, `FR.json`, `fref.json`, `summary-full.json`, 1 s samples in `*.samples.csv`, engine stderr in `*.engine.err`), window log and restore check in `window5-full131k/`.
Command: `e2e_two_session.py --phase full` inside `window.sh exec` (GPU was free at start, nothing killed). Engine: this branch's build, `--max-context 131072 --sessions 2 --kv-pool-tokens 131072 --kv-park-mib 12432 --queue-control --eagle .../r15long.safetensors --eagle-k 4`, K5:V4 (live `G4_*` environment), queue timeout 900 s, queue max 32.
Host before launch: 93 GiB total, 63 GiB available (`free -g`), live service stopped by the window.

## Scenario
Conversations A and B: turn 1 = 128,000-token prompt (cold), turn 2 = 129,500, turn 3 = 131,000 tokens (previous prompt + previous output + new corpus tokens), 48 new tokens per turn, temperature 0, seed 0. Order A1 B1 A2 B2 A3 B3, then C1 and D1 (two fresh 128,000-token conversations) submitted at the same instant. After turn 3 each of A and B holds 131,048 positions.
Reference (phase FR): same engine shape, parking off, A1-A3, B1-B3, C1, D1 each alone in order. The parked run (FP) builds its prompts from the reference outputs, so the prompts are identical.

## Result
| Turn | Prompt tokens | Client s | Target prefill ms | Queue ms (incl. swap) | Resumed from | Swap events (pages, ms) | Output = reference |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 | 128,000 | 104.64 | 99,756.6 | 58.8 | cold | none | yes |
| B1 | 128,000 | 105.10 | 99,918.6 | 570.2 | cold | park A 1,955 pages 529.5 | yes |
| A2 | 129,500 | 5.38 | 2,127.5 | 1,314.4 | 128,047 | park B 1,978 565.0; restore A 1,955 597.7 | yes |
| B2 | 129,500 | 5.50 | 2,148.5 | 1,247.9 | 128,047 | park A 2,002 567.2; restore B 1,978 614.5 | yes |
| A3 | 131,000 | 5.36 | 2,154.2 | 1,269.2 | 129,547 | park B 2,025 580.3; restore A 2,002 604.8 | yes |
| B3 | 131,000 | 5.45 | 2,151.6 | 1,281.6 | 129,547 | park A 2,048 588.0; restore B 2,025 617.7 | yes |
| C1 | 128,000 | 211.28 | 99,929.7 | 617.3 | cold | park B 2,002 556.9; park A 1,955 529.2 | yes |
| D1 | 128,000 | 106.31 | 99,776.1 | 106,584.3 | cold | none | yes |
C1 and D1 were submitted together; the engine admitted one first (it carries the 617 ms queue), the other waited 106.6 s behind that prefill. The pair finished in 211.3 s wall. The table labels follow the client thread, the engine trace order is in `FP.json` (`pair_engine_queue_ms` 617.3 / 106,584.3).

- **Cold 128K prefill:** A1 104.6 s, B1 105.1 s client time, of which 99.8-99.9 s target prefill (1,244-1,282 prompt tokens/s), 2.85 s EAGLE draft catch-up, 1.7-1.8 s decode of 48 tokens. The parking-off reference took 104.2 s (A1, B1, C1, D1: 104.2-104.4 s), so parking adds no measurable cost to a cold prefill (B1 includes a 0.53 s park of A inside its queue time).
- **Resumed turn at 129.5K-131K positions:** 5.36-5.50 s client time with parking on against 3.9 s for the same turn with parking off and one conversation per engine: +1.5 s, of which the park + restore pair is 1.17-1.22 s (sum of the two events) and the rest is queue handling.
- **Park / restore at full size:** A3 (131,048 positions after the turn) was parked in full during B3: 2,048 pages, 588.0 ms; the matching restore of B (2,025 pages, 617.7 ms). Park 529-588 ms for 1,955-2,048 pages, restore 598-618 ms for 1,955-2,025 pages (11.7-12.0 GB/s park, 10.4-10.9 GB/s restore as reported by the engine).
- **Totals:** 7 parks, 4 restores, 0 drops. 4 resumed turns each resumed from 128,047-129,547 matched positions, no re-prefill.
- **Output equality:** the 48 output token ids of all 8 parked turns (A1-A3, B1-B3, C1, D1) are identical to the parking-off reference of the same turn (`outputs_equal_reference_all_8_turns` true, `first_diff` absent). The comparison is token-id equality of the full generated sequence, not text similarity. Nothing was left unreferenced; no turn lacked a reference.
- **Reserve:** `reserve_mib` 858 (default self-check), unchanged from the earlier measurement at maxContext 131,072 (858 with the 131,056-token self-check, `e2e/M.json`).
- **VRAM peak:** 15,175 MiB of 16,376 MiB (nvidia-smi, 1 s samples over the whole parked run; 15,137 MiB right after ready). 1,201 MiB below the card total. The parking-off reference peaked at 15,145 MiB.
- **Host RSS:** peak 22,830,660 KiB (22.8 GB) with parking on; the parking-off reference peaked at 10,097,756 KiB (10.1 GB). Host store alloc took 8,576 ms in this run (2.8 s in earlier runs; cause not investigated, estimate: page-cache pressure after the other windows). Engine boot 58.4 s.
- **Host RAM after the window:** 45 GiB available (page cache refilled), live service restored.

## Queue timeout (900 s)
Measured 128K cold prefill: 105.1 s (client), 106.3 s for the second of a simultaneous pair, plus about 1.2 s for a full swap. A request arriving behind k cold 128K requests waits about k x 106 s, so 900 s covers 8 of them (900 / 106.3 = 8.5, calculation). For two sessions the longest wait seen was 106.6 s, 12 % of the timeout. **Verdict: 900 s is adequate; the default is unchanged.** Note that the depth bound of 32 is larger than what 900 s can drain at 128K (about 8 cold requests); in that situation the timeout fires first and later requests get 503 `queue_timeout`, which is the intended behaviour. Estimate, not measured: a queue deeper than two cold requests (no third session exists in this deployment).
