# P6 Stage 3 addendum: repeat of the seed-order arms (registered 2026-11-30 after windows LW and SW, before the repeats)
Main protocol: `live-diagnosis-PROTOCOL-2026-11-30.md`. Windows LW (live unit) and SW (exact-copy staging) ran as registered; both ended healthy (health ok, 0 guard timers, no `p6-diag-*` unit, `/var/lib/granite4-diag` removed).

## What was seen before this addendum
Risk accuracy (200 cases) and identity, from `docs/p6-results/live-diagnosis/diag.json` as scored by `p6_s3_diag_analyze.py`:
- File order, cache on: live L2 0.755 and exact copy X1 0.755, 720 of 720 replies byte-identical (identity 1.0). Cache off X2 0.785.
- Order `seed:20261202`, cache on: live L3 0.645 and exact copy X3 0.575, identity 0.746 (537 of 720). Cache off X4 0.785, identical to X2 (720 of 720).
- Main-protocol rule B reads "supported" because L3 against X3 is below 0.90, while L2 against X1 is 1.0. One pair is a single run of each environment; the main protocol did not register a repeat.

## Registered repeats
To separate a repeatable live-versus-exact-copy difference from run-to-run variation, each seed-order arm is run once more from a fresh process, same harness, same order, same procedure as the first run:
- **L3r**: live unit, fresh restart, c9 `seed:20261202` once (window LW2, idle-gated, guard timer armed, restart only, as LW).
- **X3r**: exact copy (transient unit `p6-diag-X3r`, cache on, as X3), c9 `seed:20261202` once (window SW2, live unit stopped by `begin`, restored by `end`).
Order: LW2, then SW2.

## Rules (fixed now)
Identity = fraction of byte-identical replies.
- **Self-reproduction.** An environment reproduces itself if the repeat against its first run has identity at least 0.99 (L3r against L3, X3r against X3). Below 0.90: run-to-run variation exists in that environment with the cache on.
- **B (final, replaces the single-pair reading).** If both environments reproduce themselves and L3 against X3 stays below 0.90 (and L3r against X3r below 0.90): a repeatable live-versus-exact-copy difference exists for this order and is a property of the environment, supported. The report then lists what still differs between the two (bind address 0.0.0.0 against 127.0.0.1, gate and state path, how the unit is started, history of earlier arms) and states that this stage does not isolate which of them acts. If either environment fails to reproduce itself (below 0.90), the L3 against X3 difference is within run-to-run variation and B is **not supported** by it. If both reproduce themselves at 0.90 to 0.99 or the pairs are mixed, B is inconclusive.
- **A, C, D and the gap statement** keep their main-protocol rules and values; the repeats do not change them, except that if an environment does not reproduce itself the gap statement also says that cache-on runs are not even self-reproducible in that environment.
Exploratory, after the runs and labelled so in the report: identity of L2, L3, X1, X3 against the stored P5.1 Stage 4a staging launches e1 (file order, cache on) and e3 (`seed:20261202`, cache on), `docs/p5-1-results/s4a/raw/`.
