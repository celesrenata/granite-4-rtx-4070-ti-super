# P5.1 Stage 4a addendum: engine build and kept prefill flags as controls (registered 2026-11-29, before window W7a2 and after the first launch e1 of window W7a)
This addendum was written after the result of launch e1 of the main Stage 4a window was seen, and before any other Stage 4a result: e1 (Stage 3c build `build-s3c3`, the kept Stage 3a/3b flags, file order, fresh launch) scored risk accuracy 0.755 and its replies were byte-identical to the P5.0 live rerun (production binary, file order, risk 0.610) in 188 of 720 cases (0.261). The main protocol (`s4a-drift-PROTOCOL-2026-11-29.md`) varies order, cache, state and sampling on one build and compares with the production-binary runs only as stored comparators; e1 shows the build or the kept flags may differ from the production binary on these prompts. That would confound every comparison of the main protocol with P5.0 and B9, so it is controlled here. Tooling: Bonsai `benchmarks/p5-1/p5_1_s4a2.sh` and the extended `p5_1_s4a_analyze.py`, commit 39497c5. The main protocol's rules R1 to R5 are unchanged and are evaluated on their own launches.
## Design
Six fresh launches (window W7a2), production shape (1 session, pool 147,456, max-context 147,456, `G4_DRAFT_KV=4 G4_KV8=5`, EAGLE r15long k4, `G4_REQ_TRACE=1`), production `granite4-api` of generation 810 on staging port 2711, c9 one pass in file order (frozen files verified), cache on, no extra request fields, in this order:
| launch | engine binary | extra env | question |
| --- | --- | --- | --- |
| g1 | production binary `/nix/store/v5zd4gdz3576jijm9fv9amdz50z3pzf0-granite4-engine-cuda-0.0.1` (the deployed generation-810 engine, the one B9 and the P5.0 rerun used) | none | does the staging harness reproduce the live production reply stream? |
| g2 | `build-s3c3` | none (no stack flags) | does the Stage 3c build with default flags equal the production binary? |
| g3 | `build-s3c3` | `G4_PREFILL_ATTN_VEC=1` | does this kept flag change replies on c9 prompts? |
| g4 | `build-s3c3` | `G4_PREFILL_GEMM_BM=128` | same for the 128-row GEMM tile |
| g5 | `build-s3c3` | `G4_PREFILL_ALIAS=1` | same for the scratch alias |
| g6 | production binary | none | rerun of g1 (launch determinism of the production binary) |
Comparators (stored): P5.0 `P810live-c9` pass 0 (live production service, file order), Stage 4a e1 (`build-s3c3` with all three kept flags).
## Rules (byte identity of the 720 replies; thresholds as in the main protocol)
- **A1** (the staging harness reproduces production) holds if g1 against P810live pass 0 and g6 against g1 both have identity at least 0.99.
- **A3** (the Stage 3c build with default flags equals the production binary on c9) holds if g2 against g1 has identity at least 0.99.
- **A2** (the kept stack flags are bit-identical on c9 prompts) holds if e1 against g2, g3 against g2, g4 against g2 and g5 against g2 all have identity at least 0.99.
Consequences, fixed now: if A1 fails, staging runs are not transferable to the live service for this prompt set and every statement in Stage 4 is about the staging harness only; the report says so and names the next control (live-service process age). If A3 fails, the Stage 3c build is not numerically the production binary in default configuration on c9 prompts: this is recorded as a finding against the Stage 1 to 3 statement "defaults unchanged" for short prompts (the evidence for it was the 12-prompt DEF arm, the 60 isolation prompts of 1,024 tokens and above and the device tests) and is reported in the Stage 4 summary; no Stage 1 to 3 conclusion is edited. If A2 fails, the failing flag is named: its Stage 3 "bit-identical" claim does not hold on short prompts, which is recorded in the Stage 4 summary as an open item for the user (the flags stay off by default; nothing is activated). Risk accuracy of g1 to g6 with intervals and paired differences (`PAIRED` in the analyzer) are descriptive.
## Not claimed
Byte identity on one prompt family, one pass, one card. A difference found here says the numerics differ; it does not say which kernel. Isolating the kernel is not part of this addendum.
## Window protocol
As in the main protocol: `host_gpu_session.sh status/begin/end`, staging only, `end` in a trap, `:2701/health` ok and no `granite-restore-guard` timer afterwards, host state JSON files committed. The window runs after W7a ends (never concurrently).
