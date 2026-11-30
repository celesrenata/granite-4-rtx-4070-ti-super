#!/usr/bin/env bash
# P5.1 W1 part 3: fail-closed / self-check device tests (protocol section 4), device test suite, parity gate, one diagnostic launch.
cd /root/p5-1-stage
NEW=/root/p5-1-stage/build-s1/engine/granite4-infer
OLD=/root/p5-0-stage/build-instr/engine/granite4-infer
T9=G4_ATTN_SPLIT_TPS=9
f() { echo "##### $(date -u +%H:%M:%S) $*"; ./p5_1_fc.sh "$@"; }
# 1-3: pool too large for the card (P5.0 reproduction), sessions 1, no EAGLE
f fc1-require-pool162000 $NEW 1 162000 147456 0 G4_REQUIRE_PREFILL_SCRATCH=1
f fc2-unset-pool162000 $NEW 1 162000 147456 0
f fc3-selfcheck-unset-pool162000 $NEW 1 162000 147456 0 G4_SELFCHECK_PREFILL=1
# chosen shape R6: 3 sessions, pool 139,264, max-context 65,536, EAGLE, split pinned
f fc4-min100000 $NEW 3 139264 65536 1 $T9 G4_REQUIRE_PREFILL_SCRATCH=1 G4_SELFCHECK_PREFILL=1 G4_MIN_RESERVE_MIB=100000
f fc5-recommended-512 $NEW 3 139264 65536 1 $T9 G4_REQUIRE_PREFILL_SCRATCH=1 G4_SELFCHECK_PREFILL=1 G4_MIN_RESERVE_MIB=512
f fc5b-min529 $NEW 3 139264 65536 1 $T9 G4_REQUIRE_PREFILL_SCRATCH=1 G4_SELFCHECK_PREFILL=1 G4_MIN_RESERVE_MIB=529
f fc6-min-without-selfcheck $NEW 3 139264 65536 1 $T9 G4_MIN_RESERVE_MIB=512
f fc7-flags-unset $NEW 3 139264 65536 1 $T9
f fc7b-flags-unset-old-build $OLD 3 139264 65536 1 $T9
f fc8-selfcheck-29651 $NEW 3 139264 65536 1 $T9 G4_REQUIRE_PREFILL_SCRATCH=1 G4_SELFCHECK_PREFILL=1 G4_SELFCHECK_TOKENS=29651
f fc9-production-shape-min256 $NEW 1 147456 147456 1 G4_REQUIRE_PREFILL_SCRATCH=1 G4_SELFCHECK_PREFILL=1 G4_MIN_RESERVE_MIB=256
f fc10-R7-min256 $NEW 3 147456 65536 1 $T9 G4_REQUIRE_PREFILL_SCRATCH=1 G4_SELFCHECK_PREFILL=1 G4_MIN_RESERVE_MIB=256
f fc11-R6-selfcheck-noeagle $NEW 3 139264 65536 0 $T9 G4_REQUIRE_PREFILL_SCRATCH=1 G4_SELFCHECK_PREFILL=1
# diagnostic (exploratory, not pre-registered): is the post-ready memory growth lazy CUDA module loading?
echo "##### $(date -u +%H:%M:%S) DIAG R6 with CUDA_MODULE_LOADING=EAGER"
for rep in a b; do ./p5_1_mem_run.sh DIAG-eager-$rep $NEW 3 139264 65536 $T9 G4_ATTN_SPLIT_TPS=9 CUDA_MODULE_LOADING=EAGER; done
echo "FC DONE $(date -u +%H:%M:%S)"
