#!/usr/bin/env bash
# P5.1 Stage 2 window W2 (engine-level): smoke, section 2 ident arms, RESUME, refs, faults F1-F3, F5-F8.
# Run on gremlin-1 inside an open GPU window (host_gpu_session.sh begin). Protocol: Granite docs/p5-1-protocols/s2-scheduler-PROTOCOL-2026-11-29.md
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
PYB=/nix/store/jy00n3jp5xj8s40n1fbldmkcr5n7avxc-python3-3.13.15/bin/python3
B=/root/p5-1-stage/build-s2/engine/granite4-infer
P=prompts.jsonl
r() { echo "##### $(date -u +%H:%M:%S) $*"; ./p5_1_iso_run.sh "$@"; }
mkdir -p raw/s2
if [ "${SMOKE:-1}" = 1 ]; then
  r SMOKE-S3-E $B 3 139264 65536 1 $P first_of_group G4_ATTN_SPLIT_TPS=9 G4_SCHED_TRACE=1
  r SMOKE-C1024-E $B 3 139264 65536 1 $P first_of_group G4_ATTN_SPLIT_TPS=9 G4_SCHED_TRACE=1 G4_PREFILL_BUDGET=1024
  cmp <(grep -h '"generated"' raw/iso/SMOKE-S3-E.out | sort) <(grep -h '"generated"' raw/iso/SMOKE-C1024-E.out | sort) && echo "SMOKE IDENTICAL" || echo "SMOKE DIFFERS"
fi
for E in 1 0; do
  t=$([ $E = 1 ] && echo E || echo P)
  r S3-$t $B 3 139264 65536 $E $P all G4_ATTN_SPLIT_TPS=9 G4_SCHED_TRACE=1
  for b in 1024 512 2048; do
    r C$b-$t $B 3 139264 65536 $E $P all G4_ATTN_SPLIT_TPS=9 G4_SCHED_TRACE=1 G4_PREFILL_BUDGET=$b
  done
  r C1024-2-$t $B 2 114688 65536 $E $P all G4_ATTN_SPLIT_TPS=9 G4_SCHED_TRACE=1 G4_PREFILL_BUDGET=1024
done
echo "IDENT DONE $(date -u +%H:%M:%S)"
$PYB p5_1_s2_engine.py refs raw/s2 2>&1 | tail -3
$PYB p5_1_s2_engine.py resume raw/s2 2>&1 | tail -6
for t in F1 F2e F2p F3 F5 F5b F6 F7 F8; do
  echo "##### $(date -u +%H:%M:%S) fault $t"
  $PYB p5_1_s2_engine.py fault raw/s2 $t 2>&1 | tail -3
done
echo "W2 DONE $(date -u +%H:%M:%S)"
