#!/usr/bin/env bash
# P5.1 Stage 4a addendum window W7a2 (gremlin-1, root), detached. Protocol: Granite docs/p5-1-protocols/s4a-drift-ADDENDUM-2026-11-29.md.
# Six fresh launches at the production shape (1 session, pool 147,456, max-context 147,456, K5:V4, EAGLE r15long k4), c9 once in file order, cache on, no extra request fields:
#   g1 production binary (nix store v5zd4, the deployed gen-810 engine)   g2 Stage 3c build, G4_REQ_TRACE only (no stack flags)   g3 g2 + G4_PREFILL_ATTN_VEC=1
#   g4 g2 + G4_PREFILL_GEMM_BM=128   g5 g2 + G4_PREFILL_ALIAS=1   g6 production binary again.
set -uo pipefail
S=/root/p5-1-stage; O=$S/raw/s4a2; C=$S/c4
export PY=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
NEW=$S/build-s3c3/engine/granite4-infer; PROD=/nix/store/v5zd4gdz3576jijm9fv9amdz50z3pzf0-granite4-engine-cuda-0.0.1/bin/granite4-infer
mkdir -p $O
cleanup() {
  $S/host_gpu_session.sh end $O/host-state-after-w7a2.json >> $O/window.log 2>&1; echo "end rc=$?" >> $O/window.log
  sleep 60; systemctl list-timers --all | grep -c granite-restore-guard > $O/guard-timer-count.txt
  { curl -s -m 5 http://127.0.0.1:2701/health; echo; systemctl is-active granite4-rtx; } > $O/health-after.json 2>&1
  echo "W7a2 done $(date -u +%H:%M:%S)" >> $O/window.log
}
trap cleanup EXIT
$S/host_gpu_session.sh status $O/host-state-before-w7a2.json > $O/status.log 2>&1
$S/host_gpu_session.sh begin $O/host-state-w7a2-begin.json >> $O/window.log 2>&1 || exit 1
sleep 20
sha256sum $NEW $PROD > $O/binaries.sha256; cat $S/src-s3c3/COMMIT >> $O/binaries.sha256
rm -rf $C; mkdir -p $C; cp -r $S/c-src/scripts $S/c-src/benchmarks $C/
one() { # label bin [env ...]
  local lab=$1 bin=$2; shift 2
  echo "== $lab bin=$bin env=$* $(date -u +%H:%M:%S)" >> $O/window.log
  bash $S/launch_stage.sh start "$lab" "$bin" 1 147456 147456 1 "$@" >> $O/window.log 2>&1
  curl -s -m5 localhost:2711/health >> $O/window.log; echo >> $O/window.log
  ( cd $C
    $PY benchmarks/p5-1/p5_1_s4_run.py c9 http://127.0.0.1:2711 $O/$lab-c9.json --order file --label $lab-c9 > $O/$lab-c9.summary 2>&1
    echo "c9 rc=$?" >> $O/window.log )
  bash $S/launch_stage.sh stop "$lab" >> $O/window.log 2>&1
  cp $S/logs/$lab.config.json $S/logs/$lab.err $O/ 2>/dev/null
}
one g1 $PROD G4_REQ_TRACE=1
one g2 $NEW G4_REQ_TRACE=1
one g3 $NEW G4_REQ_TRACE=1 G4_PREFILL_ATTN_VEC=1
one g4 $NEW G4_REQ_TRACE=1 G4_PREFILL_GEMM_BM=128
one g5 $NEW G4_REQ_TRACE=1 G4_PREFILL_ALIAS=1
one g6 $PROD G4_REQ_TRACE=1
echo "sequence finished $(date -u +%H:%M:%S)" >> $O/window.log
