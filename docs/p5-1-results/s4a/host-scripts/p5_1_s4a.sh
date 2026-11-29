#!/usr/bin/env bash
# P5.1 Stage 4a window W7a (gremlin-1, root), detached. Protocol: Granite docs/p5-1-protocols/s4a-drift-PROTOCOL-2026-11-29.md.
# Ten fresh staging launches of the Stage 3c engine build (default numerics) at the production shape (1 session, pool 147,456, max-context 147,456, K5:V4, EAGLE r15long k4),
# in the registered sequence; each runs c9 once (e4: the unscored s9 shakedown, then c9 three passes in file order, as B9 did). Staging only under /root/p5-1-stage.
# The window is closed by `end` in a trap (restores Granite, removes the guard).
set -uo pipefail
S=/root/p5-1-stage; O=$S/raw/s4a; C=$S/c4
export PY=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
BIN=$S/build-s3c3/engine/granite4-infer
STACK="G4_PREFILL_ATTN_VEC=1 G4_PREFILL_GEMM_BM=128 G4_PREFILL_ALIAS=1 G4_REQ_TRACE=1"
mkdir -p $O
cleanup() {
  $S/host_gpu_session.sh end $O/host-state-after-w7a.json >> $O/window.log 2>&1; echo "end rc=$?" >> $O/window.log
  sleep 60; systemctl list-timers --all | grep -c granite-restore-guard > $O/guard-timer-count.txt
  { curl -s -m 5 http://127.0.0.1:2701/health; echo; systemctl is-active granite4-rtx; } > $O/health-after.json 2>&1
  echo "W7a done $(date -u +%H:%M:%S)" >> $O/window.log
}
trap cleanup EXIT
$S/host_gpu_session.sh status $O/host-state-before-w7a.json > $O/status.log 2>&1
$S/host_gpu_session.sh begin $O/host-state-w7a-begin.json >> $O/window.log 2>&1 || exit 1
sleep 20
sha256sum $BIN > $O/binaries.sha256; cat $S/src-s3c3/COMMIT >> $O/binaries.sha256
bash $S/p5_1_s3b_ckpt_check.sh $O/ckpt-before.txt >> $O/window.log 2>&1
rm -rf $C; mkdir -p $C; cp -r $S/c-src/scripts $S/c-src/benchmarks $C/
one() { # label order(file|seed:N) passes shakedown(0|1) [env VAR=val ...] ; body extra from $BODY
  local lab=$1 ord=$2 passes=$3 s9=$4; shift 4
  echo "== $lab order=$ord passes=$passes s9=$s9 env=$* body=${BODY:-} $(date -u +%H:%M:%S)" >> $O/window.log
  bash $S/launch_stage.sh start "$lab" "$BIN" 1 147456 147456 1 $STACK "$@" >> $O/window.log 2>&1
  curl -s -m5 localhost:2711/health >> $O/window.log; echo >> $O/window.log
  ( cd $C
    if [ "$s9" = 1 ]; then
      $PY benchmarks/p5-1/p5_1_s4_run.py s9 http://127.0.0.1:2711 $O/$lab-s9.json --order file --label $lab-s9 > $O/$lab-s9.summary 2>&1; echo "s9 rc=$?" >> $O/window.log
    fi
    $PY benchmarks/p5-1/p5_1_s4_run.py c9 http://127.0.0.1:2711 $O/$lab-c9.json --order "$ord" --passes $passes --body-extra "${BODY:-{\}}" --label $lab-c9 > $O/$lab-c9.summary 2>&1
    echo "c9 rc=$?" >> $O/window.log )
  bash $S/launch_stage.sh stop "$lab" >> $O/window.log 2>&1
  cp $S/logs/$lab.config.json $O/ 2>/dev/null; cp $S/logs/$lab.err $O/$lab.err 2>/dev/null
}
one e1 file 1 0
one e2 seed:20261201 1 0 G4_FORCE_REPREFILL=1
one e3 seed:20261202 1 0
one e4 file 3 1
one e5 seed:20261202 1 0 G4_FORCE_REPREFILL=1
one e6 seed:20261201 1 0
one e7 file 1 0 G4_FORCE_REPREFILL=1
one e8 seed:20261203 1 0 G4_FORCE_REPREFILL=1
BODY='{"temperature":0.7,"seed":99}' one e9 file 1 0
one e10 seed:20261201 1 0 G4_FORCE_REPREFILL=1
bash $S/p5_1_s3b_ckpt_check.sh $O/ckpt-after.txt >> $O/window.log 2>&1
echo "sequence finished $(date -u +%H:%M:%S)" >> $O/window.log
