#!/usr/bin/env bash
# P5.1 Stage 4c window (gremlin-1, root), detached. Protocol: Granite docs/p5-1-protocols/s4c-unit-conversion-PROTOCOL-2026-11-29.md.
#   p5_1_s4c.sh dev            window W8a: DEV split only. 3 fresh launches (production shape), each runs the five variants V0..V4 (rotated order) over the DEV find-contradictions
#                              cases (223) in the seeded order 2026120k; replicate k = 1..3.
#   p5_1_s4c.sh held VARIANT   window W8b: the one confirmation on the HELD-OUT split (97 cases): 3 fresh launches, each runs V0 and VARIANT (order alternates).
# The id file of the side that is not being run is not read. Staging only under /root/p5-1-stage; Granite is restored by `end` in a trap.
set -uo pipefail
MODE=${1:?dev|held}; VAR=${2:-}
S=/root/p5-1-stage; O=$S/raw/s4c-$MODE; C=$S/c4; export LD_LIBRARY_PATH=/run/opengl-driver/lib
export PY=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
BIN=$S/build-s3c3/engine/granite4-infer
STACK="G4_PREFILL_ATTN_VEC=1 G4_PREFILL_GEMM_BM=128 G4_PREFILL_ALIAS=1 G4_REQ_TRACE=1"
W=W8a; IDS=$S/s4c-dev-ids.json; [ "$MODE" = held ] && { W=W8b; IDS=$S/s4c-held-ids.json; }
mkdir -p $O
cleanup() {
  $S/host_gpu_session.sh end $O/host-state-after-$W.json >> $O/window.log 2>&1; echo "end rc=$?" >> $O/window.log
  sleep 60; systemctl list-timers --all | grep -c granite-restore-guard > $O/guard-timer-count.txt
  { curl -s -m 5 http://127.0.0.1:2701/health; echo; systemctl is-active granite4-rtx; } > $O/health-after.json 2>&1
  echo "$W done $(date -u +%H:%M:%S)" >> $O/window.log
}
trap cleanup EXIT
[ -s "$IDS" ] || { echo "no id file $IDS" > $O/ABORT.txt; exit 1; }
$S/host_gpu_session.sh status $O/host-state-before-$W.json > $O/status.log 2>&1
$S/host_gpu_session.sh begin $O/host-state-$W-begin.json >> $O/window.log 2>&1 || exit 1
sleep 20
sha256sum $BIN $IDS > $O/binaries.sha256; cat $S/src-s3c3/COMMIT >> $O/binaries.sha256
rm -rf $C; mkdir -p $C; cp -r $S/c-src/scripts $S/c-src/benchmarks $C/
for r in 1 2 3; do
  lab=s4c-$MODE-r$r
  if [ "$MODE" = dev ]; then
    all=(V0 V1 V2 V3 V4); vs=(); for i in 0 1 2 3 4; do vs+=(${all[$(( (i + r - 1) % 5 ))]}); done
  else
    if [ $((r % 2)) = 1 ]; then vs=(V0 $VAR); else vs=($VAR V0); fi
  fi
  echo "== $lab variants=${vs[*]} $(date -u +%H:%M:%S)" >> $O/window.log
  bash $S/launch_stage.sh start "$lab" "$BIN" 1 147456 147456 1 $STACK >> $O/window.log 2>&1
  curl -s -m5 localhost:2711/health >> $O/window.log; echo >> $O/window.log
  ( cd $C
    for v in "${vs[@]}"; do
      $PY benchmarks/p5-1/p5_1_s4_run.py c9 http://127.0.0.1:2711 $O/r$r-$v-c9.json --order seed:2026120$r --ids-file $IDS --variant $v --label r$r-$v > $O/r$r-$v-c9.summary 2>&1
      echo "$v rc=$?" >> $O/window.log
    done )
  bash $S/launch_stage.sh stop "$lab" >> $O/window.log 2>&1
  cp $S/logs/$lab.config.json $S/logs/$lab.err $O/ 2>/dev/null
done
echo "sequence finished $(date -u +%H:%M:%S)" >> $O/window.log
