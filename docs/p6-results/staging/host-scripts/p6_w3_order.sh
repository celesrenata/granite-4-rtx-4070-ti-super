#!/usr/bin/env bash
# P6 stage 2 window W3: order sensitivity on the 200 risk-class c9 cases. O1 cache ON file order, O2 cache ON seed:20261202, O3 cache OFF file order, O4 cache OFF seed:20261202.
# Needs $S/c4 (copy of the P5.1 Stage 4a benchmarks/ and scripts/ tree: frozen golden_eval + b9 cases) and $S/risk-ids.json (the 200 risk-class c9 ids).
. /root/p6-stage/p6_env.sh
R=$S/raw/w3; mkdir -p $R
trap 'finish $R w3' EXIT
$S/idle_gate.sh $R/idle-gate.txt || { echo "not idle, window not started" >> $R/window.log; trap - EXIT; exit 2; }
$S/host_gpu_session.sh status $R/host-state-before-w3.json > /dev/null 2>&1
$S/host_gpu_session.sh begin $R/host-state-w3-begin.json >> $R/window.log 2>&1 || exit 1
sleep 20
{ sha256sum "$(bin granite4-infer)"; cat $D/COMMIT; } > $R/binaries.sha256
one() { # label order [VAR=val ...]
  local lab=$1 ord=$2; shift 2
  echo "== $lab order=$ord $* $(date -u +%H:%M:%S)" >> $R/window.log
  $S/client/scripts/gpu_sample.sh start $R/gpu-$lab.csv >/dev/null 2>&1
  $S/launch_stage.sh start "$lab" "$(bin granite4-infer)" $SHAPE 1 $FULL "$@" >> $R/window.log 2>&1 < /dev/null
  ( cd $S/c4 && $PY benchmarks/p5-1/p5_1_s4_run.py c9 http://127.0.0.1:2711 $R/$lab-c9.json --order $ord --ids-file $S/risk-ids.json --label $lab > $R/$lab-c9.summary 2>&1
    echo "c9 rc=$?" >> $R/window.log )
  $S/client/scripts/gpu_sample.sh stop $R/gpu-$lab.csv >/dev/null 2>&1
  $S/launch_stage.sh stop "$lab" >> $R/window.log 2>&1
  cp $S/logs/$lab.config.json $S/logs/$lab.err $R/ 2>/dev/null
}
one O1 file
one O3 file G4_FORCE_REPREFILL=1
one O2 seed:20261202
one O4 seed:20261202 G4_FORCE_REPREFILL=1
