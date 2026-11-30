#!/usr/bin/env bash
# P6 stage 2 window W2: worst workload, S1 S2 S3 (cache ON, shipped) and N1 (cache OFF, diagnostic), fixed order S1 N1 S2 S3. Protocol section 4.
. /root/p6-stage/p6_env.sh
R=$S/raw/w2; mkdir -p $R
trap 'finish $R w2' EXIT
$S/idle_gate.sh $R/idle-gate.txt || { echo "not idle, window not started" >> $R/window.log; trap - EXIT; exit 2; }
$S/host_gpu_session.sh status $R/host-state-before-w2.json > /dev/null 2>&1
$S/host_gpu_session.sh begin $R/host-state-w2-begin.json >> $R/window.log 2>&1 || exit 1
sleep 20
{ sha256sum "$(bin granite4-infer)"; cat $D/COMMIT; } > $R/binaries.sha256
$S/ckpt_check.sh $R/ckpt-before.txt > /dev/null
for spec in "S1" "N1 G4_FORCE_REPREFILL=1" "S2" "S3"; do
  set -- $spec; lab=$1; shift
  echo "== $lab $* $(date -u +%H:%M:%S)" >> $R/window.log
  $S/p6_mem_run.sh $lab "$@" >> $R/window.log 2>&1
  cp $S/logs/$lab.config.json $S/logs/$lab.err $S/logs/$lab.launch $S/logs/$lab.warm.json $R/ 2>/dev/null
done
$S/ckpt_check.sh $R/ckpt-after.txt > /dev/null
