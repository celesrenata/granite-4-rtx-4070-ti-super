#!/usr/bin/env bash
# P5.1 Stage 3c quality window W8 (gremlin-1, root), detached. Protocol: Granite docs/p5-1-protocols/s3c-quality-PROTOCOL-2026-11-29.md.
# Six fresh staging launches (production shape: 1 session, pool 147,456, max-context 147,456, EAGLE r15long k4, K5:V4) of the same engine build, arms
# interleaved B F F B B F (bf16 / fp8), each with its own request-order seed; per launch c9 (720, --final protocol check) then real50 dev and held-out.
# Staging only under /root/p5-1-stage; /etc/nixos is never touched. The window is closed by `end` in a trap (restores Granite, removes the guard).
set -uo pipefail
S=/root/p5-1-stage; O=$S/raw/s3c4; C=$S/c
export PY=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
BIN=$S/build-s3c3/engine/granite4-infer
STACK="G4_PREFILL_ATTN_VEC=1 G4_PREFILL_GEMM_BM=128 G4_PREFILL_ALIAS=1 G4_REQ_TRACE=1"
mkdir -p $O
cleanup() {
  $S/host_gpu_session.sh end $O/host-state-after-w8.json >> $O/window.log 2>&1; echo "end rc=$?" >> $O/window.log
  sleep 60; systemctl list-timers --all | grep -c granite-restore-guard > $O/guard-timer-count.txt
  { curl -s -m 5 http://127.0.0.1:2701/health; echo; systemctl is-active granite4-rtx; } > $O/health-after.json 2>&1
  echo "W8 done $(date -u +%H:%M:%S)" >> $O/window.log
}
trap cleanup EXIT
$S/host_gpu_session.sh status $O/host-state-before-w8.json > $O/status.log 2>&1
$S/host_gpu_session.sh begin $O/host-state-w8-begin.json >> $O/window.log 2>&1 || exit 1
sleep 20
sha256sum $BIN > $O/binaries.sha256; cat $S/src-s3c3/COMMIT >> $O/binaries.sha256
bash $S/p5_1_s3b_ckpt_check.sh $O/ckpt-before.txt >> $O/window.log 2>&1
rm -rf $C; mkdir -p $C; cp -r $S/c-src/scripts $S/c-src/benchmarks $C/
one() { # label seed [extra env]
  local lab=$1 seed=$2; shift 2
  echo "== $lab seed $seed $(date -u +%H:%M:%S)" >> $O/window.log
  bash $S/launch_stage.sh start "$lab" "$BIN" 1 147456 147456 1 $STACK "$@" >> $O/window.log 2>&1
  curl -s -m5 localhost:2711/health >> $O/window.log; echo >> $O/window.log
  ( cd $C
    for ds in c9 real50dev real50held; do
      $PY benchmarks/p5-1/p5_1_s3c_quality_run.py $ds http://127.0.0.1:2711 $seed $O/$lab-$ds.json --label $lab-$ds > $O/$lab-$ds.summary 2>&1
      echo "$ds rc=$?" >> $O/window.log
    done )
  bash $S/launch_stage.sh stop "$lab" >> $O/window.log 2>&1
  cp $S/logs/$lab.config.json $O/ 2>/dev/null; cp $S/logs/$lab.err $O/$lab.err 2>/dev/null
}
one bf16-r1 20261201
one fp8-r1  20261201 G4_PREFILL_FP8=1
one fp8-r2  20261202 G4_PREFILL_FP8=1
one bf16-r2 20261202
one bf16-r3 20261203
one fp8-r3  20261203 G4_PREFILL_FP8=1
bash $S/p5_1_s3b_ckpt_check.sh $O/ckpt-after.txt >> $O/window.log 2>&1
echo "quality sequence finished $(date -u +%H:%M:%S)" >> $O/window.log
