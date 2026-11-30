#!/usr/bin/env bash
# Shared settings of the P6 stage 2 windows (sourced on gremlin-1). TS = staging dir timestamp (file /root/p6-stage/TS).
export S=/root/p6-stage
export TS="$(cat $S/TS)"
export D=/opt/granite4-rtx-4070-ti-super/staging-$TS
export P6_SRC=$D/src
export PY=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
export LD_LIBRARY_PATH=/run/opengl-driver/lib
bin() { find $D/build -name "$1" -type f | head -1; }
# shipped shape R6 and the full flag stack (protocol section 3)
SHAPE="3 139264 65536"
STACK_V=G4_PREFILL_ATTN_VEC=1; STACK_S=G4_PREFILL_ATTN_VEC=1,G4_PREFILL_GEMM_BM=128,G4_PREFILL_ALIAS=1
FULL="G4_ATTN_SPLIT_TPS=9 G4_REQUIRE_PREFILL_SCRATCH=1 G4_SELFCHECK_PREFILL=1 G4_MIN_RESERVE_MIB=256 G4_PREFILL_ATTN_VEC=1 G4_PREFILL_GEMM_BM=128 G4_PREFILL_ALIAS=1 G4_MEM_LOG=1 G4_REQ_TRACE=1"
finish() { # RAWDIR TAG: restore Granite and record health, guard timers
  $S/host_gpu_session.sh end $1/host-state-after-$2.json >> $1/window.log 2>&1; echo "end rc=$?" >> $1/window.log
  sleep 60
  systemctl list-timers --all | grep -c granite-restore-guard > $1/guard-timer-count.txt
  { curl -s -m 5 http://127.0.0.1:2701/health; echo; systemctl is-active granite4-rtx; } > $1/health-after.json 2>&1
  echo "$2 done $(date -u +%H:%M:%S)" >> $1/window.log
}
