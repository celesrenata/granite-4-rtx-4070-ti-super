#!/usr/bin/env bash
# P5.1 Stage 2 window W3: section 4 matrix. Two passes, reversed order: P0 S3 C3 then C3 S3 P0. 1 warm-up + 3 measured rounds per cell.
source /root/p5-1-stage/p5_1_s2_lib.sh
SH="G4_ATTN_SPLIT_TPS=9 G4_SCHED_TRACE=1 G4_REQ_TRACE=1"
arm() { # PASS ARM
  local pass="$1" a="$2" label="$2-p$1"
  echo "##### $(date -u +%H:%M:%S) matrix $label"
  case $a in
    P0) start_arm "$label" $BIN 1 147456 147456 1 G4_SCHED_TRACE=1 G4_REQ_TRACE=1 ;;
    S3) start_arm "$label" $BIN 3 139264 65536 1 $SH ;;
    C3) start_arm "$label" $BIN 3 139264 65536 1 $SH G4_PREFILL_BUDGET=1024 ;;
  esac
  run_client "raw/s2/matrix/$a-matrix-p$pass.jsonl" "$label" matrix --label "$label" --pass "$pass" --readers 1,2,3 --modes sync,stag --rounds 3 --warm 1
  stop_arm "$label"
  cp raw/s2/$label.err.gz raw/s2/matrix/; cp raw/s2/$label.config.json raw/s2/matrix/
}
for a in P0 S3 C3; do arm 1 $a; done
for a in C3 S3 P0; do arm 2 $a; done
echo "W3 DONE $(date -u +%H:%M:%S)"
