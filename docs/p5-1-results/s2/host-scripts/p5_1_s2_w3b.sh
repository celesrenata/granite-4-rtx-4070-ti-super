#!/usr/bin/env bash
# P5.1 Stage 2 window W3b: section 6. Sessions 3 vs 4 (arms S3b, S4b, readers 3 and 4, two passes reversed), P0 at 4 readers (validation
# reference for the 4-reader keys), and the idle-conversation cache (P0, S3b, S4b; first launch of each).
source /root/p5-1-stage/p5_1_s2_lib.sh
SH="G4_ATTN_SPLIT_TPS=9 G4_SCHED_TRACE=1 G4_REQ_TRACE=1"
arm() { # PASS ARM(P0|S3b|S4b) WHAT(matrix4|matrix34) IDLE(0|1)
  local pass="$1" a="$2" what="$3" idle="$4" label="$2-p$1"
  echo "##### $(date -u +%H:%M:%S) $label ($what, idle=$idle)"
  case $a in
    P0) start_arm "$label" $BIN 1 147456 147456 1 G4_SCHED_TRACE=1 G4_REQ_TRACE=1 ;;
    S3b) start_arm "$label" $BIN 3 139264 65536 1 $SH ;;
    S4b) start_arm "$label" $BIN 4 139264 65536 1 $SH ;;
  esac
  [ "$idle" = 1 ] && run_client "raw/s2/idle/$a-idle4.jsonl" "$label" idle4 --label "$label" --repeats 3
  rd=$([ "$what" = matrix4 ] && echo 4 || echo 3,4)
  run_client "raw/s2/matrix/$a-matrix-p${pass}b.jsonl" "$label" matrix --label "$label" --pass "$pass" --readers $rd --modes sync,stag --rounds 3 --warm 1
  stop_arm "$label"
  cp raw/s2/$label.err.gz raw/s2/matrix/; cp raw/s2/$label.config.json raw/s2/matrix/
  [ "$idle" = 1 ] && cp raw/s2/$label.err.gz "raw/s2/idle/$a.err.gz"
}
arm 1 P0 matrix4 1
arm 1 S3b matrix34 1
arm 1 S4b matrix34 1
arm 2 S4b matrix34 0
arm 2 S3b matrix34 0
arm 2 P0 matrix4 0
echo "W3b DONE $(date -u +%H:%M:%S)"
