#!/usr/bin/env bash
# Window Qe command (API level): Q5 matrix. Two passes, reversed order: S3 C3 then C3 S3. 1 warm-up + 3 measured rounds per cell.
. /root/p6-stage/p6_s5_apilib.sh
arm() { # PASS ARM
  local pass="$1" a="$2" label="$2-p$1"
  echo "##### $(date -u +%H:%M:%S) matrix $label"
  case $a in
    S3) start_arm "$label" 3 139264 65536 1 $SH ;;
    C3) start_arm "$label" 3 139264 65536 1 $SH G4_PREFILL_BUDGET=1024 ;;
  esac
  run_client "$QD/matrix/$a-matrix-p$pass.jsonl" "$label" matrix --label "$label" --pass "$pass" --readers 1,2,3 --modes sync,stag --rounds 3 --warm 1
  stop_arm "$label"
  cp $QD/$label.err.gz $QD/matrix/; cp $QD/$label.config.json $QD/matrix/
}
for a in S3 C3; do arm 1 $a; done
for a in C3 S3; do arm 2 $a; done
echo "QE DONE $(date -u +%H:%M:%S)"
