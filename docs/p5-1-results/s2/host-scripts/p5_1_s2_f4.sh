#!/usr/bin/env bash
# P5.1 Stage 2 F4 (client disconnect through the staging API), with the p5-1 frontend (api-s2.sh). a: GRANITE_ENGINE_CANCEL=1; b: unset.
source /root/p5-1-stage/p5_1_s2_lib.sh
export API=/root/p5-1-stage/api-s2.sh
SH="G4_ATTN_SPLIT_TPS=9 G4_SCHED_TRACE=1 G4_REQ_TRACE=1"
for v in a b; do
  label=F4$v
  echo "##### $(date -u +%H:%M:%S) F4 $label"
  extra=(G4_PREFILL_BUDGET=512)
  [ $v = a ] && extra+=(GRANITE_ENGINE_CANCEL=1)
  start_arm $label $BIN 3 139264 65536 1 $SH "${extra[@]}"
  run_client raw/s2/f4/$label.jsonl $label probe --label before --text "What is two plus two? Answer with one word." --max-tokens 16
  run_client raw/s2/f4/$label.jsonl $label abandon --label $label --abandon-after 3
  sleep 45
  run_client raw/s2/f4/$label.jsonl $label probe --label after --text "What is two plus two? Answer with one word." --max-tokens 16
  curl -s -m 5 http://127.0.0.1:2711/health > raw/s2/f4/$label.health.json
  stop_arm $label
  cp raw/s2/$label.err.gz raw/s2/f4/$label.err.gz; cp raw/s2/$label.config.json raw/s2/f4/$label.config.json
  cp logs/$label.out raw/s2/f4/$label.api.out 2>/dev/null
done
echo "F4 DONE $(date -u +%H:%M:%S)"
