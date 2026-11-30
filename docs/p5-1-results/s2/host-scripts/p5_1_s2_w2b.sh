#!/usr/bin/env bash
# P5.1 Stage 2 window W2b: section 3 stall arms and fault test F4 (disconnect through the API).
source /root/p5-1-stage/p5_1_s2_lib.sh
SH="G4_ATTN_SPLIT_TPS=9 G4_SCHED_TRACE=1 G4_REQ_TRACE=1"
stall_arm() { # LABEL EAGLE [VAR=val ...]
  local label="$1" eagle="$2"; shift 2
  echo "##### $(date -u +%H:%M:%S) stall arm $label"
  start_arm "$label" $BIN 3 139264 65536 "$eagle" $SH "$@"
  run_client "raw/s2/stall/$label-stall.jsonl" "$label" stall --label "$label" --trials 5 --warm 1 --decoders 2 --max-tokens 2500 --delay 4
  stop_arm "$label"
  cp "raw/s2/$label.err.gz" "raw/s2/stall/$label.err.gz"; cp "raw/s2/$label.config.json" "raw/s2/stall/$label.config.json"
}
stall_arm S3 1
stall_arm C1024 1 G4_PREFILL_BUDGET=1024
stall_arm C512 1 G4_PREFILL_BUDGET=512
stall_arm C2048 1 G4_PREFILL_BUDGET=2048
stall_arm S3p 0
stall_arm C1024p 0 G4_PREFILL_BUDGET=1024
# F4: client disconnect. a: cancel on; b: negative control (cancel flag unset, same budget)
for v in a b; do
  label=F4$v
  echo "##### $(date -u +%H:%M:%S) F4 $label"
  extra=(G4_PREFILL_BUDGET=512)
  [ $v = a ] && extra+=(GRANITE_ENGINE_CANCEL=1)
  start_arm $label $BIN 3 139264 65536 1 $SH "${extra[@]}"
  P="--text 'What is two plus two? Answer with one word.' --max-tokens 16"
  eval run_client raw/s2/f4/$label.jsonl $label probe --label before $P
  run_client raw/s2/f4/$label.jsonl $label abandon --label $label --abandon-after 3
  sleep 45
  eval run_client raw/s2/f4/$label.jsonl $label probe --label after $P
  curl -s -m 5 http://127.0.0.1:2711/health > raw/s2/f4/$label.health.json
  stop_arm $label
  cp raw/s2/$label.err.gz raw/s2/f4/$label.err.gz; cp raw/s2/$label.config.json raw/s2/f4/$label.config.json
done
echo "W2b DONE $(date -u +%H:%M:%S)"
