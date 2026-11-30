#!/usr/bin/env bash
# Window Qd command (API level): Q4 stall arms, F4 (client disconnect), Q7 parity gate with G4_PREFILL_BUDGET=1024.
. /root/p6-stage/p6_s5_apilib.sh
stall_arm() { # LABEL EAGLE [VAR=val ...]
  local label="$1" eagle="$2"; shift 2
  echo "##### $(date -u +%H:%M:%S) stall arm $label"
  start_arm "$label" 3 139264 65536 "$eagle" $SH "$@"
  run_client "$QD/stall/$label-stall.jsonl" "$label" stall --label "$label" --trials 5 --warm 1 --decoders 2 --max-tokens 2500 --delay 4
  stop_arm "$label"
  cp "$QD/$label.err.gz" "$QD/stall/$label.err.gz"; cp "$QD/$label.config.json" "$QD/stall/$label.config.json"
}
stall_arm S3-E 1
stall_arm C1024-E 1 G4_PREFILL_BUDGET=1024
stall_arm S3-P 0
stall_arm C1024-P 0 G4_PREFILL_BUDGET=1024
for v in a b; do
  label=F4$v
  echo "##### $(date -u +%H:%M:%S) F4 $label"
  extra=(G4_PREFILL_BUDGET=512)
  [ $v = a ] && extra+=(GRANITE_ENGINE_CANCEL=1)
  start_arm $label 3 139264 65536 1 $SH "${extra[@]}"
  run_client $QD/f4/$label.jsonl $label probe --label before --text "What is two plus two? Answer with one word." --max-tokens 16
  run_client $QD/f4/$label.jsonl $label abandon --label $label --abandon-after 3
  sleep 45
  run_client $QD/f4/$label.jsonl $label probe --label after --text "What is two plus two? Answer with one word." --max-tokens 16
  curl -s -m 5 http://127.0.0.1:2711/health > $QD/f4/$label.health.json
  stop_arm $label
  cp $QD/$label.err.gz $QD/f4/$label.err.gz; cp $QD/$label.config.json $QD/f4/$label.config.json
  cp logs/$label.out $QD/f4/$label.api.out 2>/dev/null
done
mkdir -p $QD/parity; cd $D/src
( export G4_PREFILL_BUDGET=1024 G4_ATTN_SPLIT_TPS=9 G4_REQUIRE_PREFILL_SCRATCH=1 G4_PREFILL_ATTN_VEC=1 G4_PREFILL_GEMM_BM=128 G4_PREFILL_ALIAS=1
  PYTHONPATH=$D/src $PY scripts/parity_gate.py --checkpoint /opt/granite4-rtx-4070-ti-super/ckpt --engine $BIN \
  --prompt "The capital of France is" --max-tokens 24 --min-match 1.0 --gpu --mode teacher-forced --ulp-tolerance 2 \
  --reference reference/granite/parity_ref.json --out $QD/parity/report-budget.json --gate-out $QD/parity/gate-budget.json > $QD/parity/budget.out 2>&1 )
echo "parity budget rc=$?" | tee $QD/parity/budget.exit
echo "QD DONE $(date -u +%H:%M:%S)"
