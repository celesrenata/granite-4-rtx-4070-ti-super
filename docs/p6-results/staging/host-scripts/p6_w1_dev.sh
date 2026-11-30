#!/usr/bin/env bash
# P6 stage 2 window W1 (gremlin-1, root, detached): device tests, P4 speculative == plain / flags, teacher-forced parity gate (no flags, full stack). Protocol section 4.
. /root/p6-stage/p6_env.sh
R=$S/raw/w1; mkdir -p $R/dev $R/p4 $R/parity
trap 'finish $R w1' EXIT
$S/idle_gate.sh $R/idle-gate.txt || { echo "not idle, window not started" >> $R/window.log; trap - EXIT; exit 2; }
$S/host_gpu_session.sh status $R/host-state-before-w1.json > /dev/null 2>&1
$S/host_gpu_session.sh begin $R/host-state-w1-begin.json >> $R/window.log 2>&1 || exit 1
sleep 20
{ sha256sum "$(bin granite4-infer)" "$(bin granite4-kernel-test)"; cat $D/COMMIT; } > $R/binaries.sha256
$S/ckpt_check.sh $R/ckpt-before.txt > /dev/null
bad=0
for t in granite4-kernel-test granite4-verify-gemv-test granite4-skinny-test; do
  "$(bin $t)" > $R/dev/$t.out 2>&1; rc=$?; echo "rc=$rc" > $R/dev/$t.exit; echo "$t rc=$rc" >> $R/window.log; [ $rc -ne 0 ] && bad=1
done
grep -c "bit-identical" $R/dev/granite4-kernel-test.out > $R/dev/bit-identical-lines.txt
grep -c "DIFFERS" $R/dev/granite4-kernel-test.out > $R/dev/differs-lines.txt
echo "== P4 $(date -u +%H:%M:%S)" >> $R/window.log
( cd /root/p5-1-stage && $PY p5_1_s3b_e2e.py p4 $R/p4 "$(bin granite4-infer)" none=- stack=$STACK_S nflag=G4_ATTN_SPLIT_TPS=9 full=$STACK_S,G4_ATTN_SPLIT_TPS=9,G4_REQUIRE_PREFILL_SCRATCH=1 ) > $R/p4.log 2>&1; echo "p4 rc=$?" >> $R/window.log
echo "== parity $(date -u +%H:%M:%S)" >> $R/window.log
cd $D/src
for arm in none full; do
  unset G4_PREFILL_ATTN_VEC G4_PREFILL_GEMM_BM G4_PREFILL_ALIAS G4_ATTN_SPLIT_TPS G4_REQUIRE_PREFILL_SCRATCH
  [ $arm = full ] && export G4_PREFILL_ATTN_VEC=1 G4_PREFILL_GEMM_BM=128 G4_PREFILL_ALIAS=1 G4_ATTN_SPLIT_TPS=9 G4_REQUIRE_PREFILL_SCRATCH=1
  PYTHONPATH=$D/src $PY scripts/parity_gate.py --checkpoint /opt/granite4-rtx-4070-ti-super/ckpt --engine "$(bin granite4-infer)" \
    --prompt "The capital of France is" --max-tokens 24 --min-match 1.0 --gpu --mode teacher-forced --ulp-tolerance 2 \
    --reference reference/granite/parity_ref.json --out $R/parity/report-$arm.json --gate-out $R/parity/gate-$arm.json > $R/parity/$arm.out 2>&1
  echo "parity $arm rc=$?" | tee -a $R/window.log > $R/parity/$arm.exit
done
$S/ckpt_check.sh $R/ckpt-after.txt > /dev/null
