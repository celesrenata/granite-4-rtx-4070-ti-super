#!/usr/bin/env bash
# P5.1 final merge-candidate window (gremlin-1): device tests, P4 speculative == plain (defaults and the kept stack), parity gate; then restore Granite.
# Engine = build-merge (src-merge/COMMIT). Stack S = the Stage 3a/3b kept flags.
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
PYE=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
export PY=$PYE
R=raw/final; mkdir -p $R/dev $R/p4 $R/parity
B=build-merge
bin() { find $B -name "$1" -type f | head -1; }
V=G4_PREFILL_ATTN_VEC=1
S=$V,G4_PREFILL_GEMM_BM=128,G4_PREFILL_ALIAS=1
./host_gpu_session.sh status $R/host-state-before-wf.json
./host_gpu_session.sh begin $R/host-state-wf-begin.json
sleep 20
{ sha256sum "$(bin granite4-infer)" "$(bin granite4-kernel-test)"; cat src-merge/COMMIT; } > $R/binaries.sha256
bash p5_1_s3b_ckpt_check.sh $R/ckpt-before.txt
bad=0
for t in granite4-kernel-test granite4-verify-gemv-test granite4-skinny-test; do
  "$(bin $t)" > $R/dev/$t.out 2>&1; rc=$?; echo "rc=$rc" > $R/dev/$t.exit; echo "$t rc=$rc"; tail -1 $R/dev/$t.out; [ $rc -ne 0 ] && bad=1
done
grep -c "bit-identical" $R/dev/granite4-kernel-test.out | sed 's/^/bit-identical lines: /'
grep "DIFFERS" $R/dev/granite4-kernel-test.out | head
if [ $bad -eq 0 ]; then
  echo "== P4 $(date -u +%H:%M:%S)"
  $PYE p5_1_s3b_e2e.py p4 $R/p4 "$(bin granite4-infer)" default=$V stack=$S nflag=G4_ATTN_SPLIT_TPS=9 > $R/p4.log 2>&1; echo "rc=$?"
  echo "== parity $(date -u +%H:%M:%S)"
  for arm in default stack; do
    unset G4_PREFILL_ATTN_VEC G4_PREFILL_GEMM_BM G4_PREFILL_ALIAS
    [ $arm = stack ] && export G4_PREFILL_ATTN_VEC=1 G4_PREFILL_GEMM_BM=128 G4_PREFILL_ALIAS=1
    $PYE src-merge/scripts/parity_gate.py --checkpoint /opt/granite4-rtx-4070-ti-super/ckpt --engine /root/p5-1-stage/$(bin granite4-infer) \
      --prompt "The capital of France is" --max-tokens 24 --min-match 1.0 --gpu --mode teacher-forced --ulp-tolerance 2 \
      --reference src-merge/reference/granite/parity_ref.json --out $R/parity/report-$arm.json --gate-out $R/parity/gate-$arm.json > $R/parity/$arm.out 2>&1
    echo "parity $arm rc=$?" | tee $R/parity/$arm.exit
  done
else
  echo "device tests failed: skipping the rest of the window"
fi
bash p5_1_s3b_ckpt_check.sh $R/ckpt-after.txt
echo "== end $(date -u +%H:%M:%S)"
./host_gpu_session.sh end $R/host-state-after-wf.json
sleep 60
curl -s -m 5 http://127.0.0.1:2701/health > $R/health-after.json; echo >> $R/health-after.json
systemctl list-timers --all 2>/dev/null | grep -c granite-restore-guard > $R/guard-timer-count.txt
systemctl is-active granite4-rtx >> $R/health-after.json
echo "WF done $(date -u +%H:%M:%S)"
