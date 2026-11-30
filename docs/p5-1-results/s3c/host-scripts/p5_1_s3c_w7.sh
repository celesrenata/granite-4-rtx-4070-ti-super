#!/usr/bin/env bash
# P5.1 Stage 3c window W7 (gremlin-1), detached: device tests (kernel-test incl. the FP8 W8A8 tests, verify-gemv, skinny), P4 speculative == plain
# (default stack twice, and FP8 mode separately), e2e prefill A/B (stack vs stack vs FP8), measured 32K task, parity gate (descriptive for FP8),
# page-cache check; then restore Granite. Engine = build-s3c3 (src-s3c3, commit in src-s3c3/COMMIT). Stack S = the Stage 3a/3b kept flags.
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
PYE=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
export PY=$PYE
R=raw/s3c3; mkdir -p $R/dev $R/e2e $R/task $R/p4 $R/p4fp8 $R/parity
B=build-s3c3
bin() { find $B -name "$1" -type f | head -1; }
V=G4_PREFILL_ATTN_VEC=1
S=$V,G4_PREFILL_GEMM_BM=128,G4_PREFILL_ALIAS=1
F=$S,G4_PREFILL_FP8=1
./host_gpu_session.sh status $R/host-state-before-w7.json
./host_gpu_session.sh begin $R/host-state-w7-begin.json
sleep 20
{ sha256sum "$(bin granite4-infer)" "$(bin granite4-kernel-test)" "$(bin granite4-fp8-gemm-bench)"; cat src-s3c3/COMMIT; } > $R/binaries.sha256
bash p5_1_s3b_ckpt_check.sh $R/ckpt-before.txt
echo "== device tests $(date -u +%H:%M:%S)"
bad=0
for t in granite4-kernel-test granite4-verify-gemv-test granite4-skinny-test; do
  "$(bin $t)" > $R/dev/$t.out 2>&1; rc=$?; echo "rc=$rc" > $R/dev/$t.exit; echo "$t rc=$rc"; tail -1 $R/dev/$t.out; [ $rc -ne 0 ] && bad=1
done
grep -c "bit-identical" $R/dev/granite4-kernel-test.out | sed 's/^/bit-identical lines: /'
grep "DIFFERS" $R/dev/granite4-kernel-test.out | head
grep "fp8" $R/dev/granite4-kernel-test.out | head -20
if [ $bad -eq 0 ]; then
  echo "== P4 default stack $(date -u +%H:%M:%S)"
  $PYE p5_1_s3b_e2e.py p4 $R/p4 "$(bin granite4-infer)" default=$V stack=$S > $R/p4.log 2>&1; echo "rc=$?"
  echo "== P4 fp8 $(date -u +%H:%M:%S)"
  $PYE p5_1_s3b_e2e.py p4 $R/p4fp8 "$(bin granite4-infer)" fp8=$F > $R/p4fp8.log 2>&1; echo "rc=$?"
  echo "== e2e $(date -u +%H:%M:%S)"
  $PYE p5_1_s3b_e2e.py e2e $R/e2e "$(bin granite4-infer)" 7 base=$S base2=$S fp8=$F > $R/e2e.log 2>&1; echo "rc=$?"
  echo "== task $(date -u +%H:%M:%S)"
  $PYE p5_1_s3b_e2e.py task $R/task "$(bin granite4-infer)" 5 base=$S fp8=$F > $R/task.log 2>&1; echo "rc=$?"
  echo "== parity $(date -u +%H:%M:%S)"
  for arm in default fp8; do
    if [ $arm = fp8 ]; then export G4_PREFILL_ATTN_VEC=1 G4_PREFILL_GEMM_BM=128 G4_PREFILL_ALIAS=1 G4_PREFILL_FP8=1; else export G4_PREFILL_ATTN_VEC=1 G4_PREFILL_GEMM_BM=128 G4_PREFILL_ALIAS=1; unset G4_PREFILL_FP8; fi
    $PYE src-s3c3/scripts/parity_gate.py --checkpoint /opt/granite4-rtx-4070-ti-super/ckpt --engine /root/p5-1-stage/$(bin granite4-infer) \
      --prompt "The capital of France is" --max-tokens 24 --min-match 1.0 --gpu --mode teacher-forced --ulp-tolerance 2 \
      --reference src-s3c3/reference/granite/parity_ref.json --out $R/parity/report-$arm.json --gate-out $R/parity/gate-$arm.json > $R/parity/$arm.out 2>&1
    echo "parity $arm rc=$?" | tee $R/parity/$arm.exit
  done
else
  echo "device tests failed: skipping the rest of the window"
fi
bash p5_1_s3b_ckpt_check.sh $R/ckpt-after.txt
echo "== end $(date -u +%H:%M:%S)"
./host_gpu_session.sh end $R/host-state-after-w7.json
sleep 60
curl -s -m 5 http://127.0.0.1:2701/health > $R/health-after.json; echo >> $R/health-after.json
systemctl list-timers --all 2>/dev/null | grep -c granite-restore-guard > $R/guard-timer-count.txt
systemctl is-active granite4-rtx >> $R/health-after.json
echo "W7 done $(date -u +%H:%M:%S)"
