#!/usr/bin/env bash
# P5.1 final merge-candidate window 2 (gremlin-1): teacher-forced parity gate for the merge build (default and kept stack) and the checkpoint page-cache check
# (window 1 failed on a missing frontend/ package in src-merge and on a relative output path); then restore Granite.
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
PYE=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
R=/root/p5-1-stage/raw/final2; mkdir -p $R/parity
B=build-merge
bin() { find $B -name "$1" -type f | head -1; }
./host_gpu_session.sh status $R/host-state-before-wf2.json
./host_gpu_session.sh begin $R/host-state-wf2-begin.json
sleep 20
bash p5_1_s3b_ckpt_check.sh $R/ckpt-before.txt
cd src-merge
for arm in default stack; do
  unset G4_PREFILL_ATTN_VEC G4_PREFILL_GEMM_BM G4_PREFILL_ALIAS
  [ $arm = stack ] && export G4_PREFILL_ATTN_VEC=1 G4_PREFILL_GEMM_BM=128 G4_PREFILL_ALIAS=1
  PYTHONPATH=/root/p5-1-stage/src-merge $PYE scripts/parity_gate.py --checkpoint /opt/granite4-rtx-4070-ti-super/ckpt --engine /root/p5-1-stage/$(cd ..; bin granite4-infer) \
    --prompt "The capital of France is" --max-tokens 24 --min-match 1.0 --gpu --mode teacher-forced --ulp-tolerance 2 \
    --reference reference/granite/parity_ref.json --out $R/parity/report-$arm.json --gate-out $R/parity/gate-$arm.json > $R/parity/$arm.out 2>&1
  echo "parity $arm rc=$?" | tee $R/parity/$arm.exit
done
cd ..
bash p5_1_s3b_ckpt_check.sh $R/ckpt-after.txt
./host_gpu_session.sh end $R/host-state-after-wf2.json
sleep 60
curl -s -m 5 http://127.0.0.1:2701/health > $R/health-after.json; echo >> $R/health-after.json
systemctl list-timers --all 2>/dev/null | grep -c granite-restore-guard > $R/guard-timer-count.txt
systemctl is-active granite4-rtx >> $R/health-after.json
echo "WF2 done $(date -u +%H:%M:%S)"
