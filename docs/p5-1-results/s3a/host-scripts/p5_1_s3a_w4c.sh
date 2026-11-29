#!/usr/bin/env bash
# P5.1 Stage 3a window W4 phase 3 (gremlin-1, inside a GPU window): P4 (speculative == plain, default vs the kept stack), P5 (teacher-forced parity gate
# with the kept stack's flags), then the descriptive ncu. The kept stack was fixed from the e2e analysis of phase 2: G4_PREFILL_ATTN_VEC=1 only.
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
R=raw/s3a; mkdir -p $R/p4 $R/parity
B=build-s3a
PYE=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
BIN="$(find $B -name granite4-infer -type f | head -1)"
echo "== P4 $(date -u +%H:%M:%S)"
$PYE p5_1_s3a_e2e.py p4 $R/p4 "$BIN" default=- stack=G4_PREFILL_ATTN_VEC=1 > $R/p4.log 2>&1; echo "rc=$?" | tee $R/p4.exit
echo "== P5 parity gate $(date -u +%H:%M:%S)"
for arm in default stack; do
  if [ $arm = stack ]; then export G4_PREFILL_ATTN_VEC=1; else unset G4_PREFILL_ATTN_VEC; fi
  $PYE src-s3a/scripts/parity_gate.py --checkpoint /opt/granite4-rtx-4070-ti-super/ckpt --engine /root/p5-1-stage/$BIN \
    --prompt "The capital of France is" --max-tokens 24 --min-match 1.0 --gpu --mode teacher-forced --ulp-tolerance 2 \
    --reference src-s3a/reference/granite/parity_ref.json --out $R/parity/report-$arm.json --gate-out $R/parity/gate-$arm.json > $R/parity/$arm.out 2>&1
  echo "parity $arm rc=$?" | tee $R/parity/$arm.exit; tail -2 $R/parity/$arm.out
done
unset G4_PREFILL_ATTN_VEC
echo "== ncu $(date -u +%H:%M:%S)"
bash p5_1_s3a_ncu.sh > $R/ncu.log 2>&1; tail -8 $R/ncu.log
echo "W4 phase 3 done $(date -u +%H:%M:%S)"
