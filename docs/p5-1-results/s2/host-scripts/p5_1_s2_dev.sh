#!/usr/bin/env bash
# P5.1 Stage 2: device test suite and teacher-forced parity gate with the Stage 2 engine (build-s2, 381d323).
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
mkdir -p raw/s2/dev
TARGETS="granite4-kernel-test granite4-verify-gemv-test granite4-skinny-test" nice bash build_targets.sh /root/p5-1-stage/src-s2 /root/p5-1-stage/build-s2 > raw/s2/dev/build-tests.log 2>&1; echo "build rc=$?" | tee raw/s2/dev/build-tests.exit
for t in granite4-kernel-test granite4-verify-gemv-test granite4-skinny-test; do
  b=$(find build-s2 -name $t -type f | head -1)
  echo "== $t ($b)"; "$b" > raw/s2/dev/$t.out 2>&1; echo "rc=$?" | tee raw/s2/dev/$t.exit; tail -2 raw/s2/dev/$t.out
done
PYE=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
$PYE src-s2/scripts/parity_gate.py --checkpoint /opt/granite4-rtx-4070-ti-super/ckpt --engine /root/p5-1-stage/build-s2/engine/granite4-infer \
  --prompt "The capital of France is" --max-tokens 24 --min-match 1.0 --gpu --mode teacher-forced --ulp-tolerance 2 \
  --reference src-s2/reference/granite/parity_ref.json --out raw/s2/dev/parity_gate_report.json --gate-out raw/s2/dev/parity_gate.json > raw/s2/dev/parity_gate.out 2>&1
echo "parity rc=$?" | tee raw/s2/dev/parity_gate.exit; tail -3 raw/s2/dev/parity_gate.out
echo "DEV DONE $(date -u +%H:%M:%S)"
