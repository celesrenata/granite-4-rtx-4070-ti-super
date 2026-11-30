#!/usr/bin/env bash
# P5.1 W1 part 4: device test suite and teacher-forced parity gate with the new engine (protocol section 5).
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
mkdir -p raw/dev
TARGETS="granite4-kernel-test granite4-verify-gemv-test granite4-skinny-test" nice bash build_targets.sh /root/p5-1-stage/src /root/p5-1-stage/build-s1 > raw/dev/build-tests.log 2>&1; echo "build rc=$?" | tee raw/dev/build-tests.exit
for t in granite4-kernel-test granite4-verify-gemv-test granite4-skinny-test; do
  b=$(find build-s1 -name $t -type f | head -1)
  echo "== $t ($b)"; "$b" > raw/dev/$t.out 2>&1; echo "rc=$?" | tee raw/dev/$t.exit; tail -2 raw/dev/$t.out
done
PYE=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
$PYE src/scripts/parity_gate.py --checkpoint /opt/granite4-rtx-4070-ti-super/ckpt --engine /root/p5-1-stage/build-s1/engine/granite4-infer \
  --prompt "The capital of France is" --max-tokens 24 --min-match 1.0 --gpu --mode teacher-forced --ulp-tolerance 2 \
  --reference src/reference/granite/parity_ref.json --out raw/dev/parity_gate_report.json --gate-out raw/dev/parity_gate.json > raw/dev/parity_gate.out 2>&1
echo "parity rc=$?" | tee raw/dev/parity_gate.exit; tail -3 raw/dev/parity_gate.out
echo "DEV DONE $(date -u +%H:%M:%S)"
