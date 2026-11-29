#!/usr/bin/env bash
# P5.1 Stage 3a descriptive ncu of the FINAL build (build-s3a-final): base and vec, chunks 14, 28, 57 (see p5_1_s3a_ncu.sh for the launch-index rule).
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
NCU=/nix/store/zr6rc4vv046l2756ddy9hz3h6pwald5m-cuda12.9-nsight_compute-2025.2.1.3/bin/ncu
BENCH="$(find build-s3a-final -name granite4-prefill-attn-bench -type f | head -1)"
D=raw/s3a/final/ncu; mkdir -p $D
for spec in base:0 vec:1; do
  IFS=: read -r label a <<< "$spec"
  for c in 14 28 57; do
    skip=$((116 + a * 58 + c))
    $NCU --set full --clock-control none --launch-skip $skip --launch-count 1 -k regex:prefill_attention_q_kernel -f -o $D/$label-c$c \
      "$BENCH" --layers 1 --rounds 0 --arm base= --arm vec=vec=1 > $D/$label-c$c.stdout 2> $D/$label-c$c.stderr
    echo "$label c$c rc=$?"
    $NCU -i $D/$label-c$c.ncu-rep --page raw --csv > $D/$label-c$c.csv 2> /dev/null
  done
done
