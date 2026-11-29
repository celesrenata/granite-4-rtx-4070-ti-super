#!/usr/bin/env bash
# P5.1 Stage 3a descriptive ncu (gremlin-1, inside a GPU window): one layer of chunks 14, 28, 57 for base and the stack, through the bench (--layers 1).
# Launch index of the matching kernel = 116 (two warm-up passes of 58 chunks) + arm_index * 58 + chunk (the hash pass runs arm 0 then arm 1).
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
NCU=/nix/store/zr6rc4vv046l2756ddy9hz3h6pwald5m-cuda12.9-nsight_compute-2025.2.1.3/bin/ncu
BENCH="$(find build-s3a -name granite4-prefill-attn-bench -type f | head -1)"
mkdir -p raw/s3a/ncu
for spec in base:0:0 stack:1:0; do
  IFS=: read -r label a _ <<< "$spec"
  for c in 14 28 57; do
    skip=$((116 + a * 58 + c))
    $NCU --set full --clock-control none --launch-skip $skip --launch-count 1 -k regex:prefill_attention_q_kernel -f -o raw/s3a/ncu/$label-c$c \
      "$BENCH" --layers 1 --rounds 0 --arm base= --arm stack=vec=1,warps=16,short_warps=8,short_depth=4096 > raw/s3a/ncu/$label-c$c.stdout 2> raw/s3a/ncu/$label-c$c.stderr
    echo "$label c$c rc=$?"
    $NCU -i raw/s3a/ncu/$label-c$c.ncu-rep --page raw --csv > raw/s3a/ncu/$label-c$c.csv 2> /dev/null
  done
done
