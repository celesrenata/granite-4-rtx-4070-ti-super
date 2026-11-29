#!/usr/bin/env bash
# ncu.sh LABEL SKIP : profile 9 kernels (one layer) of the cold prefill, production shape, EAGLE on
cd /root/p5-0-stage; export LD_LIBRARY_PATH=/run/opengl-driver/lib
L=$1; SKIP=$2
BIN=/root/p5-0-stage/build-instr/engine/granite4-infer
NCU=/nix/store/zr6rc4vv046l2756ddy9hz3h6pwald5m-cuda12.9-nsight_compute-2025.2.1.3/bin/ncu
mkdir -p winb/ncu
export G4_DRAFT_KV=4 G4_KV8=5 G4_REQ_TRACE=1
args=(serve --checkpoint /opt/granite4-rtx-4070-ti-super/ckpt --gpu 1 --max-context 147456 --sessions 1 --kv-pool-tokens 147456 --eagle /opt/granite4-rtx-4070-ti-super/eagle/heads/r15long.safetensors --eagle-k 4)
cat winb/prof/req1.json | $NCU --set full --clock-control none --launch-skip $SKIP --launch-count 9 -k "regex:gemm_fp8w_kernel|prefill_attention_q_kernel|silu_mul_rows_kernel|rmsnorm_kernel|rope_split_append_k5v4_kernel" -f -o winb/ncu/$L $BIN "${args[@]}" > winb/ncu/$L.stdout 2> winb/ncu/$L.stderr
echo rc=$?
tail -3 winb/ncu/$L.stderr | cut -c1-300
