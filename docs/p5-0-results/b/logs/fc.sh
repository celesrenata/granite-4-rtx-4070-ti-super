#!/usr/bin/env bash
# fail-closed probe: fc.sh LABEL POOL REQUIRE(0|1) EAGLE(0|1)
cd /root/p5-0-stage; export LD_LIBRARY_PATH=/run/opengl-driver/lib
L=$1; POOL=$2; REQ=$3; EG=$4
BIN=/root/p5-0-stage/build-instr/engine/granite4-infer
mkdir -p winb/failclosed
args=(serve --checkpoint /opt/granite4-rtx-4070-ti-super/ckpt --gpu 1 --max-context 147456 --sessions 1 --kv-pool-tokens $POOL)
[ "$EG" = 1 ] && args+=(--eagle /opt/granite4-rtx-4070-ti-super/eagle/heads/r15long.safetensors --eagle-k 4)
envs=(G4_DRAFT_KV=4 G4_KV8=5 G4_MEM_LOG=1)
[ "$REQ" = 1 ] && envs+=(G4_REQUIRE_PREFILL_SCRATCH=1)
req=$(python3 -c 1 2>/dev/null; /nix/store/jy00n3jp5xj8s40n1fbldmkcr5n7avxc-python3-3.13.15/bin/python3 -c 'import json;print(json.dumps({"tokens":[1000+(i*7)%5000 for i in range(3000)],"max_tokens":8}))')
out=winb/failclosed/$L
{ echo "env: ${envs[*]}"; echo "args: ${args[*]}"; } > $out.txt
t0=$(date +%s)
echo "$req" | env "${envs[@]}" timeout 120 $BIN "${args[@]}" > $out.stdout 2> $out.stderr
rc=$?
echo "exit_code: $rc" >> $out.txt
echo "wall_s: $(( $(date +%s) - t0 ))" >> $out.txt
echo "== $L pool=$POOL require=$REQ eagle=$EG rc=$rc"; grep -E "mem |WARNING|prefill scratch|error|Error" $out.stderr | cut -c1-230 | tail -8; head -c 300 $out.stdout; echo
