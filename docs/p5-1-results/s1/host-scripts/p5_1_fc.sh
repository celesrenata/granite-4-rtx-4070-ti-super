#!/usr/bin/env bash
# P5.1 stage 1 fail-closed / self-check probe, engine run directly on stdin (as P5.0 fc.sh).
#   p5_1_fc.sh LABEL BIN SESSIONS POOL MAXCTX EAGLE(0|1) [VAR=val ...]
# One 3,000-token request, 8 tokens. Output raw/fc/LABEL.{txt,stdout,stderr}; txt carries env, args, exit code, wall.
set -uo pipefail
cd /root/p5-1-stage; export LD_LIBRARY_PATH=/run/opengl-driver/lib
L="${1:?}"; BIN="${2:?}"; SESS="${3:?}"; POOL="${4:?}"; MC="${5:?}"; EG="${6:?}"; shift 6
mkdir -p raw/fc
args=(serve --checkpoint /opt/granite4-rtx-4070-ti-super/ckpt --gpu 1 --max-context "$MC" --sessions "$SESS" --kv-pool-tokens "$POOL")
ek=0; [ "$EG" = 1 ] && { args+=(--eagle /opt/granite4-rtx-4070-ti-super/eagle/heads/r15long.safetensors --eagle-k 4); ek=4; }
envs=(G4_DRAFT_KV=4 G4_KV8=5 G4_MEM_LOG=1 "$@")
req=$(/nix/store/jy00n3jp5xj8s40n1fbldmkcr5n7avxc-python3-3.13.15/bin/python3 -c "import json;print(json.dumps({'tokens':[1000+(i*7)%5000 for i in range(3000)],'max_tokens':8,'eagle':$ek}))")
out=raw/fc/$L
{ echo "env: ${envs[*]}"; echo "args: ${args[*]}"; echo "bin: $BIN"; } > $out.txt
t0=$(date +%s)
echo "$req" | env "${envs[@]}" timeout 300 "$BIN" "${args[@]}" > $out.stdout 2> $out.stderr
rc=$?
echo "exit_code: $rc" >> $out.txt; echo "wall_s: $(( $(date +%s) - t0 ))" >> $out.txt
echo "== $L rc=$rc"; grep -E "selfcheck|WARNING|prefill scratch|reserve|error|Error|self-check" $out.stderr | cut -c1-260 | tail -6; head -c 400 $out.stdout; echo
