#!/usr/bin/env bash
# P5.1 stage 1 isolation: run one arm of the engine directly (stdin JSON lines), as P5.0 fc.sh.
#   p5_1_iso_run.sh LABEL BIN SESSIONS POOL MAXCTX EAGLE(0|1) PROMPTS.jsonl SELECT(all|first_of_group) [VAR=val ...]
# Output: raw/iso/LABEL.{out,err,json}: out = engine stdout (one {"id","generated"} line per request), json = launch config.
set -uo pipefail
STAGE=/root/p6-stage/raw-chunked/q1
export LD_LIBRARY_PATH=/run/opengl-driver/lib
PY=/nix/store/jy00n3jp5xj8s40n1fbldmkcr5n7avxc-python3-3.13.15/bin/python3
label="${1:?}"; bin="${2:?}"; sessions="${3:?}"; pool="${4:?}"; maxctx="${5:?}"; eagle="${6:?}"; prompts="${7:?}"; sel="${8:?}"; shift 8
mkdir -p "$STAGE/ident"; o="$STAGE/ident/$label"
args=(serve --checkpoint /opt/granite4-rtx-4070-ti-super/ckpt --gpu 1 --max-context "$maxctx" --sessions "$sessions" --kv-pool-tokens "$pool")
ek=0
if [ "$eagle" = 1 ]; then args+=(--eagle /opt/granite4-rtx-4070-ti-super/eagle/heads/r15long.safetensors --eagle-k 4); ek=4; fi
envs=(G4_DRAFT_KV=4 G4_KV8=5 "$@")
"$PY" - "$prompts" "$sel" "$ek" > "$o.in" <<'PYEOF'
import json, sys
p, sel, ek = sys.argv[1], sys.argv[2], int(sys.argv[3])
for i, line in enumerate(open(p)):
    r = json.loads(line)
    if sel == "first_of_group" and r["variant"] != 0: continue
    print(json.dumps({"id": r["idx"], "tokens": r["tokens"], "max_tokens": 96, "eagle": ek}))
PYEOF
"$PY" - "$label" "$bin" "$(sha256sum "$bin" | cut -d' ' -f1)" "${args[*]}" "${envs[*]}" <<'PYEOF' > "$o.json"
import json, sys
print(json.dumps({"label": sys.argv[1], "engine": sys.argv[2], "engine_sha256": sys.argv[3], "args": sys.argv[4], "env": sys.argv[5]}))
PYEOF
t0=$(date +%s)
env "${envs[@]}" "$bin" "${args[@]}" < "$o.in" > "$o.out" 2> "$o.err"
rc=$?
echo "{\"exit_code\": $rc, \"wall_s\": $(( $(date +%s) - t0 ))}" > "$o.exit.json"
rm -f "$o.in"
echo "== $label rc=$rc wall=$(( $(date +%s) - t0 ))s lines=$(wc -l < "$o.out")"
