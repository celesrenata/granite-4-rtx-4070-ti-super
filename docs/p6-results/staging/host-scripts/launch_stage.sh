#!/usr/bin/env bash
# P6 staging launch on gremlin-1 (adapted from benchmarks/p5-1/launch_stage.sh): the STAGED P6 frontend (api-p6.sh, needs P6_SRC) in front of a staging engine
# binary, port 2711, state under /root/p6-stage. Never touches /etc/nixos or the granite4-rtx unit. Run only inside a GPU window.
#   launch_stage.sh start LABEL BIN SESSIONS POOL MAXCTX EAGLE(0|1) [VAR=val ...]    extra VARs go to the engine/API environment
#   launch_stage.sh stop LABEL
# Engine stderr is prefixed with an epoch timestamp (perl) into logs/LABEL.err; logs/LABEL.config.json records the launch.
# stop kills only processes whose /proc exe is the recorded BIN (the production engine has the same process name).
set -uo pipefail
STAGE=/root/p6-stage
API="${API:-$STAGE/api-p6.sh}"
PORT="${PORT:-2711}"
mkdir -p "$STAGE/logs" "$STAGE/run"
cmd="${1:?start|stop}"; label="${2:?label}"
case "$cmd" in
  start)
    bin="${3:?bin}"; sessions="${4:?}"; pool="${5:?}"; maxctx="${6:?}"; eagle="${7:?}"; shift 7
    jq --arg e "$bin" '.engine=$e' /var/lib/granite4-rtx/parity_gate.json > "$STAGE/run/gate-$label.json" 2>/dev/null \
      || { echo "no /var/lib/granite4-rtx/parity_gate.json" >&2; exit 1; }
    echo "$bin" > "$STAGE/run/$label.bin"
    envs=(G4_DRAFT_KV=4 G4_KV8=5 GRANITE4_GATE="$STAGE/run/gate-$label.json" GRANITE4_SESSIONS="$sessions"
          GRANITE4_KV_POOL_TOKENS="$pool" GRANITE4_MAX_CONTEXT="$maxctx" GRANITE4_EAGLE_K=4 "$@")
    [ "$eagle" = 1 ] && envs+=(GRANITE4_EAGLE_HEAD=/opt/granite4-rtx-4070-ti-super/eagle/heads/r15long.safetensors)
    printf '%s\n' "${envs[@]}" | jq -R . | jq -s --arg l "$label" --arg b "$bin" --arg sha "$(sha256sum "$bin" | cut -d' ' -f1)" \
      '{label:$l,engine:$b,engine_sha256:$sha,env:.}' > "$STAGE/logs/$label.config.json"
    ( env "${envs[@]}" "$API" --host 127.0.0.1 --port "$PORT" 2> >(perl -MTime::HiRes=time -ne 'BEGIN{$|=1} printf "%.6f %s", time, $_' > "$STAGE/logs/$label.err" 2>/dev/null) > "$STAGE/logs/$label.out" < /dev/null &
      echo $! > "$STAGE/run/$label.pid" )
    for _ in $(seq 1 120); do curl -s -m 2 "http://127.0.0.1:$PORT/health" | grep -q '"ok"' && break; sleep 1; done
    t0=$(date +%s)
    curl -s -m 900 "http://127.0.0.1:$PORT/v1/chat/completions" -H 'content-type: application/json' \
      -d '{"model":"granite-4.2-8b","messages":[{"role":"user","content":"Say hi."}],"max_tokens":4,"temperature":0}' > "$STAGE/logs/$label.warm.json"
    echo "launch $label ready in $(( $(date +%s) - t0 ))s: $(head -c 200 "$STAGE/logs/$label.warm.json")" ;;
  stop)
    pid=$(cat "$STAGE/run/$label.pid" 2>/dev/null)
    [ -n "$pid" ] && kill "$pid" 2>/dev/null
    bin=$(readlink -f "$(cat "$STAGE/run/$label.bin" 2>/dev/null)" 2>/dev/null)
    for p in $(pgrep -x granite4-infer); do [ -n "$bin" ] && [ "$(readlink -f /proc/$p/exe)" = "$bin" ] && kill "$p" 2>/dev/null; done
    for _ in $(seq 1 60); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 1; done
    echo "stopped $label; gpu apps: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';')" ;;
esac
