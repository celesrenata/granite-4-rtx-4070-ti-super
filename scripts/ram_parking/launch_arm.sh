#!/usr/bin/env bash
# Launch one RAM-parking arm on gremlin-1 (adapted from scripts/kv_pool_200k on exp/kv-pool-200k) (root): the live unit's API binary in front of the live engine, on 127.0.0.1:$PORT, no drop-in,
# no /etc/nixos access. Modelled on bonsai benchmarks/p5-1/launch_stage.sh with two fixes: the API/engine paths and the FULL environment
# are read from the live service (captured by `window.sh status` / capture_live into $STAGE/pre), never hard-coded.
#   launch_arm.sh [--print-only] ARM       start ARM (print-only: show command + env diff against the live service, start nothing)
#   launch_arm.sh stop ARM                 stop that arm's API/engine process group and sample loop
# ARM: RP-LIVE RP-OFF RP-ON RP-SMALL-OFF RP-SMALL-ON (see arms.sh). Run `start` only inside a GPU window (service stopped).
# Environment: only G4_*, GRANITE4_*, PATH, LOCALE_ARCHIVE, TZDIR are taken from the live service; arms override sessions/pool/max-context/
# EAGLE/KV format; G4_MEM_LOG=1 and G4_REQ_TRACE=1 are added (stderr only; RAMPARK_NO_TRACE=1 drops them). GRANITE4_GATE keeps the live
# path (same engine binary, so the gate needs no rewrite); an arm with another checkpoint gets a gate copy with .checkpoint rewritten.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=arms.sh
. "$HERE/arms.sh"

print_only=0
if [ "${1:-}" = "--print-only" ]; then print_only=1; shift; fi
cmd=start
if [ "${1:-}" = "stop" ]; then cmd=stop; shift; fi
arm="${1:?usage: launch_arm.sh [--print-only] ARM | stop ARM}"
label="${LABEL:-$arm}"
mkdir -p "$STAGE/logs" "$STAGE/run"

if [ "$cmd" = stop ]; then
  pgid=$(cat "$STAGE/run/$label.pgid" 2>/dev/null); spid=$(cat "$STAGE/run/$label.smi.pid" 2>/dev/null)
  [ -n "$spid" ] && kill "$spid" 2>/dev/null
  [ -n "$pgid" ] && kill -TERM -- "-$pgid" 2>/dev/null
  for _ in $(seq 1 60); do
    [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] && break
    [ -n "$pgid" ] && [ "$_" = 30 ] && kill -KILL -- "-$pgid" 2>/dev/null
    sleep 1
  done
  echo "stopped $label; gpu apps: $(nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ';')"
  exit 0
fi

arm_load "$arm" || exit 2
# Live state: refresh from the active service (read-only); inside a window the saved capture is used.
if [ "$(systemctl is-active "$UNIT" 2>/dev/null)" = active ]; then capture_live || true; fi
[ -s "$PRE/live-environ.txt" ] && [ -s "$PRE/live-api-path.txt" ] || { echo "no live capture in $PRE (run window.sh status while $UNIT is active)" >&2; exit 1; }
API="$(cat "$PRE/live-api-path.txt")"
ENGINE="$(cat "$PRE/live-engine-path.txt" 2>/dev/null || true)"

live_env="$(grep -E "$COMPARE_RE" "$PRE/live-environ.txt" | sort)"
declare -A E=()
while IFS= read -r line; do [ -n "$line" ] && E["${line%%=*}"]="${line#*=}"; done <<< "$live_env"
touched=(G4_MEM_LOG G4_REQ_TRACE)
set_env() { E["$1"]="$2"; touched+=("$1"); }
set_env GRANITE4_SESSIONS "$ARM_SESSIONS"; set_env GRANITE4_KV_POOL_TOKENS "$ARM_POOL"; set_env GRANITE4_MAX_CONTEXT "$ARM_MAXCTX"
if [ "$ARM_EAGLE" = 0 ]; then unset 'E[GRANITE4_EAGLE_HEAD]'; touched+=(GRANITE4_EAGLE_HEAD); fi
for kv in "${ARM_ENV[@]}"; do set_env "${kv%%=*}" "${kv#*=}"; done
for k in "${ARM_UNSET[@]}"; do unset "E[$k]"; touched+=("$k"); done
if [ -z "${RAMPARK_NO_TRACE:-}" ]; then E[G4_MEM_LOG]=1; E[G4_REQ_TRACE]=1; fi
gate_path="${E[GRANITE4_GATE]:-}"
# Arms with ARM_NEW=1 run the worktree build: its engine binary (via a gate copy whose .engine is rewritten) and its Python
# frontend (python3 -m frontend.api from $SRC with the live service's interpreter). RP-LIVE keeps the live API and engine.
SRC="${RAMPARK_SRC:-/root/ram-parking-src}"
PYBIN=""
if [ "${ARM_NEW:-0}" = 1 ]; then
  ENGINE="$SRC/build/engine/granite4-infer"
  pydir=$(grep -o '/nix/store/[a-z0-9]*-python3-[0-9.]*/bin' "$API" | head -1)
  PYBIN="$pydir/python3"
  gate_path="$STAGE/run/gate-$label.json"; set_env GRANITE4_GATE "$gate_path"
  if [ "$print_only" = 0 ]; then
    jq --arg e "$ENGINE" --arg c "${ARM_CKPT:-}" '.engine=$e | (if $c != "" then .checkpoint=$c else . end)' \
      /var/lib/granite4-rtx/parity_gate.json > "$gate_path" || { echo "cannot rewrite gate" >&2; exit 1; }
  fi
elif [ -n "$ARM_CKPT" ]; then
  gate_path="$STAGE/run/gate-$label.json"; set_env GRANITE4_GATE "$gate_path"
  if [ "$print_only" = 0 ]; then
    jq --arg c "$ARM_CKPT" '.checkpoint=$c' /var/lib/granite4-rtx/parity_gate.json > "$gate_path" || { echo "cannot rewrite gate" >&2; exit 1; }
  fi
fi
eff_env="$(for k in "${!E[@]}"; do echo "$k=${E[$k]}"; done | sort)"

api_args=(--host "$HOST_BIND" --port "$PORT")
echo "arm=$arm label=$label sessions=$ARM_SESSIONS pool=$ARM_POOL max_context=$ARM_MAXCTX eagle=$ARM_EAGLE weights=$ARM_WEIGHTS ckpt=${ARM_CKPT:-live}"
if [ "${ARM_NEW:-0}" = 1 ]; then echo "api:    $PYBIN -m frontend.api ${api_args[*]} (PYTHONPATH=$SRC)"; else echo "api:    $API ${api_args[*]}"; fi
echo "engine: ${ENGINE:-<not captured>} (spawned by the API from GRANITE4_GATE .engine)"
[ "${ARM_NEW:-0}" = 1 ] && [ ! -x "$ENGINE" ] && echo "WARNING: $ENGINE missing (run build_on_gremlin.sh)" >&2
echo "live api cmdline: $(cat "$PRE/live-api-cmdline.txt" 2>/dev/null)"
echo "--- env diff (live service '<' vs this arm '>'), compared variables only ---"
env_diff="$(diff <(echo "$live_env") <(echo "$eff_env") | grep -E '^[<>]')"
[ -n "$env_diff" ] && echo "$env_diff" || echo "(no difference)"
echo "--- end env diff ---"
# Abort on any difference in a variable the arm does not own.
unexpected=$(echo "$env_diff" | sed -E 's/^[<>] //; s/=.*//' | sort -u | grep -vxFf <(printf '%s\n' "${touched[@]}") || true)
if [ -n "$unexpected" ]; then echo "ABORT: unexpected env difference: $unexpected" >&2; exit 3; fi
[ "$print_only" = 1 ] && exit 0

# ---- start ----
[ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null)" ] || { echo "ABORT: GPU is not empty (run inside a window)" >&2; exit 4; }
[ -n "${ARM_CKPT:-}" ] && [ ! -f "$ARM_CKPT/config.json" ] && { echo "ABORT: no checkpoint at $ARM_CKPT" >&2; exit 5; }
sha=$(sha256sum "${ENGINE:-/dev/null}" 2>/dev/null | cut -d' ' -f1)
printf '%s\n' "$eff_env" | jq -R . | jq -s --arg l "$label" --arg a "$arm" --arg b "$ENGINE" --arg api "$API" --arg sha "$sha" \
  --arg w "$ARM_WEIGHTS" --argjson new "${ARM_NEW:-0}" --argjson s "$ARM_SESSIONS" --argjson p "$ARM_POOL" --argjson m "$ARM_MAXCTX" --argjson e "$ARM_EAGLE" \
  '{label:$l,arm:$a,engine:$b,engine_sha256:$sha,api:$api,new_build:($new==1),weights:$w,sessions:$s,pool_tokens_requested:$p,max_context:$m,eagle:($e==1),env:.}' \
  > "$STAGE/logs/$label.config.json"
env_args=(); for k in "${!E[@]}"; do env_args+=("$k=${E[$k]}"); done
for _ in $(seq 1 30); do # the previous engine's memory is released a moment after its process exits; do not sample that tail
  [ "$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')" -lt 1000 ] && break; sleep 1
done
nvidia-smi --query-gpu=timestamp,memory.used,power.draw,temperature.gpu --format=csv,noheader,nounits -lms 500 > "$STAGE/logs/$label.gpu.csv" 2>/dev/null &
echo $! > "$STAGE/run/$label.smi.pid"
t0=$(date +%s)
if [ "${ARM_NEW:-0}" = 1 ]; then api_cmd=("$PYBIN" -m frontend.api "${api_args[@]}"); cd "$SRC" && env_args+=("PYTHONPATH=$SRC" PYTHONNOUSERSITE=true)
else api_cmd=("$API" "${api_args[@]}"); fi
setsid env -i HOME=/root "${env_args[@]}" "${api_cmd[@]}" \
  2> >(perl -MTime::HiRes=time -ne 'BEGIN{$|=1} printf "%.6f %s", time, $_' > "$STAGE/logs/$label.err" 2>/dev/null) \
  > "$STAGE/logs/$label.out" < /dev/null &
apid=$!
echo "$apid" > "$STAGE/run/$label.pid"; echo "$apid" > "$STAGE/run/$label.pgid"
for _ in $(seq 1 120); do curl -s -m 2 "http://$HOST_BIND:$PORT/health" | grep -q '"ok"' && break; sleep 1; done
# first request loads the engine (checkpoint pack + upload); wait for it
curl -s -m 1200 "http://$HOST_BIND:$PORT/v1/chat/completions" -H 'content-type: application/json' \
  -d '{"model":"granite-4.2-8b","messages":[{"role":"user","content":"Say hi."}],"max_tokens":4,"temperature":0}' > "$STAGE/logs/$label.warm.json"
load_s=$(( $(date +%s) - t0 ))
echo "$load_s" > "$STAGE/run/$label.load_s"
ready=$(grep -m1 'serve ready' "$STAGE/logs/$label.err" 2>/dev/null)
echo "launch $label load ${load_s}s"
echo "ready line: ${ready:-<none; engine did not reach ready, see $STAGE/logs/$label.err>}"
echo "warm: $(head -c 200 "$STAGE/logs/$label.warm.json")"
[ -n "$ready" ] || exit 6
