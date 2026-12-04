#!/usr/bin/env bash
# Verify that granite4-rtx is back in exactly the pre-window state (adapted from scripts/kv_pool_200k on exp/kv-pool-200k). Runs on gremlin-1 as root.
#   restore_verify.sh [OUT.json]      default OUT: $STAGE/restore-<UTC>.json ; exit 0 only if every check passes
# Compares against the capture in $STAGE/pre written by capture_live (window.sh status) while the service was healthy.
# NO_RESTART=1 only reports (use outside a window). On a failed check it runs `systemctl restart granite4-rtx` once and re-checks. It never runs nixos-rebuild or edits /etc/nixos.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=arms.sh
. "$HERE/arms.sh"
OUT="${1:-$STAGE/restore-$(date -u +%Y%m%dT%H%M%SZ).json}"
SETTLE_S="${SETTLE_S:-240}"
ROWS=""
add() { ROWS+="$1"$'\t'"$2"$'\t'"$3"$'\n'; }   # name ok(true|false) detail
check() {
  ROWS=""
  local pid child state health gate
  state=$(systemctl is-active "$UNIT" 2>&1); add is_active "$([ "$state" = active ] && echo true || echo false)" "$state"
  health=""
  for _ in $(seq 1 "$SETTLE_S"); do
    health=$(curl -s -m 5 http://127.0.0.1:2701/health 2>/dev/null)
    echo "$health" | grep -Eq '"status": ?"ok"' && echo "$health" | grep -Eq '"inference": ?"available"' && break; sleep 1
  done
  add health "$(echo "$health" | grep -Eq '"inference": ?"available"' && echo true || echo false)" "$health"
  local drop; drop=$(systemctl show -p DropInPaths --value "$UNIT" 2>/dev/null)
  add no_dropin "$([ -z "$drop" ] && [ ! -d /etc/systemd/system/granite4-rtx.service.d ] && echo true || echo false)" "DropInPaths='$drop'"
  gate=$(tr -d ' \n' < /var/lib/granite4-rtx/parity_gate.json 2>/dev/null)
  add parity_gate_pass "$(echo "$gate" | grep -q '"pass":true' && echo true || echo false)" "$(echo "$gate" | head -c 160)"
  pid=$(live_pid)
  if [ -n "$pid" ] && [ "$pid" != 0 ]; then
    local env_now; env_now=$(tr '\0' '\n' < "/proc/$pid/environ" | sort | grep -E "$COMPARE_RE")
    add environ_equal "$([ "$env_now" = "$(grep -E "$COMPARE_RE" "$PRE/live-environ.txt" | sort)" ] && echo true || echo false)" "pid $pid"
    child=$(pgrep -P "$pid" -f granite4-infer | head -1)
    local cmd_now=""; [ -n "$child" ] && cmd_now=$(tr '\0' ' ' < "/proc/$child/cmdline"; echo)
    add engine_cmdline_equal "$([ -n "$child" ] && [ "$cmd_now" = "$(cat "$PRE/live-engine-cmdline.txt")" ] && echo true || echo false)" "$cmd_now"
  else
    add environ_equal false "no MainPID"; add engine_cmdline_equal false "no MainPID"
  fi
  local code; code=$(curl -s -m 120 -o /dev/null -w '%{http_code}' http://127.0.0.1:2701/v1/chat/completions -H 'content-type: application/json' \
    -d '{"model":"granite-4.2-8b","messages":[{"role":"user","content":"Say hi."}],"max_tokens":8,"temperature":0}')
  add chat_200 "$([ "$code" = 200 ] && echo true || echo false)" "http $code"
  local used want; used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); want=$(cut -d, -f2 "$PRE/gpu.txt" | tr -d ' ')
  add vram_within_150 "$([ "$(( used > want ? used - want : want - used ))" -le 150 ] && echo true || echo false)" "used ${used} MiB vs saved ${want} MiB"
  local timers; timers=$(systemctl list-timers --all 2>/dev/null | grep -c granite-restore-guard)
  add guard_timer_absent "$([ "$timers" = 0 ] && echo true || echo false)" "count $timers"
  local pl_now pl_want; pl_now=$(nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1 | xargs printf '%.0f')
  pl_want=$(cut -d, -f1 "$PRE/gpu.txt" | xargs printf '%.0f')
  add power_limit_restored "$([ "$pl_now" = "$pl_want" ] && echo true || echo false)" "now ${pl_now} W, saved ${pl_want} W"
  add generation_unchanged "$([ "$(readlink /nix/var/nix/profiles/system)" = "$(cat "$PRE/generation.txt")" ] && echo true || echo false)" "$(readlink /nix/var/nix/profiles/system)"
  local en; en=$({ git -C /etc/nixos status --short 2>&1; sha256sum /etc/nixos/flake.nix /etc/nixos/hosts/gremlin-1/granite4-rtx.nix 2>&1; })
  add etc_nixos_unchanged "$([ "$en" = "$(cat "$PRE/etc-nixos.txt")" ] && echo true || echo false)" "compared git status + sha256 of flake.nix, granite4-rtx.nix"
  local xid_now xid_was; xid_now=$(dmesg 2>/dev/null | grep -c 'NVRM: Xid'); xid_was=$(cat "$PRE/xid-count.txt")
  add xid_not_increased "$([ "$xid_now" -le "$xid_was" ] && echo true || echo false)" "now $xid_now, saved $xid_was"
}
check
if echo "$ROWS" | grep -q $'\tfalse\t' && [ -z "${NO_RESTART:-}" ]; then
  echo "restore check failed once; restarting $UNIT and re-checking" >&2
  failed_first="$ROWS"
  systemctl restart "$UNIT"; sleep 5; check
else
  failed_first=""
fi
mkdir -p "$(dirname "$OUT")"
printf '%s' "$ROWS" | jq -R -s --arg utc "$(date -u +%Y-%m-%dT%H:%M:%SZ)" --arg first "$failed_first" '
  [split("\n")[] | select(length>0) | split("\t") | {check:.[0], ok:(.[1]=="true"), detail:.[2]}] as $c
  | {schema:"ramparking.restore.v1", utc:$utc, all_ok:($c|all(.ok)), restarted_after_first_failure:($first!=""), checks:$c}' > "$OUT"
cat "$OUT"
jq -e .all_ok "$OUT" >/dev/null
