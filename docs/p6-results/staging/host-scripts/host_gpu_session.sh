#!/usr/bin/env bash
# Hand the GPU from Granite to Bonsai for a measurement window and give it back. Runs on gremlin-1 as root.
#   host_gpu_session.sh status OUT.json   write host state (unit state, MainPID, granite4-infer MiB, health, generation, Xid count)
#   host_gpu_session.sh begin  [OUT.json] status, arm the dead-man timer, systemctl stop granite4-rtx, confirm GPU empty
#   host_gpu_session.sh end    [OUT.json] stop bonsai27-* units, empty GPU, stop the timer, start granite4-rtx, wait for health, write state
# The only thing ever done to Granite is `systemctl stop granite4-rtx` (begin) and `systemctl start granite4-rtx` (end).
# Nothing under /etc/nixos is touched and nixos-rebuild is never run.
# The guard is armed BEFORE the stop, so every path that stops Granite is covered by the 8 hour restore.
set -uo pipefail
PY="${PY:-python3}"
GRANITE=granite4-rtx
GUARD=granite-restore-guard
GUARD_AFTER="${GUARD_AFTER:-8h}"
WAIT_S="${WAIT_S:-120}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:2701/health}"
cmd="${1:?status|begin|end}"; out="${2:-}"

compute_apps() { nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null; }
wait_gpu_empty() {
  for _ in $(seq 1 "$WAIT_S"); do [ -z "$(compute_apps)" ] && return 0; sleep 1; done
  return 1
}

status() { # OUT.json
  local o="$1" apps
  apps="$(compute_apps)"
  UNIT="$GRANITE" ACTIVE="$(systemctl is-active $GRANITE 2>&1)" PID="$(systemctl show -p MainPID --value $GRANITE 2>/dev/null)" \
  HEALTH="$(curl -s -m 5 "$HEALTH_URL" 2>/dev/null)" APPS="$apps" GEN="$(readlink /nix/var/nix/profiles/system 2>/dev/null)" \
  GENPATH="$(readlink -f /run/current-system 2>/dev/null)" XID="$(dmesg 2>/dev/null | grep -c 'NVRM: Xid')" \
  BONSAI="$(systemctl list-units --all --plain --no-legend 'bonsai27-*' 2>/dev/null | awk '{print $1":"$3}' | paste -sd, -)" \
  UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)" OUT="$o" $PY - <<'PYEOF'
import json, os, re
apps = [l.strip() for l in os.environ["APPS"].splitlines() if l.strip()]
infer = [int(m.group(1)) for l in apps if "granite4-infer" in l for m in [re.search(r"(\d+)\s*MiB", l)] if m]
try:
    health = json.loads(os.environ["HEALTH"])
except ValueError:
    health = {"raw": os.environ["HEALTH"]}
doc = {"schema": "bonsai.b5.host-state.v1", "utc": os.environ["UTC"], "granite4_rtx": {"is_active": os.environ["ACTIVE"],
       "main_pid": os.environ["PID"], "health": health, "granite4_infer_mib": infer[0] if infer else None},
       "compute_apps": apps, "bonsai_units": os.environ["BONSAI"], "system_profile": os.environ["GEN"],
       "nixos_generation_path": os.environ["GENPATH"], "xid_count_in_kernel_log": int(os.environ["XID"] or 0),
       "etc_nixos_touched": False, "nixos_rebuild_run": False}
text = json.dumps(doc, indent=1)
if os.environ["OUT"]:
    open(os.environ["OUT"], "w").write(text + "\n")
print(text)
PYEOF
}

case "$cmd" in
  status) status "${out:?OUT.json}" ;;
  begin)
    [ -n "$out" ] && status "$out" >/dev/null || status "" >/dev/null
    systemctl stop "$GUARD.timer" 2>/dev/null; systemctl reset-failed "$GUARD.timer" "$GUARD.service" 2>/dev/null
    systemd-run --unit="$GUARD" --on-active="$GUARD_AFTER" /bin/sh -c "systemctl stop 'bonsai27-*' 2>/dev/null; systemctl start $GRANITE" || { echo "could not arm guard timer; Granite left running" >&2; exit 1; }
    systemctl stop $GRANITE
    wait_gpu_empty || { echo "GPU compute list not empty after stopping $GRANITE; run 'end' to restore" >&2; exit 1; }
    echo "begin ok: $GRANITE stopped, GPU empty, guard $GUARD armed (+$GUARD_AFTER)" ;;
  end)
    systemctl stop 'bonsai27-*' 2>/dev/null; systemctl reset-failed 'bonsai27-*' 2>/dev/null
    wait_gpu_empty || echo "warning: GPU compute list still not empty" >&2
    systemctl stop "$GUARD.timer" 2>/dev/null
    systemctl start $GRANITE
    ok=0
    for _ in $(seq 1 "$WAIT_S"); do
      if [ "$(systemctl is-active $GRANITE 2>/dev/null)" = active ] && curl -s -m 5 "$HEALTH_URL" 2>/dev/null | grep -Eq '"inference": ?"available"'; then ok=1; break; fi
      sleep 1
    done
    status "$out" >/dev/null
    [ "$ok" = 1 ] && echo "end ok: $GRANITE active, inference available" || { echo "end: $GRANITE did not become healthy within ${WAIT_S}s" >&2; exit 1; } ;;
  *) echo "usage: host_gpu_session.sh status|begin|end [OUT.json]" >&2; exit 2 ;;
esac
