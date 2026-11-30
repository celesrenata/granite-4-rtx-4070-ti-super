#!/usr/bin/env bash
# P6 stage 5 GPU window wrapper (gremlin-1). Usage: p6_s5_win.sh TAG RAWDIR -- command args...
# idle gate -> host_gpu_session begin -> command (in RAWDIR) -> end (always, via trap) -> health and guard-timer check.
# Writes RAWDIR/window.log, host-state-before-TAG.json, host-state-after-TAG.json, idle-gate-TAG.txt, guard-timer-count.txt, health-after.json.
set -uo pipefail
S=/root/p6-stage
tag="$1"; raw="$2"; shift 3
mkdir -p "$raw"
cd "$S"
export PATH=$PATH:/run/current-system/sw/bin
export PY=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
echo "$(date -u +%FT%TZ) window $tag start" >> "$raw/window.log"
if ! QUIET_S=60 MAX_WAIT_S=${MAX_WAIT_S:-3600} bash $S/idle_gate.sh "$raw/idle-gate-$tag.txt"; then
  echo "NOT IDLE: window not started" >> "$raw/window.log"; exit 3
fi
$S/host_gpu_session.sh begin "$raw/host-state-before-$tag.json" >> "$raw/window.log" 2>&1 || { echo "begin failed" >> "$raw/window.log"; $S/host_gpu_session.sh end "$raw/host-state-after-$tag.json" >> "$raw/window.log" 2>&1; exit 4; }
finish() {
  $S/host_gpu_session.sh end "$raw/host-state-after-$tag.json" >> "$raw/window.log" 2>&1; echo "end rc=$?" >> "$raw/window.log"
  sleep 45
  systemctl list-timers --all | grep -c granite-restore-guard > "$raw/guard-timer-count.txt"
  { curl -s -m 5 http://127.0.0.1:2701/health; echo; systemctl is-active granite4-rtx; } > "$raw/health-after.json" 2>&1
  echo "$(date -u +%FT%TZ) window $tag done" >> "$raw/window.log"
}
trap finish EXIT
"$@" >> "$raw/cmd.log" 2>&1
echo "cmd rc=$?" >> "$raw/window.log"
