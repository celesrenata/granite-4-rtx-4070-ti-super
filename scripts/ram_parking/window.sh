#!/usr/bin/env bash
# GPU window wrapper for the RAM-parking measurements (gremlin-1, root). Adapted from scripts/kv_pool_200k/window.sh on exp/kv-pool-200k.
#   window.sh status                    read-only: capture the live service into $STAGE/pre (unit text, environ, cmdlines, host state)
#   window.sh run "ARM [ARM...]"        wait_gpu_free, begin window (stop granite4-rtx, 250 W cap), launch each arm, run $ARM_CMD per arm, always restore
#   window.sh exec "SHELL CMD"          same window, no arm: run the command once (OUTDIR exported; for the bench and the GPU tests), always restore
# Per arm, $ARM_CMD (optional shell snippet) runs with ARM, LABEL, URL, OUTDIR exported; without it the arm is only launched and sampled.
# The EXIT trap kills the staging processes, restores the power limit, runs host_gpu_session.sh end (starts the unit, stops the guard timer)
# and restore_verify.sh, in that order, on every path (success, failure, signal). Windows are meant to stay under ~75 min; 10 min cool-down
# between windows is the caller's job. A rise in the kernel Xid count aborts the window (restore still runs) with exit 9.
# wait_gpu_free (arms.sh) runs before the window begins and never kills or signals anything (exit 4 after 6 h).
# Environment: POWER_CAP_W (default 250), XID_ABORT (default 1), HOST_SESSION (default /root/p5-1-stage/host_gpu_session.sh), PY.
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=arms.sh
. "$HERE/arms.sh"
HOST_SESSION="${HOST_SESSION:-/root/p5-1-stage/host_gpu_session.sh}"
POWER_CAP_W="${POWER_CAP_W:-250}"
XID_ABORT="${XID_ABORT:-1}"
cmd="${1:?status|run}"

xid_count() { dmesg 2>/dev/null | grep -c 'NVRM: Xid'; }

if [ "$cmd" = status ]; then
  mkdir -p "$STAGE"
  capture_live || exit 1
  "$HOST_SESSION" status "$PRE/host-state.json" > /dev/null 2>&1 || echo "host_gpu_session.sh status failed (non fatal)" >&2
  nvidia-smi -q -d POWER | sed -n '1,40p' > "$PRE/power.txt"
  echo "captured to $PRE:"; ls "$PRE"
  echo "xid=$(cat "$PRE/xid-count.txt") active=$(systemctl is-active "$UNIT") gen=$(cat "$PRE/generation.txt")"
  exit 0
fi

case "$cmd" in run|exec) ;; *) echo "usage: window.sh status | run \"ARM ...\" | exec \"CMD\"" >&2; exit 2 ;; esac
if [ "$cmd" = exec ]; then arms=""; EXEC_CMD="${2:?command}"; else arms="${2:?arm list}"; fi
OUTDIR="${OUTDIR:-$STAGE/raw/$(date -u +%Y%m%dT%H%M%SZ)}"
mkdir -p "$OUTDIR"
[ -s "$PRE/live-environ.txt" ] || { echo "run 'window.sh status' first" >&2; exit 1; }
for a in $arms; do arm_load "$a" >/dev/null || { echo "arm $a cannot be loaded" >&2; exit 2; }; done
wait_gpu_free || exit $?
orig_pl=$(cut -d, -f1 "$PRE/gpu.txt" | tr -d ' ')
xid0=$(xid_count)
current_label=""

cleanup() {
  local rc=$?
  trap - EXIT INT TERM
  echo "window cleanup (rc=$rc) $(date -u +%H:%M:%S)" | tee -a "$OUTDIR/window.log"
  [ -n "$current_label" ] && LABEL="$current_label" "$HERE/launch_arm.sh" stop "$current_label" >> "$OUTDIR/window.log" 2>&1
  nvidia-smi -pl "$orig_pl" >> "$OUTDIR/window.log" 2>&1
  "$HOST_SESSION" end "$OUTDIR/host-state-after.json" >> "$OUTDIR/window.log" 2>&1; echo "host end rc=$?" >> "$OUTDIR/window.log"
  "$HERE/restore_verify.sh" "$OUTDIR/restore-$(date -u +%Y%m%dT%H%M%SZ).json" >> "$OUTDIR/window.log" 2>&1
  local vrc=$?
  echo "restore_verify rc=$vrc" | tee -a "$OUTDIR/window.log"
  exit $(( rc != 0 ? rc : vrc ))
}
trap cleanup EXIT
trap 'exit 130' INT TERM

"$HOST_SESSION" begin "$OUTDIR/host-state-begin.json" >> "$OUTDIR/window.log" 2>&1 || { echo "begin failed" >&2; exit 1; }
sleep 20
nvidia-smi -pl "$POWER_CAP_W" >> "$OUTDIR/window.log" 2>&1 || echo "could not set power cap (continuing at $orig_pl W)" | tee -a "$OUTDIR/window.log"
nvidia-smi --query-gpu=power.limit --format=csv,noheader,nounits | head -1 > "$OUTDIR/power-cap-applied.txt"

if [ "$cmd" = exec ]; then
  export OUTDIR
  echo "== exec $(date -u +%H:%M:%S): $EXEC_CMD" | tee -a "$OUTDIR/window.log"
  bash -c "$EXEC_CMD" >> "$OUTDIR/exec.log" 2>&1; echo "exec rc=$?" | tee -a "$OUTDIR/window.log"
  if [ "$XID_ABORT" = 1 ] && [ "$(xid_count)" -gt "$xid0" ]; then
    echo "Xid count rose ($xid0 -> $(xid_count))" | tee -a "$OUTDIR/window.log"; exit 9
  fi
fi
for a in $arms; do
  fam="${a%%-[0-9]*}"
  if [ "${LADDER_STOP:-0}" = 1 ] && [[ " ${failed_fams:-} " == *" $fam "* ]]; then
    echo "== arm $a skipped (family $fam already failed)" | tee -a "$OUTDIR/window.log"; continue
  fi
  current_label="$a"; export ARM="$a" LABEL="$a" URL="http://127.0.0.1:$PORT" OUTDIR
  echo "== arm $a $(date -u +%H:%M:%S)" | tee -a "$OUTDIR/window.log"
  "$HERE/launch_arm.sh" "$a" > "$OUTDIR/$a.launch.txt" 2>&1; lrc=$?
  cat "$OUTDIR/$a.launch.txt" >> "$OUTDIR/window.log"
  if [ "$lrc" = 0 ] && [ -n "${ARM_CMD:-}" ]; then bash -c "$ARM_CMD" >> "$OUTDIR/$a.cmd.log" 2>&1; echo "arm cmd rc=$?" >> "$OUTDIR/window.log"; fi
  { [ "$lrc" != 0 ] || [ -e "$OUTDIR/$a.fail" ]; } && failed_fams="${failed_fams:-} $fam"
  [ "$lrc" != 0 ] && echo "arm $a launch rc=$lrc (recorded as failed)" | tee -a "$OUTDIR/window.log"
  cp "$STAGE/logs/$a".{config.json,err,gpu.csv,warm.json} "$OUTDIR/" 2>/dev/null
  "$HERE/launch_arm.sh" stop "$a" >> "$OUTDIR/window.log" 2>&1; current_label=""
  if [ "$XID_ABORT" = 1 ] && [ "$(xid_count)" -gt "$xid0" ]; then
    echo "Xid count rose ($xid0 -> $(xid_count)); aborting window" | tee -a "$OUTDIR/window.log"; exit 9
  fi
done
echo "window done $(date -u +%H:%M:%S)" | tee -a "$OUTDIR/window.log"
