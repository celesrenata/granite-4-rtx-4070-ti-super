#!/usr/bin/env bash
# Shared definitions for the RAM-parking windows (sourced by launch_arm.sh, window.sh, restore_verify.sh; not run directly).
# Adapted from scripts/kv_pool_200k/arms.sh on branch exp/kv-pool-200k (read only); own staging dir, own port, own arms.
# One arm_<NAME> function per arm sets: ARM_SESSIONS ARM_POOL ARM_MAXCTX ARM_EAGLE(0|1) ARM_ENV (array of VAR=val overrides)
# ARM_UNSET (array of VAR names removed) ARM_WEIGHTS (label) ARM_CKPT (empty = live checkpoint) ARM_NEW (1 = run this worktree's
# engine and frontend from $RAMPARK_SRC/build, 0 = the live service's API and engine).
STAGE="${RAMPARK_STAGE:-/root/ram-parking-stage}"
PRE="$STAGE/pre"                       # read-only capture of the live service, written by capture_live while it is active
UNIT=granite4-rtx
PORT="${RAMPARK_PORT:-2721}"
HOST_BIND=127.0.0.1
OTHER_STAGE=/root/kv-pool-200k-stage   # the other workflow's staging dir: only looked at (lock markers), never written
# Variables compared against the live service (everything else in /proc/PID/environ is systemd bookkeeping).
COMPARE_RE='^(G4_|GRANITE4_|PATH=|LOCALE_ARCHIVE=|TZDIR=)'
# PY for host_gpu_session.sh (it calls python3): the Python 3.13 env used by the P5.1 windows, else any python3 env in the store.
if [ -z "${PY:-}" ]; then
  PY=$(ls /nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3 /nix/store/*python3-3.13*-env/bin/python3 2>/dev/null | head -1)
fi
export PY
arm_known() { declare -F "arm_${1//-/_}" >/dev/null; }
arm_load() { # NAME[@SEED] -> sets the ARM_* variables (the @SEED suffix only distinguishes labels/launches)
  local n="${1%%@*}"
  ARM_SESSIONS=2; ARM_POOL=131072; ARM_MAXCTX=65536; ARM_EAGLE=1; ARM_ENV=(); ARM_UNSET=(); ARM_WEIGHTS=fp8; ARM_CKPT=""; ARM_NEW=0
  arm_known "$n" || { echo "unknown arm: $n" >&2; return 1; }
  "arm_${n//-/_}"
}
# Live shape (maxContext 65536, pool 131072, 2 sessions), the live engine binary: the control that proves the live service is untouched.
arm_RP_LIVE()      { :; }
# Same shape as the live unit but maxContext 131072, this worktree's build, parking off (default-off / bit-identical comparison).
arm_RP_OFF()       { ARM_MAXCTX=131072; ARM_NEW=1; }
# RP-OFF plus parking: 12,432 MiB host store (= 4,096 page records of 3,108 KiB, the bound for 2 sessions x 131,072) and queue control.
arm_RP_ON()        { ARM_MAXCTX=131072; ARM_NEW=1; ARM_ENV=(GRANITE4_KV_PARK_MIB=12432); }
# Small shapes for fast park/restore E2E: pool holds ONE full 4,096-position session, two sessions share it.
arm_RP_SMALL_OFF() { ARM_MAXCTX=4096; ARM_POOL=4096; ARM_NEW=1; }
arm_RP_SMALL_ON()  { ARM_MAXCTX=4096; ARM_POOL=4096; ARM_NEW=1; ARM_ENV=(GRANITE4_KV_PARK_MIB=400); }
live_pid() { systemctl show -p MainPID --value "$UNIT" 2>/dev/null; }
# capture_live: read-only snapshot of the active service into $PRE (unit text, API/engine command lines, environment, host state).
capture_live() {
  [ "$(systemctl is-active "$UNIT" 2>/dev/null)" = active ] || { echo "capture_live: $UNIT is not active" >&2; return 1; }
  local pid child
  pid=$(live_pid); [ -n "$pid" ] && [ "$pid" != 0 ] || return 1
  mkdir -p "$PRE"
  systemctl cat "$UNIT" > "$PRE/live-unit.txt" 2>&1
  tr '\0' '\n' < "/proc/$pid/environ" | sort > "$PRE/live-environ.txt"
  tr '\0' ' ' < "/proc/$pid/cmdline" > "$PRE/live-api-cmdline.txt"; echo >> "$PRE/live-api-cmdline.txt"
  child=$(pgrep -P "$pid" -f granite4-infer | head -1)
  if [ -n "$child" ]; then
    readlink "/proc/$child/exe" > "$PRE/live-engine-path.txt"
    tr '\0' ' ' < "/proc/$child/cmdline" > "$PRE/live-engine-cmdline.txt"; echo >> "$PRE/live-engine-cmdline.txt"
    tr '\0' '\n' < "/proc/$child/environ" | sort > "$PRE/live-engine-environ.txt"
  fi
  grep -oE '^ExecStart=\S+' "$PRE/live-unit.txt" | head -1 | cut -d= -f2 > "$PRE/live-api-path.txt"
  readlink /nix/var/nix/profiles/system > "$PRE/generation.txt"
  dmesg 2>/dev/null | grep -c 'NVRM: Xid' > "$PRE/xid-count.txt"
  nvidia-smi --query-gpu=power.limit,memory.used --format=csv,noheader,nounits > "$PRE/gpu.txt"
  { git -C /etc/nixos status --short 2>&1; sha256sum /etc/nixos/flake.nix /etc/nixos/hosts/gremlin-1/granite4-rtx.nix 2>&1; } > "$PRE/etc-nixos.txt"
  systemctl show -p DropInPaths --value "$UNIT" > "$PRE/dropins.txt"
  date -u +%Y-%m-%dT%H:%M:%SZ > "$PRE/captured-utc.txt"
}

# ---- wait_gpu_free: block until nothing else uses the GPU; never kills or signals anything --------------------------------------------
# Free means ALL of: no window.sh / launch_arm.sh / host_gpu_session.sh process other than this script and its ancestors; no
# granite4-infer other than the live unit's engine child; granite4-rtx active; nvidia-smi compute apps only the live engine; no *.lock
# marker in the other workflow's staging dir. Polls every 60 s, gives up after 6 h (return 4).
_self_and_ancestors() {
  local p=$$
  while [ -n "$p" ] && [ "$p" != 0 ] && [ "$p" != 1 ]; do echo "$p"; p=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' '); done
}
gpu_busy_reason() { # prints why the GPU is not free (nothing printed = free)
  local mine live child p pp other apps a
  mine=" $(_self_and_ancestors | tr '\n' ' ')"
  other=""
  for p in $(pgrep -f '(^|/)(window|launch_arm|host_gpu_session)\.sh' 2>/dev/null); do
    case "$mine" in *" $p "*) continue ;; esac
    [ -s "/proc/$p/cmdline" ] || continue   # already exited (the pgrep command-substitution subshell itself)
    pp=$(ps -o ppid= -p "$p" 2>/dev/null | tr -d ' ')   # a subshell of this script has the same command line
    case "$mine" in *" $pp "*) continue ;; esac
    other+="$p($(tr '\0' ' ' < "/proc/$p/cmdline" 2>/dev/null | head -c 80)) "
  done
  [ -n "$other" ] && { echo "other window/arm/session scripts running: $other"; return; }
  [ "$(systemctl is-active "$UNIT" 2>/dev/null)" = active ] || { echo "$UNIT is not active"; return; }
  live=$(live_pid)
  child=""; [ -n "$live" ] && [ "$live" != 0 ] && child=$(pgrep -P "$live" -x granite4-infer | head -1)
  [ -n "$child" ] || { echo "no live engine child under $UNIT (pid ${live:-none})"; return; }
  for p in $(pgrep -x granite4-infer 2>/dev/null); do
    [ "$p" = "$child" ] || { echo "extra granite4-infer pid $p"; return; }
  done
  apps=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null | tr -d ' ')
  for a in $apps; do
    [ "$a" = "$child" ] || [ "$a" = "$live" ] || { echo "GPU compute app pid $a is not the live engine ($child)"; return; }
  done
  if ls "$OTHER_STAGE"/*.lock "$OTHER_STAGE"/run/*.lock >/dev/null 2>&1; then echo "lock marker in $OTHER_STAGE"; return; fi
}
wait_gpu_free() {
  local limit="${WAIT_GPU_LIMIT_S:-21600}" waited=0 why
  while :; do
    why=$(gpu_busy_reason)
    if [ -z "$why" ]; then echo "wait_gpu_free: GPU free after ${waited}s ($(date -u +%H:%M:%SZ))"; return 0; fi
    if [ "$waited" -ge "$limit" ]; then echo "wait_gpu_free: gave up after ${waited}s: $why" >&2; return 4; fi
    echo "wait_gpu_free: busy (${waited}s): $why" >&2
    sleep 60; waited=$((waited + 60))
  done
}
