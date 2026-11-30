#!/usr/bin/env bash
# Idle gate before a GPU window (gremlin-1): established connections on :2701 must be 0 and the granite4-rtx journal must show no request line
# for QUIET_S seconds. Waits up to MAX_WAIT_S. Exit 0 when idle, 1 when an outside client stayed active (then the window must not start).
#   idle_gate.sh [OUT.txt]
QUIET_S="${QUIET_S:-60}"; MAX_WAIT_S="${MAX_WAIT_S:-3600}"; out="${1:-/dev/stdout}"
end=$(( $(date +%s) + MAX_WAIT_S ))
while :; do
  conns=$(ss -Htn state established '( sport = :2701 )' | wc -l)
  recent=$(journalctl -u granite4-rtx --since "-${QUIET_S}s" --no-pager -q 2>/dev/null | grep -ciE 'POST|completion|request|prefill' )
  { echo "$(date -u +%FT%TZ) conns=$conns recent_journal_request_lines=$recent"; } >> "$out"
  [ "$conns" = 0 ] && [ "$recent" = 0 ] && { echo "idle" >> "$out"; exit 0; }
  [ "$(date +%s)" -ge "$end" ] && { echo "NOT idle after ${MAX_WAIT_S}s" >> "$out"; exit 1; }
  sleep 15
done
