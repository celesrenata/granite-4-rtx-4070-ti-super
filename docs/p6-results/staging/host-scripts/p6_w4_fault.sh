#!/usr/bin/env bash
# P6 stage 2 window W4: fail-closed device tests under transient systemd units (Restart=on-failure RestartSec=5 StartLimitBurst=5), staged P6 frontend, port 2711.
#  a) G4_MIN_RESERVE_MIB=100000 (engine refuses)   b) kill -9 of the engine mid-request   c) two kills in a row
. /root/p6-stage/p6_env.sh
R=$S/raw/w4; mkdir -p $R
trap 'systemctl stop p6-stage-fc.service 2>/dev/null; systemctl reset-failed p6-stage-fc.service 2>/dev/null; finish $R w4' EXIT
$S/idle_gate.sh $R/idle-gate.txt || { echo "not idle, window not started" >> $R/window.log; trap - EXIT; exit 2; }
$S/host_gpu_session.sh status $R/host-state-before-w4.json > /dev/null 2>&1
$S/host_gpu_session.sh begin $R/host-state-w4-begin.json >> $R/window.log 2>&1 || exit 1
sleep 20
BIN="$(bin granite4-infer)"
{ sha256sum "$BIN"; cat $D/COMMIT; } > $R/binaries.sha256
jq --arg e "$BIN" '.engine=$e' /var/lib/granite4-rtx/parity_gate.json > $S/run/gate-fc.json
unit() { # extra VAR=val ...   starts the transient unit with the shipped shape and full stack
  local args=()
  for kv in G4_DRAFT_KV=4 G4_KV8=5 GRANITE4_GATE=$S/run/gate-fc.json GRANITE4_SESSIONS=3 GRANITE4_KV_POOL_TOKENS=139264 GRANITE4_MAX_CONTEXT=65536 GRANITE4_EAGLE_K=4 \
    GRANITE4_EAGLE_HEAD=/opt/granite4-rtx-4070-ti-super/eagle/heads/r15long.safetensors $FULL P6_SRC=$P6_SRC PATH=$PATH LD_LIBRARY_PATH=$LD_LIBRARY_PATH "$@"; do args+=(-E "$kv"); done
  systemd-run --unit=p6-stage-fc --service-type=exec -p Restart=on-failure -p RestartSec=5 -p StartLimitIntervalSec=600 -p StartLimitBurst=5 \
    -p StandardError=file:$R/unit-$LAB.err -p StandardOutput=file:$R/unit-$LAB.out "${args[@]}" $S/api-p6.sh --host 127.0.0.1 --port 2711
}
stopunit() { systemctl stop p6-stage-fc.service 2>/dev/null; systemctl reset-failed p6-stage-fc.service 2>/dev/null
  for p in $(pgrep -x granite4-infer); do [ "$(readlink -f /proc/$p/exe)" = "$(readlink -f $BIN)" ] && kill $p; done
  for _ in $(seq 1 60); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 1; done; }
# a) refusing engine
LAB=a; echo "== a refuse $(date -u +%H:%M:%S)" >> $R/window.log
unit G4_MIN_RESERVE_MIB=100000 >> $R/window.log 2>&1
for i in $(seq 1 24); do
  { echo "t=$((i*5))s $(date -u +%T) unit=$(systemctl show p6-stage-fc -p ActiveState,SubState,NRestarts,ExecMainStatus,Result | tr '\n' ' ')"
    echo "  health: $(curl -s -m 3 -o /dev/null -w '%{http_code}' http://127.0.0.1:2711/health) $(curl -s -m 3 http://127.0.0.1:2711/health | head -c 200)"
    echo "  chat: $(curl -s -m 60 -o $R/a-chat-$i.json -w '%{http_code}' http://127.0.0.1:2711/v1/chat/completions -H 'content-type: application/json' -d '{"model":"granite-4.2-8b","messages":[{"role":"user","content":"Say hi."}],"max_tokens":4}') $(head -c 160 $R/a-chat-$i.json)"; } >> $R/a-observe.log 2>&1
  sleep 5
done
journalctl -u p6-stage-fc --no-pager > $R/a-journal.txt 2>&1
stopunit
# b) one kill, c) two kills
for m in kill1 kill2; do
  LAB=$m; echo "== $m $(date -u +%H:%M:%S)" >> $R/window.log
  unit >> $R/window.log 2>&1
  $S/client/scripts/gpu_sample.sh start $R/gpu-$m.csv > /dev/null 2>&1
  # warm request spawns the engine (staged frontend starts it lazily or at startup); the client polls health first
  curl -s -m 900 http://127.0.0.1:2711/v1/chat/completions -H 'content-type: application/json' -d '{"model":"granite-4.2-8b","messages":[{"role":"user","content":"Say hi."}],"max_tokens":4}' > $R/$m-warm.json 2>&1
  $PY $S/p6_fault.py $m $S/client "$BIN" $R/$m.json --unit p6-stage-fc.service > $R/$m.log 2>&1
  echo "$m client rc=$?" >> $R/window.log
  journalctl -u p6-stage-fc --no-pager > $R/$m-journal.txt 2>&1
  $S/client/scripts/gpu_sample.sh stop $R/gpu-$m.csv > /dev/null 2>&1
  stopunit
done
