#!/usr/bin/env bash
# P6 stage 2 window W4b (added after W4: the double kill of protocol 4c never hit the same process twice because the first kill ended in exit 3 and a unit restart).
# Kill the engine each time a new engine process appears, up to 4 kills, under the same transient unit as W4; record exit codes and unit restarts.
. /root/p6-stage/p6_env.sh
R=$S/raw/w4b; mkdir -p $R
trap 'systemctl stop p6-stage-fc.service 2>/dev/null; systemctl reset-failed p6-stage-fc.service 2>/dev/null; finish $R w4b' EXIT
$S/idle_gate.sh $R/idle-gate.txt || { echo "not idle, window not started" >> $R/window.log; trap - EXIT; exit 2; }
$S/host_gpu_session.sh status $R/host-state-before-w4b.json > /dev/null 2>&1
$S/host_gpu_session.sh begin $R/host-state-w4b-begin.json >> $R/window.log 2>&1 || exit 1
sleep 20
BIN="$(bin granite4-infer)"
{ sha256sum "$BIN"; cat $D/COMMIT; } > $R/binaries.sha256
jq --arg e "$BIN" '.engine=$e' /var/lib/granite4-rtx/parity_gate.json > $S/run/gate-fc.json
args=()
for kv in G4_DRAFT_KV=4 G4_KV8=5 GRANITE4_GATE=$S/run/gate-fc.json GRANITE4_SESSIONS=3 GRANITE4_KV_POOL_TOKENS=139264 GRANITE4_MAX_CONTEXT=65536 GRANITE4_EAGLE_K=4 \
  GRANITE4_EAGLE_HEAD=/opt/granite4-rtx-4070-ti-super/eagle/heads/r15long.safetensors $FULL P6_SRC=$P6_SRC PATH=$PATH LD_LIBRARY_PATH=$LD_LIBRARY_PATH; do args+=(-E "$kv"); done
T0=$(date +"%Y-%m-%d %H:%M:%S")
systemd-run --unit=p6-stage-fc --service-type=exec -p Restart=on-failure -p RestartSec=5 -p StartLimitIntervalSec=600 -p StartLimitBurst=5 \
  -p StandardError=file:$R/unit-chain.err -p StandardOutput=file:$R/unit-chain.out "${args[@]}" $S/api-p6.sh --host 127.0.0.1 --port 2711 >> $R/window.log 2>&1
$PY $S/p6_fault.py chain $S/client "$BIN" $R/chain.json --unit p6-stage-fc.service > $R/chain.log 2>&1
echo "chain client rc=$?" >> $R/window.log
journalctl -u p6-stage-fc --since "$T0" --no-pager > $R/chain-journal.txt 2>&1
systemctl stop p6-stage-fc.service; systemctl reset-failed p6-stage-fc.service 2>/dev/null
for p in $(pgrep -x granite4-infer); do [ "$(readlink -f /proc/$p/exe)" = "$(readlink -f $BIN)" ] && kill $p; done
for _ in $(seq 1 60); do [ -z "$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)" ] && break; sleep 1; done
