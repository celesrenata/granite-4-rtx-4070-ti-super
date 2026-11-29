#!/usr/bin/env bash
# P5.1 stage 1 memory sweep: one launch of one shape under the worst workload with the nvidia-smi sampler.
#   p5_1_mem_run.sh LABEL BIN SESSIONS POOL MAXCTX [VAR=val ...]   (EAGLE on, recommended settings added here)
# Output (under /root/p5-1-stage): logs/LABEL.{err,out,config.json,launch}, raw/mem/LABEL.jsonl, raw/mem/gpu-LABEL.csv
set -uo pipefail
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
S=client/scripts/gpu_sample.sh
PY=/nix/store/jy00n3jp5xj8s40n1fbldmkcr5n7avxc-python3-3.13.15/bin/python3
L="${1:?}"; BIN="${2:?}"; SESS="${3:?}"; POOL="${4:?}"; MC="${5:?}"; shift 5
mkdir -p raw/mem logs
$S start raw/mem/gpu-$L.csv > /dev/null
./launch_stage.sh start "$L" "$BIN" "$SESS" "$POOL" "$MC" 1 G4_REQUIRE_PREFILL_SCRATCH=1 G4_SELFCHECK_PREFILL=1 G4_MEM_LOG=1 G4_REQ_TRACE=1 "$@" > "logs/$L.launch" 2>&1 < /dev/null
cut -c1-200 "logs/$L.launch"
if curl -s -m 3 http://127.0.0.1:2711/health | grep -q '"ok"' && grep -q '"choices"' "logs/$L.warm.json" 2>/dev/null; then
  $PY client/scripts/p5_1_worst.py --repo client --out "raw/mem/$L.jsonl" --config "$L" > "logs/worst-$L.log" 2>&1
  echo "worst rc=$?"
else
  echo "LAUNCH FAILED (engine did not serve the warm request): $(head -c 300 logs/$L.warm.json)"
fi
# stop the sampler BEFORE launch_stage.sh stop: its pkill -f pattern also matches this script (the engine path is in our args)
$S stop raw/mem/gpu-$L.csv
./launch_stage.sh stop "$L"
