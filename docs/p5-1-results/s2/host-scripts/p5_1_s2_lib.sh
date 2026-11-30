#!/usr/bin/env bash
# Shared helpers for the P5.1 Stage 2 API windows (source this). Runs on gremlin-1 inside a GPU window.
STAGE=/root/p5-1-stage
PYB=/nix/store/jy00n3jp5xj8s40n1fbldmkcr5n7avxc-python3-3.13.15/bin/python3
BIN=$STAGE/build-s2/engine/granite4-infer
BINF=$STAGE/build-s2f/engine/granite4-infer
cd $STAGE
mkdir -p raw/s2/matrix raw/s2/stall raw/s2/idle raw/s2/f4 raw/s2/gpu
export LD_LIBRARY_PATH=/run/opengl-driver/lib
# start_arm LABEL BIN SESSIONS POOL MAXCTX EAGLE [VAR=val ...]: launch the staging API and a 200 ms nvidia-smi sampler
start_arm() {
  local label="$1"; shift
  bash launch_stage.sh start "$label" "$@"
  ( nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 200 > "raw/s2/gpu/$label.csv" 2>/dev/null & echo $! > "run/gpu-$label.pid" )
}
# stop_arm LABEL: stop sampler and API; keep the engine log
stop_arm() {
  local label="$1"
  kill "$(cat run/gpu-$label.pid 2>/dev/null)" 2>/dev/null; sleep 1
  gzip -f "raw/s2/gpu/$label.csv" 2>/dev/null
  bash launch_stage.sh stop "$label"
  gzip -c "logs/$label.err" > "raw/s2/$label.err.gz"
  cp "logs/$label.config.json" "raw/s2/$label.config.json"
}
run_client() { # run_client OUT.jsonl CONFIG cmd args...
  local out="$1" cfg="$2"; shift 2
  $PYB client/scripts/p5_1_s2_run.py "$1" --repo client --out "$out" --config "$cfg" "${@:2}"
}
