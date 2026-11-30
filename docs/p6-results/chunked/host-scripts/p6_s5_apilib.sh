#!/usr/bin/env bash
# Shared helpers for the P6 stage 5 API windows (source this; gremlin-1, inside a GPU window).
. /root/p6-stage/p6_s5_env.sh
export P6_SRC=$D/src
export QD=/root/p6-stage/raw-chunked/q2
mkdir -p $QD/stall $QD/f4 $QD/matrix $QD/gpu
cd $S
SH="G4_ATTN_SPLIT_TPS=9 G4_SCHED_TRACE=1 G4_REQ_TRACE=1 $SHIPPED"
start_arm() { # LABEL SESSIONS POOL MAXCTX EAGLE [VAR=val ...]
  local label="$1"; shift
  bash launch_stage.sh start "$label" $BIN "$@"
  ( nvidia-smi --query-gpu=timestamp,memory.used --format=csv,noheader,nounits -lms 200 > "$QD/gpu/$label.csv" 2>/dev/null & echo $! > "run/gpu-$label.pid" )
}
stop_arm() { # LABEL
  local label="$1"
  kill "$(cat run/gpu-$label.pid 2>/dev/null)" 2>/dev/null; sleep 1
  gzip -f "$QD/gpu/$label.csv" 2>/dev/null
  bash launch_stage.sh stop "$label"
  gzip -c "logs/$label.err" > "$QD/$label.err.gz"
  cp "logs/$label.config.json" "$QD/$label.config.json"
}
run_client() { # OUT.jsonl CONFIG cmd args...
  local out="$1" cfg="$2"; shift 2
  $PYB client/scripts/p5_1_s2_run.py "$1" --repo client --out "$out" --config "$cfg" "${@:2}"
}
