#!/usr/bin/env bash
# One launch of the shipped shape (full flag stack, EAGLE on) under the Stage 1 worst workload with the 200 ms nvidia-smi sampler.
#   p6_mem_run.sh LABEL [VAR=val ...]   (VARs are added to the full stack; e.g. G4_FORCE_REPREFILL=1 for the cache-off diagnostic arm)
# Output under /root/p6-stage: logs/LABEL.{err,out,config.json,launch,warm.json}, raw/mem/LABEL.jsonl, raw/mem/gpu-LABEL.csv
. /root/p6-stage/p6_env.sh
L="${1:?}"; shift
mkdir -p $S/raw/mem $S/logs
cd $S
$S/client/scripts/gpu_sample.sh start raw/mem/gpu-$L.csv > /dev/null
$S/launch_stage.sh start "$L" "$(bin granite4-infer)" $SHAPE 1 $FULL "$@" > "logs/$L.launch" 2>&1 < /dev/null
cut -c1-200 "logs/$L.launch"
if curl -s -m 3 http://127.0.0.1:2711/health | grep -q '"ok"' && grep -q '"choices"' "logs/$L.warm.json" 2>/dev/null; then
  $PY client/scripts/p5_1_worst.py --repo client --out "raw/mem/$L.jsonl" --config "$L" > "logs/worst-$L.log" 2>&1
  echo "worst rc=$?"
else
  echo "LAUNCH FAILED (engine did not serve the warm request): $(head -c 300 logs/$L.warm.json)"
fi
$S/client/scripts/gpu_sample.sh stop raw/mem/gpu-$L.csv
$S/launch_stage.sh stop "$L"
