#!/usr/bin/env bash
# P5.1 Stage 3c window W6 run 2 (gremlin-1): FP8 W8A8 MLP microbenchmark (protocol docs/p5-1-protocols/s3c-fp8-w8a8-PROTOCOL-2026-11-29.md).
# Runs detached: status, begin (stops Granite, arms the restore guard), bench, end (restores Granite), status.
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
PYE=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
R=raw/s3c2; mkdir -p $R
BENCH=build-s3c2/engine/granite4-fp8-gemm-bench
export PY=$PYE
./host_gpu_session.sh status $R/host-state-before-w6b.json
./host_gpu_session.sh begin $R/host-state-w6b-begin.json
sleep 20
sha256sum $BENCH > $R/binaries.sha256; cat src-s3c2/COMMIT >> $R/binaries.sha256
nvidia-smi --query-gpu=name,clocks.max.sm,power.limit --format=csv > $R/gpu.txt
echo "== bench $(date -u +%H:%M:%S)"
$BENCH --promos 12 --rounds 20 --breakdown > $R/bench.jsonl 2> $R/bench.err; echo "rc=$?" | tee $R/bench.exit
echo "== end $(date -u +%H:%M:%S)"
./host_gpu_session.sh end $R/host-state-after-w6b.json
sleep 60
curl -s -m 5 http://127.0.0.1:2701/health > $R/health-after.json; echo >> $R/health-after.json
systemctl list-timers --all 2>/dev/null | grep -c granite-restore-guard > $R/guard-timer-count.txt
systemctl is-active granite4-rtx >> $R/health-after.json
echo "W6b done $(date -u +%H:%M:%S)"
