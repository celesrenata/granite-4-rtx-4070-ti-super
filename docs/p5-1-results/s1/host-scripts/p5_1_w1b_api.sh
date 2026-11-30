#!/usr/bin/env bash
# P5.1 W1b: what the production API does in front of an engine that refuses to start (G4_MIN_RESERVE_MIB above the reserve).
# Staging API on :2711 only. Output raw/api/*.
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
NEW=/root/p5-1-stage/build-s1/engine/granite4-infer
mkdir -p raw/api
L=API-refuse
./launch_stage.sh start $L $NEW 3 139264 65536 1 G4_ATTN_SPLIT_TPS=9 G4_REQUIRE_PREFILL_SCRATCH=1 G4_SELFCHECK_PREFILL=1 G4_MIN_RESERVE_MIB=100000 > raw/api/launch.txt 2>&1 < /dev/null
cat raw/api/launch.txt | cut -c1-300
for i in 1 2; do
  echo "--- request $i $(date -u +%H:%M:%S)"
  curl -s -m 120 -o raw/api/req$i.json -w "http=%{http_code} time=%{time_total}\n" http://127.0.0.1:2711/v1/chat/completions -H 'content-type: application/json' \
    -d '{"model":"granite-4.2-8b","messages":[{"role":"user","content":"Say hi."}],"max_tokens":4,"temperature":0}' | tee raw/api/req$i.http
  head -c 300 raw/api/req$i.json; echo
  curl -s -m 5 http://127.0.0.1:2711/health | tee raw/api/health$i.json; echo
done
cp logs/$L.err raw/api/engine.err; cp logs/$L.out raw/api/api.out 2>/dev/null
echo "engine spawns (ready or refusal lines in stderr): $(grep -c 'startup self-check' raw/api/engine.err)" | tee raw/api/spawns.txt
nvidia-smi --query-compute-apps=pid,used_memory --format=csv,noheader | tee raw/api/gpu-apps-after.txt
./launch_stage.sh stop $L
