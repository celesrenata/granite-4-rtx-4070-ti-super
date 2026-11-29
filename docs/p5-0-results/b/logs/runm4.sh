#!/usr/bin/env bash
cd /root/p5-0-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
BIN=/root/p5-0-stage/build-instr/engine/granite4-infer; S=client/scripts/gpu_sample.sh
L=M4
$S start winb/memory/gpu-$L.csv >/dev/null
./launch_stage.sh start $L $BIN 1 147456 147456 1 G4_REQ_TRACE=1 G4_MEM_LOG=1 | cut -c1-80
./seq.sh $L ctx replay-newq replay-sweep > logs/seq-$L.log 2>&1
$S stop winb/memory/gpu-$L.csv
./launch_stage.sh stop $L
