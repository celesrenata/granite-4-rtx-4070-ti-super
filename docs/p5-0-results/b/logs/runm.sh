#!/usr/bin/env bash
cd /root/p5-0-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
BIN=/root/p5-0-stage/build-instr/engine/granite4-infer; S=client/scripts/gpu_sample.sh
L=$1; E=$2
$S start winb/memory/gpu-$L.csv >/dev/null
./launch_stage.sh start $L $BIN 3 114688 65536 $E G4_REQ_TRACE=1 G4_MEM_LOG=1 | cut -c1-80
./seq.sh $L ctx32k128 replay-identical conc-doc_32k-3 > logs/seq-$L.log 2>&1
./launch_stage.sh stop $L; $S stop winb/memory/gpu-$L.csv
