#!/usr/bin/env bash
# prof.sh LABEL MODE(plain|nsys) NTOK : two cold prompts of NTOK pseudo-random tokens, 3 s apart, EAGLE on, production shape
cd /root/p5-0-stage; export LD_LIBRARY_PATH=/run/opengl-driver/lib
L=$1; MODE=$2; N=$3
BIN=/root/p5-0-stage/build-instr/engine/granite4-infer
NSYS=/nix/store/9y1vpmrn8k08b6v2hmkiysn8d6rsy5il-cuda13.5-nsight_systems-2026.5.2.323/target-linux-x64/nsys
PY=/nix/store/jy00n3jp5xj8s40n1fbldmkcr5n7avxc-python3-3.13.15/bin/python3
mkdir -p winb/prof
for k in 1 2; do $PY -c "
import json,random
r=random.Random($k*7919+$N)
print(json.dumps({'tokens':[r.randrange(1000,49000) for _ in range($N)],'max_tokens':8,'eagle':4}))" > winb/prof/req$k.json; done
args=(serve --checkpoint /opt/granite4-rtx-4070-ti-super/ckpt --gpu 1 --max-context 147456 --sessions 1 --kv-pool-tokens 147456 --eagle /opt/granite4-rtx-4070-ti-super/eagle/heads/r15long.safetensors --eagle-k 4)
export G4_DRAFT_KV=4 G4_KV8=5 G4_REQ_TRACE=1 G4_MEM_LOG=1
feed() { cat winb/prof/req1.json; sleep 16; cat winb/prof/req2.json; sleep 16; }
if [ $MODE = nsys ]; then
  feed | $NSYS profile --trace=cuda --sample=none --cpuctxsw=none -o winb/prof/$L --force-overwrite true $BIN "${args[@]}" > winb/prof/$L.stdout 2> winb/prof/$L.stderr
else
  feed | $BIN "${args[@]}" > winb/prof/$L.stdout 2> winb/prof/$L.stderr
fi
echo rc=$?; grep -E "req |granite4: req" winb/prof/$L.stderr | cut -c1-400
