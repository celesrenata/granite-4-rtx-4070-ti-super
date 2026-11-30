#!/usr/bin/env bash
# P5.1 Stage 3b window W5 phase 3 (gremlin-1, same GPU window): memory re-check (protocol section 6, E4): the engine's startup self-check reserve at the production
# shape, 3 launches per arm; plus the fail-closed refusal of chunk 2048 (G4_REQUIRE_PREFILL_SCRATCH=1), run by hand because the arm does not fit.
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
R=raw/s3b; mkdir -p $R/mem
B=build-s3b-dev
bin() { find $B -name "$1" -type f | head -1; }
PYE=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
V=G4_PREFILL_ATTN_VEC=1
echo "== mem $(date -u +%H:%M:%S)"
$PYE p5_1_s3b_e2e.py mem $R/mem "$(bin granite4-infer)" 3 base=$V alias=$V,G4_PREFILL_ALIAS=1 bm128=$V,G4_PREFILL_GEMM_BM=128 c256=$V,G4_PREFILL_CHUNK=256 \
  c1024=$V,G4_PREFILL_CHUNK=1024 > $R/mem.log 2>&1; echo "rc=$?" | tee $R/mem.exit
echo "== c2048 refusal $(date -u +%H:%M:%S)"
env G4_DRAFT_KV=4 G4_KV8=5 G4_ATTN_SPLIT_TPS=9 G4_PREFILL_ATTN_VEC=1 G4_PREFILL_CHUNK=2048 G4_REQUIRE_PREFILL_SCRATCH=1 \
  "$(bin granite4-infer)" serve --checkpoint /opt/granite4-rtx-4070-ti-super/ckpt --gpu 1 --max-context 147456 --sessions 1 --kv-pool-tokens 147456 \
  --eagle /opt/granite4-rtx-4070-ti-super/eagle/heads/r15long.safetensors --eagle-k 4 < /dev/null > $R/mem/c2048-require.out 2> $R/mem/c2048-require.err; echo "rc=$?" | tee $R/mem/c2048-require.exit
tail -3 $R/mem/c2048-require.err | cut -c1-400
echo "W5 phase 3 done $(date -u +%H:%M:%S)"
