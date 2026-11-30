#!/usr/bin/env bash
# P5.1 Stage 3b window W5 phase 2 (gremlin-1, inside the same GPU window): end-to-end A/B (protocol section 5, E3). Arms chosen by the pre-registered
# rules on the phase 1 micro run: chunk arms always; fuse always; alias always; bm128 passed the micro screen (+7.4%), st3 failed it (-19.7%, no e2e arm).
# c2048 was in the first launch of this script and was removed: at the production shape its 351 MiB scratch does not fit (232 MiB free), so the engine silently
# fell back to the per-position forward (1,024 tokens in 15.2 s) and the first launch ran for 28 minutes before it was killed (raw/s3b/e2e-aborted-c2048; see README).
# Every arm except default3a carries the Stage 3a kept flag G4_PREFILL_ATTN_VEC=1 (the reference `base` is the 3a stack).
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
R=raw/s3b; mkdir -p $R/e2e
B=build-s3b-dev
bin() { find $B -name "$1" -type f | head -1; }
PYE=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
V=G4_PREFILL_ATTN_VEC=1
echo "== e2e $(date -u +%H:%M:%S)"
$PYE p5_1_s3b_e2e.py e2e $R/e2e "$(bin granite4-infer)" 7 default3a=- base=$V base2=$V c256=$V,G4_PREFILL_CHUNK=256 c1024=$V,G4_PREFILL_CHUNK=1024 \
  fuse=$V,G4_PREFILL_FUSE_SILU=1 alias=$V,G4_PREFILL_ALIAS=1 bm128=$V,G4_PREFILL_GEMM_BM=128 > $R/e2e.log 2>&1; echo "rc=$?" | tee $R/e2e.exit
echo "W5 phase 2 done $(date -u +%H:%M:%S)"
