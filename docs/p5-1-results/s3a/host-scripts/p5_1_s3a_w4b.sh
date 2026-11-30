#!/usr/bin/env bash
# P5.1 Stage 3a window W4 phase 2 (gremlin-1, inside a GPU window). Arms chosen by the pre-registered screen on the phase 1 identity micro run:
# contig failed the screen (no e2e arm); vec passed; the best C3 arm was w16s8@4096 (warps 16, short_warps 8, short_depth 4096). Protocol sections 3 and 5.
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
R=raw/s3a; mkdir -p $R/micro $R/e2e $R/ncu
B=build-s3a
bin() { find $B -name "$1" -type f | head -1; }
BENCH="$(bin granite4-prefill-attn-bench)"
PYE=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3   # python3 is not on the host PATH
STEP="${1:-all}"   # all | e2e (the first run of this script did the micro part; its e2e step failed on the missing python3, see the README)
[ "$STEP" = all ] && {
echo "== micro stack identity $(date -u +%H:%M:%S)"
"$BENCH" --pt identity --rounds 15 --arm base= --arm base2= --arm vec=vec=1 --arm stack=vec=1,warps=16,short_warps=8,short_depth=4096 \
  --arm vecw16=vec=1,warps=16 > $R/micro/stack.jsonl 2> $R/micro/stack.err; echo "rc=$?" | tee $R/micro/stack.exit
}
echo "== e2e $(date -u +%H:%M:%S)"
$PYE p5_1_s3a_e2e.py e2e $R/e2e "$(bin granite4-infer)" 7 base=- base2=- vec=G4_PREFILL_ATTN_VEC=1 \
  c3=G4_PREFILL_ATTN_WARPS=16,G4_PREFILL_ATTN_SHORT_WARPS=8,G4_PREFILL_ATTN_SHORT_DEPTH=4096 > $R/e2e.log 2>&1; echo "rc=$?" | tee $R/e2e.exit
echo "W4 phase 2 done $(date -u +%H:%M:%S)"
