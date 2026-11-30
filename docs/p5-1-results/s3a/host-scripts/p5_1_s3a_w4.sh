#!/usr/bin/env bash
# P5.1 Stage 3a window W4 phase 1 (gremlin-1, inside a GPU window): device tests (P1), micro A/B benches, A/A. Protocol sections 2 to 5.
# Usage: p5_1_s3a_w4.sh   (binaries from build-s3a, source src-s3a)
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
R=raw/s3a; mkdir -p $R/dev $R/micro
B=build-s3a
bin() { find $B -name "$1" -type f | head -1; }
{ sha256sum "$(bin granite4-infer)" "$(bin granite4-prefill-attn-bench)" "$(bin granite4-kernel-test)"; cat src-s3a/COMMIT 2>/dev/null; } > $R/binaries.sha256
echo "== device tests $(date -u +%H:%M:%S)"
for t in granite4-kernel-test granite4-verify-gemv-test granite4-skinny-test; do
  "$(bin $t)" > $R/dev/$t.out 2>&1; echo "rc=$?" > $R/dev/$t.exit; echo "$t $(cat $R/dev/$t.exit)"; tail -1 $R/dev/$t.out
done
grep -c "bit-identical" $R/dev/granite4-kernel-test.out | sed 's/^/bit-identical lines: /'
grep "DIFFERS" $R/dev/granite4-kernel-test.out | head
echo "== micro identity $(date -u +%H:%M:%S)"
ARMS=(--arm base= --arm base2= --arm contig=contig=1 --arm vec=vec=1 --arm contig+vec=contig=1,vec=1 --arm w4=warps=4 --arm w16=warps=16
  --arm s4@2048=short_warps=4,short_depth=2048 --arm s4@4096=short_warps=4,short_depth=4096 --arm s4@8192=short_warps=4,short_depth=8192
  --arm s4@16384=short_warps=4,short_depth=16384 --arm w16s8@4096=warps=16,short_warps=8,short_depth=4096
  --arm w16s8@8192=warps=16,short_warps=8,short_depth=8192 --arm w16s8@16384=warps=16,short_warps=8,short_depth=16384)
"$(bin granite4-prefill-attn-bench)" --pt identity --rounds 15 "${ARMS[@]}" > $R/micro/identity.jsonl 2> $R/micro/identity.err; echo "rc=$?" | tee $R/micro/identity.exit
echo "== micro shuffled $(date -u +%H:%M:%S)"
"$(bin granite4-prefill-attn-bench)" --pt shuffled --rounds 7 --arm base= --arm base2= --arm contig=contig=1 --arm vec=vec=1 \
  --arm contig+vec=contig=1,vec=1 --arm w4=warps=4 --arm w16=warps=16 > $R/micro/shuffled.jsonl 2> $R/micro/shuffled.err; echo "rc=$?" | tee $R/micro/shuffled.exit
echo "W4 phase 1 done $(date -u +%H:%M:%S)"
