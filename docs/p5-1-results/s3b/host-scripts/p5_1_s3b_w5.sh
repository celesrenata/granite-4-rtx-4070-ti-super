#!/usr/bin/env bash
# P5.1 Stage 3b window W5 phase 1 (gremlin-1, inside a GPU window): device tests (P1), GEMM micro A/B incl. A/A (E1), per-group breakdown, ncu of the
# four prefill GEMMs (E2, descriptive). Protocol sections 2 to 5. Binaries from build-s3b-dev (engine sources identical to the commit in src-s3b/COMMIT).
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
R=raw/s3b; mkdir -p $R/dev $R/micro $R/ncu
B=build-s3b-dev
bin() { find $B -name "$1" -type f | head -1; }
BENCH="$(bin granite4-prefill-gemm-bench)"
NCU=/nix/store/zr6rc4vv046l2756ddy9hz3h6pwald5m-cuda12.9-nsight_compute-2025.2.1.3/bin/ncu
{ sha256sum "$(bin granite4-infer)" "$BENCH" "$(bin granite4-kernel-test)"; cat src-s3b/COMMIT 2>/dev/null; } > $R/binaries.sha256
echo "== device tests $(date -u +%H:%M:%S)"
for t in granite4-kernel-test granite4-verify-gemv-test granite4-skinny-test; do
  "$(bin $t)" > $R/dev/$t.out 2>&1; echo "rc=$?" > $R/dev/$t.exit; echo "$t $(cat $R/dev/$t.exit)"; tail -1 $R/dev/$t.out
done
grep -c "bit-identical" $R/dev/granite4-kernel-test.out | sed 's/^/bit-identical lines: /'
grep "DIFFERS" $R/dev/granite4-kernel-test.out | head
echo "== micro identity $(date -u +%H:%M:%S)"
"$BENCH" --rounds 15 --arm base= --arm base2= --arm c256=chunk=256 --arm c1024=chunk=1024 --arm c2048=chunk=2048 --arm fuse=fuse=1 \
  --arm bm128=bm=128 --arm st3=stages=3 > $R/micro/identity.jsonl 2> $R/micro/identity.err; echo "rc=$?" | tee $R/micro/identity.exit
echo "== breakdown $(date -u +%H:%M:%S)"
"$BENCH" --rounds 0 --breakdown --arm base= --arm fuse=fuse=1 --arm bm128=bm=128 --arm st3=stages=3 > $R/micro/breakdown.jsonl 2> $R/micro/breakdown.err; echo "rc=$?" | tee $R/micro/breakdown.exit
echo "== ncu $(date -u +%H:%M:%S)"
for spec in base: fuse:fuse=1 bm128:bm=128 st3:stages=3; do
  label="${spec%%:*}"; sp="${spec#*:}"
  $NCU --set full --clock-control none -k regex:gemm_fp8w_kernel --launch-count 4 -f -o $R/ncu/$label \
    "$BENCH" --tokens 512 --layers 1 --rounds 0 --arm $label=$sp > $R/ncu/$label.stdout 2> $R/ncu/$label.stderr
  echo "ncu $label rc=$?"
  $NCU -i $R/ncu/$label.ncu-rep --page raw --csv > $R/ncu/$label.csv 2> /dev/null
done
echo "W5 phase 1 done $(date -u +%H:%M:%S)"
