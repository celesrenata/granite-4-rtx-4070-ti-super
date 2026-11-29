#!/usr/bin/env bash
# P5.1 Stage 3a window W4 phase 4 (gremlin-1, inside the same GPU window): the FINAL code (contig and C3 removed, vec kept) built as build-s3a-final from
# src-s3a-final: device tests (P1), micro A/B (base, base2, vec), e2e base vs vec (protocol E5, 7 rounds), P4 (speculative == plain) and P5 (parity gate).
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
R=raw/s3a/final; mkdir -p $R/dev $R/micro $R/e2e $R/p4 $R/parity
B=build-s3a-final
bin() { find $B -name "$1" -type f | head -1; }
PYE=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
{ sha256sum "$(bin granite4-infer)" "$(bin granite4-prefill-attn-bench)" "$(bin granite4-kernel-test)"; cat src-s3a-final/COMMIT; } > $R/binaries.sha256
echo "== device tests $(date -u +%H:%M:%S)"
for t in granite4-kernel-test granite4-verify-gemv-test granite4-skinny-test; do
  "$(bin $t)" > $R/dev/$t.out 2>&1; echo "rc=$?" > $R/dev/$t.exit; echo "$t $(cat $R/dev/$t.exit)"
done
echo "== micro final $(date -u +%H:%M:%S)"
"$(bin granite4-prefill-attn-bench)" --pt identity --rounds 15 --arm base= --arm base2= --arm vec=vec=1 > $R/micro/final.jsonl 2> $R/micro/final.err; echo "rc=$?"
echo "== e2e final $(date -u +%H:%M:%S)"
$PYE p5_1_s3a_e2e.py e2e $R/e2e "$(bin granite4-infer)" 7 base=- base2=- vec=G4_PREFILL_ATTN_VEC=1 > $R/e2e.log 2>&1; echo "rc=$?"
echo "== P4 $(date -u +%H:%M:%S)"
$PYE p5_1_s3a_e2e.py p4 $R/p4 "$(bin granite4-infer)" default=- stack=G4_PREFILL_ATTN_VEC=1 > $R/p4.log 2>&1; echo "rc=$?"
echo "== P5 $(date -u +%H:%M:%S)"
for arm in default stack; do
  if [ $arm = stack ]; then export G4_PREFILL_ATTN_VEC=1; else unset G4_PREFILL_ATTN_VEC; fi
  $PYE src-s3a-final/scripts/parity_gate.py --checkpoint /opt/granite4-rtx-4070-ti-super/ckpt --engine /root/p5-1-stage/$(bin granite4-infer) \
    --prompt "The capital of France is" --max-tokens 24 --min-match 1.0 --gpu --mode teacher-forced --ulp-tolerance 2 \
    --reference src-s3a-final/reference/granite/parity_ref.json --out $R/parity/report-$arm.json --gate-out $R/parity/gate-$arm.json > $R/parity/$arm.out 2>&1
  echo "parity $arm rc=$?" | tee $R/parity/$arm.exit
done
echo "W4 phase 4 done $(date -u +%H:%M:%S)"
