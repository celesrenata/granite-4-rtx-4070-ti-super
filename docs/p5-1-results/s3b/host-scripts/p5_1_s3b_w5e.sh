#!/usr/bin/env bash
# P5.1 Stage 3b window W5 phase 4b (re-run of phase 4 after the page-cache corruption of checkpoint shard 1 was found and the clean pages were reloaded from disk) (gremlin-1, same GPU window): the FINAL code (fused epilogue and the 3-stage tile removed; chunk flag, G4_PREFILL_ALIAS and
# G4_PREFILL_GEMM_BM=128 kept) built as build-s3b-final from src-s3b-final: device tests (P1), micro (base, base2, bm128), e2e base vs bm128 vs the stack
# bm128+alias (protocol E5, 7 rounds), measured 32K task (default3a, base, stack), P4 (speculative == plain) and P5 (parity gate).
cd /root/p5-1-stage
export LD_LIBRARY_PATH=/run/opengl-driver/lib
R=raw/s3b/final2; mkdir -p $R/dev $R/micro $R/e2e $R/task $R/p4 $R/parity
B=build-s3b-final
bin() { find $B -name "$1" -type f | head -1; }
PYE=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
V=G4_PREFILL_ATTN_VEC=1
S=$V,G4_PREFILL_GEMM_BM=128,G4_PREFILL_ALIAS=1
{ sha256sum "$(bin granite4-infer)" "$(bin granite4-prefill-gemm-bench)" "$(bin granite4-kernel-test)"; cat src-s3b-final/COMMIT; } > $R/binaries.sha256
bash p5_1_s3b_ckpt_check.sh $R/ckpt-before.txt
echo "== device tests $(date -u +%H:%M:%S)"
for t in granite4-kernel-test granite4-verify-gemv-test granite4-skinny-test; do
  "$(bin $t)" > $R/dev/$t.out 2>&1; echo "rc=$?" > $R/dev/$t.exit; echo "$t $(cat $R/dev/$t.exit)"; tail -1 $R/dev/$t.out
done
grep -c "bit-identical" $R/dev/granite4-kernel-test.out | sed 's/^/bit-identical lines: /'
grep "DIFFERS" $R/dev/granite4-kernel-test.out | head
echo "== micro final $(date -u +%H:%M:%S)"
"$(bin granite4-prefill-gemm-bench)" --rounds 15 --arm base= --arm base2= --arm bm128=bm=128 > $R/micro/final.jsonl 2> $R/micro/final.err; echo "rc=$?"
echo "== e2e final $(date -u +%H:%M:%S)"
$PYE p5_1_s3b_e2e.py e2e $R/e2e "$(bin granite4-infer)" 7 base=$V base2=$V bm128=$V,G4_PREFILL_GEMM_BM=128 stack=$S > $R/e2e.log 2>&1; echo "rc=$?"
echo "== task $(date -u +%H:%M:%S)"
$PYE p5_1_s3b_e2e.py task $R/task "$(bin granite4-infer)" 5 default3a=- base=$V stack=$S > $R/task.log 2>&1; echo "rc=$?"
echo "== P4 $(date -u +%H:%M:%S)"
$PYE p5_1_s3b_e2e.py p4 $R/p4 "$(bin granite4-infer)" default=$V stack=$S > $R/p4.log 2>&1; echo "rc=$?"
echo "== P5 $(date -u +%H:%M:%S)"
for arm in default stack; do
  if [ $arm = stack ]; then export G4_PREFILL_ATTN_VEC=1 G4_PREFILL_GEMM_BM=128 G4_PREFILL_ALIAS=1; else export G4_PREFILL_ATTN_VEC=1; unset G4_PREFILL_GEMM_BM G4_PREFILL_ALIAS; fi
  $PYE src-s3b-final/scripts/parity_gate.py --checkpoint /opt/granite4-rtx-4070-ti-super/ckpt --engine /root/p5-1-stage/$(bin granite4-infer) \
    --prompt "The capital of France is" --max-tokens 24 --min-match 1.0 --gpu --mode teacher-forced --ulp-tolerance 2 \
    --reference src-s3b-final/reference/granite/parity_ref.json --out $R/parity/report-$arm.json --gate-out $R/parity/gate-$arm.json > $R/parity/$arm.out 2>&1
  echo "parity $arm rc=$?" | tee $R/parity/$arm.exit
done
bash p5_1_s3b_ckpt_check.sh $R/ckpt-after.txt
echo "W5 phase 4b done $(date -u +%H:%M:%S)"
