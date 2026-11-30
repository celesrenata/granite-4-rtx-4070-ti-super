#!/usr/bin/env bash
# Window Qa command (engine level): device tests, default-env parity gate, Q1 ident arms, Q2 DEF arms. Protocol chunked-prefill-PROTOCOL-2026-11-30.md.
. /root/p6-stage/p6_s5_env.sh
mkdir -p $Q/dev $Q/parity $Q/ident
{ sha256sum $BIN $D/build/engine/granite4-kernel-test; cat $D/COMMIT; } > $Q/binaries.sha256
for t in granite4-kernel-test granite4-verify-gemv-test granite4-skinny-test; do
  $D/build/engine/$t > $Q/dev/$t.out 2>&1; echo "rc=$?" > $Q/dev/$t.exit; echo "$t $(cat $Q/dev/$t.exit)"
done
grep -c "bit-identical" $Q/dev/granite4-kernel-test.out > $Q/dev/bit-identical-lines.txt
grep -c "DIFFERS" $Q/dev/granite4-kernel-test.out > $Q/dev/differs-lines.txt
cd $D/src
PYTHONPATH=$D/src $PY scripts/parity_gate.py --checkpoint /opt/granite4-rtx-4070-ti-super/ckpt --engine $BIN \
  --prompt "The capital of France is" --max-tokens 24 --min-match 1.0 --gpu --mode teacher-forced --ulp-tolerance 2 \
  --reference reference/granite/parity_ref.json --out $Q/parity/report-default.json --gate-out $Q/parity/gate-default.json > $Q/parity/default.out 2>&1
echo "parity default rc=$?" | tee $Q/parity/default.exit
cd /root/p6-stage
P=/root/p5-1-stage/prompts.jsonl
r() { echo "##### $(date -u +%H:%M:%S) $1"; bash p6_s5_iso_run.sh "$@"; }
for E in 1 0; do
  t=$([ $E = 1 ] && echo E || echo P)
  r S3-$t $BIN 3 139264 65536 $E $P all $SHIPPED G4_ATTN_SPLIT_TPS=9 G4_SCHED_TRACE=1
  r C1024-$t $BIN 3 139264 65536 $E $P all $SHIPPED G4_ATTN_SPLIT_TPS=9 G4_SCHED_TRACE=1 G4_PREFILL_BUDGET=1024
  r DEF-$t $BIN 3 139264 65536 $E $P all G4_ATTN_SPLIT_TPS=9 G4_SCHED_TRACE=1
done
echo "QA DONE $(date -u +%H:%M:%S)"
