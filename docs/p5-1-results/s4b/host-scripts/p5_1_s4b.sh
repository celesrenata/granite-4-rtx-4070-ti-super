#!/usr/bin/env bash
# P5.1 Stage 4b window W7c (gremlin-1, root), detached: accuracy of the three KV formats at the pools that fit. Protocol: Granite docs/p5-1-protocols/s4b-kv-format-PROTOCOL-2026-11-29.md.
# Shapes: k5v4 = 3 sessions, pool 139,264, max-context 65,536 (Stage 1 R6); int8 and bf16 = the pools chosen by the W7b fit and its W7b2 extension (raw/s4b-fit2/chosen-ext.txt, else raw/s4b-fit/chosen.txt), max-context min(pool, 65,536).
# All: G4_ATTN_SPLIT_TPS=9, EAGLE r15long k4, G4_REQUIRE_PREFILL_SCRATCH=1 G4_SELFCHECK_PREFILL=1, Stage 3c build with the kept stack flags.
# 9 launches, formats interleaved over 3 replicates (rotated), replicate k uses the request-order seed 2026120k (the Stage 3c orders); each runs c9, real50 dev, real50 held-out
# (concurrency 1, one call per case). With REPREFILL_ARMS=1 (decided by the registered rule on Stage 4a, see the protocol) three more launches run c9 once in file order
# with G4_FORCE_REPREFILL=1, one per format. The nvidia-smi sampler runs through each launch (reserve over the c9 workload).
set -uo pipefail
S=/root/p5-1-stage; O=$S/raw/s4b; export LD_LIBRARY_PATH=/run/opengl-driver/lib
export PY=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
BIN=$S/build-s3c3/engine/granite4-infer; C=$S/c4
STACK="G4_PREFILL_ATTN_VEC=1 G4_PREFILL_GEMM_BM=128 G4_PREFILL_ALIAS=1 G4_REQ_TRACE=1"
. $S/p5_1_s4b_lib.sh
mkdir -p $O
cleanup() {
  $S/host_gpu_session.sh end $O/host-state-after-w7c.json >> $O/window.log 2>&1; echo "end rc=$?" >> $O/window.log
  sleep 60; systemctl list-timers --all | grep -c granite-restore-guard > $O/guard-timer-count.txt
  { curl -s -m 5 http://127.0.0.1:2701/health; echo; systemctl is-active granite4-rtx; } > $O/health-after.json 2>&1
  echo "W7c done $(date -u +%H:%M:%S)" >> $O/window.log
}
trap cleanup EXIT
POOL_k5v4=139264
CH=$S/raw/s4b-fit2/chosen-ext.txt; [ -s $CH ] || CH=$S/raw/s4b-fit/chosen.txt   # the W7b2 extension (addendum) wins when it exists
POOL_int8=$(awk '$1=="int8"{print $2}' $CH); POOL_bf16=$(awk '$1=="bf16"{print $2}' $CH)
for f in int8 bf16; do p="POOL_$f"; case "${!p}" in ''|none) echo "no fitting pool for $f; nothing to run" > $O/ABORT.txt; exit 1;; esac; done
$S/host_gpu_session.sh status $O/host-state-before-w7c.json > $O/status.log 2>&1
$S/host_gpu_session.sh begin $O/host-state-w7c-begin.json >> $O/window.log 2>&1 || exit 1
sleep 20
sha256sum $BIN > $O/binaries.sha256; cat $S/src-s3c3/COMMIT >> $O/binaries.sha256
bash $S/p5_1_s3b_ckpt_check.sh $O/ckpt-before.txt >> $O/window.log 2>&1
rm -rf $C; mkdir -p $C; cp -r $S/c-src/scripts $S/c-src/benchmarks $C/
one() { # fmt rep seed datasets(c9|all) [env ...]
  local fmt=$1 rep=$2 seed=$3 ds=$4; shift 4
  local pv="POOL_$fmt" pool lab mc
  pool=${!pv}; mc=$(maxctx_of $pool); lab="$fmt-$rep"
  echo "== $lab pool=$pool maxctx=$mc seed=$seed ds=$ds env=$* $(date -u +%H:%M:%S)" >> $O/window.log
  bash $S/gpu_sample_wrap.sh start $O/gpu-$lab.csv > /dev/null
  bash $S/launch_stage.sh start "$lab" "$BIN" 3 $pool $mc 1 $STACK $MEM_ENV $(fmt_env $fmt) "$@" >> $O/window.log 2>&1
  curl -s -m5 localhost:2711/health >> $O/window.log; echo >> $O/window.log
  ( cd $C
    if [ "$seed" = file ]; then ord=file; else ord=seed:$seed; fi
    sets="c9"; [ "$ds" = all ] && sets="c9 real50dev real50held"
    for d in $sets; do
      $PY benchmarks/p5-1/p5_1_s4_run.py $d http://127.0.0.1:2711 $O/$lab-$d.json --order $ord --label $lab-$d > $O/$lab-$d.summary 2>&1
      echo "$d rc=$?" >> $O/window.log
    done )
  bash $S/gpu_sample_wrap.sh stop $O/gpu-$lab.csv > /dev/null
  bash $S/launch_stage.sh stop "$lab" >> $O/window.log 2>&1
  cp $S/logs/$lab.config.json $S/logs/$lab.err $O/ 2>/dev/null
  echo "$lab reserve(c9 workload)=$(reserve_of $O/gpu-$lab.csv)" >> $O/window.log
}
one k5v4 r1 20261201 all; one int8 r1 20261201 all; one bf16 r1 20261201 all
one bf16 r2 20261202 all; one k5v4 r2 20261202 all; one int8 r2 20261202 all
one int8 r3 20261203 all; one bf16 r3 20261203 all; one k5v4 r3 20261203 all
if [ "${REPREFILL_ARMS:-0}" = 1 ]; then
  one k5v4 rp file c9 G4_FORCE_REPREFILL=1; one int8 rp file c9 G4_FORCE_REPREFILL=1; one bf16 rp file c9 G4_FORCE_REPREFILL=1
fi
bash $S/p5_1_s3b_ckpt_check.sh $O/ckpt-after.txt >> $O/window.log 2>&1
echo "accuracy sequence finished $(date -u +%H:%M:%S)" >> $O/window.log
