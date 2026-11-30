#!/usr/bin/env bash
# P5.1 Stage 4b window W7b (gremlin-1, root), detached: memory fit of the int8 and bf16 KV pools. Protocol: Granite docs/p5-1-protocols/s4b-kv-format-PROTOCOL-2026-11-29.md.
# Shape: 3 sessions, max-context min(pool, 65,536), G4_ATTN_SPLIT_TPS=9, EAGLE r15long k4, recommended fail-closed settings, the Stage 3c build with the kept stack flags.
# Per launch: nvidia-smi sampler (200 ms) + the scaled worst workload (p5_1_s4b_worst.py). Ladder per format: ascending from the start rung until the first failure
# (descending if the start rung fails), then the chosen rung is run to 3 launches; a rung passes if min reserve >= 512 MiB and every request returned 200.
set -uo pipefail
S=/root/p5-1-stage; O=$S/raw/s4b-fit; export LD_LIBRARY_PATH=/run/opengl-driver/lib
export PY=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
BIN=$S/build-s3c3/engine/granite4-infer
STACK="G4_PREFILL_ATTN_VEC=1 G4_PREFILL_GEMM_BM=128 G4_PREFILL_ALIAS=1 G4_REQ_TRACE=1"
. $S/p5_1_s4b_lib.sh
mkdir -p $O
cleanup() {
  $S/host_gpu_session.sh end $O/host-state-after-w7b.json >> $O/window.log 2>&1; echo "end rc=$?" >> $O/window.log
  sleep 60; systemctl list-timers --all | grep -c granite-restore-guard > $O/guard-timer-count.txt
  { curl -s -m 5 http://127.0.0.1:2701/health; echo; systemctl is-active granite4-rtx; } > $O/health-after.json 2>&1
  echo "W7b done $(date -u +%H:%M:%S)" >> $O/window.log
}
trap cleanup EXIT
$S/host_gpu_session.sh status $O/host-state-before-w7b.json > $O/status.log 2>&1
$S/host_gpu_session.sh begin $O/host-state-w7b-begin.json >> $O/window.log 2>&1 || exit 1
sleep 20
sha256sum $BIN > $O/binaries.sha256; cat $S/src-s3c3/COMMIT >> $O/binaries.sha256
fit_launch() { # fmt pool rep -> appends a line to fit-results.tsv, sets RESULT=pass|fail
  local fmt=$1 pool=$2 rep=$3 lab="fit-$1-$2-$3" mc dt res bad
  mc=$(maxctx_of $pool); dt=$(doc_tokens $pool)
  echo "== $lab sessions=3 pool=$pool maxctx=$mc doc_tokens=$dt $(date -u +%H:%M:%S)" >> $O/window.log
  bash $S/gpu_sample_wrap.sh start $O/gpu-$lab.csv > /dev/null
  bash $S/launch_stage.sh start "$lab" "$BIN" 3 $pool $mc 1 $STACK $MEM_ENV $(fmt_env $fmt) > $O/$lab.launch 2>&1 < /dev/null
  if curl -s -m 3 http://127.0.0.1:2711/health | grep -q '"ok"' && grep -q '"choices"' $S/logs/$lab.warm.json 2>/dev/null; then
    $PY $S/client/scripts/p5_1_s4b_worst.py --repo $S/client --out $O/$lab.jsonl --config $lab --doc-tokens $dt > $O/$lab.worst.log 2>&1
  else
    echo "LAUNCH FAILED: $(head -c 300 $S/logs/$lab.warm.json 2>/dev/null)" >> $O/$lab.launch
  fi
  bash $S/gpu_sample_wrap.sh stop $O/gpu-$lab.csv > /dev/null
  bash $S/launch_stage.sh stop "$lab" >> $O/window.log 2>&1
  cp $S/logs/$lab.config.json $S/logs/$lab.err $O/ 2>/dev/null
  res=$(reserve_of $O/gpu-$lab.csv)
  bad=$(jq -s '[.[] | select(.kind==null) | select(.status!=200)] | length' $O/$lab.jsonl 2>/dev/null || echo 999)
  [ -s $O/$lab.jsonl ] || bad=999
  printf '%s\t%s\t%s\t%s\t%s\t%s\n' $fmt $pool $rep $res $bad $dt >> $O/fit-results.tsv
  echo "$lab reserve=$res non200=$bad" >> $O/window.log
  if [ "$res" -ge 512 ] && [ "$bad" = 0 ]; then RESULT=pass; else RESULT=fail; fi
}
ladder() { # fmt start step cap floor
  local fmt=$1 pool=$2 step=$3 cap=$4 floor=$5 chosen=0 downs=0 r1 r2
  fit_launch $fmt $pool a
  if [ "$RESULT" = pass ]; then
    chosen=$pool
    while [ $((chosen + step)) -le $cap ]; do
      fit_launch $fmt $((chosen + step)) a
      [ "$RESULT" = pass ] && chosen=$((chosen + step)) || break
    done
  else
    pool=$((pool - step))
    while [ $pool -ge $floor ]; do
      fit_launch $fmt $pool a
      [ "$RESULT" = pass ] && { chosen=$pool; break; }
      pool=$((pool - step))
    done
  fi
  [ $chosen -gt 0 ] || { echo "$fmt none" >> $O/chosen.txt; return; }
  # confirmation: launches b and c at the chosen rung; a failure steps one rung down (launch a there, then b and c), at most 2 step-downs
  while true; do
    fit_launch $fmt $chosen b; r1=$RESULT
    fit_launch $fmt $chosen c; r2=$RESULT
    [ "$r1" = pass ] && [ "$r2" = pass ] && break
    echo "$fmt $chosen failed confirmation ($r1 $r2); stepping down" >> $O/window.log
    downs=$((downs + 1)); chosen=$((chosen - step))
    if [ $downs -gt 2 ] || [ $chosen -lt $floor ]; then echo "$fmt none" >> $O/chosen.txt; return; fi
    fit_launch $fmt $chosen a
    [ "$RESULT" = pass ] || { echo "$fmt none" >> $O/chosen.txt; return; }
  done
  echo "$fmt $chosen" >> $O/chosen.txt
}
ladder int8 57344 4096 65536 40960
ladder bf16 28672 4096 40960 16384
echo "fit finished $(date -u +%H:%M:%S)" >> $O/window.log
