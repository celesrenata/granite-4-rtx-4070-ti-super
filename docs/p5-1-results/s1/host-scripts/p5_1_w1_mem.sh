#!/usr/bin/env bash
# P5.1 W1 part 2: memory sweep (protocol section 3). n=3 launches per shape; conditional ascending pool extension after R2.
cd /root/p5-1-stage
NEW=/root/p5-1-stage/build-s1/engine/granite4-infer
reserve() { awk -F, 'NR>1{gsub(/[^0-9]/,"",$NF); if($NF+0>m)m=$NF+0} END{print 16376-m}' "raw/mem/gpu-$1.csv"; }
# shape ID SESSIONS POOL MAXCTX -> echoes "pass" or "fail" (min reserve over 3 launches >= 512)
shape() {
  local id=$1 s=$2 pool=$3 mc=$4 min=99999 extra=()
  [ "$mc" = 65536 ] && extra=(G4_ATTN_SPLIT_TPS=9)
  for rep in a b c; do
    echo "##### $(date -u +%H:%M:%S) $id-$rep sessions=$s pool=$pool maxctx=$mc ${extra[*]}"
    ./p5_1_mem_run.sh "$id-$rep" "$NEW" "$s" "$pool" "$mc" "${extra[@]}"
    r=$(reserve "$id-$rep"); echo "reserve $id-$rep = $r MiB"
    [ "$r" -lt "$min" ] && min=$r
  done
  echo "SHAPE $id min_reserve=$min"
  [ "$min" -ge 512 ] && echo pass > "state/shape-$id.result" || echo fail > "state/shape-$id.result"
}
shape R1 3 114688 65536
shape R2 3 122880 65536
shape R3 3 98304 65536
shape R4 2 114688 65536
shape P0 1 147456 147456
if [ "$(cat state/shape-R2.result)" = pass ]; then
  shape R5 3 131072 65536
  if [ "$(cat state/shape-R5.result)" = pass ]; then
    shape R6 3 139264 65536
    [ "$(cat state/shape-R6.result)" = pass ] && shape R7 3 147456 65536
  fi
fi
echo "MEM DONE $(date -u +%H:%M:%S)"
