#!/usr/bin/env bash
# P5.1 W1 part 1: isolation arms (protocol section 2). Run on gremlin-1 inside an open GPU window.
cd /root/p5-1-stage
NEW=/root/p5-1-stage/build-s1/engine/granite4-infer
OLD=/root/p5-0-stage/build-instr/engine/granite4-infer
P=prompts.jsonl
r() { echo "##### $(date -u +%H:%M:%S) $*"; ./p5_1_iso_run.sh "$@"; }
for E in 1 0; do
  t=$([ $E = 1 ] && echo E || echo P)
  r MECH-$t $NEW 1 147456 65536 $E $P all G4_ATTN_MAX_SPLITS=114
  r REF-$t  $NEW 1 147456 147456 $E $P all
  r NEG-$t  $NEW 1 147456 65536 $E $P all
  r PIN-$t  $NEW 1 147456 65536 $E $P all G4_ATTN_SPLIT_TPS=9
  [ $E = 1 ] && r DEF-E $OLD 1 147456 147456 1 $P first_of_group
done
for E in 1 0; do
  t=$([ $E = 1 ] && echo E || echo P)
  r REF3-$t $NEW 3 147456 147456 $E $P all
  r PIN3-$t $NEW 3 114688 65536 $E $P all G4_ATTN_SPLIT_TPS=9
done
echo "ISO DONE $(date -u +%H:%M:%S)"
