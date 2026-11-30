#!/usr/bin/env bash
# Window RC command: the 16 root-cause arms of chunked-prefill-rootcause-PROTOCOL-2026-11-30.md, run one after another.
export LD_LIBRARY_PATH=/run/opengl-driver/lib
PYB=/nix/store/jy00n3jp5xj8s40n1fbldmkcr5n7avxc-python3-3.13.15/bin/python3
OUT=/root/p6-stage/raw-chunked/rc
mkdir -p $OUT
ARMS=""
for cfg in ser c3 c3r c2 off3; do for s in S3 C1024; do
  case "$cfg-$s" in c3r-C1024|c2-C1024) continue;; esac
  for m in E P; do ARMS="$ARMS,$s-$cfg-$m"; done
done; done
ARMS=${ARMS#,}
echo "arms: $ARMS"
$PYB /root/p6-stage/p6_s5_engine.py rc $OUT $ARMS
