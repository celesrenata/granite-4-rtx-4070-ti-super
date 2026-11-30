#!/usr/bin/env bash
# Window RC2 command: addendum arms of chunked-prefill-rootcause-ADDENDUM-2026-11-30.md (mode E).
export LD_LIBRARY_PATH=/run/opengl-driver/lib
PYB=/nix/store/jy00n3jp5xj8s40n1fbldmkcr5n7avxc-python3-3.13.15/bin/python3
OUT=/root/p6-stage/raw-chunked/rc2
mkdir -p $OUT
$PYB /root/p6-stage/p6_s5_engine.py rc $OUT S3-ser-E,S3-serr-E,C1024-ser-E,C1024-serr-E,S3-serm0-E,S3-serrm0-E,C1024-serm0-E,S3-c3m0-E,C1024-c3m0-E
