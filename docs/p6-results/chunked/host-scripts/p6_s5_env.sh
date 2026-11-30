#!/usr/bin/env bash
# Shared settings of the P6 stage 5 qualification windows (sourced on gremlin-1).
export S=/root/p6-stage
export D=/opt/granite4-rtx-4070-ti-super/staging-p6s5-a
export Q=/root/p6-stage/raw-chunked/q1
export PY=/nix/store/a1ix6fp6hinpbnra6vwn43zvkvhsyam3-python3-3.13.15-env/bin/python3
export PYB=/nix/store/jy00n3jp5xj8s40n1fbldmkcr5n7avxc-python3-3.13.15/bin/python3
export LD_LIBRARY_PATH=/run/opengl-driver/lib
BIN=$D/build/engine/granite4-infer
BINF=$D/buildf/engine/granite4-infer
SHIPPED="G4_REQUIRE_PREFILL_SCRATCH=1 G4_SELFCHECK_PREFILL=1 G4_MIN_RESERVE_MIB=256 G4_PREFILL_ATTN_VEC=1 G4_PREFILL_GEMM_BM=128 G4_PREFILL_ALIAS=1"
