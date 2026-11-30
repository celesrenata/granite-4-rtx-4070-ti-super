# P5.1 Stage 4b shared shell functions (sourced by p5_1_s4b_fit.sh and p5_1_s4b.sh on gremlin-1; needs S, O, BIN, PY, STACK set by the caller).
FMT_ENV_k5v4="G4_KV8=5"; FMT_ENV_int8="G4_KV8=1"; FMT_ENV_bf16="G4_KV8=0"
MEM_ENV="G4_ATTN_SPLIT_TPS=9 G4_REQUIRE_PREFILL_SCRATCH=1 G4_SELFCHECK_PREFILL=1 G4_MEM_LOG=1"
reserve_of() { # csv -> 16376 minus max memory.used (MiB)
  awk -F, 'NR>1{gsub(/[^0-9]/,"",$NF); if($NF+0>m)m=$NF+0} END{print 16376-m}' "$1"
}
fmt_env() { local v="FMT_ENV_$1"; echo "${!v}"; }
doc_tokens() { echo $(( ( $1 / 3 - 700 ) / 512 * 512 )); }   # pool -> document tokens so that 3 readers + 256 reply tokens fit
maxctx_of() { [ "$1" -lt 65536 ] && echo "$1" || echo 65536; }
