// Tensor-core prefill primitives (prefill_gemm.cu). Device pointers only;
// every launcher returns 0 on success and -1 on bad arguments or a launch
// error. Compiled only with GRANITE_ENABLE_CUDA=ON.
#ifndef GRANITE4_PREFILL_GEMM_H
#define GRANITE4_PREFILL_GEMM_H

#include <cstddef>
#include <cstdint>

namespace granite4 {

enum class GemmOut {
  kBf16,      // out_bf16[m][n] = bf16(scale(n) * acc)
  kF32,       // out_f32[m][n]  = scale(n) * acc
  kResidual,  // out_bf16[m][n] = bf16(residual[m][n] + resid_scale * scale(n) * acc)
  kSiluMul,   // internal to prefill_gemm_gate_up_silu: out_bf16[m][i] = bf16(silu(gate) * up)
};

// scale(n) = scale0 for n < seg1, scale1 for n < seg2, else scale2: one GEMM
// covers weight tensors stored back to back with separate per-tensor scales.
struct GemmEpilogue {
  float scale0 = 1.0f, scale1 = 1.0f, scale2 = 1.0f;
  int seg1 = INT32_MAX, seg2 = INT32_MAX;
  std::uint16_t* out_bf16 = nullptr;
  float* out_f32 = nullptr;
  const std::uint16_t* residual = nullptr;  // may alias out_bf16
  float resid_scale = 1.0f;
  int ldc = 0;  // output (and residual) row pitch, elements
};

// C[M][N] = A[M][K] (bf16, row pitch lda) x W[N][K]^T (fp8 e4m3, row-major).
// Needs K % 32 == 0, lda % 8 == 0, even N / ldc, 16-byte aligned A and W.
// With a workspace (f32, ws_bytes), GEMMs with too few output tiles to fill
// the card split K across blocks and reduce deterministically.
// Tile choices (P5.1 Stage 3b, B4). The split-K decision and the K partition do not depend on them, so
// every output element is accumulated in the same order for every value (bit-identical outputs).
struct PrefillGemmOptions {
  int bm = 0;      // 0 = default (64-row tile above 48 rows); 128 = 128-row tile (G4_PREFILL_GEMM_BM=128)
  int stages = 0;  // 0 = default (2 stages for the 64-row tile); 3 = 3 stages (G4_PREFILL_GEMM_STAGES=3)
};
PrefillGemmOptions prefill_gemm_options_from_env();
int prefill_gemm(GemmOut out, const std::uint16_t* A, int lda, const std::uint8_t* W,
                 int M, int N, int K, const GemmEpilogue& ep, float* ws = nullptr,
                 std::size_t ws_bytes = 0, const PrefillGemmOptions* opts = nullptr);
// Fused gate|up + SiLU*up (P5.1 Stage 3b, B2): W holds the gate rows [0, I) then the up rows [I, 2I) (K
// columns each); ep.scale0 / ep.scale1 are the gate / up scales, ep.out_bf16 / ep.ldc the act matrix
// [M][I]. act = bf16(silu(gs) * us) with gs, us the scaled accumulators: the bits of prefill_gemm
// (kF32, N = 2I) followed by prefill_silu_mul. Returns 0 on success, -1 on bad arguments or a launch
// error, 1 when nothing was launched because the plain path must be used to stay bit-identical (the
// plain GEMM would split K for this M, or I % 64 != 0).
int prefill_gemm_gate_up_silu(const std::uint16_t* A, int lda, const std::uint8_t* W, int M, int I,
                              int K, const GemmEpilogue& ep, float* ws = nullptr,
                              std::size_t ws_bytes = 0, const PrefillGemmOptions* opts = nullptr);

// Workspace that lets prefill_gemm use its largest split for an M x N GEMM.
std::size_t prefill_gemm_workspace_bytes(int M, int N);

// out[r][:] = mult * emb[tokens[start + r]][:], r in [0, rows).
int prefill_embed_rows(const std::int32_t* d_tokens, int start, int rows,
                       const std::uint16_t* emb, float mult, std::uint16_t* out, int H);

// Split token-major q|k|v rows at positions [base_pos, base_pos + rows):
// RoPE q into q_rot [rows][Hq*d]; RoPE k and copy v into the [Hk][stride][d]
// caches.
int prefill_rope_split_append(const std::uint16_t* qkv, const float* cos_tbl,
                              const float* sin_tbl, int base_pos, int rows, int Hq,
                              int Hk, int d, int stride, std::uint16_t* q_rot,
                              std::uint16_t* cache_k, std::uint16_t* cache_v,
                               const int* d_pt = nullptr);

// KV8: append the prefill chunk's K/V to the int8 persistent cache - K is
// rotated then quantized per (head, position) row, V is quantized as-is - with
// a per-row float scale (Q8_0). Q is rotated to bf16 as in the bf16 path.
// Requires d == 128. Returns -1 on bad args or a launch error.
int prefill_rope_split_append_int8(const std::uint16_t* qkv, const float* cos_tbl,
                                   const float* sin_tbl, int base_pos, int rows,
                                   int Hq, int Hk, int d, int stride,
                                   std::uint16_t* q_rot, std::int8_t* cache_k,
                                   std::int8_t* cache_v, float* cache_k_scale,
                                   float* cache_v_scale,
                                   const int* d_pt = nullptr);

// KV4: append the prefill chunk's K/V to the int4 persistent cache - K is
// rotated then quantized per (head, position) row as two-per-byte int4
// codes, V is quantized as-is - with a per-row float scale (Q4_0). Q is
// rotated to bf16 as in the bf16 path. Requires d == 128. Returns -1 on
// bad args or a launch error.
// K5:V4 (K 5-bit in 80-byte rows, V int4): prefill append twin of prefill_rope_split_append_int4.
int prefill_rope_split_append_k5v4(const std::uint16_t* qkv, const float* cos_tbl,
                                   const float* sin_tbl, int base_pos, int rows,
                                   int Hq, int Hk, int d, int stride,
                                   std::uint16_t* q_rot, std::uint8_t* cache_k,
                                   std::uint8_t* cache_v, float* cache_k_scale,
                                   float* cache_v_scale,
                                   const int* d_pt = nullptr);
int prefill_rope_split_append_int4(const std::uint16_t* qkv, const float* cos_tbl,
                                   const float* sin_tbl, int base_pos, int rows,
                                   int Hq, int Hk, int d, int stride,
                                   std::uint16_t* q_rot, std::uint8_t* cache_k,
                                   std::uint8_t* cache_v, float* cache_k_scale,
                                   float* cache_v_scale,
                                   const int* d_pt = nullptr);

// Causal attention for query rows at positions [base_pos, base_pos + rows)
// (q_rot [rows][Hq*d]) over the cache positions [0, position]; out is
// [rows][Hq*d]. Tensor cores; head_dim 128 and Hq / Hk == 4 only (-1
// otherwise, so the caller can fall back to the fused GQA kernel). With
// int8/int4, the KV cache is read as int8/int4 codes + per-row scales
// (cache_k8/cache_v8 [Hk][stride][d], cache_k4/cache_v4 [Hk][stride][d/2],
// *_scale [Hk][stride]) and dequantized on load.
// Prefill-attention kernel choices (P5.1 Stage 3a). Each field leaves every output row's arithmetic
// unchanged (bit-identical outputs) and defaults to today's behaviour. prefill_attention reads these
// from the environment once when no options are passed; the device tests and the A/B bench pass them.
struct PrefillAttnOptions {
  int warps = 0;     // 0 = default choice; else 4 or 8 warps per block (G4_PREFILL_ATTN_WARPS)
  bool vec = false;  // G4_PREFILL_ATTN_VEC=1: 16-byte K/V loads (KV4 / K5:V4 code kernels). Verified for K5:V4 only.
};
PrefillAttnOptions prefill_attn_options_from_env();
int prefill_attention(const std::uint16_t* q_rot, const std::uint16_t* cache_k,
                       const std::uint16_t* cache_v, float scale, int Hq, int Hk, int d,
                       int base_pos, int rows, int stride, std::uint16_t* out,
                       const std::int8_t* cache_k8, const std::int8_t* cache_v8,
                       const float* k_scale, const float* v_scale, bool int8,
                       const std::uint8_t* cache_k4, const std::uint8_t* cache_v4,
                       bool int4, const int* d_pt = nullptr, bool k5 = false,
                       int window = 0, const PrefillAttnOptions* opts = nullptr);
// window > 0: row p attends only to keys (p - window, p] (the draft head, G4_EAGLE_WINDOW).

// act[r][i] = bf16(silu(gu[r][i]) * gu[r][I + i]).
int prefill_silu_mul(const float* gu, int I, int rows, std::uint16_t* act);

}  // namespace granite4

#endif  // GRANITE4_PREFILL_GEMM_H
