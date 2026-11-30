// Phase 3/4 (GPU forward): device forward pass for Granite 4.2 8B.
//
// Mirrors the host oracle forward_logits_f32 (kernel_math.h)
// operation-for-operation:
//   embed -> (per layer: rmsnorm -> QKV -> rope -> kv-append -> gqa -> o
//             -> +residual -> rmsnorm -> swiglu -> down -> +residual)
//   -> rmsnorm -> lm_head
//
// Conventions (shared with the P2 kernels):
//   * BF16 activations; GEMM weights FP8 e4m3, per-tensor dequant scale
//     (the P1 storage decision - Ada has no block-scaled MMA).
//   * Logit scale = attention_multiplier, applied to the logits; the softmax
//     then runs with scale 1.0 - exactly like the host oracle.
//   * KV: a persistent [L][Hk][max_pos][d] history per K and V. Attention
//     reads it in place (direct KV); G4_DIRECT_KV=0 restores the gather of
//     the causal prefix into a contiguous [Hk][t+1][d] buffer first.
//
// Execution paths (forward_impl picks one per call, by suffix length):
//   * 1 row: forward_position - decode GEMVs, split-KV attention, every
//     kernel position-indexed from device memory so gpu_decode_greedy can
//     capture it once as a CUDA graph and chain greedy steps on the device.
//   * 2..4 rows: forward_rows_batched - speculative verify, batched GEMVs
//     that stream each weight row once for all rows.
//   * 5+ rows: forward_prefill - tensor-core GEMMs and attention in chunks
//     (prefill_gemm.cu).
//
// Kernels in this file are the thin glue the P2 set does not cover:
//   * embed_kernel          - embedding lookup (token id from device memory)
//   * kv_append_kernel      - append this position's K/V into the cache
//   * kv_append_compact_kernel - append + gather the causal prefix [0..t]
//                             (G4_DIRECT_KV=0 / long-context fallback)
//   * rope_at_pos_*_kernel  - Llama half-split RoPE at one position, all
//                             heads (the P2 rope_kernel indexes its table by
//                             row, so a per-position call would need one
//                             table row per head; this folds the position
//                             into the table pointer. Formula identical to
//                             the P2 kernel.)
//   * row_gemm_dequant_*    - the M=1 form of the P2 gemm_dequant kernel
//   * argmax_rows_kernel    - device greedy pick over a logits row
//
// Compiled only with GRANITE_ENABLE_CUDA=ON, targets sm_89.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <climits>
#include <algorithm>
#include <new>
#include <memory>
#include <vector>

#include "forward_gpu.h"      // GpuWeightsLayout
#include "forward_gpu_api.h"  // public C ABI
#include "model_config.h"     // ModelConfig, ForwardSpec
#include "attention_gpu.h"
#include "prefill_gemm.h"
#include "prefill_sched.h"  // prefill_chunk_from
#include "readiness.h"

#define GRANITE_CUDA 1
#include "device_math.cuh"
#include "kernel_math.h"

#include <cuda_runtime.h>

namespace granite4 {
namespace {

using dev::bf16_hi;
using dev::bf16_lo;
using dev::bf16_to_f32;
using dev::f32_to_bf16;
using dev::fp8_to_f32;
using dev::fp8x4_to_f32;

// ---------------------------------------------------------------------------
// Glue kernels (one thread per element; bound-checked).
// ---------------------------------------------------------------------------

// The single-position decode kernels read the position from device memory
// (*d_pos), so one captured CUDA graph replays the step at any position.

// out[j] = mult * emb[tokens[*d_pos], j]
__global__ void embed_kernel(const std::int32_t* tokens, const int* d_pos,
                             const std::uint16_t* emb, float mult, std::uint16_t* out,
                             int H) {
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= H) return;
  const std::int32_t tok = tokens[*d_pos];
  out[j] =
      f32_to_bf16(mult * bf16_to_f32(emb[static_cast<std::size_t>(tok) * H + j]));
}

__global__ void embed_v8_kernel(const std::int32_t* tokens, const int* d_pos,
                                const std::uint16_t* emb, float mult, std::uint16_t* out, int H) {
  const int j = 8 * (blockIdx.x * blockDim.x + threadIdx.x);
  if (j >= H) return;
  const std::int32_t tok = tokens[*d_pos];
  *reinterpret_cast<uint4*>(out + j) =
      dev::scale_bf16x8(*reinterpret_cast<const uint4*>(emb + static_cast<std::size_t>(tok) * H + j), mult);
}
// Store position *d_pos's RoPE'd K and raw V in the persistent
// [Hk][stride][d] cache; direct-cache GQA reads the rows in place.
__global__ void kv_append_kernel(const std::uint16_t* src_k, const std::uint16_t* src_v,
                                 std::uint16_t* cache_k, std::uint16_t* cache_v,
                                 const int* d_pos, int stride, int Hk, int d,
                                 const int* __restrict__ d_pt) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= Hk * d) return;
  const int t = *d_pos;
  const int hkv = idx / d;
  const int i = idx % d;
  // Logical position t lives in arena row d_pt[t] (== t when d_pt is null,
  // the contiguous identity layout). The row table is the same one attention
  // reads through, so the appended KV lands exactly where a later read looks.
  const int row = (d_pt != nullptr) ? d_pt[t] : t;
  const std::size_t off = (static_cast<std::size_t>(hkv) * stride + row) * d + i;
  cache_k[off] = src_k[idx];
  cache_v[off] = src_v[idx];
}

__global__ void set_pos_kernel(int* d_pos, int t) { *d_pos = t; }

// KV8 (Q8_0): one block per KV head appends this position's K/V as int8 codes
// + a per-row scale, quantized with dev::kv8_* (the committed device math).
// Each thread quantizes one dim; thread 0 computes the row amax/scale and
// publishes it before the quantized codes are written.
constexpr int kKvAppendInt8Threads = 128;
__global__ void __launch_bounds__(kKvAppendInt8Threads)
    kv_append_int8_kernel(const std::uint16_t* __restrict__ src_k,
                          const std::uint16_t* __restrict__ src_v,
                          std::int8_t* __restrict__ cache_k,
                          std::int8_t* __restrict__ cache_v,
                          float* __restrict__ cache_k_scale,
                          float* __restrict__ cache_v_scale,
                          const int* __restrict__ d_pos, int stride, int Hk, int d,
                          const int* __restrict__ d_pt) {
  const int hkv = blockIdx.x;
  const int t = *d_pos;
  const int row = (d_pt != nullptr) ? d_pt[t] : t;
  const int i = threadIdx.x;
  const std::size_t src = static_cast<std::size_t>(hkv) * d + i;
  const std::size_t cache = (static_cast<std::size_t>(hkv) * stride + row) * d;
  const std::size_t sc = static_cast<std::size_t>(hkv) * stride + row;
  __shared__ float s_amax[2];
  if (i == 0) {
    float a = 0.0f, b = 0.0f;
    for (int j = 0; j < d; ++j) {
      const float x = bf16_to_f32(src_k[static_cast<std::size_t>(hkv) * d + j]);
      const float y = bf16_to_f32(src_v[static_cast<std::size_t>(hkv) * d + j]);
      a = fmaxf(a, fabsf(x));
      b = fmaxf(b, fabsf(y));
    }
    s_amax[0] = a;
    s_amax[1] = b;
  }
  __syncthreads();
  const float sk = dev::kv8_scale(s_amax[0]);
  const float sv = dev::kv8_scale(s_amax[1]);
  if (i == 0) {
    cache_k_scale[sc] = sk;
    cache_v_scale[sc] = sv;
  }
  __syncthreads();
  cache_k[cache + i] = dev::kv8_quant(bf16_to_f32(src_k[src]), sk);
  cache_v[cache + i] = dev::kv8_quant(bf16_to_f32(src_v[src]), sv);
}

// KV4 (Q4_0): one block per KV head appends this position's K/V as int4 codes
// (two per byte: lower nibble = the even dim, upper = the odd dim) + a per-row
// scale, quantized with dev::q4_* (the committed device math). With d == 128
// that is 64 threads, one byte each; thread 0 computes the row amax/scale and
// publishes it before the quantized bytes are written.
constexpr int kKvAppendInt4Threads = 64;
__global__ void __launch_bounds__(kKvAppendInt4Threads)
    kv_append_int4_kernel(const std::uint16_t* __restrict__ src_k,
                          const std::uint16_t* __restrict__ src_v,
                          std::uint8_t* __restrict__ cache_k,
                          std::uint8_t* __restrict__ cache_v,
                          float* __restrict__ cache_k_scale,
                          float* __restrict__ cache_v_scale,
                          const int* __restrict__ d_pos, int stride, int Hk, int d,
                          const int* __restrict__ d_pt) {
  const int hkv = blockIdx.x;
  const int t = *d_pos;
  const int row = (d_pt != nullptr) ? d_pt[t] : t;
  const int w = threadIdx.x;
  const int d0 = 2 * w;      // even dim (lower nibble)
  const int d1 = d0 + 1;     // odd dim (upper nibble)
  const std::size_t src0 = static_cast<std::size_t>(hkv) * d + d0;
  const std::size_t src1 = static_cast<std::size_t>(hkv) * d + d1;
  const std::size_t cache = (static_cast<std::size_t>(hkv) * stride + row) * (d / 2) + w;
  const std::size_t sc = static_cast<std::size_t>(hkv) * stride + row;
  __shared__ float s_amax[2];
  if (w == 0) {
    float a = 0.0f, b = 0.0f;
    for (int j = 0; j < d; ++j) {
      const float x = bf16_to_f32(src_k[static_cast<std::size_t>(hkv) * d + j]);
      const float y = bf16_to_f32(src_v[static_cast<std::size_t>(hkv) * d + j]);
      a = fmaxf(a, fabsf(x));
      b = fmaxf(b, fabsf(y));
    }
    s_amax[0] = a;
    s_amax[1] = b;
  }
  __syncthreads();
  const float sk = dev::q4_scale(s_amax[0]);
  const float sv = dev::q4_scale(s_amax[1]);
  if (w == 0) {
    cache_k_scale[sc] = sk;
    cache_v_scale[sc] = sv;
  }
  __syncthreads();
  const unsigned char ck =
      static_cast<unsigned char>((dev::q4_quant(bf16_to_f32(src_k[src0]), sk) & 0x0fu) |
                                 (dev::q4_quant(bf16_to_f32(src_k[src1]), sk) << 4));
  const unsigned char cv =
      static_cast<unsigned char>((dev::q4_quant(bf16_to_f32(src_v[src0]), sv) & 0x0fu) |
                                 (dev::q4_quant(bf16_to_f32(src_v[src1]), sv) << 4));
  cache_k[cache] = ck;
  cache_v[cache] = cv;
}

// K5:V4 (docs/kv-k5v4.md): kv_append_int4_kernel with a 5-bit K. K goes to an 80-byte row (64
// nibble bytes laid out exactly like int4, then a 16-byte high-bit plane); V stays int4.
__global__ void __launch_bounds__(kKvAppendInt4Threads)
    kv_append_k5v4_kernel(const std::uint16_t* __restrict__ src_k,
                          const std::uint16_t* __restrict__ src_v,
                          std::uint8_t* __restrict__ cache_k,
                          std::uint8_t* __restrict__ cache_v,
                          float* __restrict__ cache_k_scale,
                          float* __restrict__ cache_v_scale,
                          const int* __restrict__ d_pos, int stride, int Hk, int d,
                          const int* __restrict__ d_pt) {
  const int hkv = blockIdx.x;
  const int t = *d_pos;
  const int row = (d_pt != nullptr) ? d_pt[t] : t;
  const int w = threadIdx.x;
  const int d0 = 2 * w;
  const int d1 = d0 + 1;
  const std::size_t src0 = static_cast<std::size_t>(hkv) * d + d0;
  const std::size_t src1 = static_cast<std::size_t>(hkv) * d + d1;
  const std::size_t krow = (static_cast<std::size_t>(hkv) * stride + row) * dev::kK5RowBytes;
  const std::size_t vcache = (static_cast<std::size_t>(hkv) * stride + row) * (d / 2) + w;
  const std::size_t sc = static_cast<std::size_t>(hkv) * stride + row;
  __shared__ float s_amax[2];
  __shared__ unsigned char s_hi[128];
  if (w == 0) {
    float a = 0.0f, b = 0.0f;
    for (int j = 0; j < d; ++j) {
      const float x = bf16_to_f32(src_k[static_cast<std::size_t>(hkv) * d + j]);
      const float y = bf16_to_f32(src_v[static_cast<std::size_t>(hkv) * d + j]);
      a = fmaxf(a, fabsf(x));
      b = fmaxf(b, fabsf(y));
    }
    s_amax[0] = a;
    s_amax[1] = b;
  }
  __syncthreads();
  const float sk = dev::k5_scale(s_amax[0]);
  const float sv = dev::q4_scale(s_amax[1]);
  if (w == 0) {
    cache_k_scale[sc] = sk;
    cache_v_scale[sc] = sv;
  }
  __syncthreads();
  const unsigned char c0 = dev::k5_quant(bf16_to_f32(src_k[src0]), sk);
  const unsigned char c1 = dev::k5_quant(bf16_to_f32(src_k[src1]), sk);
  cache_k[krow + w] = static_cast<unsigned char>((c0 & 0x0fu) | ((c1 & 0x0fu) << 4));
  s_hi[d0] = static_cast<unsigned char>(c0 >> 4);
  s_hi[d1] = static_cast<unsigned char>(c1 >> 4);
  cache_v[vcache] =
      static_cast<unsigned char>((dev::q4_quant(bf16_to_f32(src_v[src0]), sv) & 0x0fu) |
                                 (dev::q4_quant(bf16_to_f32(src_v[src1]), sv) << 4));
  __syncthreads();
  if (w < dev::kK5RowBytes - dev::kK5NibbleBytes) dev::k5_write_plane(s_hi, cache_k + krow, w);
}

// Greedy pick per logits row: the first index of the row maximum (the host
// sample_greedy_f32 / argmax_f32 tie rule). One block per row. With d_pos
// (single-row decode) the token goes to out[*d_pos + 1] and *d_pos advances,
// which chains captured decode steps on the device.
constexpr int kArgmaxThreads = 1024;
__global__ void __launch_bounds__(kArgmaxThreads)
    argmax_rows_kernel(const std::uint16_t* logits, int V, std::int32_t* out,
                       int* d_pos) {
  const int row = blockIdx.x;
  const std::uint16_t* const p = logits + static_cast<std::size_t>(row) * V;
  float bv = -INFINITY;
  int bi = INT_MAX;
  for (int i = threadIdx.x; i < V; i += blockDim.x) {
    const float v = bf16_to_f32(p[i]);
    if (v > bv) {  // i ascends per thread: strict > keeps the first max
      bv = v;
      bi = i;
    }
  }
  auto better = [](float v, int i, float bv_, int bi_) {
    return v > bv_ || (v == bv_ && i < bi_);
  };
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) {
    const float ov = __shfl_down_sync(0xffffffffu, bv, off);
    const int oi = __shfl_down_sync(0xffffffffu, bi, off);
    if (better(ov, oi, bv, bi)) {
      bv = ov;
      bi = oi;
    }
  }
  __shared__ float sv[32];
  __shared__ int si[32];
  const int warp = threadIdx.x >> 5;
  if ((threadIdx.x & 31) == 0) {
    sv[warp] = bv;
    si[warp] = bi;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < static_cast<int>(blockDim.x >> 5); ++w)
      if (better(sv[w], si[w], bv, bi)) {
        bv = sv[w];
        bi = si[w];
      }
    const int best = bi == INT_MAX ? 0 : bi;
    if (d_pos != nullptr) {
      const int pos = *d_pos;
      out[pos + 1] = best;
      *d_pos = pos + 1;
    } else {
      out[row] = best;
    }
  }
}

// ---------------------------------------------------------------------------
// Multi-session decode (P4): one step decodes the next token of several
// sessions that share the weights and one KV arena. Each row is its own
// sequence: position, row table and token buffer come from a device
// descriptor, so a captured graph replays the step and the positions advance
// on the device. Every kernel below is the multi-row twin of the batched
// verify kernel with the same per-element arithmetic, so each session's row
// is bit-identical to that session decoding alone.
// ---------------------------------------------------------------------------
using MultiRows = GpuMultiRows;  // forward_gpu_api.h
// Multi-session verify groups a session's rows in attention from this
// position on (attention_split.cu kShortCtx: below it one row per block).
constexpr int kMultiGroupMinCtx = 1024;
// Attention launch bound for a verify step, rounded up to 1K positions so one
// captured verify graph covers a whole bucket (attn_split kv_hint).
int kv_bucket(int len) { return (len + 1023) / 1024 * 1024; }
// Decode graphs: 2K buckets (re-captured when a session crosses one).
int decode_bucket(int len) { return (len + 2047) / 2048 * 2048; }
static_assert(kMaxTreeDepth == kAttnTailStride, "tree tail layout");
// Token index / KV write position of multi row r (tree rows: their slot).
__device__ __forceinline__ int multi_slot(const MultiRows* mr, int r) {
  return mr->tree ? mr->slot[r] : mr->pos[r];
}

__global__ void embed_multi_kernel(const MultiRows* __restrict__ mr,
                                   const std::uint16_t* emb, float mult, std::uint16_t* out,
                                   int H) {
  const int r = blockIdx.y;
  const int j = blockIdx.x * blockDim.x + threadIdx.x;
  if (j >= H) return;
  const std::int32_t tok = mr->tok[r][multi_slot(mr, r)];
  out[static_cast<std::size_t>(r) * H + j] =
      f32_to_bf16(mult * bf16_to_f32(emb[static_cast<std::size_t>(tok) * H + j]));
}

__global__ void embed_multi_v8_kernel(const MultiRows* __restrict__ mr, const std::uint16_t* emb,
                                      float mult, std::uint16_t* out, int H) {
  const int r = blockIdx.y;
  const int j = 8 * (blockIdx.x * blockDim.x + threadIdx.x);
  if (j >= H) return;
  const std::int32_t tok = mr->tok[r][multi_slot(mr, r)];
  *reinterpret_cast<uint4*>(out + static_cast<std::size_t>(r) * H + j) =
      dev::scale_bf16x8(*reinterpret_cast<const uint4*>(emb + static_cast<std::size_t>(tok) * H + j), mult);
}
// rope_at_pos_batched_kernel with row r at its own position.
__global__ void rope_multi_kernel(const std::uint16_t* x, const float* cos_tbl,
                                  const float* sin_tbl, const MultiRows* __restrict__ mr,
                                  int rows, int heads, int d, std::uint16_t* out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * heads * d) return;
  const int row = idx / (heads * d);
  const int local = idx % (heads * d);
  const int h = local / d;
  const int col = local % d;
  const int half = d / 2;
  const int i = col < half ? col : col - half;
  const std::size_t t = static_cast<std::size_t>(mr->pos[row]) * half + i;
  const float c = cos_tbl[t];
  const float s = sin_tbl[t];
  const std::size_t base =
      static_cast<std::size_t>(row) * heads * d + static_cast<std::size_t>(h) * d;
  float y;
  if (col < half) {
    const float a = bf16_to_f32(x[base + col]);
    const float b = bf16_to_f32(x[base + col + half]);
    y = a * c - b * s;
  } else {
    const float a = bf16_to_f32(x[base + col]);
    const float b = bf16_to_f32(x[base + col - half]);
    y = a * c + b * s;
  }
  out[idx] = f32_to_bf16(y);
}

// kv_append_batched_kernel (bf16) with per-row position / table.
__global__ void kv_append_multi_kernel(const std::uint16_t* src_k, const std::uint16_t* src_v,
                                       std::uint16_t* cache_k, std::uint16_t* cache_v,
                                       const MultiRows* __restrict__ mr, int rows, int stride,
                                       int Hk, int d) {
  const int r = blockIdx.y;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows || idx >= Hk * d) return;
  const int hkv = idx / d;
  const int i = idx % d;
  const int row = mr->pt[r][multi_slot(mr, r)];
  const std::size_t cache_row = static_cast<std::size_t>(hkv) * stride * d;
  const std::size_t src_off =
      static_cast<std::size_t>(r) * Hk * d + static_cast<std::size_t>(idx);
  cache_k[cache_row + static_cast<std::size_t>(row) * d + i] = src_k[src_off];
  cache_v[cache_row + static_cast<std::size_t>(row) * d + i] = src_v[src_off];
}

// kv_append_int8_batched_kernel with per-row position / table.
__global__ void kv_append_int8_multi_kernel(
    const std::uint16_t* __restrict__ src_k, const std::uint16_t* __restrict__ src_v,
    std::int8_t* __restrict__ cache_k, std::int8_t* __restrict__ cache_v,
    float* __restrict__ cache_k_scale, float* __restrict__ cache_v_scale,
    const MultiRows* __restrict__ mr, int stride, int Hk, int d) {
  const int hkv = blockIdx.x;
  const int r = blockIdx.y;
  const int i = threadIdx.x;  // blockDim.x == d
  const int row = mr->pt[r][multi_slot(mr, r)];
  const std::size_t src = (static_cast<std::size_t>(r) * Hk + hkv) * d + i;
  const std::size_t cache = (static_cast<std::size_t>(hkv) * stride + row) * d + i;
  const std::size_t sc = static_cast<std::size_t>(hkv) * stride + row;
  const float x = bf16_to_f32(src_k[src]);
  const float y = bf16_to_f32(src_v[src]);
  __shared__ float smax[2];
  const int lane = i & 31;
  float ax = fabsf(x), ay = fabsf(y);
  for (int off = 16; off > 0; off >>= 1) {
    ax = fmaxf(ax, __shfl_down_sync(0xffffffffu, ax, off));
    ay = fmaxf(ay, __shfl_down_sync(0xffffffffu, ay, off));
  }
  __shared__ float wmax[2][32];
  if (lane == 0) {
    wmax[0][i >> 5] = ax;
    wmax[1][i >> 5] = ay;
  }
  __syncthreads();
  float mk = 0.0f, mv = 0.0f;
  for (int w = 0; w < (d + 31) >> 5; ++w) {
    mk = fmaxf(mk, wmax[0][w]);
    mv = fmaxf(mv, wmax[1][w]);
  }
  if (i == 0) {
    const float sk = dev::kv8_scale(mk);
    const float sv = dev::kv8_scale(mv);
    smax[0] = sk;
    smax[1] = sv;
    cache_k_scale[sc] = sk;
    cache_v_scale[sc] = sv;
  }
  __syncthreads();
  cache_k[cache] = dev::kv8_quant(x, smax[0]);
  cache_v[cache] = dev::kv8_quant(y, smax[1]);
}

// kv_append_int4_batched_kernel with per-row position / table.
__global__ void kv_append_int4_multi_kernel(
    const std::uint16_t* __restrict__ src_k, const std::uint16_t* __restrict__ src_v,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    float* __restrict__ cache_k_scale, float* __restrict__ cache_v_scale,
    const MultiRows* __restrict__ mr, int stride, int Hk, int d) {
  const int hkv = blockIdx.x;
  const int r = blockIdx.y;
  const int w = threadIdx.x;  // blockDim.x == d/2
  const int row = mr->pt[r][multi_slot(mr, r)];
  const int d0 = 2 * w;
  const int d1 = d0 + 1;
  const std::size_t src0 = (static_cast<std::size_t>(r) * Hk + hkv) * d + d0;
  const std::size_t src1 = (static_cast<std::size_t>(r) * Hk + hkv) * d + d1;
  const std::size_t cache = (static_cast<std::size_t>(hkv) * stride + row) * (d / 2) + w;
  const std::size_t sc = static_cast<std::size_t>(hkv) * stride + row;
  const float x0 = bf16_to_f32(src_k[src0]);
  const float x1 = bf16_to_f32(src_k[src1]);
  const float y0 = bf16_to_f32(src_v[src0]);
  const float y1 = bf16_to_f32(src_v[src1]);
  __shared__ float smax[2];
  const int lane = w & 31;
  float ax = fmaxf(fabsf(x0), fabsf(x1));
  float ay = fmaxf(fabsf(y0), fabsf(y1));
  for (int off = 16; off > 0; off >>= 1) {
    ax = fmaxf(ax, __shfl_down_sync(0xffffffffu, ax, off));
    ay = fmaxf(ay, __shfl_down_sync(0xffffffffu, ay, off));
  }
  __shared__ float wmax[2][32];
  if (lane == 0) {
    wmax[0][w >> 5] = ax;
    wmax[1][w >> 5] = ay;
  }
  __syncthreads();
  float mk = 0.0f, mv = 0.0f;
  for (int wp = 0; wp < ((d / 2) + 31) >> 5; ++wp) {
    mk = fmaxf(mk, wmax[0][wp]);
    mv = fmaxf(mv, wmax[1][wp]);
  }
  if (w == 0) {
    const float sk = dev::q4_scale(mk);
    const float sv = dev::q4_scale(mv);
    smax[0] = sk;
    smax[1] = sv;
    cache_k_scale[sc] = sk;
    cache_v_scale[sc] = sv;
  }
  __syncthreads();
  const unsigned char ck =
      static_cast<unsigned char>((dev::q4_quant(x0, smax[0]) & 0x0fu) |
                                 (dev::q4_quant(x1, smax[0]) << 4));
  const unsigned char cv =
      static_cast<unsigned char>((dev::q4_quant(y0, smax[1]) & 0x0fu) |
                                 (dev::q4_quant(y1, smax[1]) << 4));
  cache_k[cache] = ck;
  cache_v[cache] = cv;
}

// K5:V4 mirror of kv_append_int4_multi_kernel (per-row position / table).
__global__ void kv_append_k5v4_multi_kernel(
    const std::uint16_t* __restrict__ src_k, const std::uint16_t* __restrict__ src_v,
    std::uint8_t* __restrict__ cache_k, std::uint8_t* __restrict__ cache_v,
    float* __restrict__ cache_k_scale, float* __restrict__ cache_v_scale,
    const MultiRows* __restrict__ mr, int stride, int Hk, int d) {
  const int hkv = blockIdx.x;
  const int r = blockIdx.y;
  const int w = threadIdx.x;  // blockDim.x == d/2 == 64
  const int row = mr->pt[r][multi_slot(mr, r)];
  const int d0 = 2 * w;
  const int d1 = d0 + 1;
  const std::size_t src0 = (static_cast<std::size_t>(r) * Hk + hkv) * d + d0;
  const std::size_t src1 = (static_cast<std::size_t>(r) * Hk + hkv) * d + d1;
  const std::size_t krow = (static_cast<std::size_t>(hkv) * stride + row) * dev::kK5RowBytes;
  const std::size_t vcache = (static_cast<std::size_t>(hkv) * stride + row) * (d / 2) + w;
  const std::size_t sc = static_cast<std::size_t>(hkv) * stride + row;
  const float x0 = bf16_to_f32(src_k[src0]);
  const float x1 = bf16_to_f32(src_k[src1]);
  const float y0 = bf16_to_f32(src_v[src0]);
  const float y1 = bf16_to_f32(src_v[src1]);
  __shared__ float smax[2];
  __shared__ unsigned char s_hi[128];
  const int lane = w & 31;
  float ax = fmaxf(fabsf(x0), fabsf(x1));
  float ay = fmaxf(fabsf(y0), fabsf(y1));
  for (int off = 16; off > 0; off >>= 1) {
    ax = fmaxf(ax, __shfl_down_sync(0xffffffffu, ax, off));
    ay = fmaxf(ay, __shfl_down_sync(0xffffffffu, ay, off));
  }
  __shared__ float wmax[2][32];
  if (lane == 0) {
    wmax[0][w >> 5] = ax;
    wmax[1][w >> 5] = ay;
  }
  __syncthreads();
  float mk = 0.0f, mv = 0.0f;
  for (int wp = 0; wp < ((d / 2) + 31) >> 5; ++wp) {
    mk = fmaxf(mk, wmax[0][wp]);
    mv = fmaxf(mv, wmax[1][wp]);
  }
  if (w == 0) {
    const float sk = dev::k5_scale(mk);
    const float sv = dev::q4_scale(mv);
    smax[0] = sk;
    smax[1] = sv;
    cache_k_scale[sc] = sk;
    cache_v_scale[sc] = sv;
  }
  __syncthreads();
  const unsigned char c0 = dev::k5_quant(x0, smax[0]);
  const unsigned char c1 = dev::k5_quant(x1, smax[0]);
  cache_k[krow + w] = static_cast<unsigned char>((c0 & 0x0fu) | ((c1 & 0x0fu) << 4));
  s_hi[d0] = static_cast<unsigned char>(c0 >> 4);
  s_hi[d1] = static_cast<unsigned char>(c1 >> 4);
  cache_v[vcache] = static_cast<unsigned char>((dev::q4_quant(y0, smax[1]) & 0x0fu) |
                                               (dev::q4_quant(y1, smax[1]) << 4));
  __syncthreads();
  if (w < dev::kK5RowBytes - dev::kK5NibbleBytes) dev::k5_write_plane(s_hi, cache_k + krow, w);
}

// RoPE of q and k plus the KV append of multi rows in ONE launch (it was
// three): block (h, r), d threads. h < Hq rotates query head h of row r into
// q_rot; h >= Hq rotates KV head h - Hq's key and appends it with the value
// at the row's slot - exactly rope_multi_kernel's rotation and the
// kv_append_*_multi_kernel quantization (the scales are maxima, exact in any
// order), so the cache and q_rot are bit-identical to the three launches.
template <int BITS>
__global__ void rope_append_multi_kernel(const std::uint16_t* __restrict__ q,
                                         const std::uint16_t* __restrict__ k,
                                         const std::uint16_t* __restrict__ v, const float* cos_tbl,
                                         const float* sin_tbl, const MultiRows* __restrict__ mr,
                                         int Hq, int Hk, int d, int stride,
                                         std::uint16_t* __restrict__ q_rot, void* cache_k,
                                         void* cache_v, float* k_scale, float* v_scale) {
  const int hh = blockIdx.x, r = blockIdx.y, i = threadIdx.x;  // blockDim.x == d
  const int half = d / 2;
  const int ii = i < half ? i : i - half;
  const std::size_t t = static_cast<std::size_t>(mr->pos[r]) * half + ii;
  const float c = cos_tbl[t], s = sin_tbl[t];
  auto rot = [&](const std::uint16_t* x) {
    const float a = bf16_to_f32(x[i]);
    const float b = bf16_to_f32(x[i < half ? i + half : i - half]);
    return f32_to_bf16(i < half ? a * c - b * s : a * c + b * s);
  };
  if (hh < Hq) {
    const std::size_t base = (static_cast<std::size_t>(r) * Hq + hh) * d;
    q_rot[base + i] = rot(q + base);
    return;
  }
  const int hkv = hh - Hq;
  const std::size_t src = (static_cast<std::size_t>(r) * Hk + hkv) * d;
  const std::uint16_t kr = rot(k + src);
  const std::uint16_t vr = v[src + i];
  const int row = mr->pt[r][multi_slot(mr, r)];
  if (BITS == 16) {
    const std::size_t o = (static_cast<std::size_t>(hkv) * stride + row) * d + i;
    static_cast<std::uint16_t*>(cache_k)[o] = kr;
    static_cast<std::uint16_t*>(cache_v)[o] = vr;
    return;
  }
  const std::size_t sc = static_cast<std::size_t>(hkv) * stride + row;
  __shared__ float wmax[2][32];
  __shared__ float smax[2];
  if (BITS == 8) {
    const float x = bf16_to_f32(kr), y = bf16_to_f32(vr);
    const int lane = i & 31;
    float ax = fabsf(x), ay = fabsf(y);
    for (int off = 16; off > 0; off >>= 1) {
      ax = fmaxf(ax, __shfl_down_sync(0xffffffffu, ax, off));
      ay = fmaxf(ay, __shfl_down_sync(0xffffffffu, ay, off));
    }
    if (lane == 0) {
      wmax[0][i >> 5] = ax;
      wmax[1][i >> 5] = ay;
    }
    __syncthreads();
    float mk = 0.0f, mv = 0.0f;
    for (int w = 0; w < (d + 31) >> 5; ++w) {
      mk = fmaxf(mk, wmax[0][w]);
      mv = fmaxf(mv, wmax[1][w]);
    }
    if (i == 0) {
      const float sk = dev::kv8_scale(mk), sv = dev::kv8_scale(mv);
      smax[0] = sk;
      smax[1] = sv;
      k_scale[sc] = sk;
      v_scale[sc] = sv;
    }
    __syncthreads();
    const std::size_t o = (static_cast<std::size_t>(hkv) * stride + row) * d + i;
    static_cast<std::int8_t*>(cache_k)[o] = dev::kv8_quant(x, smax[0]);
    static_cast<std::int8_t*>(cache_v)[o] = dev::kv8_quant(y, smax[1]);
    return;
  }
  // BITS == 4 / 5: threads w < d / 2 pack dims (2w, 2w + 1), as the int4 append. BITS == 5 is
  // K5:V4 (K 5-bit in an 80-byte row; docs/kv-k5v4.md) and requires d == 128.
  __shared__ float sk_[256], sv_[256];
  sk_[i] = bf16_to_f32(kr);
  sv_[i] = bf16_to_f32(vr);
  __syncthreads();
  const int w = i;
  const bool act = w < half;
  float x0 = 0, x1 = 0, y0 = 0, y1 = 0;
  if (act) {
    x0 = sk_[2 * w];
    x1 = sk_[2 * w + 1];
    y0 = sv_[2 * w];
    y1 = sv_[2 * w + 1];
  }
  float ax = fmaxf(fabsf(x0), fabsf(x1)), ay = fmaxf(fabsf(y0), fabsf(y1));
  for (int off = 16; off > 0; off >>= 1) {
    ax = fmaxf(ax, __shfl_down_sync(0xffffffffu, ax, off));
    ay = fmaxf(ay, __shfl_down_sync(0xffffffffu, ay, off));
  }
  if (act && (w & 31) == 0) {
    wmax[0][w >> 5] = ax;
    wmax[1][w >> 5] = ay;
  }
  __syncthreads();
  if (w == 0) {
    float mk = 0.0f, mv = 0.0f;
    for (int wp = 0; wp < (half + 31) >> 5; ++wp) {
      mk = fmaxf(mk, wmax[0][wp]);
      mv = fmaxf(mv, wmax[1][wp]);
    }
    const float sk = BITS == 5 ? dev::k5_scale(mk) : dev::q4_scale(mk), sv = dev::q4_scale(mv);
    smax[0] = sk;
    smax[1] = sv;
    k_scale[sc] = sk;
    v_scale[sc] = sv;
  }
  __syncthreads();
  if (BITS == 5) {
    __shared__ unsigned char s_hi[128];
    const std::size_t krow = (static_cast<std::size_t>(hkv) * stride + row) * dev::kK5RowBytes;
    if (act) {
      const unsigned char c0 = dev::k5_quant(x0, smax[0]);
      const unsigned char c1 = dev::k5_quant(x1, smax[0]);
      static_cast<std::uint8_t*>(cache_k)[krow + w] =
          static_cast<unsigned char>((c0 & 0x0fu) | ((c1 & 0x0fu) << 4));
      s_hi[2 * w] = static_cast<unsigned char>(c0 >> 4);
      s_hi[2 * w + 1] = static_cast<unsigned char>(c1 >> 4);
      const std::size_t vo = (static_cast<std::size_t>(hkv) * stride + row) * (d / 2) + w;
      static_cast<std::uint8_t*>(cache_v)[vo] = static_cast<unsigned char>(
          (dev::q4_quant(y0, smax[1]) & 0x0fu) | (dev::q4_quant(y1, smax[1]) << 4));
    }
    __syncthreads();  // every thread reaches this barrier, active or not
    if (act && w < dev::kK5RowBytes - dev::kK5NibbleBytes)
      dev::k5_write_plane(s_hi, static_cast<std::uint8_t*>(cache_k) + krow, w);
    return;
  }
  if (!act) return;
  const std::size_t o = (static_cast<std::size_t>(hkv) * stride + row) * (d / 2) + w;
  static_cast<std::uint8_t*>(cache_k)[o] = static_cast<unsigned char>(
      (dev::q4_quant(x0, smax[0]) & 0x0fu) | (dev::q4_quant(x1, smax[0]) << 4));
  static_cast<std::uint8_t*>(cache_v)[o] = static_cast<unsigned char>(
      (dev::q4_quant(y0, smax[1]) & 0x0fu) | (dev::q4_quant(y1, smax[1]) << 4));
}

int rope_append_multi(const std::uint16_t* q, const std::uint16_t* k, const std::uint16_t* v,
                      const float* cos_tbl, const float* sin_tbl, const MultiRows* d_rows,
                      int rows, int Hq, int Hk, int d, int stride, int bits,
                      std::uint16_t* q_rot, void* ck, void* cv, float* ks, float* vs) {
  if (d > 256 || (d & 63) != 0) return -1;
  const dim3 grid(Hq + Hk, rows);
  if (bits == 8)
    rope_append_multi_kernel<8><<<grid, d>>>(q, k, v, cos_tbl, sin_tbl, d_rows, Hq, Hk, d, stride,
                                            q_rot, ck, cv, ks, vs);
  else if (bits == 5)
    rope_append_multi_kernel<5><<<grid, d>>>(q, k, v, cos_tbl, sin_tbl, d_rows, Hq, Hk, d, stride,
                                            q_rot, ck, cv, ks, vs);
  else if (bits == 4)
    rope_append_multi_kernel<4><<<grid, d>>>(q, k, v, cos_tbl, sin_tbl, d_rows, Hq, Hk, d, stride,
                                            q_rot, ck, cv, ks, vs);
  else
    rope_append_multi_kernel<16><<<grid, d>>>(q, k, v, cos_tbl, sin_tbl, d_rows, Hq, Hk, d,
                                             stride, q_rot, ck, cv, ks, vs);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
bool env_enabled(const char* name);
bool fused_rope_append() {
  static const bool on = env_enabled("G4_FUSED_ROPE");
  return on;
}

// Row r's greedy id becomes its session's next token; positions advance.
__global__ void multi_scatter_advance_kernel(MultiRows* mr, const std::int32_t* ids) {
  const int r = threadIdx.x;
  if (r >= mr->n) return;
  const int p = mr->pos[r];
  mr->tok[r][p + 1] = ids[r];
  mr->pos[r] = p + 1;
}

__global__ void kv_append_compact_kernel(const std::uint16_t* src_k,
                                         const std::uint16_t* src_v,
                                         std::uint16_t* cache_k,
                                         std::uint16_t* cache_v,
                                         std::uint16_t* compact_k,
                                         std::uint16_t* compact_v,
                                         int kv_len, int t, int pos, int Hk, int d, const int* d_pt) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= Hk * d) return;
  const int hkv = idx / d;
  const int i = idx % d;
  const std::size_t cache_row = static_cast<std::size_t>(hkv) * pos * d;
  const std::size_t comp_row = static_cast<std::size_t>(hkv) * kv_len * d;
  const std::uint16_t kk = src_k[idx];
  const std::uint16_t vv = src_v[idx];
  const int t_row = (d_pt != nullptr) ? d_pt[t] : t;
  cache_k[cache_row + static_cast<std::size_t>(t_row) * d + i] = kk;
  cache_v[cache_row + static_cast<std::size_t>(t_row) * d + i] = vv;
  for (int kv = 0; kv < kv_len; ++kv) {
    const int kv_row = (d_pt != nullptr) ? d_pt[kv] : kv;
    const std::size_t coff = cache_row + static_cast<std::size_t>(kv_row) * d + i;
    const std::size_t doff = comp_row + static_cast<std::size_t>(kv) * d + i;
    compact_k[doff] = (kv == t) ? kk : cache_k[coff];
    compact_v[doff] = (kv == t) ? vv : cache_v[coff];
  }
}

// Llama half-split RoPE at ONE position, applied to every head. cos_row /
// sin_row are that position's [d/2] table rows (rope_freqs_f32 layout).
// Formula identical to the P2 rope_kernel.
__global__ void rope_at_pos_kernel(const std::uint16_t* x, const float* cos_row,
                                   const float* sin_row, int heads, int d,
                                   std::uint16_t* out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= heads * d) return;
  const int h = idx / d;
  const int col = idx % d;
  const int half = d / 2;
  const int i = col < half ? col : col - half;
  const float c = cos_row[i];
  const float s = sin_row[i];
  float y;
  if (col < half) {
    const float a = bf16_to_f32(x[h * d + col]);
    const float b = bf16_to_f32(x[h * d + col + half]);
    y = a * c - b * s;
  } else {
    // Back half: out[col] = x[col]*c + x[col-half]*s (Llama convention).
    const float a = bf16_to_f32(x[h * d + col]);
    const float b = bf16_to_f32(x[h * d + col - half]);
    y = a * c + b * s;
  }
  out[idx] = f32_to_bf16(y);
}

// Batched RoPE over `rows` consecutive positions (speculative verify): row r
// rotates every head with cos_rows/sin_rows row r. Same formula and
// per-element arithmetic as rope_at_pos_kernel.
__global__ void rope_at_pos_batched_kernel(const std::uint16_t* x,
                                           const float* cos_rows,
                                           const float* sin_rows, int rows,
                                           int heads, int d,
                                           std::uint16_t* out) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= rows * heads * d) return;
  const int row = idx / (heads * d);
  const int local = idx % (heads * d);
  const int h = local / d;
  const int col = local % d;
  const int half = d / 2;
  const int i = col < half ? col : col - half;
  const float c = cos_rows[row * half + i];
  const float s = sin_rows[row * half + i];
  const std::size_t base =
      static_cast<std::size_t>(row) * heads * d + static_cast<std::size_t>(h) * d;
  float y;
  if (col < half) {
    const float a = bf16_to_f32(x[base + col]);
    const float b = bf16_to_f32(x[base + col + half]);
    y = a * c - b * s;
  } else {
    const float a = bf16_to_f32(x[base + col]);
    const float b = bf16_to_f32(x[base + col - half]);
    y = a * c + b * s;
  }
  out[idx] = f32_to_bf16(y);
}

// Llama half-split RoPE at position *d_pos, fused over the q and k
// projections (one launch instead of two). Same formula and per-element
// arithmetic as rope_at_pos_kernel.
__global__ void rope_at_pos_qk_kernel(const std::uint16_t* q, const std::uint16_t* k,
                                      const float* cos_tbl, const float* sin_tbl,
                                      const int* d_pos, int Hq, int Hk, int d,
                                      std::uint16_t* q_out, std::uint16_t* k_out) {
  const int nq = Hq * d;
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= nq + Hk * d) return;
  const bool is_q = idx < nq;
  const int local = is_q ? idx : idx - nq;
  const std::uint16_t* x = is_q ? q : k;
  std::uint16_t* out = is_q ? q_out : k_out;
  const int h = local / d;
  const int col = local % d;
  const int half = d / 2;
  const int i = col < half ? col : col - half;
  const std::size_t row = static_cast<std::size_t>(*d_pos) * half;
  const float c = cos_tbl[row + i];
  const float s = sin_tbl[row + i];
  float y;
  if (col < half) {
    const float a = bf16_to_f32(x[h * d + col]);
    const float b = bf16_to_f32(x[h * d + col + half]);
    y = a * c - b * s;
  } else {
    const float a = bf16_to_f32(x[h * d + col]);
    const float b = bf16_to_f32(x[h * d + col - half]);
    y = a * c + b * s;
  }
  out[local] = f32_to_bf16(y);
}

// out[i] = scale * sum_k a[k] * fp8_to_f32(B[i, k])  (M=1 GEMV: a is one row).
//
// Coalesced block-per-row GEMV. The previous form (one thread per output row,
// each reading its whole K-byte weight row) made consecutive threads read
// addresses K bytes apart, so a warp fetched 32 separate 32-byte cache lines
// while using only 32 bytes - roughly 1/32 of the achievable bandwidth. At
// this shape that pinned decode at ~3.9 tps against a 76 tps roofline
// (kernels_bench measured 635 GB/s). Here one block computes one row of out:
// its threads stride over K so consecutive lanes read consecutive bytes
// (fully coalesced), every byte of B is read exactly once, and the per-row
// partials are combined with a warp-shuffle + shared reduce. Same per-k
// fp8_to_f32 * bf16_to_f32 float arithmetic as the P2 reference (only the
// summation order differs, within float rounding); parity vs the host oracle
// is unchanged.
//
// P4: 16-byte (uint4) weight loads. Each lane loads 16 fp8 bytes per
// iteration (four 4-element subgroups) instead of one uint32 of 4, so the
// kernel issues 4x fewer global loads and each lane has 4x the bytes in
// flight. On the real decode shapes this lifted the measured read bandwidth
// from 381 to 409 GB/s per token (q 330->368, k 234->251, gate 400->429,
// lm_head 517->542 GB/s) and the GEMV-only bench from 22.1 to 20.5
// ms/token; the uninstrumented decode step went 18.5 -> 18.3 ms. The bf16
// outputs are bit-identical to the uint32 form on every shape (the changed
// summation order stays inside bf16 rounding) and the 24-token greedy
// generate is token-identical. Requires K 16-aligned, a 16-aligned row
// start, and a 4-aligned activation vector (the layout's offsets are all
// multiples of H=4096, so this always holds for the checkpoint; the
// alignment tests keep the fast path honest if that ever changes). The
// 4-element and scalar paths remain as fallbacks for shapes/pointers that
// fail those tests.
//
// P4: 128 threads per block. With 16-byte loads a lane covers one uint4 per
// iteration at K=4096, so 128 threads (not 256) leave no idle lanes; the
// small-grid Q/K/V shapes gain most from the shorter ramp. Same-run A/B on
// the full decode: 18.06-18.08 ms/step vs 18.29-18.33 ms at 256 threads
// (token-identical).
//
// P4: the Q/K/V projections use row_gemm_dequant_qkv_kernel below, one grid
// over three row ranges. It shares this exact per-row arithmetic and launch
// width while retaining each projection's weight, scale, and output buffer.
// The O-projection and FFN-down calls use row_gemm_dequant_resid_kernel,
// which folds the residual add into the thread-0 epilogue (template
// AddResidual) and writes d_hidden in place.
constexpr int kRowGemvThreads = 128;

template <bool AddResidual>
__device__ __forceinline__ void gemv_row_dequant(const std::uint16_t* a,
                                                 const std::uint8_t* row,
                                                 float scale, int K,
                                                 std::uint16_t* out, int i,
                                                 const std::uint16_t* residual = nullptr,
                                                 float residual_scale = 0.0f) {
  const int t = threadIdx.x;
  const int nt = blockDim.x;
  const std::uint32_t* const a4 = reinterpret_cast<const std::uint32_t*>(a);
  float acc = 0.0f;
  // 16-byte vector path: one uint4 of 16 fp8 bytes per lane per iteration,
  // with the matching 16 bf16 (two uint32 pairs per 4-element subgroup).
  if ((K & 15) == 0 &&
      (reinterpret_cast<std::uintptr_t>(row) & 15u) == 0 &&
      (reinterpret_cast<std::uintptr_t>(a) & 3u) == 0) {
    const int K16 = K >> 4;
    const uint4* const row16 = reinterpret_cast<const uint4*>(row);
    for (int g = t; g < K16; g += nt) {
      const uint4 w = row16[g];
      const std::uint32_t ws[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
      for (int q = 0; q < 4; ++q) {  // each ws[q] = 4 fp8 elements
        const int e = 16 * g + 4 * q;  // element index of this subgroup
        const std::uint32_t y0 = a4[e / 2];      // elements e, e+1
        const std::uint32_t y1 = a4[e / 2 + 1];  // elements e+2, e+3
        float b0, b1, b2, b3;
        fp8x4_to_f32(ws[q], b0, b1, b2, b3);
        acc += b0 * bf16_lo(y0) + b1 * bf16_hi(y0) + b2 * bf16_lo(y1) +
               b3 * bf16_hi(y1);
      }
    }
  } else if ((K & 3) == 0) {
    const std::uint32_t* const row4 =
        reinterpret_cast<const std::uint32_t*>(row);
    const int K4 = K >> 2;
    for (int k4 = t; k4 < K4; k4 += nt) {
      const std::uint32_t x0 = a4[2 * k4];
      const std::uint32_t x1 = a4[2 * k4 + 1];
      // Little-endian: byte j of the word = element 4*k4+j.
      float b0, b1, b2, b3;
      fp8x4_to_f32(row4[k4], b0, b1, b2, b3);
      acc += b0 * bf16_lo(x0) + b1 * bf16_hi(x0) + b2 * bf16_lo(x1) +
             b3 * bf16_hi(x1);
    }
  } else {
    for (int k = t; k < K; k += nt)
      acc += fp8_to_f32(row[k]) * bf16_to_f32(a[k]);
  }
  // Reduce the block: warp shuffle, then a small shared tree over warps.
  #pragma unroll
  for (int off = 16; off > 0; off >>= 1) acc += __shfl_down_sync(0xffffffffu, acc, off);
  __shared__ float red[32];
  if ((t & 31) == 0) red[t >> 5] = acc;
  __syncthreads();
  if (t == 0) {
    float s = red[0];
    for (int j = 1; j < (nt >> 5); ++j) s += red[j];
    const float y = scale * s;
    out[i] = AddResidual
                 ? f32_to_bf16(bf16_to_f32(residual[i]) + residual_scale * y)
                 : f32_to_bf16(y);
  }
}
__global__ void row_gemm_dequant_kernel(const std::uint16_t* a, const std::uint8_t* B,
                                        float scale, int N, int K, std::uint16_t* out) {
  const int i = blockIdx.x;  // one output row per block
  if (i >= N) return;
  gemv_row_dequant<false>(a, B + static_cast<std::size_t>(i) * K, scale, K, out, i);
}

__global__ void row_gemm_dequant_resid_kernel(const std::uint16_t* a,
                                               const std::uint8_t* B, float scale,
                                               const std::uint16_t* residual,
                                               float residual_scale, int N, int K,
                                               std::uint16_t* out) {
  const int i = blockIdx.x;
  if (i >= N) return;
  gemv_row_dequant<true>(a, B + static_cast<std::size_t>(i) * K, scale, K, out, i,
                         residual, residual_scale);
}

// Batched residual projection: one block per (token, output row), preserving
// the production row-GEMV arithmetic while eliminating the per-token launch
// loop used by the single-position path.
__global__ void row_gemm_dequant_resid_batched_kernel(
    const std::uint16_t* a, const std::uint8_t* B, float scale,
    const std::uint16_t* residual, float residual_scale, int tokens, int N, int K,
    std::uint16_t* out) {
  const int block = blockIdx.x;
  const int token = block / N;
  const int row = block % N;
  if (token >= tokens) return;
  gemv_row_dequant<true>(
      a + static_cast<std::size_t>(token) * K,
      B + static_cast<std::size_t>(row) * K, scale, K,
      out + static_cast<std::size_t>(token) * N, row,
      residual + static_cast<std::size_t>(token) * N, residual_scale);
}

// Fused Q/K/V decode GEMV: one launch for the three attention projections, so
// the small k/v grids stop paying a separate ramp/drain and launch gap per
// layer. Blocks are dispatched by range; per-row arithmetic is identical to
// row_gemm_dequant_kernel.
__global__ void row_gemm_dequant_qkv_kernel(const std::uint16_t* a,
                                            const std::uint8_t* wq,
                                            const std::uint8_t* wk,
                                            const std::uint8_t* wv,
                                            float sq, float sk, float sv,
                                            int Nq, int Nk, int Nv, int K,
                                            std::uint16_t* oq,
                                            std::uint16_t* ok,
                                            std::uint16_t* ov) {
  const int b = blockIdx.x;
  if (b < Nq) {
    gemv_row_dequant<false>(a, wq + static_cast<std::size_t>(b) * K, sq, K, oq, b);
  } else if (b < Nq + Nk) {
    const int i = b - Nq;
    gemv_row_dequant<false>(a, wk + static_cast<std::size_t>(i) * K, sk, K, ok, i);
  } else {
    const int i = b - Nq - Nk;
    if (i >= Nv) return;
    gemv_row_dequant<false>(a, wv + static_cast<std::size_t>(i) * K, sv, K, ov, i);
  }
}


__global__ void row_gemm_dequant_qkv_batched_kernel(
    const std::uint16_t* a, const std::uint8_t* wq, const std::uint8_t* wk,
    const std::uint8_t* wv, float sq, float sk, float sv, int tokens,
    int Nq, int Nk, int Nv, int K, std::uint16_t* oq, std::uint16_t* ok,
    std::uint16_t* ov) {
  const int b = blockIdx.x;
  const int total = Nq + Nk + Nv;
  const int token = b / total;
  const int row = b % total;
  if (token >= tokens) return;
  const std::uint16_t* at = a + static_cast<std::size_t>(token) * K;
  if (row < Nq) {
    gemv_row_dequant<false>(at, wq + static_cast<std::size_t>(row) * K, sq, K,
                            oq + static_cast<std::size_t>(token) * Nq, row);
  } else if (row < Nq + Nk) {
    const int i = row - Nq;
    gemv_row_dequant<false>(at, wk + static_cast<std::size_t>(i) * K, sk, K,
                            ok + static_cast<std::size_t>(token) * Nk, i);
  } else {
    const int i = row - Nq - Nk;
    if (i >= Nv) return;
    gemv_row_dequant<false>(at, wv + static_cast<std::size_t>(i) * K, sv, K,
                            ov + static_cast<std::size_t>(token) * Nv, i);
  }
}

// P2 device-verified primitives (kernels_phase2.cu; no header, declared the
// way test_kernels.cu does).
extern "C" {
int granite4_rope_tables_build(double theta, int head_dim, int max_pos,
                               float** d_cos, float** d_sin);
int granite4_kernel_rmsnorm(const std::uint16_t* d_x, const std::uint16_t* d_w,
                            float eps, int rows, int cols, std::uint16_t* d_out);
int granite4_kernel_softmax(const std::uint16_t* d_x, float scale, int rows,
                            int seq_len, std::uint16_t* d_out);
int granite4_kernel_gqa_logits(const std::uint16_t* d_q, const std::uint16_t* d_k,
                               float scale, int Hq, int Hk, int d, int kv_len,
                               std::uint16_t* d_logits);
int granite4_kernel_gqa_value(const std::uint16_t* d_p, const std::uint16_t* d_v,
                              int Hq, int Hk, int d, int kv_len, std::uint16_t* d_out);
int granite4_kernel_gqa_fused(const std::uint16_t* d_q, const std::uint16_t* d_k,
                              const std::uint16_t* d_v, float att_scale, int Hq,
                              int Hk, int d, int kv_len, int k_stride,
                              std::uint16_t* d_out,
                              const int* d_pt = nullptr);
int granite4_kernel_gqa_fused_pos(const std::uint16_t* d_q, const std::uint16_t* d_k,
                                  const std::uint16_t* d_v, float att_scale, int Hq,
                                  int Hk, int d, int kv_len, int k_stride,
                                  const int* d_pos, std::uint16_t* d_out,
                                  const int* d_pt = nullptr);
int granite4_kernel_gqa_fused_rows(const std::uint16_t* d_q, const std::uint16_t* d_k,
                                   const std::uint16_t* d_v, float att_scale, int Hq,
                                   int Hk, int d, int base_kv, int rows, int k_stride,
                                   std::uint16_t* d_out,
                                   const int* d_pt = nullptr);
std::size_t granite4_gqa_fused_smem_bytes(int d, int kv_len_max);
int granite4_gqa_fused_smem_limit();
int granite4_kernel_kv_append_batched(const std::uint16_t* d_src_k,
                                      const std::uint16_t* d_src_v,
                                      std::uint16_t* d_cache_k,
                                      std::uint16_t* d_cache_v, int base_pos,
                                      int rows, int stride, int Hk, int d,
                                      const int* d_pt = nullptr);
int granite4_kernel_kv_append_int8_batched(const std::uint16_t* d_src_k,
                                           const std::uint16_t* d_src_v,
                                           std::int8_t* d_cache_k,
                                           std::int8_t* d_cache_v,
                                           float* d_cache_k_scale,
                                           float* d_cache_v_scale, int base_pos,
                                           int rows, int stride, int Hk, int d,
                                           const int* d_pt = nullptr);
int granite4_kernel_kv_append_int4_batched(const std::uint16_t* d_src_k,
                                           const std::uint16_t* d_src_v,
                                           std::uint8_t* d_cache_k,
                                           std::uint8_t* d_cache_v,
                                           float* d_cache_k_scale,
                                           float* d_cache_v_scale, int base_pos,
                                           int rows, int stride, int Hk, int d,
                                           const int* d_pt = nullptr);
int granite4_kernel_kv_append_k5v4_batched(const std::uint16_t* d_src_k,
                                           const std::uint16_t* d_src_v,
                                           std::uint8_t* d_cache_k,
                                           std::uint8_t* d_cache_v,
                                           float* d_cache_k_scale,
                                           float* d_cache_v_scale, int base_pos,
                                           int rows, int stride, int Hk, int d,
                                           const int* d_pt = nullptr);
int granite4_kernel_gqa_fused_batched(const std::uint16_t* d_q,
                                      const std::uint16_t* d_k,
                                      const std::uint16_t* d_v, float att_scale,
                                      int Hq, int Hk, int d, int base_kv,
                                      int rows, int k_stride,
                                      std::uint16_t* d_out,
                                      const int* d_pt = nullptr);
int granite4_kernel_verify_attention_stage(
    const std::uint16_t* d_q, const std::uint16_t* d_k,
    const std::uint16_t* d_v, const float* d_cos, const float* d_sin,
    float att_scale, int base_pos, int rows, int Hq, int Hk, int d,
    int cache_stride, std::uint16_t* d_q_rot, std::uint16_t* d_k_rot,
    std::uint16_t* d_cache_k, std::uint16_t* d_cache_v, std::uint16_t* d_out,
    const int* d_pt = nullptr);
int granite4_kernel_qkv_dequant_batched(
    const std::uint16_t* d_a, const std::uint8_t* d_wq, const std::uint8_t* d_wk,
    const std::uint8_t* d_wv, float sq, float sk, float sv, int tokens,
    int Nq, int Nk, int Nv, int K, std::uint16_t* d_q, std::uint16_t* d_k,
    std::uint16_t* d_v);
int granite4_kernel_verify_qkv_stage(
    const std::uint16_t* d_q, const std::uint16_t* d_k, const std::uint16_t* d_v,
    const float* d_cos, const float* d_sin, int base_pos, int rows, int Hq, int Hk,
    int d, int cache_stride, std::uint16_t* d_q_rot, std::uint16_t* d_k_rot,
    std::uint16_t* d_cache_k, std::uint16_t* d_cache_v, const int* d_pt = nullptr);
int granite4_kernel_silu_gate_up(const std::uint8_t* d_wg, const std::uint8_t* d_wu,
                                 const std::uint16_t* d_x, float scale_g, float scale_u,
                                 int N, int K, std::uint16_t* d_out);
int granite4_kernel_rmsnorm_batched(const std::uint16_t* d_x,
                                    const std::uint16_t* d_w, float eps, int rows,
                                    int cols, std::uint16_t* d_out);
}  // extern "C"

#define G4_CUDA_CHECK(expr)                                                   \
  do {                                                                        \
    cudaError_t e_ = (expr);                                                  \
    if (e_ != cudaSuccess) {                                                  \
      std::fprintf(stderr, "granite4: CUDA error at %s:%d: %s\n", __FILE__,  \
                   __LINE__, cudaGetErrorString(e_));                        \
      return -1;                                                              \
    }                                                                         \
  } while (0)

}  // namespace

// ---------------------------------------------------------------------------
// Persistent weight upload, shared across contexts (namespace granite4 -
// GpuWeights, forward-declared in forward_gpu_api.h).
//
// Owns the packed weight blob (device) and the dequant scales (pinned host)
// independently of any GpuCtx. gpu_weights_load uploads into the object;
// every context that needs the model attaches to it with gpu_ctx_use_weights
// and keeps it alive for its own lifetime. One object can therefore serve
// N contexts, so the ~9.5 GiB blob lives once per device instead of once
// per sequence.
// ---------------------------------------------------------------------------
struct GpuWeights {
  // Base of the packed GpuWeightsLayout. With a host prefix it is dev_alloc - prefix_bytes: offsets
  // below prefix_bytes are never dereferenced through it (they live at prefix_dev).
  std::uint8_t* weights = nullptr;
  std::uint8_t* dev_alloc = nullptr;    // the device allocation (== weights without a prefix)
  std::uint8_t* host_prefix = nullptr;  // pinned host copy of bytes [0, prefix_bytes), or null
  const std::uint8_t* prefix_dev = nullptr;  // its device-mapped address
  std::size_t prefix_bytes = 0;
  float* scales = nullptr;          // [scales_count] dequant scales (HOST, pinned, host-read)
  std::size_t weights_bytes = 0;
  std::size_t scales_count = 0;
};

// Free the persistent packed weights/scales if loaded (idempotent).
void gpu_weights_free(GpuCtx* ctx);

GpuWeights* gpu_weights_create() {
  GpuWeights* w = new (std::nothrow) GpuWeights();
  return w;
}

void gpu_weights_free_obj(GpuWeights* w) {
  if (w == nullptr) return;
  if (w->dev_alloc != nullptr) cudaFree(w->dev_alloc);
  if (w->host_prefix != nullptr) cudaFreeHost(w->host_prefix);
  if (w->scales != nullptr) cudaFreeHost(w->scales);
  delete w;
}

// Upload packed weights + scales into a weight object (replaces any
// existing upload).
int gpu_weights_load(GpuWeights* w, const std::uint8_t* h_weights,
                     std::size_t bytes, const float* h_scales,
                     std::size_t n_scales, char* error,
                     std::size_t error_size, std::size_t host_prefix_bytes) {
  auto seterr = [&](const char* what) {
    if (error != nullptr && error_size > 0)
      std::snprintf(error, error_size, "%s", what);
    return -1;
  };
  if (host_prefix_bytes >= bytes || (host_prefix_bytes & 255u) != 0)
    return seterr("invalid host prefix");
  if (w == nullptr || h_weights == nullptr || bytes == 0 ||
      h_scales == nullptr || n_scales == 0 ||
      n_scales > SIZE_MAX / sizeof(float))
    return seterr("invalid arguments");
  for (std::size_t i = 0; i < n_scales; ++i) {
    if (!std::isfinite(h_scales[i])) return seterr("non-finite scale");
  }
  // Replacing existing weights: free first (idempotent semantics).
  if (w->dev_alloc != nullptr) cudaFree(w->dev_alloc);
  if (w->host_prefix != nullptr) cudaFreeHost(w->host_prefix);
  if (w->scales != nullptr) cudaFreeHost(w->scales);
  w->weights = nullptr;
  w->dev_alloc = nullptr;
  w->host_prefix = nullptr;
  w->prefix_dev = nullptr;
  w->prefix_bytes = 0;
  w->scales = nullptr;
  w->weights_bytes = 0;
  w->scales_count = 0;
  const std::size_t P = host_prefix_bytes;
  std::uint8_t* d_weights = nullptr;
  if (cudaMalloc(&d_weights, bytes - P) != cudaSuccess)
    return seterr("cudaMalloc weights failed");
  if (cudaMemcpy(d_weights, h_weights + P, bytes - P, cudaMemcpyHostToDevice) !=
      cudaSuccess) {
    cudaFree(d_weights);
    return seterr("cudaMemcpy weights failed");
  }
  std::uint8_t* h_prefix = nullptr;
  void* d_prefix = nullptr;
  if (P > 0) {
    if (cudaHostAlloc(&h_prefix, P, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer(&d_prefix, h_prefix, 0) != cudaSuccess) {
      if (h_prefix != nullptr) cudaFreeHost(h_prefix);
      cudaFree(d_weights);
      return seterr("cudaHostAlloc weight prefix failed");
    }
    std::memcpy(h_prefix, h_weights, P);
  }
  // The dequant scales are read on the host (every kernel launcher takes
  // them by value), so they must stay in HOST memory - pinned for the
  // lifetime of the upload.
  float* h_scales_pin = nullptr;
  if (cudaHostAlloc(&h_scales_pin, n_scales * sizeof(float),
                    cudaHostAllocDefault) != cudaSuccess) {
    cudaFree(d_weights);
    return seterr("cudaHostAlloc scales failed");
  }
  std::memcpy(h_scales_pin, h_scales, n_scales * sizeof(float));
  w->dev_alloc = d_weights;
  w->weights = d_weights - P;
  w->host_prefix = h_prefix;
  w->prefix_dev = static_cast<const std::uint8_t*>(d_prefix);
  w->prefix_bytes = P;
  w->weights_bytes = bytes;
  w->scales = h_scales_pin;
  w->scales_count = n_scales;
  return 0;
}

// ---------------------------------------------------------------------------
// Persistent per-sequence context (namespace granite4 - the public API's
// GpuCtx, forward-declared in forward_gpu_api.h).
// ---------------------------------------------------------------------------
// Shared paged KV arena (P4). One allocation holds the persistent cache for
// every resident sequence: [L][Hk][rows][d] per K and V in the resolved
// format (bf16, int8 + scale, or int4 + scale), where `rows` is the whole
// pool. A context attached to it addresses it through its own position ->
// row table (d_pt), so sequences share one pool instead of each owning a
// private [max_pos] cache. The arena only owns memory; the host decides
// which rows belong to which sequence (kv_pool_controller.h).
struct GpuKvArena {
  int rows = 0;  // positions per (layer, kv head): the pool, in rows
  int L = 0, Hk = 0, d = 0;
  bool kv8 = false, kv4 = false;
  bool k5 = false;  // K5:V4 (implies kv4): K is 5-bit in 80-byte rows, V int4
  std::uint16_t* kv_k = nullptr;
  std::uint16_t* kv_v = nullptr;
  std::int8_t* kv8_k = nullptr;
  std::int8_t* kv8_v = nullptr;
  float* kv8_k_scale = nullptr;
  float* kv8_v_scale = nullptr;
  std::uint8_t* kv4_k = nullptr;
  std::uint8_t* kv4_v = nullptr;
  float* kv4_k_scale = nullptr;
  float* kv4_v_scale = nullptr;
  std::size_t bytes = 0;
  ~GpuKvArena() {
    cudaFree(kv_k);
    cudaFree(kv_v);
    cudaFree(kv8_k);
    cudaFree(kv8_v);
    cudaFree(kv8_k_scale);
    cudaFree(kv8_v_scale);
    cudaFree(kv4_k);
    cudaFree(kv4_v);
    cudaFree(kv4_k_scale);
    cudaFree(kv4_v_scale);
  }
};
struct GpuCtx {
  ForwardSpec spec;  // copied from the caller at create time.

  int L, H, I, Hq, Hk, d, V, max_pos;

  std::uint16_t* kv_k = nullptr;  // [L][Hk][max_pos][d] (full history)
  std::uint16_t* kv_v = nullptr;  // [L][Hk][max_pos][d]
  // KV8 (Q8_0): the persistent cache stored as int8 codes + a per-row scale.
  // Quantized on append, dequantized on load inside attention (into the same
  // bf16 tiles), so only the KV round-trip differs from the bf16 cache.
  std::int8_t* kv8_k = nullptr;    // [L][Hk][max_pos][d]
  std::int8_t* kv8_v = nullptr;    // [L][Hk][max_pos][d]
  float* kv8_k_scale = nullptr;    // [L][Hk][max_pos]
  float* kv8_v_scale = nullptr;    // [L][Hk][max_pos]
  bool kv8 = false;                // store the persistent cache as int8
  // KV4 (Q4_0): the persistent cache stored as two-per-byte int4 codes
  // (lower nibble = even dim, upper nibble = odd dim) + a per-row scale.
  // d/2 code bytes per (head,position) row, so half the footprint of KV8.
  // Same quantize-on-append / dequantize-on-load contract as KV8.
  std::uint8_t* kv4_k = nullptr;   // [L][Hk][max_pos][d/2]
  std::uint8_t* kv4_v = nullptr;   // [L][Hk][max_pos][d/2]
  float* kv4_k_scale = nullptr;    // [L][Hk][max_pos]
  float* kv4_v_scale = nullptr;    // [L][Hk][max_pos]
  bool kv4 = false;                // store the persistent cache as int4
  // K5:V4 (docs/kv-k5v4.md): implies kv4. K rows are 80 bytes (64 nibble bytes + a 16-byte
  // high-bit plane), V rows stay d/2. G4_KV8=5 selects it.
  bool k5 = false;
  std::uint16_t* compact_k = nullptr;  // [Hk][max_pos][d] working prefix
  std::uint16_t* compact_v = nullptr;  // [Hk][max_pos][d]
  std::uint16_t* logits_scratch = nullptr;  // [Hq][max_pos] (fallback path)
  std::uint16_t* probs_scratch = nullptr;   // [Hq][max_pos] (fallback path)
  std::uint16_t* scratch = nullptr;
  std::uint16_t* scratch_batched = nullptr;  // token-major [kMaxVerifyRows][...], batched verify forward
  int* d_pos = nullptr;     // device position of the single-position step
  // P4: device position -> physical-arena-row table ([max_pos] ints). null
  // means the contiguous identity layout (row == position); a non-null table
  // makes every append/attention kernel gather its row through d_pt so the
  // persistent cache can be a permuted (paged) arena. Set via
  // gpu_ctx_set_kv_rows; the live default stays contiguous.
  int* d_pt = nullptr;
  // Row stride of the KV cache: rows per (layer, head). max_pos for a private
  // cache; the arena's pool size when attached to a shared arena. max_pos
  // stays the logical sequence bound (rope tables, d_pt, scratch).
  int kv_stride = 0;
  // Positions [0, mapped) have a valid d_pt entry; nothing past it may be
  // forwarded. max_pos for the identity layout; set by gpu_ctx_set_kv_rows_n.
  int mapped = 0;
  // Host mirror of d_pt[0, mapped) (gpu_ctx_kv_move); empty = identity.
  std::vector<int> h_pt;
  // Attention launch bound of the single-position step (attn_split kv_hint;
  // 0 = all splits). Baked into the decode graph: graph_kv_hint is the value
  // it was captured with.
  int decode_kv_hint = 0;
  int graph_kv_hint = -1;
  GpuKvArena* kv_arena = nullptr;  // non-null: kv_* alias the arena (not owned)
  // Multi-session decode (gpu_decode_multi), owned by the step's lead context.
  MultiRows* d_multi = nullptr;      // device descriptor
  std::int32_t* d_multi_ids = nullptr;
  cudaGraphExec_t multi_graph = nullptr;
  std::vector<const void*> multi_key;  // what multi_graph was captured with
  // Verify-step graphs (gpu_forward_multi / gpu_forward_tree): one per
  // (rows, attention groups, tree, output buffers); the rows themselves are
  // read from d_multi, uploaded before every replay. exec == null: capture
  // failed for that key, run uncaptured.
  struct VerifyGraph {
    int n, ngroups;
    bool tree;
    int kv_hint;
    const void *logits, *argmax, *hidden;
    cudaGraphExec_t exec;
  };
  std::vector<VerifyGraph> verify_graphs;
  // Non-null: the prefill scratch is borrowed from this context (sessions
  // that run one at a time share one ~0.8 GiB scratch).
  GpuCtx* prefill_owner = nullptr;
  bool gqa_fusable = true;  // fused GQA fits the per-block shared memory at max_pos
  bool direct_kv = false;   // A/B: attention indexes the persistent cache
  // Split-KV attention (attention_split.cu) for decode and verify rows;
  // G4_SPLIT_ATTN=0 selects the fused one-block-per-head GQA instead.
  bool split_attn = false;
  void* attn_scratch = nullptr;
  bool owns_attn_scratch = true;  // false: a shared buffer (gpu_ctx_share_attn_scratch)

  // Tensor-core prefill scratch (allocated on first use, prefill_rows rows).
  std::uint8_t* prefill = nullptr;
  int prefill_rows = 0;

  // Captured single-position greedy decode step (see gpu_decode_greedy).
  cudaGraphExec_t decode_graph = nullptr;
  const std::int32_t* graph_tokens = nullptr;  // pointers the graph was
  const std::uint16_t* graph_logits = nullptr;  // captured with

  bool owns_tables = true;   // false: cos/sin borrowed (gpu_ctx_share_rope_tables)
  float* cos_tbl = nullptr;  // [max_pos][d/2]
  float* sin_tbl = nullptr;
  int written = 0;  // KV positions written so far

  // Persistent packed weights + scales (uploaded once via gpu_weights_load;
  // the per-step forward must not re-upload ~9.5 GB). `weights`/`scales` are
  // raw pointers into a GpuWeights object so every view helper keeps
  // reading them unchanged. The object is either context-owned
  // (gpu_weights_load on the ctx) or externally shared
  // (gpu_ctx_use_weights), recorded in owns_weights so gpu_ctx_free frees
  // it only when it owns it.
  std::uint8_t* weights = nullptr;  // [weights_bytes] packed GpuWeightsLayout (device)
  float* scales = nullptr;          // [num_layers*kGpuScalesPerLayer+1] dequant scales (HOST)
  GpuWeights* weights_obj = nullptr;  // owner of the above buffers
  bool owns_weights = false;
};

// ---------------------------------------------------------------------------
// Public API (forward_gpu_api.h), namespace granite4.
// ---------------------------------------------------------------------------
namespace {
// The persistent-KV format a context (or arena) resolves to for `model`:
// split-KV attention is the only path that reads the quantized caches, so a
// KV8/KV4 request on a shape it cannot serve falls back to bf16.
void resolve_kv_mode(const ModelConfig& model, bool* kv8, bool* kv4, bool* split, bool* k5) {
  *split = model.head_dim == 128 && model.num_attention_heads == 4 * model.num_key_value_heads;
  const char* const sa = std::getenv("G4_SPLIT_ATTN");
  if (sa != nullptr && sa[0] == '0') *split = false;
  const char* const kvfmt = std::getenv("G4_KV8");
  *kv8 = kvfmt != nullptr && kvfmt[0] == '1' && *split;
  *kv4 = kvfmt != nullptr && (kvfmt[0] == '4' || kvfmt[0] == '5') && *split;
  *k5 = kvfmt != nullptr && kvfmt[0] == '5' && *split;
}
GpuCtx* create_ctx(const ModelConfig& model, const ForwardSpec& spec, int max_positions,
                   GpuKvArena* arena);
}  // namespace
GpuCtx* gpu_ctx_create(const ModelConfig& model, const ForwardSpec& spec,
                       int max_positions) {
  return create_ctx(model, spec, max_positions, nullptr);
}
GpuCtx* gpu_ctx_create_paged(const ModelConfig& model, const ForwardSpec& spec,
                             int max_positions, GpuKvArena* arena) {
  return arena == nullptr ? nullptr : create_ctx(model, spec, max_positions, arena);
}
namespace {
GpuCtx* create_ctx(const ModelConfig& model, const ForwardSpec& spec, int max_positions,
                   GpuKvArena* arena) {
  if (max_positions <= 0 || model.num_layers == 0 || model.hidden_size == 0 ||
      model.intermediate_size == 0 || model.num_attention_heads == 0 ||
      model.num_key_value_heads == 0 || model.head_dim == 0 ||
      model.vocab_size == 0 || model.num_attention_heads < model.num_key_value_heads ||
      model.num_attention_heads % model.num_key_value_heads != 0 ||
      model.head_dim > static_cast<std::size_t>(INT_MAX) ||
      model.head_dim > static_cast<std::size_t>(granite4::kMaxHeadDim) ||
      model.hidden_size > static_cast<std::size_t>(INT_MAX) ||
      model.intermediate_size > static_cast<std::size_t>(INT_MAX) ||
      model.num_layers > static_cast<std::size_t>(INT_MAX) ||
      model.num_attention_heads > static_cast<std::size_t>(INT_MAX) ||
      model.num_key_value_heads > static_cast<std::size_t>(INT_MAX) ||
      model.vocab_size > static_cast<std::size_t>(INT_MAX) ||
      static_cast<unsigned long long>(model.num_attention_heads) * model.head_dim >
          static_cast<unsigned long long>(INT_MAX) ||
      static_cast<unsigned long long>(model.num_key_value_heads) * model.head_dim >
          static_cast<unsigned long long>(INT_MAX) ||
      !std::isfinite(spec.rope_theta) || spec.rope_theta <= 0.0)
    return nullptr;
  auto g = new GpuCtx();
  g->spec = spec;
  g->L = static_cast<int>(model.num_layers);
  g->H = static_cast<int>(model.hidden_size);
  g->I = static_cast<int>(model.intermediate_size);
  g->Hq = static_cast<int>(model.num_attention_heads);
  g->Hk = static_cast<int>(model.num_key_value_heads);
  g->d = static_cast<int>(model.head_dim);
  g->V = static_cast<int>(model.vocab_size);
  g->max_pos = max_positions;
  g->kv_stride = arena != nullptr ? arena->rows : max_positions;
  // A private cache is the identity layout (every position mapped); a context
  // on a shared arena owns no rows until the host maps some.
  g->mapped = arena != nullptr ? 0 : max_positions;
  g->kv_arena = arena;
  if (arena != nullptr && (arena->L != g->L || arena->Hk != g->Hk || arena->d != g->d ||
                           arena->rows < max_positions)) {
    std::fprintf(stderr, "granite4: KV arena does not fit this context (rows %d < max_pos %d "
                         "or shape mismatch)\n", arena->rows, max_positions);
    delete g;
    return nullptr;
  }
  const auto checked_mul = [](std::size_t a, std::size_t b, std::size_t* out) {
    if (b != 0 && a > SIZE_MAX / b) return false;
    *out = a * b;
    return true;
  };
  const auto checked_add = [](std::size_t a, std::size_t b, std::size_t* out) {
    if (a > SIZE_MAX - b) return false;
    *out = a + b;
    return true;
  };
  std::size_t kv_rows = 0;
  std::size_t compact_elems = 0;
  std::size_t kv8_scale_elems = 0;
  std::size_t scratch_elems = 0;
  std::size_t term = 0;
  if (!checked_mul(static_cast<std::size_t>(g->L), g->Hk, &term) ||
      !checked_mul(term, static_cast<std::size_t>(max_positions), &kv_rows) ||
      !checked_mul(kv_rows, static_cast<std::size_t>(g->d), &term) ||
      !checked_mul(static_cast<std::size_t>(g->Hk), static_cast<std::size_t>(max_positions), &term) ||
      !checked_mul(term, static_cast<std::size_t>(g->d), &compact_elems) ||
      !checked_mul(static_cast<std::size_t>(g->L), g->Hk, &term) ||
      !checked_mul(term, static_cast<std::size_t>(max_positions), &kv8_scale_elems)) {
    delete g;
    return nullptr;
  }
  // Scratch: hidden(H) + normed(H) + normed2(H) + qf(Hq*d) + k_new(Hk*d)
  //          + v_new(Hk*d) + attn_out(Hq*d) + o_out(H) + gate_out(I)
  //          + ffn_out(H) + qf_rot(Hq*d) + k_new_rot(Hk*d)
  if (!checked_mul(5, static_cast<std::size_t>(g->H), &scratch_elems) ||
      !checked_mul(static_cast<std::size_t>(g->Hq), static_cast<std::size_t>(g->d), &term) ||
      !checked_mul(term, 2, &term) || !checked_add(scratch_elems, term, &scratch_elems) ||
      !checked_mul(static_cast<std::size_t>(g->Hk), static_cast<std::size_t>(g->d), &term) ||
      !checked_mul(term, 2, &term) || !checked_add(scratch_elems, term, &scratch_elems) ||
      !checked_add(scratch_elems, static_cast<std::size_t>(g->I), &scratch_elems) ||
      !checked_add(static_cast<std::size_t>(g->Hq), static_cast<std::size_t>(g->Hk), &term) ||
      !checked_mul(term, static_cast<std::size_t>(g->d), &term) ||
      !checked_add(scratch_elems, term, &scratch_elems)) {
    delete g;
    return nullptr;
  }

  // Batched verify scratch: token-major [rows][...] for rows <= kMaxVerifyRows.
  // Per row: hidden(H) + normed(H) + normed2(H) + qf(Hq*d) + k_new(Hk*d)
  //          + v_new(Hk*d) + qf_rot(Hq*d) + k_new_rot(Hk*d) + attn_out(Hq*d)
  //          + gate_out(I) = 3*H + 3*(Hq*d) + 3*(Hk*d) + I.
  std::size_t scratch_batched_elems = 0;
  if (!checked_mul(static_cast<std::size_t>(g->H), 3, &term) ||
      !checked_add(term, static_cast<std::size_t>(g->I), &term) ||
      !checked_mul(static_cast<std::size_t>(g->Hq), static_cast<std::size_t>(g->d), &scratch_batched_elems) ||
      !checked_mul(scratch_batched_elems, 3, &scratch_batched_elems) ||
      !checked_add(term, scratch_batched_elems, &term) ||
      !checked_mul(static_cast<std::size_t>(g->Hk), static_cast<std::size_t>(g->d), &scratch_batched_elems) ||
      !checked_mul(scratch_batched_elems, 3, &scratch_batched_elems) ||
      !checked_add(term, scratch_batched_elems, &term) ||
      !checked_mul(term, kMaxVerifyRows, &scratch_batched_elems)) {
    delete g;
    return nullptr;
  }

  // KV8 (Q8_0): store the persistent cache as int8 codes + a per-row float
  // scale (quantized on append, dequantized on load in attention). Off by
  // default so the bf16 path is untouched.
  // G4_KV8 selects the persistent-KV format: "1" = int8 (KV8/Q8_0), "4" =
  // int4 (KV4/Q4_0), anything else (unset / "0") = bf16. Both quantized
  // formats store codes + a per-row float scale.
  const char* const kvfmt = std::getenv("G4_KV8");
  g->kv8 = kvfmt != nullptr && kvfmt[0] == '1';
  g->kv4 = kvfmt != nullptr && (kvfmt[0] == '4' || kvfmt[0] == '5');
  g->k5 = kvfmt != nullptr && kvfmt[0] == '5';
  // Split-KV attention is the only int8 dequant-on-load path wired (decode,
  // verify and prefill); the fused-GQA variants read the bf16 cache, which is
  // not allocated under KV8. Resolve split_attn before allocating so a kv8
  // config that cannot use it falls back to bf16 (or fails, see dispatch).
  g->split_attn = g->d == 128 && g->Hq == 4 * g->Hk;
  {
    const char* sa = std::getenv("G4_SPLIT_ATTN");
    if (sa != nullptr && sa[0] == '0') g->split_attn = false;
  }
  if (g->kv8 && !g->split_attn)
    std::fprintf(stderr, "granite4: G4_KV8=1 needs split-KV attention "
                         "(d==128, Hq==4*Hk); falling back to bf16 cache\n");
  if (g->kv4 && !g->split_attn)
    std::fprintf(stderr, "granite4: G4_KV8=4 needs split-KV attention "
                         "(d==128, Hq==4*Hk); falling back to bf16 cache\n");
  g->kv8 = g->kv8 && g->split_attn;
  g->kv4 = g->kv4 && g->split_attn;
  g->k5 = g->k5 && g->kv4;
  if (arena != nullptr) {
    // The arena fixes the format; a context on it needs the split-KV path
    // (the compact-prefix fallback indexes by position, not by arena row).
    g->kv8 = arena->kv8;
    g->kv4 = arena->kv4;
    g->k5 = arena->k5;
    if (!g->split_attn) {
      std::fprintf(stderr, "granite4: a shared KV arena needs split-KV attention "
                           "(d==128, Hq==4*Hk, G4_SPLIT_ATTN != 0)\n");
      delete g;
      return nullptr;
    }
  }
  std::size_t kv_bytes = 0;
  std::size_t kv_k_bytes = 0;  // K buffer: wider than V under K5 (80-byte rows)
  std::size_t kv8_scale_bytes = 0;
  std::size_t compact_bytes = 0;
  std::size_t token_scratch_elems = 0;
  std::size_t token_scratch_bytes = 0;
  std::size_t scratch_batched_bytes = 0;
  // Persistent-cache bytes per (head,position) row: bf16 = d*2, int8 (KV8) =
  // d, int4 (KV4) = d/2 (two 4-bit codes pack into one byte). kv_rows is
  // L*Hk*max_pos (the [L][Hk][max_pos] row count of the pool).
  const std::size_t kv_row_bytes =
      g->kv4 ? static_cast<std::size_t>(g->d) / 2
             : (g->kv8 ? static_cast<std::size_t>(g->d)
                       : static_cast<std::size_t>(g->d) * sizeof(std::uint16_t));
  if (!checked_mul(kv_rows, kv_row_bytes, &kv_bytes) ||
      !checked_mul(kv_rows, g->k5 ? static_cast<std::size_t>(dev::kK5RowBytes) : kv_row_bytes,
                   &kv_k_bytes) ||
      !checked_mul(kv8_scale_elems, sizeof(float), &kv8_scale_bytes) ||
      !checked_mul(compact_elems, sizeof(std::uint16_t), &compact_bytes) ||
      !checked_mul(static_cast<std::size_t>(g->Hq),
                   static_cast<std::size_t>(max_positions), &token_scratch_elems) ||
      !checked_mul(token_scratch_elems, sizeof(std::uint16_t), &token_scratch_bytes) ||
      !checked_mul(scratch_elems, sizeof(std::uint16_t), &term) ||
      !checked_mul(scratch_batched_elems, sizeof(std::uint16_t),
                   &scratch_batched_bytes)) {
    delete g;
    return nullptr;
  }
  cudaError_t e;
  if (arena != nullptr) {
    // Shared arena: alias its buffers (the arena owns them). No private KV,
    // and no compact-prefix scratch - the arena path is split-KV only.
    e = cudaSuccess;
    g->kv_k = arena->kv_k;
    g->kv_v = arena->kv_v;
    g->kv8_k = arena->kv8_k;
    g->kv8_v = arena->kv8_v;
    g->kv8_k_scale = arena->kv8_k_scale;
    g->kv8_v_scale = arena->kv8_v_scale;
    g->kv4_k = arena->kv4_k;
    g->kv4_v = arena->kv4_v;
    g->kv4_k_scale = arena->kv4_k_scale;
    g->kv4_v_scale = arena->kv4_v_scale;
  } else if (g->kv8) {
    // KV8: int8 codes + a per-row float scale; no bf16 persistent cache and no
    // compact-prefix scratch (both left null).
    e = cudaMalloc(&g->kv8_k, kv_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&g->kv8_v, kv_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&g->kv8_k_scale, kv8_scale_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&g->kv8_v_scale, kv8_scale_bytes);
  } else if (g->kv4) {
    // KV4: int4 codes (d/2 bytes/row) + a per-row float scale; no bf16
    // persistent cache and no compact-prefix scratch (both left null).
    e = cudaMalloc(&g->kv4_k, kv_k_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&g->kv4_v, kv_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&g->kv4_k_scale, kv8_scale_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&g->kv4_v_scale, kv8_scale_bytes);
  } else {
    e = cudaMalloc(&g->kv_k, kv_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&g->kv_v, kv_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&g->compact_k, compact_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&g->compact_v, compact_bytes);
  }
  if (e == cudaSuccess) e = cudaMalloc(&g->logits_scratch, token_scratch_bytes);
  if (e == cudaSuccess) e = cudaMalloc(&g->probs_scratch, token_scratch_bytes);
  if (e == cudaSuccess) e = cudaMalloc(&g->scratch, term);
  if (e == cudaSuccess) e = cudaMalloc(&g->scratch_batched, scratch_batched_bytes);
  if (e == cudaSuccess) e = cudaMalloc(&g->d_pos, sizeof(int));
  // P4: arena row table, identity at create time (row == position); the
  // device address is stable for the lifetime of the context, so a captured
  // decode graph always sees the current table contents.
  if (e == cudaSuccess)
    e = cudaMalloc(&g->d_pt, sizeof(int) * static_cast<std::size_t>(max_positions));
  if (e == cudaSuccess && g->d_pt != nullptr) {
    std::vector<int> ident(static_cast<std::size_t>(max_positions));
    for (std::size_t i = 0; i < ident.size(); ++i) ident[i] = static_cast<int>(i);
    e = cudaMemcpy(g->d_pt, ident.data(),
                   sizeof(int) * ident.size(), cudaMemcpyHostToDevice);
  }
  if (e == cudaSuccess && g->split_attn)
    e = cudaMalloc(&g->attn_scratch, attn_split_scratch_bytes(g->Hq, kMaxVerifyRows, max_positions));
  // Fused GQA keeps [q row + logits + probs (+ exp terms)] in shared memory;
  // past the per-block opt-in limit the 3-kernel scratch path runs.
  g->gqa_fusable = granite4_gqa_fused_smem_bytes(g->d, max_positions) <=
                   static_cast<std::size_t>(granite4_gqa_fused_smem_limit());
  // Direct-cache GQA (skip the per-step prefix gather) is an A/B switch.
  {
    const char* dkv = std::getenv("G4_DIRECT_KV");
    g->direct_kv = dkv == nullptr || dkv[0] == '1';
  }
  if (e == cudaSuccess) {
    float* c = nullptr;
    float* s = nullptr;
    if (granite4_rope_tables_build(spec.rope_theta, g->d, max_positions, &c, &s) != 0)
      e = cudaErrorInvalidValue;
    else {
      g->cos_tbl = c;
      g->sin_tbl = s;
    }
  }
  if (e != cudaSuccess) {
    gpu_ctx_free(g);
    return nullptr;
  }
  g->written = 0;
  return g;
}
}  // namespace

// Free the persistent packed weights/scales if loaded (idempotent).
void gpu_weights_free(GpuCtx* ctx);

void gpu_ctx_free(GpuCtx* ctx) {
  if (ctx == nullptr) return;
  if (ctx->kv_arena == nullptr) {  // an arena owns the KV it lent out
    cudaFree(ctx->kv_k);
    cudaFree(ctx->kv_v);
    cudaFree(ctx->kv8_k);
    cudaFree(ctx->kv8_v);
    cudaFree(ctx->kv8_k_scale);
    cudaFree(ctx->kv8_v_scale);
    cudaFree(ctx->kv4_k);
    cudaFree(ctx->kv4_v);
    cudaFree(ctx->kv4_k_scale);
    cudaFree(ctx->kv4_v_scale);
  }
  cudaFree(ctx->compact_k);
  cudaFree(ctx->compact_v);
  cudaFree(ctx->logits_scratch);
  cudaFree(ctx->probs_scratch);
  cudaFree(ctx->scratch);
  cudaFree(ctx->scratch_batched);
  cudaFree(ctx->d_pos);
  cudaFree(ctx->d_pt);
  if (ctx->owns_attn_scratch) cudaFree(ctx->attn_scratch);
  if (ctx->prefill_owner == nullptr) cudaFree(ctx->prefill);
  cudaFree(ctx->d_multi);
  cudaFree(ctx->d_multi_ids);
  if (ctx->multi_graph != nullptr) cudaGraphExecDestroy(ctx->multi_graph);
  for (auto& vg : ctx->verify_graphs)
    if (vg.exec != nullptr) cudaGraphExecDestroy(vg.exec);
  if (ctx->decode_graph != nullptr) cudaGraphExecDestroy(ctx->decode_graph);
  if (ctx->owns_tables) {
    cudaFree(ctx->cos_tbl);
    cudaFree(ctx->sin_tbl);
  }
  if (ctx->owns_weights && ctx->weights_obj != nullptr)
    gpu_weights_free_obj(ctx->weights_obj);
  ctx->weights_obj = nullptr;
  ctx->weights = nullptr;
  ctx->scales = nullptr;
  ctx->owns_weights = false;
  delete ctx;
}

namespace {

// Multi-token verify GEMVs (verify_gemv.cu): stream each FP8 weight row once
// while accumulating up to kMaxVerifyRows activation rows; each row is
// bit-identical to its single-token decode twin. Declared here because it is
// a standalone TU linked into the same library (no shared header).
extern "C" int granite4_verify_skinny_enabled();
extern "C" int granite4_verify_gemv(const std::uint16_t* d_a,
                                    const std::uint8_t* d_b, float scale,
                                    int tokens, int rows, int k,
                                    std::uint16_t* d_c);
extern "C" int granite4_verify_gemv_resid(const std::uint16_t* d_a, const std::uint8_t* d_b,
                                          float scale, const std::uint16_t* d_residual,
                                          float residual_scale, int tokens, int rows, int k,
                                          std::uint16_t* d_out);
extern "C" int granite4_verify_qkv(const std::uint16_t* d_a, const std::uint8_t* d_wq,
                                   const std::uint8_t* d_wk, const std::uint8_t* d_wv,
                                   float sq, float sk, float sv, int tokens, int nq, int nk,
                                   int nv, int k, std::uint16_t* d_q, std::uint16_t* d_k,
                                   std::uint16_t* d_v);
extern "C" int granite4_verify_silu(const std::uint8_t* d_wg, const std::uint8_t* d_wu,
                                    const std::uint16_t* d_x, float sg, float su, int n,
                                    int k, int tokens, std::uint16_t* d_out);
extern "C" int granite4_kernel_rope_at_pos_batched(const std::uint16_t* d_x,
                                                   const float* d_cos, const float* d_sin,
                                                   int rows, int heads, int d,
                                                   std::uint16_t* d_out);

bool env_enabled(const char* name) {
  const char* v = std::getenv(name);
  return v == nullptr || v[0] != '0';
}

// Attention reads the persistent [Hk][max_pos][d] cache in place (split-KV
// attention has no length limit; fused GQA needs its row in shared memory).
bool direct_path(const GpuCtx* g) {
  return g->direct_kv && (g->split_attn || g->gqa_fusable);
}

// Device views of one layer's packed weights and its KV cache slice.
struct LayerView {
  const std::uint16_t* attn_norm;
  const std::uint16_t* ffn_norm;
  const std::uint8_t *wq, *wk, *wv, *wo, *wg, *wu, *wd;
  const float* sc;  // dequant scales: q k v o gate up down
  std::uint16_t* kv_k;
  std::uint16_t* kv_v;
  // KV8 (Q8_0): int8 persistent cache + per-row scales (null unless g->kv8).
  // The scales are written by the append kernels and read by the attention
  // kernels, hence non-const (matching the GpuCtx buffers).
  std::int8_t* kv8_k;
  std::int8_t* kv8_v;
  float* kv8_k_scale;
  float* kv8_v_scale;
  bool kv8;
  // KV4 (Q4_0): int4 persistent cache (d/2 code bytes/row) + per-row scales
  // (null unless g->kv4). Same write-on-append / read-on-load contract as KV8.
  std::uint8_t* kv4_k;
  std::uint8_t* kv4_v;
  float* kv4_k_scale;
  float* kv4_v_scale;
  bool kv4;
  bool k5;  // K5:V4: kv4_k rows are kK5RowBytes
};

LayerView layer_view(const GpuCtx* g, int layer) {
  const GpuWeightsLayout lay{static_cast<std::size_t>(g->H), static_cast<std::size_t>(g->I),
                             static_cast<std::size_t>(g->V), static_cast<std::size_t>(g->L),
                             static_cast<std::size_t>(g->Hq), static_cast<std::size_t>(g->Hk),
                             static_cast<std::size_t>(g->d)};
  const std::uint8_t* const b =
      g->weights + lay.embed_bytes() + static_cast<std::size_t>(layer) * lay.layer_bytes();
  const std::size_t kv = static_cast<std::size_t>(layer) * g->Hk * g->kv_stride * g->d;
  const std::size_t kv4 = static_cast<std::size_t>(layer) * g->Hk * g->kv_stride * (g->d / 2);
  const std::size_t kv4k = g->k5 ? static_cast<std::size_t>(layer) * g->Hk * g->kv_stride * dev::kK5RowBytes : kv4;
  const std::size_t kv8 = static_cast<std::size_t>(layer) * g->Hk * g->kv_stride;
  LayerView v;
  v.attn_norm = reinterpret_cast<const std::uint16_t*>(b + lay.off_attn_norm());
  v.ffn_norm = reinterpret_cast<const std::uint16_t*>(b + lay.off_ffn_norm());
  v.wq = b + lay.off_q();
  v.wk = b + lay.off_k();
  v.wv = b + lay.off_v();
  v.wo = b + lay.off_o();
  v.wg = b + lay.off_gate();
  v.wu = b + lay.off_up();
  v.wd = b + lay.off_down();
  v.sc = g->scales + static_cast<std::size_t>(layer) * kGpuScalesPerLayer;
  v.kv_k = g->kv_k + kv;
  v.kv_v = g->kv_v + kv;
  v.kv8 = g->kv8;
  v.kv8_k = g->kv8 ? g->kv8_k + kv : nullptr;
  v.kv8_v = g->kv8 ? g->kv8_v + kv : nullptr;
  v.kv8_k_scale = g->kv8 ? g->kv8_k_scale + kv8 : nullptr;
  v.kv8_v_scale = g->kv8 ? g->kv8_v_scale + kv8 : nullptr;
  v.kv4 = g->kv4;
  v.k5 = g->k5;
  v.kv4_k = g->kv4 ? g->kv4_k + kv4k : nullptr;
  v.kv4_v = g->kv4 ? g->kv4_v + kv4 : nullptr;
  v.kv4_k_scale = g->kv4 ? g->kv4_k_scale + kv8 : nullptr;
  v.kv4_v_scale = g->kv4 ? g->kv4_v_scale + kv8 : nullptr;
  return v;
}

struct HeadView {
  const std::uint16_t* embed;
  const std::uint16_t* final_norm;
  const std::uint8_t* lm_head;
  float lm_scale;  // dequant scale * logits_scaling
};

HeadView head_view(const GpuCtx* g) {
  const GpuWeightsLayout lay{static_cast<std::size_t>(g->H), static_cast<std::size_t>(g->I),
                             static_cast<std::size_t>(g->V), static_cast<std::size_t>(g->L),
                             static_cast<std::size_t>(g->Hq), static_cast<std::size_t>(g->Hk),
                             static_cast<std::size_t>(g->d)};
  HeadView h;
  // The embedding is the blob's first bytes; with a host prefix it lives in mapped host memory.
  h.embed = reinterpret_cast<const std::uint16_t*>(
      g->weights_obj != nullptr && g->weights_obj->prefix_bytes >= lay.embed_bytes()
          ? g->weights_obj->prefix_dev
          : g->weights);
  h.final_norm = reinterpret_cast<const std::uint16_t*>(g->weights + lay.final_norm_off());
  h.lm_head = g->weights + lay.lm_head_off();
  h.lm_scale = g->scales[static_cast<std::size_t>(g->L) * kGpuScalesPerLayer] *
               g->spec.logits_scaling;
  return h;
}

// G4_TIMESTEP=2: per-bucket and per-GEMV device time of one position,
// summed over layers, plus host wall time of the launch+sync span.
class StepProbe {
 public:
  enum Bucket { kEmbed, kAttnGemm, kAttnAttn, kAttnOut, kFfnGemm, kFfnOut, kLm, kBuckets };
  enum Gemv { kQkv, kO, kGateUp, kDown, kLmHead, kGemvs };

  bool init(int layers) {
    layers_ = layers;
    ev_.resize(static_cast<std::size_t>(int{kBuckets} + int{kGemvs}) * layers * 2);
    for (auto& e : ev_)
      if (cudaEventCreate(&e) != cudaSuccess) return false;
    wall_ = std::chrono::steady_clock::now();
    return true;
  }
  ~StepProbe() {
    for (auto& e : ev_)
      if (e != nullptr) cudaEventDestroy(e);
  }
  void bucket(int b, int layer, int which) { mark(b, layer, which); }
  void gemv(int gv, int layer, int which) { mark(kBuckets + gv, layer, which); }

  // Prints one G4_BUCKET line (synchronizes on the last recorded event).
  void print(int end, int start, float total_ms) {
    cudaEventSynchronize(ev_[index(kLm, 0, 1)]);
    const double wall = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - wall_)
                            .count();
    std::fprintf(stderr, "G4_BUCKET end=%d start=%d gpu=%.2fms wall=%.2fms total=%.2fms ",
                 end, start, total_ms, wall, total_ms);
    static const char* const names[kBuckets] = {"embed", "attn_g", "attn_a", "attn_o",
                                                "ffn_g", "ffn_o",  "lm"};
    for (int b = 0; b < kBuckets; ++b)
      std::fprintf(stderr, "%s=%.2f ", names[b],
                   sum(b, (b == kEmbed || b == kLm) ? 1 : layers_));
    static const char* const gnames[kGemvs] = {"qkv", "o", "gateup", "down", "lm"};
    for (int gv = 0; gv < kGemvs; ++gv)
      std::fprintf(stderr, "g%s=%.2f ", gnames[gv],
                   sum(kBuckets + gv, gv == kLmHead ? 1 : layers_));
    std::fprintf(stderr, "\n");
  }

 private:
  std::size_t index(int slot, int layer, int which) const {
    return (static_cast<std::size_t>(slot) * layers_ + layer) * 2 + which;
  }
  void mark(int slot, int layer, int which) {
    if (ev_.empty()) return;
    cudaEventRecord(ev_[index(slot, layer, which)]);
  }
  float sum(int slot, int n) const {
    float total = 0.0f;
    for (int i = 0; i < n; ++i) {
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, ev_[index(slot, i, 0)], ev_[index(slot, i, 1)]);
      total += ms;
    }
    return total;
  }

  int layers_ = 0;
  std::vector<cudaEvent_t> ev_;
  std::chrono::steady_clock::time_point wall_;
};

// G4_TIMESTEP=1: device time of one forward call.
class CallTimer {
 public:
  explicit CallTimer(bool on) {
    if (on && cudaEventCreate(&e0_) == cudaSuccess && cudaEventCreate(&e1_) == cudaSuccess)
      cudaEventRecord(e0_);
  }
  ~CallTimer() {
    if (e0_ != nullptr) cudaEventDestroy(e0_);
    if (e1_ != nullptr) cudaEventDestroy(e1_);
  }
  bool on() const { return e1_ != nullptr; }
  float stop() {
    if (!on()) return 0.0f;
    cudaEventRecord(e1_);
    cudaEventSynchronize(e1_);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0_, e1_);
    return ms;
  }

 private:
  cudaEvent_t e0_ = nullptr, e1_ = nullptr;
};

// Where the logits/argmax of position t go (nullptr: this row is not
// requested, so the final norm and lm_head are skipped for it).
struct RowOut {
  std::uint16_t* logits;
  std::int32_t* argmax;
  std::uint16_t* hidden;  // final-normed hidden state (GpuForwardOut::d_hidden)
};

int hidden_from(const GpuForwardOut& out) {
  return out.hidden_from >= 0 ? out.hidden_from : out.logits_from;
}

// First row that needs the final norm (end: none).
int first_out_row(const GpuForwardOut& out, int end) {
  int first = end;
  if (out.d_logits != nullptr) first = std::min(first, out.logits_from);
  if (out.d_hidden != nullptr) first = std::min(first, hidden_from(out));
  return first;
}

// Copy chunk rows [c0, c0 + M) of the residual stream that fall in
// [hidden_from, hidden_from + feat_rows) into feature slot k.
int copy_feat_rows(const GpuForwardOut& out, int k, int c0, int M, const std::uint16_t* src,
                   int H) {
  const int h0 = hidden_from(out);
  const int a = std::max(c0, h0), b = std::min(c0 + M, h0 + out.feat_rows);
  if (b <= a) return 0;
  std::uint16_t* dst = out.d_layer_feat +
                       (static_cast<std::size_t>(k) * out.feat_rows + (a - h0)) * H;
  return cudaMemcpyAsync(dst, src + static_cast<std::size_t>(a - c0) * H,
                         static_cast<std::size_t>(b - a) * H * 2, cudaMemcpyDeviceToDevice,
                         cudaStreamPerThread) == cudaSuccess ? 0 : -1;
}

bool wants_rows(const GpuForwardOut& out) {
  return out.d_logits != nullptr || out.d_hidden != nullptr;
}

RowOut row_out(const GpuForwardOut& out, int t, int V, int H) {
  RowOut ro{nullptr, nullptr, nullptr};
  if (out.d_logits != nullptr && t >= out.logits_from) {
    const std::size_t r = static_cast<std::size_t>(t - out.logits_from);
    ro.logits = out.d_logits + r * V;
    ro.argmax = out.d_argmax != nullptr ? out.d_argmax + r : nullptr;
  }
  if (out.d_hidden != nullptr && t >= hidden_from(out))
    ro.hidden = out.d_hidden + static_cast<std::size_t>(t - hidden_from(out)) * H;
  return ro;
}

// After the final norm of rows [first, end) into `normed` ([end - first][H]):
// copy the requested hidden rows out, then the lm_head (+ argmax) over the
// requested logits rows (verify GEMV up to kMaxVerifyRows rows, else the
// tensor-core GEMM).
int emit_rows(const GpuForwardOut& out, int first, int end, const std::uint16_t* normed,
              int H, int V, const std::uint8_t* lm_head, float lm_scale);

// ---------------------------------------------------------------------------
// Single position *g->d_pos (= t_host). Every kernel of the direct-KV path
// reads the position from device memory, so this exact launch sequence is
// what gpu_decode_greedy captures into a CUDA graph. t_host only drives the
// compact-prefix fallback (G4_DIRECT_KV=0 or past the fused-GQA limit),
// which is never captured.
//
// logits == nullptr skips the final norm and lm_head. chain_tokens != nullptr
// (decode chaining) writes the greedy token to chain_tokens[*d_pos + 1] and
// advances *d_pos; otherwise argmax (optional) receives it.
// ---------------------------------------------------------------------------
int forward_position(GpuCtx* g, const std::int32_t* d_tokens, int t_host,
                     std::uint16_t* logits, std::int32_t* argmax,
                     std::int32_t* chain_tokens, StepProbe* probe,
                     std::uint16_t* hidden = nullptr) {
  const int L = g->L, H = g->H, I = g->I, Hq = g->Hq, Hk = g->Hk, d = g->d, V = g->V;
  const int max_pos = g->max_pos;
  const int kv_stride = g->kv_stride;  // arena row stride (== max_pos when private)
  const float rms_eps = g->spec.rms_norm_eps;
  const float att_scale = g->spec.attention_multiplier;
  const float resid_scale = g->spec.residual_multiplier;
  const bool direct = direct_path(g);
  const HeadView hv = head_view(g);
  const bool skinny = granite4_verify_skinny_enabled() != 0;
  auto bucket = [&](int b, int layer, int which) {
    if (probe != nullptr) probe->bucket(b, layer, which);
  };
  auto gemv = [&](int gv, int layer, int which) {
    if (probe != nullptr) probe->gemv(gv, layer, which);
  };

  std::uint16_t* const d_hidden = g->scratch;
  std::uint16_t* const d_normed = d_hidden + H;
  std::uint16_t* const d_normed2 = d_normed + H;
  std::uint16_t* const d_qf = d_normed2 + H;
  std::uint16_t* const d_k_new = d_qf + Hq * d;
  std::uint16_t* const d_v_new = d_k_new + Hk * d;
  std::uint16_t* const d_attn_out = d_v_new + Hk * d;
  std::uint16_t* const d_gate_out = d_attn_out + Hq * d;
  // RoPE is not in-place safe (a thread reads its partner element while the
  // partner writes it), so rotate into separate scratch.
  std::uint16_t* const d_qf_rot = d_gate_out + I;
  std::uint16_t* const d_k_new_rot = d_qf_rot + Hq * d;

  bucket(StepProbe::kEmbed, 0, 0);
  if (H % 8 == 0)
    embed_v8_kernel<<<(H / 8 + 255) / 256, 256>>>(d_tokens, g->d_pos, hv.embed,
                                                  g->spec.embedding_multiplier, d_hidden, H);
  else
  embed_kernel<<<(H + 255) / 256, 256>>>(d_tokens, g->d_pos, hv.embed,
                                         g->spec.embedding_multiplier, d_hidden, H);
  G4_CUDA_CHECK(cudaGetLastError());
  bucket(StepProbe::kEmbed, 0, 1);

  const int qkv_rows = (Hq + 2 * Hk) * d;
  for (int layer = 0; layer < L; ++layer) {
    const LayerView lw = layer_view(g, layer);

    // ---- attention block (causal over positions 0..t) ----
    bucket(StepProbe::kAttnGemm, layer, 0);
    if (granite4_kernel_rmsnorm(d_hidden, lw.attn_norm, rms_eps, 1, H, d_normed) != 0)
      return -1;
    gemv(StepProbe::kQkv, layer, 0);
    if (skinny) {
      if (granite4_verify_qkv(d_normed, lw.wq, lw.wk, lw.wv, lw.sc[0], lw.sc[1], lw.sc[2], 1,
                              Hq * d, Hk * d, Hk * d, H, d_qf, d_k_new, d_v_new) != 0)
        return -1;
    } else {
      row_gemm_dequant_qkv_kernel<<<qkv_rows, kRowGemvThreads>>>(
          d_normed, lw.wq, lw.wk, lw.wv, lw.sc[0], lw.sc[1], lw.sc[2], Hq * d, Hk * d,
          Hk * d, H, d_qf, d_k_new, d_v_new);
    }
    G4_CUDA_CHECK(cudaGetLastError());
    gemv(StepProbe::kQkv, layer, 1);
    bucket(StepProbe::kAttnGemm, layer, 1);

    bucket(StepProbe::kAttnAttn, layer, 0);
    rope_at_pos_qk_kernel<<<(qkv_rows - Hk * d + 255) / 256, 256>>>(
        d_qf, d_k_new, g->cos_tbl, g->sin_tbl, g->d_pos, Hq, Hk, d, d_qf_rot,
        d_k_new_rot);
    G4_CUDA_CHECK(cudaGetLastError());
    const int kv_len = t_host + 1;
    if (g->kv4 && g->k5) {
      kv_append_k5v4_kernel<<<Hk, kKvAppendInt4Threads>>>(
          d_k_new_rot, d_v_new, lw.kv4_k, lw.kv4_v, lw.kv4_k_scale, lw.kv4_v_scale,
          g->d_pos, kv_stride, Hk, d, g->d_pt);
    } else if (g->kv4) {
      kv_append_int4_kernel<<<Hk, kKvAppendInt4Threads>>>(
          d_k_new_rot, d_v_new, lw.kv4_k, lw.kv4_v, lw.kv4_k_scale, lw.kv4_v_scale,
          g->d_pos, kv_stride, Hk, d, g->d_pt);
    } else if (g->kv8) {
      kv_append_int8_kernel<<<Hk, kKvAppendInt8Threads>>>(
          d_k_new_rot, d_v_new, lw.kv8_k, lw.kv8_v, lw.kv8_k_scale, lw.kv8_v_scale,
          g->d_pos, kv_stride, Hk, d, g->d_pt);
    } else if (direct) {
      kv_append_kernel<<<(Hk * d + 255) / 256, 256>>>(d_k_new_rot, d_v_new, lw.kv_k,
                                                      lw.kv_v, g->d_pos, kv_stride, Hk, d,
                                                      g->d_pt);
    } else {
      kv_append_compact_kernel<<<(Hk * d + 255) / 256, 256>>>(
          d_k_new_rot, d_v_new, lw.kv_k, lw.kv_v, g->compact_k, g->compact_v, kv_len,
          t_host, max_pos, Hk, d, g->d_pt);
    }
    G4_CUDA_CHECK(cudaGetLastError());
    bucket(StepProbe::kAttnAttn, layer, 1);

    bucket(StepProbe::kAttnOut, layer, 0);
    if (g->kv4) {
      // KV4: the persistent cache is int4, so only the split-KV attention
      // (int4 dequant-on-load) is valid here - the fused-GQA variants read
      // the (unallocated) bf16 cache.
      if (!g->split_attn) return -1;
      if (attn_split(d_qf_rot, nullptr, nullptr, att_scale, Hq, Hk, d, 0, g->d_pos, 1,
                     kv_stride, g->attn_scratch, d_attn_out, nullptr, nullptr,
                     lw.kv4_k_scale, lw.kv4_v_scale, false, lw.kv4_k, lw.kv4_v,
                     true, g->d_pt, max_pos, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
                     g->decode_kv_hint, g->k5) != 0)
        return -1;
    } else if (g->kv8) {
      // KV8: the persistent cache is int8, so only the split-KV attention
      // (int8 dequant-on-load) is valid here - the fused-GQA variants read
      // the (unallocated) bf16 cache.
      if (!g->split_attn) return -1;
      if (attn_split(d_qf_rot, nullptr, nullptr, att_scale, Hq, Hk, d, 0, g->d_pos, 1,
                     kv_stride, g->attn_scratch, d_attn_out, lw.kv8_k, lw.kv8_v,
                     lw.kv8_k_scale, lw.kv8_v_scale, true, nullptr, nullptr,
                     false, g->d_pt, max_pos, nullptr, nullptr, nullptr, 0, nullptr, nullptr,
                     g->decode_kv_hint) != 0)
        return -1;
    } else if (direct && g->split_attn) {
      if (attn_split(d_qf_rot, lw.kv_k, lw.kv_v, att_scale, Hq, Hk, d, 0, g->d_pos, 1,
                     kv_stride, g->attn_scratch, d_attn_out, nullptr, nullptr,
                     nullptr, nullptr, false, nullptr, nullptr, false, g->d_pt, max_pos,
                     nullptr, nullptr, nullptr, 0, nullptr, nullptr, g->decode_kv_hint) != 0)
        return -1;
    } else if (direct) {
      // kv_len = *d_pos + 1 on the device; max_pos bounds the shared memory.
      if (granite4_kernel_gqa_fused_pos(d_qf_rot, lw.kv_k, lw.kv_v, att_scale, Hq, Hk, d,
                                        max_pos, kv_stride, g->d_pos, d_attn_out,
                                         g->d_pt) != 0)
        return -1;
    } else if (g->gqa_fusable) {
      if (granite4_kernel_gqa_fused(d_qf_rot, g->compact_k, g->compact_v, att_scale, Hq,
                                    Hk, d, kv_len, kv_len, d_attn_out) != 0)
        return -1;
    } else {
      // Very long contexts: the classic three-kernel path over global
      // scratch (the fused row exceeds the shared-memory limit).
      if (granite4_kernel_gqa_logits(d_qf_rot, g->compact_k, att_scale, Hq, Hk, d, kv_len,
                                     g->logits_scratch) != 0 ||
          granite4_kernel_softmax(g->logits_scratch, 1.0f, Hq, kv_len,
                                  g->probs_scratch) != 0 ||
          granite4_kernel_gqa_value(g->probs_scratch, g->compact_v, Hq, Hk, d, kv_len,
                                    d_attn_out) != 0)
        return -1;
    }
    gemv(StepProbe::kO, layer, 0);
    if (skinny) {
      if (granite4_verify_gemv_resid(d_attn_out, lw.wo, lw.sc[3], d_hidden, resid_scale, 1, H,
                                     H, d_hidden) != 0)
        return -1;
    } else {
      row_gemm_dequant_resid_kernel<<<H, kRowGemvThreads>>>(d_attn_out, lw.wo, lw.sc[3],
                                                            d_hidden, resid_scale, H, H,
                                                            d_hidden);
    }
    G4_CUDA_CHECK(cudaGetLastError());
    gemv(StepProbe::kO, layer, 1);
    bucket(StepProbe::kAttnOut, layer, 1);

    // ---- FFN block ----
    bucket(StepProbe::kFfnGemm, layer, 0);
    if (granite4_kernel_rmsnorm(d_hidden, lw.ffn_norm, rms_eps, 1, H, d_normed2) != 0)
      return -1;
    gemv(StepProbe::kGateUp, layer, 0);
    if ((skinny ? granite4_verify_silu(lw.wg, lw.wu, d_normed2, lw.sc[4], lw.sc[5], I, H, 1,
                                       d_gate_out)
                : granite4_kernel_silu_gate_up(lw.wg, lw.wu, d_normed2, lw.sc[4], lw.sc[5], I,
                                               H, d_gate_out)) != 0)
      return -1;
    gemv(StepProbe::kGateUp, layer, 1);
    bucket(StepProbe::kFfnGemm, layer, 1);
    bucket(StepProbe::kFfnOut, layer, 0);
    gemv(StepProbe::kDown, layer, 0);
    if (skinny) {
      if (granite4_verify_gemv_resid(d_gate_out, lw.wd, lw.sc[6], d_hidden, resid_scale, 1, H,
                                     I, d_hidden) != 0)
        return -1;
    } else {
      row_gemm_dequant_resid_kernel<<<H, kRowGemvThreads>>>(d_gate_out, lw.wd, lw.sc[6],
                                                            d_hidden, resid_scale, H, I,
                                                            d_hidden);
    }
    G4_CUDA_CHECK(cudaGetLastError());
    gemv(StepProbe::kDown, layer, 1);
    bucket(StepProbe::kFfnOut, layer, 1);
  }

  // ---------- final RMSNorm + lm_head (+ greedy pick) ----------
  bucket(StepProbe::kLm, 0, 0);
  gemv(StepProbe::kLmHead, 0, 0);
  if (hidden != nullptr && logits == nullptr) {
    if (granite4_kernel_rmsnorm(d_hidden, hv.final_norm, rms_eps, 1, H, hidden) != 0)
      return -1;
  }
  if (logits != nullptr) {
    if (granite4_kernel_rmsnorm(d_hidden, hv.final_norm, rms_eps, 1, H, d_normed) != 0)
      return -1;
    if (hidden != nullptr)
      G4_CUDA_CHECK(cudaMemcpyAsync(hidden, d_normed, sizeof(std::uint16_t) * H,
                                    cudaMemcpyDeviceToDevice, cudaStreamPerThread));
    if (skinny) {
      if (granite4_verify_gemv(d_normed, hv.lm_head, hv.lm_scale, 1, V, H, logits) != 0)
        return -1;
    } else {
      row_gemm_dequant_kernel<<<V, kRowGemvThreads>>>(d_normed, hv.lm_head, hv.lm_scale, V,
                                                      H, logits);
    }
    G4_CUDA_CHECK(cudaGetLastError());
    if (chain_tokens != nullptr) {
      argmax_rows_kernel<<<1, kArgmaxThreads>>>(logits, V, chain_tokens, g->d_pos);
      G4_CUDA_CHECK(cudaGetLastError());
    } else if (argmax != nullptr) {
      argmax_rows_kernel<<<1, kArgmaxThreads>>>(logits, V, argmax, nullptr);
      G4_CUDA_CHECK(cudaGetLastError());
    }
  }
  gemv(StepProbe::kLmHead, 0, 1);
  bucket(StepProbe::kLm, 0, 1);
  return 0;
}

// Positions [start, end) one at a time (the reference path, and the fallback
// for every shape the batched paths do not cover).
int forward_positions(GpuCtx* g, const std::int32_t* d_tokens, int start, int end,
                      const GpuForwardOut& out, bool bucketed) {
  for (int t = start; t < end; ++t) {
    StepProbe probe;
    if (bucketed && !probe.init(g->L)) return -1;
    CallTimer timer(bucketed);
    set_pos_kernel<<<1, 1>>>(g->d_pos, t);
    G4_CUDA_CHECK(cudaGetLastError());
    const RowOut ro = row_out(out, t, g->V, g->H);
    g->decode_kv_hint = t + 1;
    if (forward_position(g, d_tokens, t, ro.logits, ro.argmax, nullptr,
                         bucketed ? &probe : nullptr, ro.hidden) != 0)
      return -1;
    if (bucketed) probe.print(t + 1, t, timer.stop());
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Batched suffix forward, rows = end - start in [2, kMaxVerifyRows]
// (speculative verify): one token-major batch through the verify GEMVs, each
// weight row streamed once for all rows. It reads/writes the same persistent
// KV rows as the direct per-position path, and every stage (RMSNorm, the
// verify GEMVs, RoPE, split-KV attention, lm_head) is bit-identical per row
// to the decode step at that position (test_kernels.cu), so the greedy
// verify gate accepts exactly the tokens plain greedy decoding emits.
// ---------------------------------------------------------------------------
int forward_rows_batched(GpuCtx* g, const std::int32_t* d_tokens, int start, int end,
                         const GpuForwardOut& out) {
  const int rows = end - start;
  const int L = g->L, H = g->H, I = g->I, Hq = g->Hq, Hk = g->Hk, d = g->d, V = g->V;
  const int half = d / 2;
  const float rms_eps = g->spec.rms_norm_eps;
  const float resid_scale = g->spec.residual_multiplier;
  const HeadView hv = head_view(g);

  const std::size_t nq = static_cast<std::size_t>(Hq) * d;
  const std::size_t nk = static_cast<std::size_t>(Hk) * d;
  std::uint16_t* const d_hidden = g->scratch_batched;  // [rows][H]
  std::uint16_t* const d_normed = d_hidden + rows * H;
  std::uint16_t* const d_normed2 = d_normed + rows * H;
  std::uint16_t* const d_qf = d_normed2 + rows * H;
  std::uint16_t* const d_k_new = d_qf + rows * nq;
  std::uint16_t* const d_v_new = d_k_new + rows * nk;
  std::uint16_t* const d_qf_rot = d_v_new + rows * nk;
  std::uint16_t* const d_k_new_rot = d_qf_rot + rows * nq;
  std::uint16_t* const d_attn_out = d_k_new_rot + rows * nk;
  std::uint16_t* const d_gate_out = d_attn_out + rows * nq;

  if (prefill_embed_rows(d_tokens, start, rows, hv.embed, g->spec.embedding_multiplier,
                         d_hidden, H) != 0)
    return -1;
  for (int layer = 0; layer < L; ++layer) {
    const LayerView lw = layer_view(g, layer);
        if (granite4_kernel_rmsnorm_batched(d_hidden, lw.attn_norm, rms_eps, rows, H,
                                        d_normed) != 0 ||
        granite4_verify_qkv(d_normed, lw.wq, lw.wk, lw.wv, lw.sc[0], lw.sc[1], lw.sc[2],
                            rows, Hq * d, Hk * d, Hk * d, H, d_qf, d_k_new, d_v_new) != 0)
      return -1;
    if (g->kv4) {
      // KV4: rotate Q/K, append the verify rows to the int4 persistent cache,
      // and run the int4 split-KV attention. Only the split-KV path is valid
      // under KV4 (fused-GQA reads the unallocated bf16 cache), so guard it.
      if (!g->split_attn ||
          granite4_kernel_rope_at_pos_batched(
              d_qf, g->cos_tbl + static_cast<std::size_t>(start) * half,
              g->sin_tbl + static_cast<std::size_t>(start) * half, rows, Hq, d,
              d_qf_rot) != 0 ||
          granite4_kernel_rope_at_pos_batched(
              d_k_new, g->cos_tbl + static_cast<std::size_t>(start) * half,
              g->sin_tbl + static_cast<std::size_t>(start) * half, rows, Hk, d,
              d_k_new_rot) != 0 ||
          (g->k5 ? granite4_kernel_kv_append_k5v4_batched(
                       d_k_new_rot, d_v_new, lw.kv4_k, lw.kv4_v, lw.kv4_k_scale, lw.kv4_v_scale,
                       start, rows, g->kv_stride, Hk, d, g->d_pt)
                 : granite4_kernel_kv_append_int4_batched(
                       d_k_new_rot, d_v_new, lw.kv4_k, lw.kv4_v, lw.kv4_k_scale, lw.kv4_v_scale,
                       start, rows, g->kv_stride, Hk, d, g->d_pt)) != 0 ||
          attn_split(d_qf_rot, nullptr, nullptr, g->spec.attention_multiplier, Hq, Hk, d,
                     start, nullptr, rows, g->kv_stride, g->attn_scratch, d_attn_out,
                     nullptr, nullptr, lw.kv4_k_scale, lw.kv4_v_scale, false, lw.kv4_k,
                     lw.kv4_v, true, g->d_pt, g->max_pos, nullptr, nullptr, nullptr, 0,
                     nullptr, nullptr, end, g->k5) != 0)
        return -1;
    } else if (g->kv8) {
      // KV8: rotate Q/K (the bf16 stage's RoPE), append the verify rows to the
      // int8 persistent cache, and run the int8 split-KV attention. Only the
      // split-KV path is valid under KV8 (fused-GQA reads the unallocated
      // bf16 cache), so guard it.
      if (!g->split_attn ||
          granite4_kernel_rope_at_pos_batched(
              d_qf, g->cos_tbl + static_cast<std::size_t>(start) * half,
              g->sin_tbl + static_cast<std::size_t>(start) * half, rows, Hq, d,
              d_qf_rot) != 0 ||
          granite4_kernel_rope_at_pos_batched(
              d_k_new, g->cos_tbl + static_cast<std::size_t>(start) * half,
              g->sin_tbl + static_cast<std::size_t>(start) * half, rows, Hk, d,
              d_k_new_rot) != 0 ||
          granite4_kernel_kv_append_int8_batched(
              d_k_new_rot, d_v_new, lw.kv8_k, lw.kv8_v, lw.kv8_k_scale, lw.kv8_v_scale,
              start, rows, g->kv_stride, Hk, d, g->d_pt) != 0 ||
          attn_split(d_qf_rot, nullptr, nullptr, g->spec.attention_multiplier, Hq, Hk, d,
                     start, nullptr, rows, g->kv_stride, g->attn_scratch, d_attn_out, lw.kv8_k,
                     lw.kv8_v, lw.kv8_k_scale, lw.kv8_v_scale, true, nullptr, nullptr,
                     false, g->d_pt, g->max_pos, nullptr, nullptr, nullptr, 0, nullptr,
                     nullptr, end) != 0)
        return -1;
    } else if (granite4_kernel_verify_qkv_stage(
                   d_qf, d_k_new, d_v_new,
                   g->cos_tbl + static_cast<std::size_t>(start) * half,
                   g->sin_tbl + static_cast<std::size_t>(start) * half, start, rows, Hq, Hk, d,
                   g->kv_stride, d_qf_rot, d_k_new_rot, lw.kv_k, lw.kv_v, g->d_pt) != 0 ||
               (g->split_attn
                    ? attn_split(d_qf_rot, lw.kv_k, lw.kv_v, g->spec.attention_multiplier, Hq,
                                 Hk, d, start, nullptr, rows, g->kv_stride, g->attn_scratch,
                                 d_attn_out, nullptr, nullptr, nullptr, nullptr, false,
                                  nullptr, nullptr, false, g->d_pt, g->max_pos, nullptr,
                                  nullptr, nullptr, 0, nullptr, nullptr, end)
                    : granite4_kernel_gqa_fused_batched(d_qf_rot, lw.kv_k, lw.kv_v,
                                                        g->spec.attention_multiplier, Hq, Hk, d,
                                                        start, rows, g->kv_stride,
                                                        d_attn_out, g->d_pt)) != 0)
      return -1;
    if (granite4_verify_gemv_resid(d_attn_out, lw.wo, lw.sc[3], d_hidden, resid_scale, rows,
                                   H, H, d_hidden) != 0 ||
        granite4_kernel_rmsnorm_batched(d_hidden, lw.ffn_norm, rms_eps, rows, H,
                                        d_normed2) != 0 ||
        granite4_verify_silu(lw.wg, lw.wu, d_normed2, lw.sc[4], lw.sc[5], I, H, rows,
                             d_gate_out) != 0 ||
        granite4_verify_gemv_resid(d_gate_out, lw.wd, lw.sc[6], d_hidden, resid_scale, rows,
                                   H, I, d_hidden) != 0)
      return -1;
  }

  // Final norm + fused-K lm_head over the requested rows only.
  const int first = std::max(start, first_out_row(out, end));
  const int n = end - first;
  if (n > 0) {
    std::uint16_t* const normed = d_normed + static_cast<std::size_t>(first - start) * H;
    if (granite4_kernel_rmsnorm_batched(
            d_hidden + static_cast<std::size_t>(first - start) * H, hv.final_norm,
            rms_eps, n, H, normed) != 0 ||
        emit_rows(out, first, end, normed, H, V, hv.lm_head, hv.lm_scale) != 0)
      return -1;
  }
  return 0;
}

// G4_MULTI_PROFILE=1: per-phase GPU time of forward_multi_step (events at
// phase boundaries; a mark closes the segment since the previous mark).
struct MultiProfile {
  enum { kNorm, kGemm, kRope, kAttn, kLm, kOther, kN };
  static bool enabled() {
    static const bool on = [] {
      const char* e = std::getenv("G4_MULTI_PROFILE");
      return e != nullptr && e[0] == '1';
    }();
    return on;
  }
  bool on = enabled();
  std::vector<cudaEvent_t> ev;
  std::vector<int> cat;
  void mark(int c) {
    if (!on) return;
    cudaEvent_t e;
    cudaEventCreate(&e);
    cudaEventRecord(e, cudaStreamPerThread);
    ev.push_back(e);
    cat.push_back(c);
  }
  void finish(int rows) {
    if (!on || ev.empty()) return;
    static double tot[kN] = {};
    static long calls = 0, rowsum = 0;
    cudaEventSynchronize(ev.back());
    for (std::size_t i = 1; i < ev.size(); ++i) {
      float ms = 0;
      cudaEventElapsedTime(&ms, ev[i - 1], ev[i]);
      tot[cat[i]] += ms;
    }
    for (cudaEvent_t e : ev) cudaEventDestroy(e);
    ++calls;
    rowsum += rows;
    if (calls % 64 == 0) {
      const double c = static_cast<double>(calls);
      std::fprintf(stderr, "G4_MULTI_PROFILE calls=%ld rows=%.1f norm=%.3f gemm=%.3f rope=%.3f "
                   "attn=%.3f lm+tail=%.3f other=%.3f ms/call\n", calls, rowsum / c,
                   tot[kNorm] / c, tot[kGemm] / c, tot[kRope] / c, tot[kAttn] / c, tot[kLm] / c,
                   tot[kOther] / c);
    }
  }
};

// One multi-session decode step (see MultiRows): n rows, row r = session r's
// next position. Weights and KV arena come from g (all sessions share them);
// scratch_batched / attn_scratch are g's. Logits land in d_logits [n][V], the
// greedy ids in d_ids, then each session's token and position advance.
int forward_multi_step(GpuCtx* g, MultiRows* d_mr, int n, std::uint16_t* d_logits,
                       std::int32_t* d_ids, std::uint16_t* d_hidden_out = nullptr,
                       bool advance = true, int ngroups = 0, bool tree = false,
                       int kv_hint = 0) {
  const int rows = n;
  const int L = g->L, H = g->H, I = g->I, Hq = g->Hq, Hk = g->Hk, d = g->d, V = g->V;
  const float rms_eps = g->spec.rms_norm_eps;
  const float resid_scale = g->spec.residual_multiplier;
  const HeadView hv = head_view(g);
  const std::size_t nq = static_cast<std::size_t>(Hq) * d;
  const std::size_t nk = static_cast<std::size_t>(Hk) * d;
  std::uint16_t* const d_hidden = g->scratch_batched;  // [rows][H]
  std::uint16_t* const d_normed = d_hidden + rows * H;
  std::uint16_t* const d_normed2 = d_normed + rows * H;
  std::uint16_t* const d_qf = d_normed2 + rows * H;
  std::uint16_t* const d_k_new = d_qf + rows * nq;
  std::uint16_t* const d_v_new = d_k_new + rows * nk;
  std::uint16_t* const d_qf_rot = d_v_new + rows * nk;
  std::uint16_t* const d_k_new_rot = d_qf_rot + rows * nq;
  std::uint16_t* const d_attn_out = d_k_new_rot + rows * nk;
  std::uint16_t* const d_gate_out = d_attn_out + rows * nq;
  const int* const row_pos = d_mr->pos;  // device addresses inside the descriptor
  const int* const* const row_pt = d_mr->pt;
  const int* const row_grp = ngroups > 0 ? d_mr->grp : nullptr;
  const int* const row_tbase = tree ? d_mr->tbase : nullptr;
  const int* const row_tail = tree ? &d_mr->tail[0][0] : nullptr;

  // G4_MULTI_PROFILE=1: events between the phases of every call (graph
  // replays bypassed), per-call averages printed every 64 calls.
  MultiProfile prof;
  prof.mark(-1);
  if (H % 8 == 0)
    embed_multi_v8_kernel<<<dim3((H / 8 + 255) / 256, rows), 256>>>(
        d_mr, hv.embed, g->spec.embedding_multiplier, d_hidden, H);
  else
  embed_multi_kernel<<<dim3((H + 255) / 256, rows), 256>>>(d_mr, hv.embed,
                                                           g->spec.embedding_multiplier,
                                                           d_hidden, H);
  G4_CUDA_CHECK(cudaGetLastError());
  prof.mark(MultiProfile::kOther);
  for (int layer = 0; layer < L; ++layer) {
    const LayerView lw = layer_view(g, layer);
    if (granite4_kernel_rmsnorm_batched(d_hidden, lw.attn_norm, rms_eps, rows, H,
                                        d_normed) != 0)
      return -1;
    prof.mark(MultiProfile::kNorm);
    if (granite4_verify_qkv(d_normed, lw.wq, lw.wk, lw.wv, lw.sc[0], lw.sc[1], lw.sc[2],
                            rows, Hq * d, Hk * d, Hk * d, H, d_qf, d_k_new, d_v_new) != 0)
      return -1;
    prof.mark(MultiProfile::kGemm);
    // G4_FUSED_ROPE=0: separate RoPE (q, k) and KV-append launches.
    const bool fused = fused_rope_append();
    if (fused) {
      const int bits = g->k5 ? 5 : (g->kv4 ? 4 : (g->kv8 ? 8 : 16));
      void* const ck = g->kv4 ? static_cast<void*>(lw.kv4_k)
                              : (g->kv8 ? static_cast<void*>(lw.kv8_k) : static_cast<void*>(lw.kv_k));
      void* const cv = g->kv4 ? static_cast<void*>(lw.kv4_v)
                              : (g->kv8 ? static_cast<void*>(lw.kv8_v) : static_cast<void*>(lw.kv_v));
      float* const ks = g->kv4 ? lw.kv4_k_scale : lw.kv8_k_scale;
      float* const vs = g->kv4 ? lw.kv4_v_scale : lw.kv8_v_scale;
      if (rope_append_multi(d_qf, d_k_new, d_v_new, g->cos_tbl, g->sin_tbl, d_mr, rows, Hq, Hk, d,
                            g->kv_stride, bits, d_qf_rot, ck, cv, ks, vs) != 0)
        return -1;
    } else {
      rope_multi_kernel<<<static_cast<unsigned>((rows * nq + 255) / 256), 256>>>(
          d_qf, g->cos_tbl, g->sin_tbl, d_mr, rows, Hq, d, d_qf_rot);
      rope_multi_kernel<<<static_cast<unsigned>((rows * nk + 255) / 256), 256>>>(
          d_k_new, g->cos_tbl, g->sin_tbl, d_mr, rows, Hk, d, d_k_new_rot);
    }
    G4_CUDA_CHECK(cudaGetLastError());
    prof.mark(MultiProfile::kRope);
    int rc;
    if (g->kv4) {
      if (!fused && g->k5)
      kv_append_k5v4_multi_kernel<<<dim3(Hk, rows), d / 2>>>(
          d_k_new_rot, d_v_new, lw.kv4_k, lw.kv4_v, lw.kv4_k_scale, lw.kv4_v_scale, d_mr,
          g->kv_stride, Hk, d);
      else if (!fused)
      kv_append_int4_multi_kernel<<<dim3(Hk, rows), d / 2>>>(
          d_k_new_rot, d_v_new, lw.kv4_k, lw.kv4_v, lw.kv4_k_scale, lw.kv4_v_scale, d_mr,
          g->kv_stride, Hk, d);
      rc = attn_split(d_qf_rot, nullptr, nullptr, g->spec.attention_multiplier, Hq, Hk, d, 0,
                      nullptr, rows, g->kv_stride, g->attn_scratch, d_attn_out, nullptr,
                      nullptr, lw.kv4_k_scale, lw.kv4_v_scale, false, lw.kv4_k, lw.kv4_v,
                      true, nullptr, g->max_pos, row_pos, row_pt, row_grp, ngroups, row_tbase,
                      row_tail, kv_hint, g->k5);
    } else if (g->kv8) {
      if (!fused)
      kv_append_int8_multi_kernel<<<dim3(Hk, rows), d>>>(
          d_k_new_rot, d_v_new, lw.kv8_k, lw.kv8_v, lw.kv8_k_scale, lw.kv8_v_scale, d_mr,
          g->kv_stride, Hk, d);
      rc = attn_split(d_qf_rot, nullptr, nullptr, g->spec.attention_multiplier, Hq, Hk, d, 0,
                      nullptr, rows, g->kv_stride, g->attn_scratch, d_attn_out, lw.kv8_k,
                      lw.kv8_v, lw.kv8_k_scale, lw.kv8_v_scale, true, nullptr, nullptr, false,
                      nullptr, g->max_pos, row_pos, row_pt, row_grp, ngroups, row_tbase, row_tail,
                      kv_hint);
    } else {
      if (!fused)
      kv_append_multi_kernel<<<dim3((Hk * d + 255) / 256, rows), 256>>>(
          d_k_new_rot, d_v_new, lw.kv_k, lw.kv_v, d_mr, rows, g->kv_stride, Hk, d);
      rc = attn_split(d_qf_rot, lw.kv_k, lw.kv_v, g->spec.attention_multiplier, Hq, Hk, d, 0,
                      nullptr, rows, g->kv_stride, g->attn_scratch, d_attn_out, nullptr,
                      nullptr, nullptr, nullptr, false, nullptr, nullptr, false, nullptr,
                      g->max_pos, row_pos, row_pt, row_grp, ngroups, row_tbase, row_tail,
                      kv_hint);
    }
    G4_CUDA_CHECK(cudaGetLastError());
    if (rc != 0) return -1;
    prof.mark(MultiProfile::kAttn);  // KV append + split attention + combine
    if (granite4_verify_gemv_resid(d_attn_out, lw.wo, lw.sc[3], d_hidden, resid_scale, rows,
                                   H, H, d_hidden) != 0)
      return -1;
    prof.mark(MultiProfile::kGemm);
    if (granite4_kernel_rmsnorm_batched(d_hidden, lw.ffn_norm, rms_eps, rows, H,
                                        d_normed2) != 0)
      return -1;
    prof.mark(MultiProfile::kNorm);
    if (granite4_verify_silu(lw.wg, lw.wu, d_normed2, lw.sc[4], lw.sc[5], I, H, rows,
                             d_gate_out) != 0 ||
        granite4_verify_gemv_resid(d_gate_out, lw.wd, lw.sc[6], d_hidden, resid_scale, rows,
                                   H, I, d_hidden) != 0)
      return -1;
    prof.mark(MultiProfile::kGemm);
  }
  if (granite4_kernel_rmsnorm_batched(d_hidden, hv.final_norm, rms_eps, rows, H, d_normed) !=
          0 ||
      granite4_verify_gemv(d_normed, hv.lm_head, hv.lm_scale, rows, V, H, d_logits) != 0)
    return -1;
  if (d_hidden_out != nullptr)
    G4_CUDA_CHECK(cudaMemcpyAsync(d_hidden_out, d_normed, sizeof(std::uint16_t) * rows * H,
                                  cudaMemcpyDeviceToDevice, cudaStreamPerThread));
  argmax_rows_kernel<<<rows, kArgmaxThreads>>>(d_logits, V, d_ids, nullptr);
  if (advance) multi_scatter_advance_kernel<<<1, 32>>>(d_mr, d_ids);
  G4_CUDA_CHECK(cudaGetLastError());
  prof.mark(MultiProfile::kLm);
  prof.finish(rows);
  return 0;
}

int emit_rows(const GpuForwardOut& out, int first, int end, const std::uint16_t* normed,
              int H, int V, const std::uint8_t* lm_head, float lm_scale) {
  const RowOut ro = row_out(out, std::max(first, hidden_from(out)), V, H);
  if (ro.hidden != nullptr) {
    const int h0 = std::max(first, hidden_from(out));
    G4_CUDA_CHECK(cudaMemcpyAsync(ro.hidden, normed + static_cast<std::size_t>(h0 - first) * H,
                                  sizeof(std::uint16_t) * (end - h0) * H,
                                  cudaMemcpyDeviceToDevice, cudaStreamPerThread));
  }
  if (out.d_logits == nullptr) return 0;
  const int l0 = std::max(first, out.logits_from);
  const int n = end - l0;
  if (n <= 0) return 0;
  const RowOut lo = row_out(out, l0, V, H);
  const std::uint16_t* const a = normed + static_cast<std::size_t>(l0 - first) * H;
  if (n <= kMaxVerifyRows) {
    // Same weight stream and per-row arithmetic as the decode lm_head.
    if (granite4_verify_gemv(a, lm_head, lm_scale, n, V, H, lo.logits) != 0) return -1;
  } else {
    GemmEpilogue lm;
    lm.scale0 = lm.scale1 = lm.scale2 = lm_scale;
    lm.out_bf16 = lo.logits;
    lm.ldc = V;
    if (prefill_gemm(GemmOut::kBf16, a, H, lm_head, n, V, H, lm) != 0) return -1;
  }
  if (lo.argmax != nullptr) {
    argmax_rows_kernel<<<n, kArgmaxThreads>>>(lo.logits, V, lo.argmax, nullptr);
    G4_CUDA_CHECK(cudaGetLastError());
  }
  return 0;
}

// ---------------------------------------------------------------------------
// Tensor-core prefill (prefill_gemm.cu): positions [start, end) in chunks of
// up to g->prefill_rows. Every projection is one tensor-core GEMM over the
// chunk (q|k|v and gate|up are stored back to back and run as one GEMM each),
// attention is the causal fused GQA over all rows of the chunk, and the
// lm_head runs only for the rows whose logits were requested.
// ---------------------------------------------------------------------------
// Rows per prefill chunk: 512 unless G4_PREFILL_CHUNK=256|1024|2048 (P5.1 Stage 3b, B1; a different
// grid is not bit-identical to the 512 one in general). Read once; an invalid value warns and uses 512.
int prefill_chunk_rows() {
  static const int v = [] {
    const char* e = std::getenv("G4_PREFILL_CHUNK");
    const int c = prefill_chunk_from(e);
    if (c == 0) {
      std::fprintf(stderr, "granite4: WARNING: G4_PREFILL_CHUNK=%s is not 256, 512, 1024 or 2048; using 512\n", e);
      return 512;
    }
    return c;
  }();
  return v;
}
// G4_PREFILL_ALIAS=1 (B3), read once; default off.
bool prefill_alias_flag() {
  static const bool v = [] { const char* e = std::getenv("G4_PREFILL_ALIAS"); return e != nullptr && e[0] == '1'; }();
  return v;
}
// G4_PREFILL_FP8=1 (P5.1 Stage 3c, EXPERIMENTAL numerical mode), read once; default off. The prefill MLP GEMMs (gate|up, down) of chunks
// of more than 48 rows run native FP8 W8A8 (per-token e4m3 activations); not bit-identical to the BF16-operand prefill. No extra scratch:
// the quantized MLP input lives in the act buffer's bytes, the quantized activation in the gu buffer's bytes and the row scales in the
// last C floats of the attn buffer, all dead at those points of a layer.
bool prefill_fp8_flag() {
  static const bool v = [] {
    const char* e = std::getenv("G4_PREFILL_FP8");
    const bool on = e != nullptr && e[0] == '1';
    if (on) std::fprintf(stderr, "granite4: EXPERIMENTAL G4_PREFILL_FP8=1: prefill MLP GEMMs run FP8 W8A8 (not bit-identical to BF16 prefill)\n");
    return on;
  }();
  return v;
}
// P6 Stage 6 mitigation variants of the FP8 prefill mode (read once, consulted only when G4_PREFILL_FP8=1; all default off):
//   G4_PREFILL_FP8_DOWN=bf16   keep the down projection on the BF16-operand GEMM (gate|up stay FP8)
//   G4_PREFILL_FP8_GROUP=1     activation scale per 64-element K group instead of per token (both MLP GEMMs)
//   G4_PREFILL_FP8_PROMOTE=32  promote the FP32 accumulator after every k32 mma instead of once per 64-element tile
// Combining GROUP with PROMOTE is refused at startup. The unset environment is the Stage 3c mode, unchanged.
struct PrefillFp8Variant {
  bool down_bf16 = false;
  bool group = false;
  bool promote32 = false;
};
const PrefillFp8Variant& prefill_fp8_variant() {
  static const PrefillFp8Variant v = [] {
    PrefillFp8Variant r;
    const char* d = std::getenv("G4_PREFILL_FP8_DOWN");
    const char* gr = std::getenv("G4_PREFILL_FP8_GROUP");
    const char* pr = std::getenv("G4_PREFILL_FP8_PROMOTE");
    r.down_bf16 = d != nullptr && std::strcmp(d, "bf16") == 0;
    r.group = gr != nullptr && gr[0] == '1';
    r.promote32 = pr != nullptr && std::strcmp(pr, "32") == 0;
    if (r.group && r.promote32) {
      std::fprintf(stderr, "granite4: G4_PREFILL_FP8_GROUP=1 and G4_PREFILL_FP8_PROMOTE=32 cannot be combined\n");
      std::exit(2);
    }
    if (r.down_bf16 || r.group || r.promote32)
      std::fprintf(stderr, "granite4: EXPERIMENTAL FP8 prefill variant: down=%s scale=%s accumulator promotion=%s\n", r.down_bf16 ? "bf16" : "fp8",
                   r.group ? "per-64-group" : "per-token", r.promote32 ? "every k32" : "every 64");
    return r;
  }();
  return v;
}
struct PrefillScratch {
  std::uint16_t* hidden;  // [C][H]
  std::uint16_t* normed;  // [C][H]
  std::uint16_t* qkv;     // [C][(Hq + 2Hk) d]
  std::uint16_t* q_rot;   // [C][Hq d]
  std::uint16_t* attn;    // [C][Hq d]
  std::uint16_t* act;     // [C][I]
  float* gu;              // [C][2I]
  float* ws;              // split-K workspace
  std::size_t ws_bytes;
};

// Split-K pays off for chunks of one M tile (short prompts), where every
// projection has too few output tiles to keep the card streaming weights.
// Sized for the widest (gate|up) GEMM at a quarter of the maximum split;
// prefill_gemm lowers the split to fit.
std::size_t prefill_ws_bytes(const GpuCtx* g) {
  return prefill_gemm_workspace_bytes(64, 2 * g->I) / 4;
}

// B3: the act buffer shares the start of the qkv | q_rot | attn region (dead once the O projection has
// run, and contiguous, so it needs (Hq + 2Hk) d + 2 Hq d >= I elements per row).
bool prefill_alias_act(const GpuCtx* g) {
  return prefill_alias_flag() &&
         static_cast<std::size_t>(g->Hq + 2 * g->Hk) * g->d + 2u * static_cast<std::size_t>(g->Hq) * g->d >=
             static_cast<std::size_t>(g->I);
}
std::size_t prefill_row_bytes(const GpuCtx* g) {
  const std::size_t bf16_elems = 2u * g->H + static_cast<std::size_t>(g->Hq + 2 * g->Hk) * g->d +
                                 2u * static_cast<std::size_t>(g->Hq) * g->d +
                                 (prefill_alias_act(g) ? 0u : static_cast<std::size_t>(g->I));
  return bf16_elems * sizeof(std::uint16_t) + 2u * g->I * sizeof(float);
}


PrefillScratch prefill_scratch(const GpuCtx* g) {
  const std::size_t C = static_cast<std::size_t>(g->prefill_rows);
  // f32 block first (16-byte alignment for the GEMM epilogue), then bf16.
  PrefillScratch s;
  s.gu = reinterpret_cast<float*>(g->prefill);
  std::uint16_t* p = reinterpret_cast<std::uint16_t*>(s.gu + C * 2 * g->I);
  s.hidden = p;
  p += C * g->H;
  s.normed = p;
  p += C * g->H;
  s.qkv = p;
  p += C * (g->Hq + 2 * g->Hk) * g->d;
  s.q_rot = p;
  p += C * g->Hq * g->d;
  s.attn = p;
  p += C * g->Hq * g->d;
  if (prefill_alias_act(g)) {
    s.act = s.qkv;  // shares the dead qkv | q_rot | attn rows
  } else {
    s.act = p;
    p += C * g->I;
  }
  s.ws = reinterpret_cast<float*>(
      (reinterpret_cast<std::uintptr_t>(p) + 255u) & ~std::uintptr_t(255));
  s.ws_bytes = prefill_ws_bytes(g);
  return s;
}

// G4_REQUIRE_PREFILL_SCRATCH=1 (read once): no silent per-position fallback in forward().
bool strict_prefill() {
  static const bool v = require_prefill_scratch_from(std::getenv("G4_REQUIRE_PREFILL_SCRATCH"));
  return v;
}
bool ensure_prefill_scratch(GpuCtx* g) {
  if (g->prefill != nullptr) return true;
  if (g->prefill_owner != nullptr) {
    // Borrowed: the owner allocates it once; sessions run one at a time.
    if (!ensure_prefill_scratch(g->prefill_owner)) return false;
    g->prefill = g->prefill_owner->prefill;
    g->prefill_rows = g->prefill_owner->prefill_rows;
    return true;
  }
  const int rows = std::min(prefill_chunk_rows(), g->max_pos);
  if (cudaMalloc(&g->prefill, prefill_row_bytes(g) * rows + 256 + prefill_ws_bytes(g)) !=
      cudaSuccess) {
    cudaGetLastError();  // clear the sticky-free allocation error
    g->prefill = nullptr;
    // Without it every long prompt runs one position at a time (minutes for 32K tokens): say so
    // once, since the cause is a pool / context too large for the card, not a slow kernel.
    static bool warned = false;
    if (!warned) {
      warned = true;
      std::size_t free_b = 0, total_b = 0;
      cudaMemGetInfo(&free_b, &total_b);
      std::fprintf(stderr,
                   "granite4: WARNING: prefill scratch (%.0f MiB) does not fit (%.0f MiB free); "
                   "long prompts fall back to the per-position forward and will be very slow. "
                   "Lower --kv-pool-tokens or --max-context.\n",
                   static_cast<double>(prefill_row_bytes(g) * rows + 256 + prefill_ws_bytes(g)) / 1048576.0,
                   static_cast<double>(free_b) / 1048576.0);
    }
    return false;
  }
  g->prefill_rows = rows;
  return true;
}

int forward_prefill(GpuCtx* g, const std::int32_t* d_tokens, int start, int end,
                    const GpuForwardOut& out) {
  const int L = g->L, H = g->H, I = g->I, Hq = g->Hq, Hk = g->Hk, d = g->d, V = g->V;
  const int nq = Hq * d, nqkv = (Hq + 2 * Hk) * d;
  const float rms_eps = g->spec.rms_norm_eps;
  const float resid_scale = g->spec.residual_multiplier;
  const HeadView hv = head_view(g);
  const PrefillScratch s = prefill_scratch(g);

  for (int c0 = start; c0 < end; c0 += g->prefill_rows) {
    const int M = std::min(g->prefill_rows, end - c0);
    if (prefill_embed_rows(d_tokens, c0, M, hv.embed, g->spec.embedding_multiplier,
                           s.hidden, H) != 0)
      return -1;
    for (int layer = 0; layer < L; ++layer) {
      const LayerView lw = layer_view(g, layer);
      GemmEpilogue qkv;
      qkv.scale0 = lw.sc[0];
      qkv.scale1 = lw.sc[1];
      qkv.scale2 = lw.sc[2];
      qkv.seg1 = nq;
      qkv.seg2 = nq + Hk * d;
      qkv.out_bf16 = s.qkv;
      qkv.ldc = nqkv;
      GemmEpilogue o;
      o.scale0 = o.scale1 = o.scale2 = lw.sc[3];
      o.out_bf16 = s.hidden;
      o.residual = s.hidden;
      o.resid_scale = resid_scale;
      o.ldc = H;
      GemmEpilogue gu;
      gu.scale0 = lw.sc[4];
      gu.scale1 = gu.scale2 = lw.sc[5];
      gu.seg1 = gu.seg2 = I;
      gu.out_f32 = s.gu;
      gu.ldc = 2 * I;
      GemmEpilogue down = o;
      down.scale0 = down.scale1 = down.scale2 = lw.sc[6];
      if (granite4_kernel_rmsnorm(s.hidden, lw.attn_norm, rms_eps, M, H, s.normed) != 0 ||
          prefill_gemm(GemmOut::kBf16, s.normed, H, lw.wq, M, nqkv, H, qkv, s.ws, s.ws_bytes) != 0)
        return -1;
      if (g->kv4) {
        // KV4: append the chunk's K/V to the int4 persistent cache (rotating
        // K, quantizing K and V per row as two-per-byte int4 codes), then run
        // the int4 tensor-core causal attention. The fused-GQA rows fallback
        // reads the unallocated bf16 cache, so it is unavailable under KV4.
        if ((g->k5 ? prefill_rope_split_append_k5v4(
                         s.qkv, g->cos_tbl, g->sin_tbl, c0, M, Hq, Hk, d, g->kv_stride, s.q_rot,
                         lw.kv4_k, lw.kv4_v, lw.kv4_k_scale, lw.kv4_v_scale, g->d_pt)
                   : prefill_rope_split_append_int4(
                         s.qkv, g->cos_tbl, g->sin_tbl, c0, M, Hq, Hk, d, g->kv_stride, s.q_rot,
                         lw.kv4_k, lw.kv4_v, lw.kv4_k_scale, lw.kv4_v_scale, g->d_pt)) != 0 ||
            prefill_attention(s.q_rot, nullptr, nullptr,
                              g->spec.attention_multiplier, Hq, Hk, d, c0, M,
                              g->kv_stride, s.attn, nullptr, nullptr, lw.kv4_k_scale,
                              lw.kv4_v_scale, false, lw.kv4_k, lw.kv4_v,
                              true, g->d_pt, g->k5) != 0)
          return -1;
      } else if (g->kv8) {
        // KV8: append the chunk's K/V to the int8 persistent cache (rotating
        // K, quantizing K and V per row), then run the int8 tensor-core causal
        // attention. The fused-GQA rows fallback reads the unallocated bf16
        // cache, so it is unavailable under KV8.
        if (prefill_rope_split_append_int8(
                s.qkv, g->cos_tbl, g->sin_tbl, c0, M, Hq, Hk, d, g->kv_stride,
                s.q_rot, lw.kv8_k, lw.kv8_v, lw.kv8_k_scale, lw.kv8_v_scale, g->d_pt) != 0 ||
            prefill_attention(s.q_rot, nullptr, nullptr,
                              g->spec.attention_multiplier, Hq, Hk, d, c0, M,
                              g->kv_stride, s.attn, lw.kv8_k, lw.kv8_v, lw.kv8_k_scale,
                              lw.kv8_v_scale, true, nullptr, nullptr, false, g->d_pt) != 0)
          return -1;
      } else if (prefill_rope_split_append(
                     s.qkv, g->cos_tbl, g->sin_tbl, c0, M, Hq, Hk, d, g->kv_stride,
                     s.q_rot, lw.kv_k, lw.kv_v, g->d_pt) != 0 ||
                 (prefill_attention(s.q_rot, lw.kv_k, lw.kv_v,
                                    g->spec.attention_multiplier, Hq, Hk, d, c0, M,
                                    g->kv_stride, s.attn, nullptr, nullptr, nullptr,
                                    nullptr, false, nullptr, nullptr, false, g->d_pt) != 0 &&
                  granite4_kernel_gqa_fused_rows(s.q_rot, lw.kv_k, lw.kv_v,
                                                 g->spec.attention_multiplier, Hq,
                                                 Hk, d, c0, M, g->kv_stride,
                                                 s.attn, g->d_pt) != 0))
        return -1;
      if (prefill_gemm(GemmOut::kResidual, s.attn, nq, lw.wo, M, H, nq, o, s.ws,
                       s.ws_bytes) != 0 ||
          granite4_kernel_rmsnorm(s.hidden, lw.ffn_norm, rms_eps, M, H, s.normed) != 0)
        return -1;
      if (prefill_fp8_flag() && prefill_w8a8_rows_ok(M)) {
        const PrefillFp8Variant& fv = prefill_fp8_variant();
        const int mode = fv.group ? kPrefillW8a8Grouped : (fv.promote32 ? kPrefillW8a8Promote32 : 0);
        std::uint8_t* const n8 = reinterpret_cast<std::uint8_t*>(s.act);  // normed as e4m3 (live until gate|up has run)
        std::uint8_t* const a8 = reinterpret_cast<std::uint8_t*>(s.gu);   // act as e4m3 (gu is dead after silu)
        // Row scales (C floats), or in the grouped mode [C][K/64] floats, at the tail of the attn rows (dead after the O projection).
        const std::size_t scale_floats = fv.group ? static_cast<std::size_t>(g->prefill_rows) * (static_cast<std::size_t>(I) / 64)
                                                  : static_cast<std::size_t>(g->prefill_rows);
        const std::size_t attn_elems = static_cast<std::size_t>(g->prefill_rows) * nq;
        if (2u * scale_floats > attn_elems) return -1;
        if (fv.group && prefill_alias_act(g) &&
            static_cast<std::size_t>(g->prefill_rows) * I > static_cast<std::size_t>(g->prefill_rows) * (g->Hq + 2 * g->Hk) * g->d +
                                                                 2u * attn_elems - 2u * scale_floats)
          return -1;  // the act rows would overlap the scales
        float* const rs = reinterpret_cast<float*>(s.attn + attn_elems - 2u * scale_floats);
        const bool q_ok = fv.group ? prefill_quant_rows_grouped(s.normed, H, H, M, n8, H, rs) == 0 : prefill_quant_rows(s.normed, H, H, M, n8, H, rs) == 0;
        if (!q_ok || prefill_gemm_w8a8(GemmOut::kF32, n8, H, rs, lw.wg, M, 2 * I, H, gu, s.ws, s.ws_bytes, mode) != 0 ||
            prefill_silu_mul(s.gu, I, M, s.act) != 0)
          return -1;
        if (fv.down_bf16) {
          if (prefill_gemm(GemmOut::kResidual, s.act, I, lw.wd, M, H, I, down, s.ws, s.ws_bytes) != 0) return -1;
        } else {
          const bool q2_ok = fv.group ? prefill_quant_rows_grouped(s.act, I, I, M, a8, I, rs) == 0 : prefill_quant_rows(s.act, I, I, M, a8, I, rs) == 0;
          if (!q2_ok || prefill_gemm_w8a8(GemmOut::kResidual, a8, I, rs, lw.wd, M, H, I, down, s.ws, s.ws_bytes, mode) != 0) return -1;
        }
      } else if (prefill_gemm(GemmOut::kF32, s.normed, H, lw.wg, M, 2 * I, H, gu, s.ws, s.ws_bytes) != 0 ||
          prefill_silu_mul(s.gu, I, M, s.act) != 0 ||
          prefill_gemm(GemmOut::kResidual, s.act, I, lw.wd, M, H, I, down, s.ws, s.ws_bytes) != 0)
        return -1;
      if (out.d_layer_feat != nullptr) {
        // Multi-layer draft features: residual stream after this layer.
        for (int k = 0; k < kMaxFeatLayers; ++k)
          if (out.feat_layers[k] == layer && copy_feat_rows(out, k, c0, M, s.hidden, H) != 0)
            return -1;
      }
    }

    // Logits for the requested rows of this chunk only (once, after the
    // last layer).
    const int first = std::max(c0, first_out_row(out, end));
    const int n = c0 + M - first;
    if (n <= 0) continue;
    const std::size_t r0 = static_cast<std::size_t>(first - c0) * H;
    if (granite4_kernel_rmsnorm(s.hidden + r0, hv.final_norm, rms_eps, n, H,
                                s.normed + r0) != 0 ||
        emit_rows(out, first, c0 + M, s.normed + r0, H, V, hv.lm_head, hv.lm_scale) != 0)
      return -1;
  }
  return 0;
}

// The forward for positions [start, end), start = min(g->written, end):
// positions below start already have their KV entries cached and are skipped
// (one sequence per ctx). If end <= written the whole prefix is recomputed
// (KV appends are idempotent), so start = 0 then.
//
// Path selection (all read and write the same persistent KV rows):
//   1 row            per-position decode step
//   2..16 rows       batched GEMV suffix (speculative verify)
//   17+ rows         tensor-core prefill
// The batched paths need the direct fused-attention branch; any failure
// falls back to the per-position loop, which recomputes from the embedding
// and re-appends the same KV rows idempotently.
// A/B switches: G4_BATCH_VERIFY=0, G4_PREFILL_GEMM=0 force the per-position
// loop for their shapes.
int forward_impl(GpuCtx* g, const std::int32_t* d_tokens, int end,
                 const GpuForwardOut& out, char* error, std::size_t error_size) {
  auto seterr = [&](const char* what) {
    if (error != nullptr && error_size > 0) std::snprintf(error, error_size, "%s", what);
    return -1;
  };
  if (g == nullptr || d_tokens == nullptr) return seterr("invalid forward arguments");
  if (end <= 0 || end > g->max_pos) return seterr("invalid sequence length");
  if (end > g->mapped) return seterr("sequence extends past the mapped KV rows");
  if (out.logits_from < 0 || out.logits_from > end ||
      (out.logits_from < end && !wants_rows(out)) ||
      (out.d_hidden != nullptr && (hidden_from(out) < 0 || hidden_from(out) > end)))
    return seterr("invalid logits range");
  const ForwardSpec& sp = g->spec;
  if (!std::isfinite(sp.rms_norm_eps) || sp.rms_norm_eps <= 0.0f ||
      !std::isfinite(sp.attention_multiplier) || !std::isfinite(sp.residual_multiplier) ||
      !std::isfinite(sp.embedding_multiplier) || !std::isfinite(sp.logits_scaling))
    return seterr("invalid forward scales");
  if (g->weights == nullptr || g->scales == nullptr)
    return seterr("weights not loaded (call gpu_weights_load first)");

  const int start = (end > g->written) ? g->written : 0;
  const int rows = end - start;
  const bool direct = direct_path(g);
  const char* const ts = std::getenv("G4_TIMESTEP");
  const bool bucketed = ts != nullptr && ts[0] == '2';
  CallTimer timer(ts != nullptr && !bucketed);

  int rc = -1;
  const char* path = "";
  if (!bucketed && direct && rows >= 2 && rows <= kMaxVerifyRows &&
      env_enabled("G4_BATCH_VERIFY")) {
    rc = forward_rows_batched(g, d_tokens, start, end, out);
    path = " (batched)";
  } else if (!bucketed && direct && rows > kMaxVerifyRows && env_enabled("G4_PREFILL_GEMM")) {
    if (ensure_prefill_scratch(g)) {
      rc = forward_prefill(g, d_tokens, start, end, out);
      path = " (prefill)";
    } else if (strict_prefill()) {
      return seterr("prefill scratch unavailable; G4_REQUIRE_PREFILL_SCRATCH=1 refuses the "
                    "per-position fallback");
    }
  }
  // G4_REQUIRE_PREFILL_SCRATCH=1: a batched path that was selected and failed is an error, not a
  // silent switch to the (much slower, differently rounded) per-position forward.
  if (rc != 0 && path[0] != '\0' && strict_prefill())
    return seterr("batched forward failed; G4_REQUIRE_PREFILL_SCRATCH=1 refuses the per-position "
                  "fallback");
  if (rc != 0 && out.d_layer_feat != nullptr)
    return seterr("layer features need the prefill path (>= 17 rows)");
  if (rc != 0) {
    path = "";
    if (forward_positions(g, d_tokens, start, end, out, bucketed) != 0)
      return seterr("forward failed");
  }
  if (timer.on())
    std::fprintf(stderr, "G4_TIMESTEP end=%d start=%d gpu_ms=%.2f%s\n", end, start,
                 timer.stop(), path);
  if (end > g->written) g->written = end;
  return 0;
}

// Capture forward_position (direct path, chained greedy pick) into a graph
// bound to (d_tokens, d_logits_row).
bool capture_decode_graph(GpuCtx* g, std::int32_t* d_tokens, std::uint16_t* d_logits_row) {
  if (g->decode_graph != nullptr) {
    if (g->graph_tokens == d_tokens && g->graph_logits == d_logits_row &&
        g->graph_kv_hint == g->decode_kv_hint)
      return true;
    cudaGraphExecDestroy(g->decode_graph);
    g->decode_graph = nullptr;
  }
  cudaStream_t s = cudaStreamPerThread;
  if (cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal) != cudaSuccess)
    return false;
  const int rc = forward_position(g, d_tokens, -1, d_logits_row, nullptr, d_tokens, nullptr);
  cudaGraph_t graph = nullptr;
  const cudaError_t ce = cudaStreamEndCapture(s, &graph);
  if (rc != 0 || ce != cudaSuccess || graph == nullptr) {
    if (graph != nullptr) cudaGraphDestroy(graph);
    cudaGetLastError();
    return false;
  }
  const cudaError_t ie = cudaGraphInstantiate(&g->decode_graph, graph, 0);
  cudaGraphDestroy(graph);
  if (ie != cudaSuccess) {
    g->decode_graph = nullptr;
    cudaGetLastError();
    return false;
  }
  g->graph_tokens = d_tokens;
  g->graph_kv_hint = g->decode_kv_hint;
  g->graph_logits = d_logits_row;
  return true;
}

}  // namespace

// Public API (forward_gpu_api.h), namespace granite4.
//
// Legacy per-ctx upload: creates (or replaces) a context-OWNED GpuWeights
// and attaches it. The context frees the object on gpu_ctx_free. Use
// gpu_weights_create + gpu_ctx_use_weights for weights shared across
// several contexts.
int gpu_weights_load(GpuCtx* ctx, const std::uint8_t* h_weights,
                     std::size_t bytes, const float* h_scales,
                     std::size_t n_scales, char* error,
                     std::size_t error_size) {
  auto seterr = [&](const char* what) {
    if (error != nullptr && error_size > 0)
      std::snprintf(error, error_size, "%s", what);
    return -1;
  };
  if (ctx == nullptr) return seterr("null context");
  // Reuse the context-owned object if there is one (reload in place);
  // otherwise allocate a fresh owned object.
  GpuWeights* w = (ctx->owns_weights && ctx->weights_obj != nullptr)
                      ? ctx->weights_obj
                      : gpu_weights_create();
  if (w == nullptr) return seterr("out of memory (weight object)");
  if (gpu_weights_load(w, h_weights, bytes, h_scales, n_scales, error,
                       error_size) != 0) {
    // Release the object either way (we own it, whether fresh or reused)
    // and clear the context: a failed reload leaves the context without
    // weights.
    gpu_weights_free_obj(w);
    ctx->weights_obj = nullptr;
    ctx->weights = nullptr;
    ctx->scales = nullptr;
    ctx->owns_weights = false;
    return -1;
  }
  ctx->weights = w->weights;
  ctx->scales = w->scales;
  ctx->weights_obj = w;
  ctx->owns_weights = true;
  return 0;
}

// Free a context-owned weight object, or detach a shared one (neither
// frees the shared object - the owner does). Idempotent.
void gpu_weights_free(GpuCtx* ctx) {
  if (ctx == nullptr) return;
  if (ctx->owns_weights && ctx->weights_obj != nullptr)
    gpu_weights_free_obj(ctx->weights_obj);
  ctx->weights_obj = nullptr;
  ctx->weights = nullptr;
  ctx->scales = nullptr;
  ctx->owns_weights = false;
}

// Attach an externally-owned weight object (shared across contexts). The
// caller keeps `w` alive for the lifetime of every context that uses it.
// Replaces any previously attached weights. Returns 0, -1 on bad args.
int gpu_ctx_use_weights(GpuCtx* ctx, GpuWeights* w) {
  if (ctx == nullptr || w == nullptr || w->weights == nullptr) return -1;
  // If this context owns a previous object, release it; if it merely used
  // one, just detach (do not free).
  if (ctx->owns_weights && ctx->weights_obj != nullptr)
    gpu_weights_free_obj(ctx->weights_obj);
  ctx->weights_obj = w;
  ctx->weights = w->weights;
  ctx->scales = w->scales;
  ctx->owns_weights = false;
  return 0;
}

int gpu_verify_attention_stage(
    const std::uint16_t* d_q, const std::uint16_t* d_k,
    const std::uint16_t* d_v, const float* d_cos, const float* d_sin,
    float attention_scale, int base_pos, int rows, int q_heads, int kv_heads,
    int head_dim, int cache_stride, std::uint16_t* d_q_rot,
    std::uint16_t* d_k_rot, std::uint16_t* d_cache_k,
    std::uint16_t* d_cache_v, std::uint16_t* d_out,
    const int* d_pt) {
  if (d_q == nullptr || d_k == nullptr || d_v == nullptr || d_cos == nullptr ||
      d_sin == nullptr || d_q_rot == nullptr || d_k_rot == nullptr ||
      d_cache_k == nullptr || d_cache_v == nullptr || d_out == nullptr ||
      !std::isfinite(attention_scale) || rows < 1 || rows > granite4::kMaxVerifyRows ||
      base_pos < 0 || q_heads <= 0 || kv_heads <= 0 || head_dim <= 0 ||
      head_dim > granite4::kMaxHeadDim || q_heads < kv_heads || q_heads % kv_heads != 0 ||
      static_cast<long long>(q_heads) * head_dim > INT_MAX ||
      static_cast<long long>(kv_heads) * head_dim > INT_MAX ||
      base_pos > INT_MAX - rows + 1 ||
      cache_stride <= base_pos + rows - 1)
    return -1;
  return granite4_kernel_verify_attention_stage(
      d_q, d_k, d_v, d_cos, d_sin, attention_scale, base_pos, rows,
      q_heads, kv_heads, head_dim, cache_stride, d_q_rot, d_k_rot,
      d_cache_k, d_cache_v, d_out, d_pt);
}

int gpu_verify_attention_layer_batched(
    const std::uint16_t* d_normed, const std::uint8_t* d_wq,
    const std::uint8_t* d_wk, const std::uint8_t* d_wv, float q_scale,
    float k_scale, float v_scale, const float* d_cos, const float* d_sin,
    float attention_scale, int base_pos, int rows, int q_heads, int kv_heads,
    int head_dim, int hidden_size, int cache_stride, std::uint16_t* d_q,
    std::uint16_t* d_k, std::uint16_t* d_v, std::uint16_t* d_q_rot,
    std::uint16_t* d_k_rot, std::uint16_t* d_cache_k, std::uint16_t* d_cache_v,
    std::uint16_t* d_attn_out, const int* d_pt) {
  if (d_normed == nullptr || d_wq == nullptr || d_wk == nullptr || d_wv == nullptr ||
      d_q == nullptr || d_k == nullptr || d_v == nullptr || d_cos == nullptr ||
      d_sin == nullptr || d_q_rot == nullptr || d_k_rot == nullptr ||
      d_cache_k == nullptr || d_cache_v == nullptr || d_attn_out == nullptr ||
      !std::isfinite(q_scale) || !std::isfinite(k_scale) ||
      !std::isfinite(v_scale) || !std::isfinite(attention_scale) ||
      hidden_size <= 0 || q_heads <= 0 || kv_heads <= 0 || head_dim <= 0 ||
      rows < 1 || rows > granite4::kMaxVerifyRows || base_pos < 0 ||
      head_dim > granite4::kMaxHeadDim ||
      static_cast<long long>(rows) * hidden_size > INT_MAX ||
      static_cast<long long>(rows) * hidden_size * static_cast<long long>(sizeof(std::uint16_t)) > INT_MAX ||
      static_cast<long long>(q_heads) * head_dim > INT_MAX ||
      static_cast<long long>(kv_heads) * head_dim > INT_MAX ||
      static_cast<long long>(rows) * q_heads * head_dim * static_cast<long long>(sizeof(std::uint16_t)) > INT_MAX ||
      static_cast<long long>(rows) * kv_heads * head_dim * static_cast<long long>(sizeof(std::uint16_t)) > INT_MAX ||
      base_pos > INT_MAX - rows + 1 ||
      cache_stride <= base_pos + rows - 1)
    return -1;
  if (q_heads < kv_heads || q_heads % kv_heads != 0 ||
      static_cast<long long>(q_heads) * head_dim <= 0 ||
      static_cast<long long>(kv_heads) * head_dim <= 0)
    return -1;
  if (granite4_kernel_qkv_dequant_batched(
          d_normed, d_wq, d_wk, d_wv, q_scale, k_scale, v_scale, rows,
          q_heads * head_dim, kv_heads * head_dim, kv_heads * head_dim,
          hidden_size, d_q, d_k, d_v) != 0)
    return -1;
  return gpu_verify_attention_stage(
      d_q, d_k, d_v, d_cos, d_sin, attention_scale, base_pos, rows,
      q_heads, kv_heads, head_dim, cache_stride, d_q_rot, d_k_rot,
      d_cache_k, d_cache_v, d_attn_out, d_pt);
}

int gpu_verify_attention_layer(
    const std::uint16_t* d_normed, const std::uint8_t* d_wq,
    const std::uint8_t* d_wk, const std::uint8_t* d_wv, float q_scale,
    float k_scale, float v_scale, const float* d_cos, const float* d_sin,
    float attention_scale, int base_pos, int rows, int q_heads, int kv_heads,
    int head_dim, int hidden_size, int cache_stride, std::uint16_t* d_q,
    std::uint16_t* d_k, std::uint16_t* d_v, std::uint16_t* d_q_rot,
    std::uint16_t* d_k_rot, std::uint16_t* d_cache_k, std::uint16_t* d_cache_v,
    std::uint16_t* d_attn_out, const int* d_pt) {
  return gpu_verify_attention_layer_batched(
      d_normed, d_wq, d_wk, d_wv, q_scale, k_scale, v_scale, d_cos, d_sin,
      attention_scale, base_pos, rows, q_heads, kv_heads, head_dim, hidden_size,
      cache_stride, d_q, d_k, d_v, d_q_rot, d_k_rot, d_cache_k, d_cache_v,
      d_attn_out, d_pt);
}

int gpu_forward(GpuCtx* ctx, const std::int32_t* d_tokens, int end,
                const GpuForwardOut& out, char* error, std::size_t error_size) {
  return forward_impl(ctx, d_tokens, end, out, error, error_size);
}

int gpu_forward_range(GpuCtx* ctx, const std::int32_t* d_tokens, int end,
                      std::uint16_t* d_logits, char* error,
                      std::size_t error_size) {
  if (d_logits == nullptr) {
    if (error != nullptr && error_size > 0)
      std::snprintf(error, error_size, "invalid arguments");
    return -1;
  }
  GpuForwardOut out;
  out.d_logits = d_logits;
  return forward_impl(ctx, d_tokens, end, out, error, error_size);
}

int gpu_decode_greedy(GpuCtx* ctx, std::int32_t* d_tokens, int steps,
                      std::uint16_t* d_logits_row, char* error,
                      std::size_t error_size) {
  auto seterr = [&](const char* what) {
    if (error != nullptr && error_size > 0) std::snprintf(error, error_size, "%s", what);
    return -1;
  };
  if (ctx == nullptr || d_tokens == nullptr || d_logits_row == nullptr || steps <= 0 ||
      ctx->written <= 0 || ctx->written > ctx->max_pos - 1 - steps ||
      ctx->written + steps > ctx->mapped)
    return seterr("invalid decode arguments");
  if (ctx->weights == nullptr) return seterr("weights not loaded");
  const char* const ts = std::getenv("G4_TIMESTEP");
  const bool direct = direct_path(ctx);
  if (!direct || (ts != nullptr && ts[0] == '2')) {
    // Compact-prefix fallback / bucket profiling: host-driven steps.
    for (int i = 0; i < steps; ++i) {
      GpuForwardOut out;
      out.d_logits = d_logits_row;
      out.logits_from = ctx->written;
      out.d_argmax = d_tokens + ctx->written + 1;
      if (forward_impl(ctx, d_tokens, ctx->written + 1, out, error, error_size) != 0)
        return -1;
    }
    return 0;
  }

  set_pos_kernel<<<1, 1>>>(ctx->d_pos, ctx->written);
  if (cudaGetLastError() != cudaSuccess) return seterr("set_pos launch failed");
  // Every step of this call attends to at most written + steps positions.
  ctx->decode_kv_hint = decode_bucket(ctx->written + steps);
  const bool graph = env_enabled("G4_GRAPH") && capture_decode_graph(ctx, d_tokens, d_logits_row);
  std::vector<cudaEvent_t> ev;
  if (ts != nullptr) {
    ev.resize(static_cast<std::size_t>(steps) + 1);
    for (auto& e : ev)
      if (cudaEventCreate(&e) != cudaSuccess) return seterr("cudaEventCreate failed");
  }
  int rc = 0;
  for (int i = 0; i < steps && rc == 0; ++i) {
    if (!ev.empty()) cudaEventRecord(ev[static_cast<std::size_t>(i)]);
    if (graph) {
      rc = cudaGraphLaunch(ctx->decode_graph, cudaStreamPerThread) == cudaSuccess ? 0 : -1;
    } else {
      rc = forward_position(ctx, d_tokens, ctx->written + i, d_logits_row, nullptr, d_tokens,
                            nullptr);
    }
  }
  if (!ev.empty()) {
    cudaEventRecord(ev.back());
    cudaEventSynchronize(ev.back());
    for (int i = 0; i < steps; ++i) {
      float ms = 0.0f;
      cudaEventElapsedTime(&ms, ev[static_cast<std::size_t>(i)], ev[static_cast<std::size_t>(i) + 1]);
      std::fprintf(stderr, "G4_TIMESTEP end=%d start=%d gpu_ms=%.2f%s\n",
                   ctx->written + i + 1, ctx->written + i, ms, graph ? " (graph)" : "");
    }
    for (auto& e : ev) cudaEventDestroy(e);
  }
  if (rc != 0) return seterr("decode step failed");
  ctx->written += steps;
  return 0;
}

int gpu_decode_multi(GpuCtx* const* ctxs, std::int32_t* const* d_tokens, int n, int steps,
                     std::uint16_t* d_logits, char* error, std::size_t error_size) {
  auto seterr = [&](const char* what) {
    if (error != nullptr && error_size > 0) std::snprintf(error, error_size, "%s", what);
    return -1;
  };
  if (ctxs == nullptr || d_tokens == nullptr || d_logits == nullptr || n < 1 ||
      n > kMaxVerifyRows || steps <= 0)
    return seterr("invalid multi-decode arguments");
  GpuCtx* const g = ctxs[0];
  for (int i = 0; i < n; ++i) {
    const GpuCtx* c = ctxs[i];
    if (c == nullptr || d_tokens[i] == nullptr || c->weights == nullptr ||
        c->weights != g->weights || c->max_pos != g->max_pos || c->kv8 != g->kv8 ||
        c->kv4 != g->kv4 || c->k5 != g->k5 || !c->split_attn || c->written <= 0 ||
        c->written > c->max_pos - 1 - steps || c->written + steps > c->mapped)
      return seterr("multi-decode: a session is not ready (weights, format, or rows)");
    if (n > 1 && (c->kv_arena == nullptr || c->kv_arena != g->kv_arena))
      return seterr("multi-decode: sessions must share one KV arena");
    for (int j = 0; j < i; ++j)
      if (ctxs[j] == c) return seterr("multi-decode: a session appears twice");
  }
  if (g->d_multi == nullptr) {
    if (cudaMalloc(&g->d_multi, sizeof(MultiRows)) != cudaSuccess ||
        cudaMalloc(&g->d_multi_ids, sizeof(std::int32_t) * kMaxVerifyRows) != cudaSuccess)
      return seterr("multi-decode: cudaMalloc failed");
  }
  MultiRows h{};
  h.n = n;
  int mpos = 0;
  for (int i = 0; i < n; ++i) mpos = std::max(mpos, ctxs[i]->written + steps);
  const int mhint = decode_bucket(mpos);
  std::vector<const void*> key{d_logits, reinterpret_cast<const void*>(static_cast<std::intptr_t>(mhint))};
  for (int i = 0; i < n; ++i) {
    h.pos[i] = ctxs[i]->written;
    h.pt[i] = ctxs[i]->d_pt;
    h.tok[i] = d_tokens[i];
    key.push_back(ctxs[i]);
    key.push_back(d_tokens[i]);
  }
  if (cudaMemcpyAsync(g->d_multi, &h, sizeof h, cudaMemcpyHostToDevice, cudaStreamPerThread) !=
      cudaSuccess)
    return seterr("multi-decode: descriptor upload failed");
  // The step reads everything that changes (positions) from the descriptor,
  // so one captured graph per (sessions, buffers) replays every step.
  if (g->multi_graph != nullptr && g->multi_key != key) {
    cudaGraphExecDestroy(g->multi_graph);
    g->multi_graph = nullptr;
  }
  bool graph = env_enabled("G4_GRAPH");
  if (graph && g->multi_graph == nullptr) {
    cudaGraph_t cg = nullptr;
    if (cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) !=
        cudaSuccess) {
      graph = false;
    } else {
      const int rc = forward_multi_step(g, g->d_multi, n, d_logits, g->d_multi_ids, nullptr,
                                        true, 0, false, mhint);
      if (cudaStreamEndCapture(cudaStreamPerThread, &cg) != cudaSuccess || rc != 0 ||
          cudaGraphInstantiate(&g->multi_graph, cg, 0) != cudaSuccess) {
        g->multi_graph = nullptr;
        graph = false;
      }
      if (cg != nullptr) cudaGraphDestroy(cg);
      cudaGetLastError();
      g->multi_key = key;
    }
  }
  for (int s = 0; s < steps; ++s) {
    const int rc = graph ? (cudaGraphLaunch(g->multi_graph, cudaStreamPerThread) == cudaSuccess
                                ? 0
                                : -1)
                         : forward_multi_step(g, g->d_multi, n, d_logits, g->d_multi_ids,
                                              nullptr, true, 0, false, mhint);
    if (rc != 0) return seterr("multi-decode step failed");
  }
  for (int i = 0; i < n; ++i) ctxs[i]->written += steps;
  return 0;
}
int verify_step(GpuCtx* g, int n, std::uint16_t* d_logits, std::int32_t* d_argmax,
                std::uint16_t* d_hidden, int ngroups, bool tree, int kv_hint);
int gpu_forward_multi(GpuCtx* const* row_ctx, std::int32_t* const* row_tokens,
                      const int* row_pos, int n, std::uint16_t* d_logits,
                      std::int32_t* d_argmax, std::uint16_t* d_hidden, char* error,
                      std::size_t error_size) {
  auto seterr = [&](const char* what) {
    if (error != nullptr && error_size > 0) std::snprintf(error, error_size, "%s", what);
    return -1;
  };
  if (row_ctx == nullptr || row_tokens == nullptr || row_pos == nullptr || d_logits == nullptr ||
      d_argmax == nullptr || n < 1 || n > kMaxVerifyRows)
    return seterr("invalid multi-forward arguments");
  GpuCtx* const g = row_ctx[0];
  // Per session: its rows are consecutive positions from its watermark.
  std::vector<GpuCtx*> seen;
  std::vector<int> next_pos;
  for (int r = 0; r < n; ++r) {
    GpuCtx* c = row_ctx[r];
    if (c == nullptr || row_tokens[r] == nullptr || c->weights != g->weights ||
        c->max_pos != g->max_pos || c->kv8 != g->kv8 || c->kv4 != g->kv4 || c->k5 != g->k5 || !c->split_attn ||
        (c != g && (c->kv_arena == nullptr || c->kv_arena != g->kv_arena)))
      return seterr("multi-forward: incompatible session");
    std::size_t i = 0;
    while (i < seen.size() && seen[i] != c) ++i;
    if (i == seen.size()) {
      seen.push_back(c);
      next_pos.push_back(c->written);
    }
    if (row_pos[r] != next_pos[i] || row_pos[r] >= c->mapped || row_pos[r] >= c->max_pos)
      return seterr("multi-forward: rows must continue each session's watermark");
    ++next_pos[i];
  }
  if (g->d_multi == nullptr) {
    if (cudaMalloc(&g->d_multi, sizeof(MultiRows)) != cudaSuccess ||
        cudaMalloc(&g->d_multi_ids, sizeof(std::int32_t) * kMaxVerifyRows) != cudaSuccess)
      return seterr("multi-forward: cudaMalloc failed");
  }
  MultiRows h{};
  h.n = n;
  int max_pos_row = 0;
  for (int r = 0; r < n; ++r) {
    h.pos[r] = row_pos[r];
    h.pt[r] = row_ctx[r]->d_pt;
    h.tok[r] = row_tokens[r];
    max_pos_row = std::max(max_pos_row, row_pos[r]);
  }
  // Attention groups: each session's consecutive rows share K/V tile reads
  // (up to 8 per block). Short contexts keep one row per block (attn_split's
  // short-context rule: enough blocks to fill the card, cheap re-reads).
  // G4_MULTI_GROUP=0 disables.
  int ngroups = 0;
  static const bool group_on = env_enabled("G4_MULTI_GROUP");
  if (group_on && max_pos_row >= kMultiGroupMinCtx) {
    for (int r = 0; r < n;) {
      int e = r + 1;
      while (e < n && e - r < 8 && row_ctx[e] == row_ctx[r] && row_pos[e] == row_pos[e - 1] + 1)
        ++e;
      h.grp[ngroups++] = r | ((e - r) << 8);
      r = e;
    }
    if (ngroups == n) ngroups = 0;  // nothing shared: the one-row-per-block path
  }
  // (gpu_decode_multi re-uploads its own descriptor before every launch, so
  // its captured graph stays valid across this call.)
  if (cudaMemcpyAsync(g->d_multi, &h, sizeof h, cudaMemcpyHostToDevice, cudaStreamPerThread) !=
          cudaSuccess ||
      verify_step(g, n, d_logits, d_argmax, d_hidden, ngroups, false,
                  kv_bucket(max_pos_row + 1)) != 0)
    return seterr("multi-forward failed");
  for (std::size_t i = 0; i < seen.size(); ++i) seen[i]->written = next_pos[i];
  return 0;
}
int gpu_ctx_written(GpuCtx* ctx) { return ctx != nullptr ? ctx->written : -1; }

// forward_multi_step(advance = false) for a verify, replayed from a captured
// graph per shape (G4_VERIFY_GRAPH=0: direct launches). The ~11 kernels per
// layer of a verify step are short; the graph removes their launch gaps.
int verify_step(GpuCtx* g, int n, std::uint16_t* d_logits, std::int32_t* d_argmax,
                std::uint16_t* d_hidden, int ngroups, bool tree, int kv_hint) {
  static const bool on = env_enabled("G4_VERIFY_GRAPH") && !MultiProfile::enabled();
  if (!on) return forward_multi_step(g, g->d_multi, n, d_logits, d_argmax, d_hidden, false,
                                     ngroups, tree, kv_hint);
  GpuCtx::VerifyGraph* vg = nullptr;
  for (auto& v : g->verify_graphs)
    if (v.n == n && v.ngroups == ngroups && v.tree == tree && v.kv_hint == kv_hint &&
        v.logits == d_logits &&
        v.argmax == d_argmax && v.hidden == d_hidden)
      vg = &v;
  if (vg == nullptr) {
    GpuCtx::VerifyGraph v{n, ngroups, tree, kv_hint, d_logits, d_argmax, d_hidden, nullptr};
    cudaGraph_t cg = nullptr;
    if (cudaStreamBeginCapture(cudaStreamPerThread, cudaStreamCaptureModeThreadLocal) ==
        cudaSuccess) {
      const int rc = forward_multi_step(g, g->d_multi, n, d_logits, d_argmax, d_hidden, false,
                                        ngroups, tree, kv_hint);
      const cudaError_t ce = cudaStreamEndCapture(cudaStreamPerThread, &cg);
      if (rc != 0 || ce != cudaSuccess || cg == nullptr ||
          cudaGraphInstantiate(&v.exec, cg, 0) != cudaSuccess)
        v.exec = nullptr;
      if (cg != nullptr) cudaGraphDestroy(cg);
    }
    cudaGetLastError();  // a failed capture must not poison later calls
    g->verify_graphs.push_back(v);
    vg = &g->verify_graphs.back();
  }
  if (vg->exec != nullptr)
    return cudaGraphLaunch(vg->exec, cudaStreamPerThread) == cudaSuccess ? 0 : -1;
  return forward_multi_step(g, g->d_multi, n, d_logits, d_argmax, d_hidden, false, ngroups,
                            tree, kv_hint);
}

int gpu_forward_tree(const GpuTreeRow* rows, int n, std::uint16_t* d_logits,
                     std::int32_t* d_argmax, std::uint16_t* d_hidden, char* error,
                     std::size_t error_size) {
  auto seterr = [&](const char* what) {
    if (error != nullptr && error_size > 0) std::snprintf(error, error_size, "%s", what);
    return -1;
  };
  if (rows == nullptr || n < 1 || n > kMaxVerifyRows || d_logits == nullptr ||
      d_argmax == nullptr)
    return seterr("tree-forward: invalid arguments");
  GpuCtx* const g = rows[0].ctx;
  if (g == nullptr || g->weights == nullptr || !direct_path(g) || !g->split_attn)
    return seterr("tree-forward: needs the direct split-attention path");
  MultiRows h{};
  h.n = n;
  h.tree = 1;
  int max_len = 0;
  std::vector<GpuCtx*> seen;
  std::vector<int> top;
  for (int r = 0; r < n; ++r) {
    const GpuTreeRow& t = rows[r];
    GpuCtx* c = t.ctx;
    if (c == nullptr || t.tokens == nullptr || c->weights != g->weights ||
        c->max_pos != g->max_pos || c->kv8 != g->kv8 || c->kv4 != g->kv4 || c->k5 != g->k5 || !c->split_attn ||
        (c != g && (c->kv_arena == nullptr || c->kv_arena != g->kv_arena)))
      return seterr("tree-forward: incompatible session");
    if (t.depth < 0 || t.depth > kMaxTreeDepth || t.pos - t.depth < 0 ||
        t.pos - t.depth > c->written || t.slot < c->written || t.slot >= c->mapped ||
        t.slot >= c->max_pos || t.pos >= c->max_pos)
      return seterr("tree-forward: row outside the session's writable rows");
    for (int j = 0; j < t.depth; ++j)
      if (t.tail[j] < c->written || t.tail[j] >= c->mapped)
        return seterr("tree-forward: ancestor slot outside the session's rows");
    if (t.depth > 0 && t.tail[t.depth - 1] != t.slot)
      return seterr("tree-forward: a row's last tail entry must be its own slot");
    for (int q = 0; q < r; ++q)
      if (rows[q].ctx == c && rows[q].slot == t.slot)
        return seterr("tree-forward: two rows write one slot");
    std::size_t i = 0;
    while (i < seen.size() && seen[i] != c) ++i;
    if (i == seen.size()) {
      seen.push_back(c);
      top.push_back(c->written);
    }
    top[i] = std::max(top[i], t.slot + 1);
    h.pos[r] = t.pos;
    max_len = std::max(max_len, t.pos + 1);
    h.slot[r] = t.slot;
    h.pt[r] = c->d_pt;
    h.tok[r] = t.tokens;
    // depth 0: nothing remapped (tbase = pos keeps p <= pos untouched).
    h.tbase[r] = t.pos - t.depth;
    for (int j = 0; j < kMaxTreeDepth; ++j) h.tail[r][j] = j < t.depth ? t.tail[j] : 0;
  }
  if (g->d_multi == nullptr) {
    if (cudaMalloc(&g->d_multi, sizeof(MultiRows)) != cudaSuccess ||
        cudaMalloc(&g->d_multi_ids, sizeof(std::int32_t) * kMaxVerifyRows) != cudaSuccess)
      return seterr("tree-forward: cudaMalloc failed");
  }
  // One attention group per session's rows (shared tbase, up to 8): the
  // prefix tiles are read once per group (G4_TREE_GROUP=0: one row per block).
  int ngroups = 0;
  static const bool tgroup = env_enabled("G4_TREE_GROUP");
  if (tgroup) {
    for (int r = 0; r < n;) {
      int e = r + 1;
      while (e < n && e - r < 8 && rows[e].ctx == rows[r].ctx && h.tbase[e] == h.tbase[r]) ++e;
      h.grp[ngroups++] = r | ((e - r) << 8);
      r = e;
    }
    if (ngroups == n) ngroups = 0;
  }
  if (cudaMemcpyAsync(g->d_multi, &h, sizeof h, cudaMemcpyHostToDevice, cudaStreamPerThread) !=
          cudaSuccess ||
      verify_step(g, n, d_logits, d_argmax, d_hidden, ngroups, true, kv_bucket(max_len)) != 0)
    return seterr("tree-forward failed");
  for (std::size_t i = 0; i < seen.size(); ++i) seen[i]->written = top[i];
  return 0;
}

namespace {
// One layer's K/V rows src[i] -> dst[i] (physical rows), i in order; per-row
// scales follow the codes. bits: 16 (bf16), 8 (int8 codes), 4 (two per byte).
struct KvMove {
  int n;
  int src[kMaxTreeDepth], dst[kMaxTreeDepth];
};
__global__ void kv_move_kernel(KvMove mv, void* ck, void* cv, float* ks, float* vs, int bits,
                               int stride, int d) {
  const int hkv = blockIdx.x;
  // bits == 5 is K5:V4: K rows are kK5RowBytes, V rows d / 2.
  const int bytes = bits == 16 ? 2 * d : (bits == 8 ? d : d / 2);
  const int kbytes = bits == 5 ? dev::kK5RowBytes : bytes;
  auto* const k = static_cast<std::uint8_t*>(ck);
  auto* const v = static_cast<std::uint8_t*>(cv);
  // In order: a later move may read a row an earlier one wrote only if
  // dst == src there, which the caller rules out.
  for (int i = 0; i < mv.n; ++i) {
    const std::size_t so = (static_cast<std::size_t>(hkv) * stride + mv.src[i]) * bytes;
    const std::size_t dd = (static_cast<std::size_t>(hkv) * stride + mv.dst[i]) * bytes;
    const std::size_t kso = (static_cast<std::size_t>(hkv) * stride + mv.src[i]) * kbytes;
    const std::size_t kdd = (static_cast<std::size_t>(hkv) * stride + mv.dst[i]) * kbytes;
    for (int b = threadIdx.x; b < kbytes; b += blockDim.x) k[kdd + b] = k[kso + b];
    for (int b = threadIdx.x; b < bytes; b += blockDim.x) v[dd + b] = v[so + b];
    if (bits != 16 && threadIdx.x == 0) {
      ks[static_cast<std::size_t>(hkv) * stride + mv.dst[i]] =
          ks[static_cast<std::size_t>(hkv) * stride + mv.src[i]];
      vs[static_cast<std::size_t>(hkv) * stride + mv.dst[i]] =
          vs[static_cast<std::size_t>(hkv) * stride + mv.src[i]];
    }
    __syncthreads();
  }
}
}  // namespace

int gpu_ctx_kv_move(GpuCtx* ctx, const int* src, const int* dst, int n) {
  if (ctx == nullptr || n < 0 || n > kMaxTreeDepth || src == nullptr || dst == nullptr) return -1;
  if (n == 0) return 0;
  KvMove mv{};
  mv.n = n;
  // Logical -> physical through the session's row table (host mirror).
  for (int i = 0; i < n; ++i) {
    if (src[i] < 0 || dst[i] < 0 || src[i] >= ctx->mapped || dst[i] >= ctx->mapped ||
        dst[i] > src[i])
      return -1;
    for (int j = i + 1; j < n; ++j)
      if (src[j] == dst[i]) return -1;
    mv.src[i] = ctx->h_pt.empty() ? src[i] : ctx->h_pt[static_cast<std::size_t>(src[i])];
    mv.dst[i] = ctx->h_pt.empty() ? dst[i] : ctx->h_pt[static_cast<std::size_t>(dst[i])];
  }
  for (int layer = 0; layer < ctx->L; ++layer) {
    const LayerView lw = layer_view(ctx, layer);
    if (ctx->kv4)
      kv_move_kernel<<<ctx->Hk, 64>>>(mv, lw.kv4_k, lw.kv4_v, lw.kv4_k_scale, lw.kv4_v_scale,
                                      ctx->k5 ? 5 : 4, ctx->kv_stride, ctx->d);
    else if (ctx->kv8)
      kv_move_kernel<<<ctx->Hk, 128>>>(mv, lw.kv8_k, lw.kv8_v, lw.kv8_k_scale, lw.kv8_v_scale, 8,
                                       ctx->kv_stride, ctx->d);
    else
      kv_move_kernel<<<ctx->Hk, 256>>>(mv, lw.kv_k, lw.kv_v, nullptr, nullptr, 16,
                                       ctx->kv_stride, ctx->d);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

int gpu_ctx_shared_weights(GpuCtx* ctx, const std::uint16_t** d_embed,
                           const std::uint8_t** d_lm_head, float* lm_scale) {
  if (ctx == nullptr || ctx->weights == nullptr || ctx->scales == nullptr) return -1;
  const HeadView hv = head_view(ctx);
  *d_embed = hv.embed;
  *d_lm_head = hv.lm_head;
  *lm_scale = hv.lm_scale;
  return 0;
}

int gpu_ctx_truncate(GpuCtx* ctx, int written) {
  if (ctx == nullptr || written < 0 || written > ctx->written ||
      written > ctx->max_pos)
    return -1;
  ctx->written = written;
  return 0;
}

void gpu_ctx_reset(GpuCtx* ctx) {
  if (ctx != nullptr) (void)gpu_ctx_truncate(ctx, 0);
}

// P4: publish a device position -> physical-arena-row table for the
// persistent KV cache. The first n logical positions map to the given arena
// rows: every row must lie in [0, kv_stride) and be distinct within the table
// (two positions of one sequence never share a row; different sequences may
// hold the same row only for shared, read-only prefix pages, which is the
// host's business). The table buffer is allocated once at context creation (a
// stable device address, so it is safe to bake into the captured decode
// graph) and only ever overwritten. Positions >= n are unmapped: gpu_forward /
// gpu_decode_greedy refuse to run past them. Returns 0 on success, -1 on a
// bad context/args (the table is left untouched on failure).
int gpu_ctx_set_kv_rows_n(GpuCtx* ctx, const int* h_rows, int n) {
  if (ctx == nullptr || h_rows == nullptr || ctx->d_pt == nullptr || n < 0 ||
      n > ctx->max_pos)
    return -1;
  std::vector<bool> seen(static_cast<std::size_t>(ctx->kv_stride), false);
  for (int i = 0; i < n; ++i) {
    const int r = h_rows[i];
    if (r < 0 || r >= ctx->kv_stride || seen[static_cast<std::size_t>(r)]) return -1;
    seen[static_cast<std::size_t>(r)] = true;
  }
  if (n > 0 && cudaMemcpy(ctx->d_pt, h_rows, sizeof(int) * static_cast<std::size_t>(n),
                          cudaMemcpyHostToDevice) != cudaSuccess)
    return -1;
  ctx->mapped = n;
  ctx->h_pt.assign(h_rows, h_rows + n);
  return 0;
}
// All max_pos positions at once; nullptr restores the identity layout
// (row == position), which needs a private cache (kv_stride == max_pos).
int gpu_ctx_set_kv_rows(GpuCtx* ctx, const int* h_rows) {
  if (ctx == nullptr) return -1;
  if (h_rows != nullptr) return gpu_ctx_set_kv_rows_n(ctx, h_rows, ctx->max_pos);
  if (ctx->kv_arena != nullptr) return -1;  // no identity layout on a shared arena
  std::vector<int> ident(static_cast<std::size_t>(ctx->max_pos));
  for (std::size_t i = 0; i < ident.size(); ++i) ident[i] = static_cast<int>(i);
  return gpu_ctx_set_kv_rows_n(ctx, ident.data(), ctx->max_pos);
}
int gpu_ctx_mapped_rows(const GpuCtx* ctx) { return ctx != nullptr ? ctx->mapped : 0; }
int gpu_ctx_kv_stride(const GpuCtx* ctx) { return ctx != nullptr ? ctx->kv_stride : 0; }
std::size_t gpu_ctx_attn_scratch_bytes(const GpuCtx* ctx) {
  return ctx != nullptr && ctx->split_attn ? attn_split_scratch_bytes(ctx->Hq, kMaxVerifyRows, ctx->max_pos)
                                           : 0;
}
int gpu_ctx_share_attn_scratch(GpuCtx* ctx, void* shared, std::size_t bytes) {
  if (ctx == nullptr || shared == nullptr || !ctx->split_attn ||
      bytes < gpu_ctx_attn_scratch_bytes(ctx))
    return -1;
  if (ctx->owns_attn_scratch) cudaFree(ctx->attn_scratch);
  ctx->attn_scratch = shared;
  ctx->owns_attn_scratch = false;
  return 0;
}
const int* gpu_ctx_kv_rows_device(const GpuCtx* ctx) {
  return ctx != nullptr ? ctx->d_pt : nullptr;
}
// Readiness probe (G4_REQUIRE_PREFILL_SCRATCH): 1 when the batched-prefill scratch is (or can be)
// allocated, 0 when it does not fit. *need_mib (optional) = its size. Allocates exactly what the
// first prefill would, so it changes nothing but the time of the allocation.
int gpu_prefill_chunk_rows() { return prefill_chunk_rows(); }
int gpu_ctx_prefill_ready(GpuCtx* ctx, double* need_mib) {
  if (ctx == nullptr) return 0;
  const GpuCtx* sized = ctx->prefill_owner != nullptr ? ctx->prefill_owner : ctx;
  if (need_mib != nullptr) {
    const int rows = std::min(prefill_chunk_rows(), sized->max_pos);
    *need_mib = static_cast<double>(prefill_row_bytes(sized) * rows + 256 + prefill_ws_bytes(sized)) /
                (1024.0 * 1024.0);
  }
  return ensure_prefill_scratch(ctx) ? 1 : 0;
}
// Let `ctx` borrow `owner`'s prefill scratch instead of allocating its own
// (~0.8 GiB). Valid only while the two contexts never prefill concurrently -
// the serve loop runs one request at a time. Call before the first prefill.
int gpu_ctx_prefill_scratch(GpuCtx* ctx, GpuPrefillScratch* out) {
  if (ctx == nullptr || out == nullptr || !ensure_prefill_scratch(ctx)) return -1;
  const PrefillScratch p = prefill_scratch(ctx);
  out->hidden = p.hidden;
  out->normed = p.normed;
  out->qkv = p.qkv;
  out->q_rot = p.q_rot;
  out->attn = p.attn;
  out->act = p.act;
  out->gu = p.gu;
  out->ws = p.ws;
  out->ws_bytes = p.ws_bytes;
  out->rows = ctx->prefill_rows;
  return 0;
}
int gpu_ctx_share_rope_tables(GpuCtx* ctx, const GpuCtx* owner) {
  if (ctx == nullptr || owner == nullptr || ctx == owner || !ctx->owns_tables ||
      owner->cos_tbl == nullptr || ctx->d != owner->d || ctx->max_pos != owner->max_pos ||
      ctx->spec.rope_theta != owner->spec.rope_theta)
    return -1;
  cudaFree(ctx->cos_tbl);
  cudaFree(ctx->sin_tbl);
  ctx->cos_tbl = owner->cos_tbl;
  ctx->sin_tbl = owner->sin_tbl;
  ctx->owns_tables = false;
  return 0;
}
int gpu_ctx_rope_tables(const GpuCtx* ctx, const float** cos_tbl, const float** sin_tbl,
                        int* max_pos, int* d, double* theta) {
  if (ctx == nullptr || ctx->cos_tbl == nullptr) return -1;
  *cos_tbl = ctx->cos_tbl;
  *sin_tbl = ctx->sin_tbl;
  *max_pos = ctx->max_pos;
  *d = ctx->d;
  *theta = ctx->spec.rope_theta;
  return 0;
}
int gpu_ctx_share_prefill_scratch(GpuCtx* ctx, GpuCtx* owner) {
  if (ctx == nullptr || owner == nullptr || ctx == owner || ctx->prefill != nullptr ||
      owner->prefill_owner != nullptr || ctx->L != owner->L || ctx->H != owner->H ||
      ctx->I != owner->I || ctx->max_pos != owner->max_pos || ctx->kv8 != owner->kv8 ||
      ctx->kv4 != owner->kv4 || ctx->k5 != owner->k5)
    return -1;
  ctx->prefill_owner = owner;
  return 0;
}
// Allocate a shared KV arena of `rows` positions per (layer, kv head) in the
// format G4_KV8 selects (bf16 / int8 / int4), for contexts created with
// gpu_ctx_create_paged. Needs split-KV attention (d == 128, Hq == 4 * Hk).
GpuKvArena* gpu_kv_arena_create(const ModelConfig& model, int rows, char* error,
                                std::size_t error_size) {
  const auto fail = [&](const char* what) -> GpuKvArena* {
    if (error != nullptr && error_size > 0) std::snprintf(error, error_size, "%s", what);
    return nullptr;
  };
  if (rows <= 0 || model.num_layers == 0 || model.num_key_value_heads == 0 ||
      model.head_dim == 0 || model.num_attention_heads == 0)
    return fail("invalid KV arena arguments");
  auto a = std::make_unique<GpuKvArena>();
  bool split = false;
  resolve_kv_mode(model, &a->kv8, &a->kv4, &split, &a->k5);
  if (!split)
    return fail("a shared KV arena needs split-KV attention (d==128, Hq==4*Hk)");
  a->rows = rows;
  a->L = static_cast<int>(model.num_layers);
  a->Hk = static_cast<int>(model.num_key_value_heads);
  a->d = static_cast<int>(model.head_dim);
  const std::size_t slices = static_cast<std::size_t>(a->L) * static_cast<std::size_t>(a->Hk) *
                             static_cast<std::size_t>(rows);  // (layer, head, row) triples
  const std::size_t row_bytes =
      a->kv4 ? static_cast<std::size_t>(a->d) / 2
             : (a->kv8 ? static_cast<std::size_t>(a->d)
                       : static_cast<std::size_t>(a->d) * sizeof(std::uint16_t));
  if (slices > SIZE_MAX / row_bytes) return fail("KV arena size overflow");
  const std::size_t code_bytes = slices * row_bytes;
  // K5:V4: the K buffer is wider than the V buffer (80-byte vs d/2 rows).
  const std::size_t k_row_bytes = a->k5 ? static_cast<std::size_t>(dev::kK5RowBytes) : row_bytes;
  if (slices > SIZE_MAX / k_row_bytes) return fail("KV arena size overflow");
  const std::size_t k_code_bytes = slices * k_row_bytes;
  const std::size_t scale_bytes = slices * sizeof(float);
  cudaError_t e = cudaSuccess;
  if (a->kv4) {
    e = cudaMalloc(&a->kv4_k, k_code_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&a->kv4_v, code_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&a->kv4_k_scale, scale_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&a->kv4_v_scale, scale_bytes);
    a->bytes = k_code_bytes + code_bytes + 2 * scale_bytes;
  } else if (a->kv8) {
    e = cudaMalloc(&a->kv8_k, code_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&a->kv8_v, code_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&a->kv8_k_scale, scale_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&a->kv8_v_scale, scale_bytes);
    a->bytes = 2 * code_bytes + 2 * scale_bytes;
  } else {
    e = cudaMalloc(&a->kv_k, code_bytes);
    if (e == cudaSuccess) e = cudaMalloc(&a->kv_v, code_bytes);
    a->bytes = 2 * code_bytes;
  }
  if (e != cudaSuccess) {
    cudaGetLastError();
    return fail("cudaMalloc failed for the shared KV arena (pool too large for free VRAM)");
  }
  return a.release();
}
void gpu_kv_arena_free(GpuKvArena* arena) { delete arena; }
std::size_t gpu_kv_arena_bytes(const GpuKvArena* arena) {
  return arena != nullptr ? arena->bytes : 0;
}
int gpu_kv_arena_rows(const GpuKvArena* arena) { return arena != nullptr ? arena->rows : 0; }
bool gpu_ctx_is_kv8(const GpuCtx* ctx) {
  return ctx != nullptr && ctx->kv8;
}

bool gpu_ctx_is_kv4(const GpuCtx* ctx) {
  return ctx != nullptr && ctx->kv4;
}

bool gpu_ctx_is_k5v4(const GpuCtx* ctx) {
  return ctx != nullptr && ctx->k5;
}
bool gpu_ctx_is_split_attn(const GpuCtx* ctx) {
  return ctx != nullptr && ctx->split_attn;
}

// Test launcher for the coalesced GEMV (consumed by tests/test_kernels.cu and
// the verify-GEMV parity test): one block per output row, at the forward's
// launch width. The width matters for bit-identity - the per-lane strided
// accumulation depends on blockDim - so it must stay kRowGemvThreads.
extern "C" int granite4_kernel_row_gemm_dequant(const std::uint16_t* d_a,
                                                const std::uint8_t* d_B,
                                                float scale, int N, int K,
                                                std::uint16_t* d_out) {
  if (d_a == nullptr || d_B == nullptr || d_out == nullptr ||
      !std::isfinite(scale) || N <= 0 || K <= 0 || N > INT_MAX ||
      static_cast<long long>(N) * K > INT_MAX)
    return -1;
  row_gemm_dequant_kernel<<<N, kRowGemvThreads>>>(d_a, d_B, scale, N, K, d_out);
  G4_CUDA_CHECK(cudaGetLastError());
  return 0;
}

extern "C" int granite4_kernel_qkv_dequant_batched(
    const std::uint16_t* d_a, const std::uint8_t* d_wq, const std::uint8_t* d_wk,
    const std::uint8_t* d_wv, float sq, float sk, float sv, int tokens, int nq,
    int nk, int nv, int k, std::uint16_t* d_q, std::uint16_t* d_kk,
    std::uint16_t* d_v) {
  const long long total = static_cast<long long>(nq) + nk + nv;
  if (d_a == nullptr || d_wq == nullptr || d_wk == nullptr || d_wv == nullptr ||
      d_q == nullptr || d_kk == nullptr || d_v == nullptr ||
      !std::isfinite(sq) || !std::isfinite(sk) || !std::isfinite(sv) ||
      tokens <= 0 || nq <= 0 || nk <= 0 || nv <= 0 || k <= 0 ||
      total > INT_MAX || static_cast<long long>(tokens) * total > INT_MAX ||
      static_cast<long long>(tokens) * k > INT_MAX)
    return -1;
  row_gemm_dequant_qkv_batched_kernel<<<tokens * static_cast<int>(total), kRowGemvThreads>>>(
      d_a, d_wq, d_wk, d_wv, sq, sk, sv, tokens, nq, nk, nv, k, d_q, d_kk, d_v);
  G4_CUDA_CHECK(cudaGetLastError());
  return 0;
}

extern "C" int granite4_kernel_qkv_dequant(
    const std::uint16_t* d_a, const std::uint8_t* d_wq, const std::uint8_t* d_wk,
    const std::uint8_t* d_wv, float sq, float sk, float sv, int nq, int nk, int k,
    std::uint16_t* d_q, std::uint16_t* d_kk, std::uint16_t* d_v) {
  const long long total = static_cast<long long>(nq) + 2 * nk;
  if (d_a == nullptr || d_wq == nullptr || d_wk == nullptr || d_wv == nullptr ||
      d_q == nullptr || d_kk == nullptr || d_v == nullptr ||
      !std::isfinite(sq) || !std::isfinite(sk) || !std::isfinite(sv) ||
      nq <= 0 || nk <= 0 || k <= 0 || total > INT_MAX ||
      static_cast<long long>(nq) * k > INT_MAX ||
      static_cast<long long>(nk) * k > INT_MAX)
    return -1;
  row_gemm_dequant_qkv_kernel<<<static_cast<int>(total), kRowGemvThreads>>>(
      d_a, d_wq, d_wk, d_wv, sq, sk, sv, nq, nk, nk, k, d_q, d_kk, d_v);
  G4_CUDA_CHECK(cudaGetLastError());
  return 0;
}

extern "C" int granite4_kernel_row_gemm_resid_dequant(
    const std::uint16_t* d_a, const std::uint8_t* d_B, float scale,
    const std::uint16_t* d_residual, float residual_scale, int tokens, int N, int K,
    std::uint16_t* d_out) {
  if (d_a == nullptr || d_B == nullptr || d_residual == nullptr || d_out == nullptr ||
      !std::isfinite(scale) || !std::isfinite(residual_scale) || tokens <= 0 ||
      N <= 0 || K <= 0 || static_cast<long long>(tokens) * N > INT_MAX ||
      static_cast<long long>(tokens) * K > INT_MAX ||
      static_cast<long long>(N) * K > INT_MAX)
    return -1;
  row_gemm_dequant_resid_batched_kernel<<<tokens * N, kRowGemvThreads>>>(
      d_a, d_B, scale, d_residual, residual_scale, tokens, N, K, d_out);
  G4_CUDA_CHECK(cudaGetLastError());
  return 0;
}

// Test launchers for the production one-position RoPE kernel (the verify
// reference) and its batched verify form.
extern "C" int granite4_kernel_rope_at_pos(const std::uint16_t* d_x,
                                           const float* d_cos,
                                           const float* d_sin, int heads, int d,
                                           std::uint16_t* d_out) {
  if (d_x == nullptr || d_cos == nullptr || d_sin == nullptr || d_out == nullptr ||
      heads <= 0 || d <= 0 || (d & 1) != 0 ||
      d > granite4::kMaxHeadDim ||
      static_cast<long long>(heads) * d > INT_MAX)
    return -1;
  rope_at_pos_kernel<<<(heads * d + 255) / 256, 256>>>(d_x, d_cos, d_sin,
                                                      heads, d, d_out);
  G4_CUDA_CHECK(cudaGetLastError());
  return 0;
}

extern "C" int granite4_kernel_rope_at_pos_batched(
    const std::uint16_t* d_x, const float* d_cos, const float* d_sin, int rows,
    int heads, int d, std::uint16_t* d_out) {
  if (d_x == nullptr || d_cos == nullptr || d_sin == nullptr || d_out == nullptr ||
      rows <= 0 || rows > granite4::kMaxVerifyRows || heads <= 0 || d <= 0 || (d & 1) != 0 ||
      d > granite4::kMaxHeadDim ||
      static_cast<long long>(rows) * heads * d > INT_MAX)
    return -1;
  const std::size_t n = static_cast<std::size_t>(rows) * heads * d;
  rope_at_pos_batched_kernel<<<(n + 255) / 256, 256>>>(
      d_x, d_cos, d_sin, rows, heads, d, d_out);
  G4_CUDA_CHECK(cudaGetLastError());
  return 0;
}

// Verified attention staging for speculative rows: rotate projected Q/K using
// position-specific tables, then append the rotated K and raw V atomically as
// one host-visible operation. GQA consumes the resulting buffers afterwards.
extern "C" int granite4_kernel_verify_qkv_stage(
    const std::uint16_t* d_q, const std::uint16_t* d_k,
    const std::uint16_t* d_v, const float* d_cos, const float* d_sin,
    int base_pos, int rows, int Hq, int Hk, int d, int cache_stride,
    std::uint16_t* d_q_rot, std::uint16_t* d_k_rot,
    std::uint16_t* d_cache_k, std::uint16_t* d_cache_v, const int* d_pt) {
  if (d_q == nullptr || d_k == nullptr || d_v == nullptr || d_cos == nullptr ||
      d_sin == nullptr || d_q_rot == nullptr || d_k_rot == nullptr ||
      d_cache_k == nullptr || d_cache_v == nullptr || base_pos < 0 ||
      rows <= 0 || rows > granite4::kMaxVerifyRows || Hq <= 0 || Hk <= 0 || Hq < Hk ||
      Hq % Hk != 0 || d <= 0 || (d & 1) != 0 ||
      d > granite4::kMaxHeadDim ||
      static_cast<long long>(rows) * Hq * d > INT_MAX ||
      static_cast<long long>(rows) * Hk * d > INT_MAX ||
      base_pos > INT_MAX - rows + 1 ||
      cache_stride <= base_pos + rows - 1)
    return -1;
  const std::size_t nq = static_cast<std::size_t>(rows) * Hq * d;
  const std::size_t nk = static_cast<std::size_t>(rows) * Hk * d;
  rope_at_pos_batched_kernel<<<(nq + 255) / 256, 256>>>(
      d_q, d_cos, d_sin, rows, Hq, d, d_q_rot);
  G4_CUDA_CHECK(cudaGetLastError());
  rope_at_pos_batched_kernel<<<(nk + 255) / 256, 256>>>(
      d_k, d_cos, d_sin, rows, Hk, d, d_k_rot);
  G4_CUDA_CHECK(cudaGetLastError());
  return granite4_kernel_kv_append_batched(
      d_k_rot, d_v, d_cache_k, d_cache_v, base_pos, rows,
      cache_stride, Hk, d, d_pt);
}

// Complete attention-stage verify primitive. Q/K are already projected; this
// composes position-aware RoPE, persistent KV append, and causal batched GQA.
extern "C" int granite4_kernel_verify_attention_stage(
    const std::uint16_t* d_q, const std::uint16_t* d_k,
    const std::uint16_t* d_v, const float* d_cos, const float* d_sin,
    float att_scale, int base_pos, int rows, int Hq, int Hk, int d,
    int cache_stride, std::uint16_t* d_q_rot, std::uint16_t* d_k_rot,
    std::uint16_t* d_cache_k, std::uint16_t* d_cache_v, std::uint16_t* d_out,
    const int* d_pt) {
  const int staged = granite4_kernel_verify_qkv_stage(
      d_q, d_k, d_v, d_cos, d_sin, base_pos, rows, Hq, Hk, d, cache_stride,
      d_q_rot, d_k_rot, d_cache_k, d_cache_v, d_pt);
  if (staged != 0) return staged;
  return granite4_kernel_gqa_fused_batched(
      d_q_rot, d_cache_k, d_cache_v, att_scale, Hq, Hk, d, base_pos,
      rows, cache_stride, d_out, d_pt);
}

// Multi-row helpers for the EAGLE head's batched steps (eagle_gpu.cu): the
// same kernels the multi-session target step runs, over a device
// GpuMultiRows descriptor.
int gpu_multi_rope(const std::uint16_t* x, const float* cos_tbl, const float* sin_tbl,
                   const GpuMultiRows* d_rows, int rows, int heads, int d, std::uint16_t* out) {
  if (x == nullptr || d_rows == nullptr || rows < 1 || rows > kMaxVerifyRows || (d & 1) != 0)
    return -1;
  const std::size_t n = static_cast<std::size_t>(rows) * heads * d;
  rope_multi_kernel<<<static_cast<unsigned>((n + 255) / 256), 256>>>(x, cos_tbl, sin_tbl, d_rows,
                                                                    rows, heads, d, out);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
int gpu_multi_rope_append(const std::uint16_t* q, const std::uint16_t* k, const std::uint16_t* v,
                          const float* cos_tbl, const float* sin_tbl, const GpuMultiRows* d_rows,
                          int rows, int Hq, int Hk, int d, int bits, void* cache_k, void* cache_v,
                          float* k_scale, float* v_scale, int stride, std::uint16_t* q_rot) {
  if (!fused_rope_append() || d_rows == nullptr || rows < 1 || rows > kMaxVerifyRows) return -1;
  return rope_append_multi(q, k, v, cos_tbl, sin_tbl, d_rows, rows, Hq, Hk, d, stride, bits, q_rot,
                           cache_k, cache_v, k_scale, v_scale);
}
int gpu_multi_kv_append(const std::uint16_t* k, const std::uint16_t* v, int bits,
                        void* cache_k, void* cache_v, float* k_scale, float* v_scale,
                        const GpuMultiRows* d_rows, int rows, int stride, int Hk, int d) {
  if (d_rows == nullptr || rows < 1 || rows > kMaxVerifyRows) return -1;
  if (bits == 8)
    kv_append_int8_multi_kernel<<<dim3(Hk, rows), d>>>(
        k, v, static_cast<std::int8_t*>(cache_k), static_cast<std::int8_t*>(cache_v), k_scale,
        v_scale, d_rows, stride, Hk, d);
  else if (bits == 5)
    kv_append_k5v4_multi_kernel<<<dim3(Hk, rows), d / 2>>>(
        k, v, static_cast<std::uint8_t*>(cache_k), static_cast<std::uint8_t*>(cache_v), k_scale,
        v_scale, d_rows, stride, Hk, d);
  else if (bits == 4)
    kv_append_int4_multi_kernel<<<dim3(Hk, rows), d / 2>>>(
        k, v, static_cast<std::uint8_t*>(cache_k), static_cast<std::uint8_t*>(cache_v), k_scale,
        v_scale, d_rows, stride, Hk, d);
  else
    kv_append_multi_kernel<<<dim3((Hk * d + 255) / 256, rows), 256>>>(
        k, v, static_cast<std::uint16_t*>(cache_k), static_cast<std::uint16_t*>(cache_v), d_rows,
        rows, stride, Hk, d);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
}  // namespace granite4
