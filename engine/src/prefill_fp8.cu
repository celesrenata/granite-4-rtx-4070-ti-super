// EXPERIMENTAL native FP8 W8A8 prefill GEMM (P5.1 Stage 3c, G4_PREFILL_FP8=1, default off). The activations of a prefill GEMM are
// quantized per token to e4m3 (scale = row amax / 448) and multiplied against the stored FP8 weights with mma.m16n8k32 e4m3 and FP32
// accumulate; the epilogue applies row scale x tensor scale. It is NOT bit-identical to the BF16-operand prefill_gemm. The kernel is the
// variant measured in granite4-fp8-gemm-bench (fp8p1_bm128_st2: 128-row tile, 2 stages, accumulator promotion once per 64-element K
// tile; run 1 of that bench showed that plain accumulation inside the mma misses the validity limit). Split-K plan, workspace and the
// deterministic reduction are those of prefill_gemm. Only the prefill MLP GEMMs use it (forward_gpu.cu); decode and verify never do.
// P6 Stage 6 mitigation variants (each off by default; mode bits of prefill_gemm_w8a8): kModeGrouped = activation scale per 64-element K group
// (a_scale is [M][K/64], applied when a K tile is promoted into the accumulator, the epilogue then uses no row scale); kModePromote32 = the
// accumulator is promoted after every k32 mma instead of once per 64-element tile. Mode 0 is the Stage 3c kernel unchanged.
#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include "device_math.cuh"
#include "prefill_gemm.h"
namespace granite4 {
namespace {
constexpr int kBM = 128, kBN = 128, kBK = 64, kThreads = 256, kStages = 2, kPitch = 80;
constexpr int kTargetBlocks = 6 * 66, kMaxSplits = 8, kMinKTilesPerSplit = 16;
constexpr int kStageBytes = (kBM + kBN) * kPitch;
constexpr int kSmem = kStages * kStageBytes;
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem, bool valid) {
  const unsigned dst = static_cast<unsigned>(__cvta_generic_to_shared(smem));
  const int bytes = valid ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(gmem), "r"(bytes));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n"); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
  asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void mma_e4m3_16832(float (&c)[4], const std::uint32_t (&a)[4], std::uint32_t b0, std::uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
      "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float epi_scale(const GemmEpilogue& ep, int n) {
  return n < ep.seg1 ? ep.scale0 : (n < ep.seg2 ? ep.scale1 : ep.scale2);
}
template <GemmOut Out>
__device__ __forceinline__ void epi_store8(const GemmEpilogue& ep, const float* a_scale, int m, int n, float v0, float v1) {  // a_scale null: no row scale (grouped mode)
  const std::size_t off = static_cast<std::size_t>(m) * ep.ldc + n;
  const float as = a_scale != nullptr ? a_scale[m] : 1.0f;
  const float y0 = as * (epi_scale(ep, n) * v0);
  const float y1 = as * (epi_scale(ep, n + 1) * v1);
  if constexpr (Out == GemmOut::kF32) {
    *reinterpret_cast<float2*>(ep.out_f32 + off) = make_float2(y0, y1);
  } else {  // kResidual: bf16(residual + resid_scale * y)
    const std::uint32_t r = *reinterpret_cast<const std::uint32_t*>(ep.residual + off);
    const float o0 = dev::bf16_lo(r) + ep.resid_scale * y0;
    const float o1 = dev::bf16_hi(r) + ep.resid_scale * y1;
    *reinterpret_cast<std::uint32_t*>(ep.out_bf16 + off) =
        static_cast<std::uint32_t>(dev::f32_to_bf16(o0)) | (static_cast<std::uint32_t>(dev::f32_to_bf16(o1)) << 16);
  }
}
// C[M][N] = A8[M][K] x W8[N][K]^T. 8 warps as 2 (M) x 4 (N), 64 x 32 per warp. Split-K (gridDim.z > 1) stores raw f32 partials.
template <GemmOut Out, bool kGrp, bool kP32>
__global__ void __launch_bounds__(kThreads)
    gemm_w8a8_kernel(const std::uint8_t* __restrict__ A, int lda, const float* __restrict__ a_scale,
                     const std::uint8_t* __restrict__ W, int M, int N, int K, int kt_per, float* __restrict__ partial,
                     GemmEpilogue ep) {
  constexpr int kWarpsN = 4, MI = 4, NI = 4, kWarpM = 64, kWarpN = 32;
  constexpr int kAChunks = kBM * kBK / 16, kWChunks = kBN * kBK / 16;
  extern __shared__ __align__(16) std::uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / kWarpsN, wn = warp % kWarpsN;
  const int g = lane >> 2, t4 = lane & 3;
  const int m0 = blockIdx.x * kBM, n0 = blockIdx.y * kBN;
  const int kt0 = blockIdx.z * kt_per;
  const int ktiles = min(kt_per, K / kBK - kt0);
  auto issue = [&](int kt) {
    const int st = kt % kStages;
    const int k0 = (kt0 + kt) * kBK;
    std::uint8_t* const as = smem + st * kStageBytes;
    std::uint8_t* const ws = as + kBM * kPitch;
    for (int c = tid; c < kAChunks; c += kThreads) {
      const int r = c / (kBK / 16), col = (c % (kBK / 16)) * 16;
      const bool ok = m0 + r < M;
      cp_async16(as + r * kPitch + col, A + static_cast<std::size_t>(ok ? m0 + r : 0) * lda + k0 + col, ok);
    }
    for (int c = tid; c < kWChunks; c += kThreads) {
      const int r = c / (kBK / 16), col = (c % (kBK / 16)) * 16;
      const bool ok = n0 + r < N;
      cp_async16(ws + r * kPitch + col, W + static_cast<std::size_t>(ok ? n0 + r : 0) * K + k0 + col, ok);
    }
  };
  float acc[MI][NI][4];
#pragma unroll
  for (int i = 0; i < MI; ++i)
#pragma unroll
    for (int j = 0; j < NI; ++j)
#pragma unroll
      for (int r = 0; r < 4; ++r) acc[i][j][r] = 0.0f;
#pragma unroll
  for (int s = 0; s < kStages - 1; ++s) {
    if (s < ktiles) issue(s);
    cp_async_commit();
  }
  for (int kt = 0; kt < ktiles; ++kt) {
    float tmp[MI][NI][4];  // accumulator promotion: this K tile's mma results, added to acc once per tile
#pragma unroll
    for (int i = 0; i < MI; ++i)
#pragma unroll
      for (int j = 0; j < NI; ++j)
#pragma unroll
        for (int r = 0; r < 4; ++r) tmp[i][j][r] = 0.0f;
    cp_async_wait<kStages - 2>();
    __syncthreads();
    if (kt + kStages - 1 < ktiles) issue(kt + kStages - 1);
    cp_async_commit();
    const std::uint8_t* const as = smem + (kt % kStages) * kStageBytes;
    const std::uint8_t* const wsm = as + kBM * kPitch;
#pragma unroll
    for (int ks = 0; ks < kBK; ks += 32) {
      if constexpr (kP32) {
        if (ks > 0) {  // promote the first k32 result before the second one starts
#pragma unroll
          for (int mi = 0; mi < MI; ++mi)
#pragma unroll
            for (int ni = 0; ni < NI; ++ni)
#pragma unroll
              for (int r = 0; r < 4; ++r) {
                acc[mi][ni][r] += tmp[mi][ni][r];
                tmp[mi][ni][r] = 0.0f;
              }
        }
      }
      std::uint32_t af[MI][4];
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const std::uint8_t* const r0 = as + (wm * kWarpM + mi * 16 + g) * kPitch + ks + 4 * t4;
        af[mi][0] = *reinterpret_cast<const std::uint32_t*>(r0);
        af[mi][1] = *reinterpret_cast<const std::uint32_t*>(r0 + 8 * kPitch);
        af[mi][2] = *reinterpret_cast<const std::uint32_t*>(r0 + 16);
        af[mi][3] = *reinterpret_cast<const std::uint32_t*>(r0 + 8 * kPitch + 16);
      }
#pragma unroll
      for (int ni = 0; ni < NI; ++ni) {
        const std::uint8_t* const wr = wsm + (wn * kWarpN + ni * 8 + g) * kPitch + ks + 4 * t4;
        const std::uint32_t b0 = *reinterpret_cast<const std::uint32_t*>(wr);
        const std::uint32_t b1 = *reinterpret_cast<const std::uint32_t*>(wr + 16);
#pragma unroll
        for (int mi = 0; mi < MI; ++mi) mma_e4m3_16832(tmp[mi][ni], af[mi], b0, b1);
      }
    }
    if constexpr (kGrp) {  // activation scale of this 64-element K group, per row (rows past M carry a zero tile and no scale)
      const int ngrp = K / kBK;
#pragma unroll
      for (int mi = 0; mi < MI; ++mi) {
        const int r0 = m0 + wm * kWarpM + mi * 16 + g;
        const float s0 = r0 < M ? a_scale[static_cast<std::size_t>(r0) * ngrp + kt0 + kt] : 0.0f;
        const float s1 = r0 + 8 < M ? a_scale[static_cast<std::size_t>(r0 + 8) * ngrp + kt0 + kt] : 0.0f;
#pragma unroll
        for (int ni = 0; ni < NI; ++ni) {
          acc[mi][ni][0] += tmp[mi][ni][0] * s0;
          acc[mi][ni][1] += tmp[mi][ni][1] * s0;
          acc[mi][ni][2] += tmp[mi][ni][2] * s1;
          acc[mi][ni][3] += tmp[mi][ni][3] * s1;
        }
      }
    } else {
#pragma unroll
      for (int mi = 0; mi < MI; ++mi)
#pragma unroll
        for (int ni = 0; ni < NI; ++ni)
#pragma unroll
          for (int r = 0; r < 4; ++r) acc[mi][ni][r] += tmp[mi][ni][r];
    }
  }
  cp_async_wait<0>();
  float* const pz = partial != nullptr ? partial + static_cast<std::size_t>(blockIdx.z) * M * N : nullptr;
#pragma unroll
  for (int mi = 0; mi < MI; ++mi) {
    const int r0 = m0 + wm * kWarpM + mi * 16 + g;
#pragma unroll
    for (int ni = 0; ni < NI; ++ni) {
      const int c = n0 + wn * kWarpN + ni * 8 + 2 * t4;
      if (c >= N) continue;
#pragma unroll
      for (int h = 0; h < 2; ++h) {
        const int r = r0 + 8 * h;
        if (r >= M) continue;
        if (pz != nullptr)
          *reinterpret_cast<float2*>(pz + static_cast<std::size_t>(r) * N + c) = make_float2(acc[mi][ni][2 * h], acc[mi][ni][2 * h + 1]);
        else
          epi_store8<Out>(ep, kGrp ? nullptr : a_scale, r, c, acc[mi][ni][2 * h], acc[mi][ni][2 * h + 1]);
      }
    }
  }
}
template <GemmOut Out>
__global__ void splitk_reduce8_kernel(const float* __restrict__ partial, int splits, int M, int N, const float* __restrict__ a_scale,
                                      GemmEpilogue ep) {
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (p >= static_cast<std::size_t>(M) * N / 2) return;
  const std::size_t e = p * 2;
  float s0 = 0.0f, s1 = 0.0f;
  for (int z = 0; z < splits; ++z) {
    const float2 v = *reinterpret_cast<const float2*>(partial + static_cast<std::size_t>(z) * M * N + e);
    s0 += v.x;
    s1 += v.y;
  }
  epi_store8<Out>(ep, a_scale, static_cast<int>(e / N), static_cast<int>(e % N), s0, s1);
}
// Per-token quantization: one block per row. scale = amax / 448 (1 for an all-zero row); q = e4m3(x / scale), saturating.
__global__ void quant_rows_kernel(const std::uint16_t* __restrict__ x, int K, int ldx, std::uint8_t* __restrict__ q, int ldq,
                                  float* __restrict__ scale) {
  const int row = blockIdx.x;
  const std::uint16_t* xr = x + static_cast<std::size_t>(row) * ldx;
  float amax = 0.0f;
  for (int i = threadIdx.x * 4; i < K; i += blockDim.x * 4) {
    const uint2 v = *reinterpret_cast<const uint2*>(xr + i);
    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(dev::bf16_lo(v.x)), fabsf(dev::bf16_hi(v.x))),
                             fmaxf(fabsf(dev::bf16_lo(v.y)), fabsf(dev::bf16_hi(v.y)))));
  }
  for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
  __shared__ float red[32];
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = amax;
  __syncthreads();
  amax = 0.0f;
  for (int w = 0; w < (blockDim.x >> 5); ++w) amax = fmaxf(amax, red[w]);
  const float s = amax > 0.0f ? amax / 448.0f : 1.0f;
  const float inv = 1.0f / s;
  if (threadIdx.x == 0) scale[row] = s;
  std::uint8_t* qr = q + static_cast<std::size_t>(row) * ldq;
  for (int i = threadIdx.x * 4; i < K; i += blockDim.x * 4) {
    const uint2 v = *reinterpret_cast<const uint2*>(xr + i);
    const std::uint32_t b0 = __nv_cvt_float_to_fp8(dev::bf16_lo(v.x) * inv, __NV_SATFINITE, __NV_E4M3);
    const std::uint32_t b1 = __nv_cvt_float_to_fp8(dev::bf16_hi(v.x) * inv, __NV_SATFINITE, __NV_E4M3);
    const std::uint32_t b2 = __nv_cvt_float_to_fp8(dev::bf16_lo(v.y) * inv, __NV_SATFINITE, __NV_E4M3);
    const std::uint32_t b3 = __nv_cvt_float_to_fp8(dev::bf16_hi(v.y) * inv, __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<std::uint32_t*>(qr + i) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
  }
}
template <GemmOut Out, bool kGrp, bool kP32>
void launch_one(dim3 grid, const std::uint8_t* A, int lda, const float* a_scale, const std::uint8_t* W, int M, int N, int K, int kt_per,
                float* partial, const GemmEpilogue& ep) {
  static const bool opted =
      cudaFuncSetAttribute(gemm_w8a8_kernel<Out, kGrp, kP32>, cudaFuncAttributeMaxDynamicSharedMemorySize, kSmem) == cudaSuccess;
  (void)opted;
  gemm_w8a8_kernel<Out, kGrp, kP32><<<grid, kThreads, kSmem>>>(A, lda, a_scale, W, M, N, K, kt_per, partial, ep);
}
template <GemmOut Out>
void launch(int mode, dim3 grid, const std::uint8_t* A, int lda, const float* a_scale, const std::uint8_t* W, int M, int N, int K,
            int kt_per, float* partial, const GemmEpilogue& ep) {
  if (mode == kPrefillW8a8Grouped) launch_one<Out, true, false>(grid, A, lda, a_scale, W, M, N, K, kt_per, partial, ep);
  else if (mode == kPrefillW8a8Promote32) launch_one<Out, false, true>(grid, A, lda, a_scale, W, M, N, K, kt_per, partial, ep);
  else launch_one<Out, false, false>(grid, A, lda, a_scale, W, M, N, K, kt_per, partial, ep);
}
// Grouped quantization: one block per row, scale per 64-element group (16 threads x 4 elements), scale[row * K/64 + group] = amax / 448.
__global__ void quant_rows_grouped_kernel(const std::uint16_t* __restrict__ x, int K, int ldx, std::uint8_t* __restrict__ q, int ldq,
                                          float* __restrict__ scale) {
  const int row = blockIdx.x;
  const std::uint16_t* xr = x + static_cast<std::size_t>(row) * ldx;
  std::uint8_t* qr = q + static_cast<std::size_t>(row) * ldq;
  for (int base = 0; base < K; base += blockDim.x * 4) {
    const int i = base + threadIdx.x * 4;
    const bool in = i < K;
    uint2 v = make_uint2(0u, 0u);
    if (in) v = *reinterpret_cast<const uint2*>(xr + i);
    const float f0 = dev::bf16_lo(v.x), f1 = dev::bf16_hi(v.x), f2 = dev::bf16_lo(v.y), f3 = dev::bf16_hi(v.y);
    float amax = fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3)));
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));  // 16 lanes = one 64-element group
    const float s = amax > 0.0f ? amax / 448.0f : 1.0f;
    const float inv = 1.0f / s;
    if (in) {
      if ((threadIdx.x & 15) == 0) scale[static_cast<std::size_t>(row) * (K / 64) + i / 64] = s;
      const std::uint32_t b0 = __nv_cvt_float_to_fp8(f0 * inv, __NV_SATFINITE, __NV_E4M3);
      const std::uint32_t b1 = __nv_cvt_float_to_fp8(f1 * inv, __NV_SATFINITE, __NV_E4M3);
      const std::uint32_t b2 = __nv_cvt_float_to_fp8(f2 * inv, __NV_SATFINITE, __NV_E4M3);
      const std::uint32_t b3 = __nv_cvt_float_to_fp8(f3 * inv, __NV_SATFINITE, __NV_E4M3);
      *reinterpret_cast<std::uint32_t*>(qr + i) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    }
  }
}
}  // namespace
bool prefill_w8a8_rows_ok(int M) { return M > 48; }
int prefill_quant_rows(const std::uint16_t* x, int K, int ldx, int M, std::uint8_t* q, int ldq, float* scale) {
  if (x == nullptr || q == nullptr || scale == nullptr || M <= 0 || K <= 0 || (K & 3) != 0 || (ldx & 3) != 0 || ldx < K || ldq < K ||
      (reinterpret_cast<std::uintptr_t>(x) & 7u) != 0)
    return -1;
  quant_rows_kernel<<<M, 256>>>(x, K, ldx, q, ldq, scale);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
int prefill_quant_rows_grouped(const std::uint16_t* x, int K, int ldx, int M, std::uint8_t* q, int ldq, float* scale) {
  if (x == nullptr || q == nullptr || scale == nullptr || M <= 0 || K <= 0 || (K % 64) != 0 || (ldx & 3) != 0 || ldx < K || ldq < K ||
      (reinterpret_cast<std::uintptr_t>(x) & 7u) != 0)
    return -1;
  quant_rows_grouped_kernel<<<M, 256>>>(x, K, ldx, q, ldq, scale);
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
int prefill_gemm_w8a8(GemmOut out, const std::uint8_t* A8, int lda, const float* a_scale, const std::uint8_t* W, int M, int N, int K,
                      const GemmEpilogue& ep, float* ws, std::size_t ws_bytes, int mode) {
  if (mode != 0 && mode != kPrefillW8a8Grouped && mode != kPrefillW8a8Promote32) return -1;
  if (A8 == nullptr || a_scale == nullptr || W == nullptr || !prefill_w8a8_rows_ok(M) || N <= 0 || K <= 0 || (K % kBK) != 0 ||
      (lda % 16) != 0 || lda < K || (N & 1) != 0 || (ep.ldc & 1) != 0 || ep.ldc < N ||
      (reinterpret_cast<std::uintptr_t>(A8) & 15u) != 0 || (reinterpret_cast<std::uintptr_t>(W) & 15u) != 0 ||
      (out != GemmOut::kF32 && out != GemmOut::kResidual) ||
      (out == GemmOut::kF32 ? ep.out_f32 == nullptr : (ep.out_bf16 == nullptr || ep.residual == nullptr)))
    return -1;
  // Split-K plan of prefill_gemm (decided from 64-row tiles), so the K partition matches the BF16 path.
  const int gm0 = (M + 63) / 64, gn = (N + kBN - 1) / kBN, ktiles = K / kBK;
  int splits = 1;
  if (ws != nullptr && gm0 * gn < kTargetBlocks) {
    splits = std::min({kMaxSplits, (kTargetBlocks + gm0 * gn - 1) / (gm0 * gn), std::max(1, ktiles / kMinKTilesPerSplit)});
    while (splits > 1 && static_cast<std::size_t>(splits) * M * N * sizeof(float) > ws_bytes) --splits;
  }
  const int kt_per = (ktiles + splits - 1) / splits;
  splits = (ktiles + kt_per - 1) / kt_per;
  const dim3 grid(static_cast<unsigned>((M + kBM - 1) / kBM), static_cast<unsigned>(gn), static_cast<unsigned>(splits));
  float* const partial = splits > 1 ? ws : nullptr;
  if (out == GemmOut::kF32) launch<GemmOut::kF32>(mode, grid, A8, lda, a_scale, W, M, N, K, kt_per, partial, ep);
  else launch<GemmOut::kResidual>(mode, grid, A8, lda, a_scale, W, M, N, K, kt_per, partial, ep);
  if (splits > 1) {
    const std::size_t pairs = static_cast<std::size_t>(M) * N / 2;
    const unsigned blocks = static_cast<unsigned>((pairs + 255) / 256);
    const float* const rscale = mode == kPrefillW8a8Grouped ? nullptr : a_scale;  // grouped scales are applied inside the kernel
    if (out == GemmOut::kF32) splitk_reduce8_kernel<GemmOut::kF32><<<blocks, 256>>>(ws, splits, M, N, rscale, ep);
    else splitk_reduce8_kernel<GemmOut::kResidual><<<blocks, 256>>>(ws, splits, M, N, rscale, ep);
  }
  return cudaGetLastError() == cudaSuccess ? 0 : -1;
}
}  // namespace granite4
