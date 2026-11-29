// P5.1 Stage 3c: microbenchmark of a native FP8 W8A8 prefill MLP (FP8 e4m3 mma m16n8k32, FP32 accumulate) against the
// BF16-operand FP8-weight prefill GEMMs, at the Granite 4.2 8B MLP shapes. MICROBENCHMARK ONLY: nothing here is linked into
// the engine. Protocol: docs/p5-1-protocols/s3c-fp8-w8a8-PROTOCOL-2026-11-29.md.
//
//   granite4-fp8-gemm-bench [--tokens N] [--layers L] [--rounds N] [--sets S] [--promos 0|1|2|12] [--no-error] [--breakdown]
//
// One timed pass = for every prefill chunk (512 rows, last one ragged) and every layer: gate|up GEMM (f32 out), silu_mul, down
// GEMM (residual). Arms: bf16_default, bf16_bm128 (prefill_gemm) and four FP8 variants (per-token quantization of the input
// and of the activation, FP8 GEMM with the row x tensor scale epilogue, same split-K plan and workspace).
// Output: JSON lines on stdout (config, pass, breakdown, validity, error).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include "device_math.cuh"
#include "kernel_math.h"
#include "prefill_gemm.h"
using namespace granite4;
#define CK(x)                                                                                    \
  do {                                                                                           \
    const cudaError_t e_ = (x);                                                                  \
    if (e_ != cudaSuccess) {                                                                     \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(2);                                                                              \
    }                                                                                            \
  } while (0)
namespace {
constexpr int kH = 4096, kI = 12800;
constexpr int kBN = 128, kBK = 64, kThreads = 256, kPitch = 80;  // fp8 rows: 64 bytes in an 80-byte pitch (conflict free)
constexpr int kTargetBlocks = 6 * 66, kMaxSplits = 8, kMinKTilesPerSplit = 16, kSmallM = 48;

struct Ep8 {
  float scale0 = 1.0f, scale1 = 1.0f;
  int seg1 = INT32_MAX;
  const float* a_scale = nullptr;  // per row
  float* out_f32 = nullptr;
  std::uint16_t* out_bf16 = nullptr;
  const std::uint16_t* residual = nullptr;
  int ldc = 0;
};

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
template <bool Resid>
__device__ __forceinline__ void epi8(const Ep8& ep, int m, int n, float v0, float v1) {
  const std::size_t off = static_cast<std::size_t>(m) * ep.ldc + n;
  const float as = ep.a_scale[m];
  const float y0 = as * ((n < ep.seg1 ? ep.scale0 : ep.scale1) * v0);
  const float y1 = as * ((n + 1 < ep.seg1 ? ep.scale0 : ep.scale1) * v1);
  if constexpr (!Resid) {
    *reinterpret_cast<float2*>(ep.out_f32 + off) = make_float2(y0, y1);
  } else {
    const std::uint32_t r = *reinterpret_cast<const std::uint32_t*>(ep.residual + off);
    const float o0 = dev::bf16_lo(r) + y0;
    const float o1 = dev::bf16_hi(r) + y1;
    *reinterpret_cast<std::uint32_t*>(ep.out_bf16 + off) =
        static_cast<std::uint32_t>(dev::f32_to_bf16(o0)) | (static_cast<std::uint32_t>(dev::f32_to_bf16(o1)) << 16);
  }
}

// C[M][N] = (A8[M][K] x W8[N][K]^T), per-row A scale and per-tensor W scale in the epilogue. Same blocking as gemm_fp8w_kernel.
// PR = accumulator promotion (Stage 3c addendum): 0 = every mma accumulates into the running FP32 accumulator (hardware
// accumulation precision); 1 = the mma instructions of one 64-element K tile accumulate into zeroed registers that are added
// to the running accumulator once per tile; 2 = one add per mma (k32).
template <bool Resid, int BM, int ST, int PR>
__global__ void __launch_bounds__(kThreads)
    gemm_w8a8_kernel(const std::uint8_t* __restrict__ A, int lda, const std::uint8_t* __restrict__ W, int M, int N, int K,
                     int kt_per, float* __restrict__ partial, Ep8 ep) {
  constexpr int kWarpsM = 2, kWarpsN = 4;
  constexpr int MI = BM / kWarpsM / 16;
  constexpr int NI = kBN / kWarpsN / 8;
  constexpr int kWarpM = BM / kWarpsM, kWarpN = kBN / kWarpsN;
  constexpr int kAChunks = BM * kBK / 16, kWChunks = kBN * kBK / 16;
  constexpr int kStageBytes = (BM + kBN) * kPitch;
  extern __shared__ __align__(16) std::uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int wm = warp / kWarpsN, wn = warp % kWarpsN;
  const int g = lane >> 2, t4 = lane & 3;
  const int m0 = blockIdx.x * BM, n0 = blockIdx.y * kBN;
  const int kt0 = blockIdx.z * kt_per;
  const int ktiles = min(kt_per, K / kBK - kt0);
  auto issue = [&](int kt) {
    const int st = kt % ST;
    const int k0 = (kt0 + kt) * kBK;
    std::uint8_t* const as = smem + st * kStageBytes;
    std::uint8_t* const ws = as + BM * kPitch;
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
  for (int s = 0; s < ST - 1; ++s) {
    if (s < ktiles) issue(s);
    cp_async_commit();
  }
  for (int kt = 0; kt < ktiles; ++kt) {
    float tmp[PR != 0 ? MI : 1][PR != 0 ? NI : 1][4];
    if constexpr (PR != 0) {
#pragma unroll
      for (int i = 0; i < MI; ++i)
#pragma unroll
        for (int j = 0; j < NI; ++j)
#pragma unroll
          for (int r = 0; r < 4; ++r) tmp[i][j][r] = 0.0f;
    }
    cp_async_wait<ST - 2>();
    __syncthreads();
    if (kt + ST - 1 < ktiles) issue(kt + ST - 1);
    cp_async_commit();
    const std::uint8_t* const as = smem + (kt % ST) * kStageBytes;
    const std::uint8_t* const wsm = as + BM * kPitch;
#pragma unroll
    for (int ks = 0; ks < kBK; ks += 32) {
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
        for (int mi = 0; mi < MI; ++mi) {
          if constexpr (PR == 0) mma_e4m3_16832(acc[mi][ni], af[mi], b0, b1);
          else mma_e4m3_16832(tmp[mi][ni], af[mi], b0, b1);
        }
      }
      if constexpr (PR == 2) {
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
    if constexpr (PR == 1) {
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
          epi8<Resid>(ep, r, c, acc[mi][ni][2 * h], acc[mi][ni][2 * h + 1]);
      }
    }
  }
}
template <bool Resid>
__global__ void reduce8_kernel(const float* __restrict__ partial, int splits, int M, int N, Ep8 ep) {
  const std::size_t p = static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  const std::size_t total = static_cast<std::size_t>(M) * N / 2;
  if (p >= total) return;
  const std::size_t e = p * 2;
  float s0 = 0.0f, s1 = 0.0f;
  for (int z = 0; z < splits; ++z) {
    const float2 v = *reinterpret_cast<const float2*>(partial + static_cast<std::size_t>(z) * M * N + e);
    s0 += v.x;
    s1 += v.y;
  }
  epi8<Resid>(ep, static_cast<int>(e / N), static_cast<int>(e % N), s0, s1);
}

// Per-token quantization: row [K] bf16 -> e4m3 bytes and scale = amax / 448 (1 for an all-zero row).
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

template <bool Resid, int BM, int ST, int PR>
void launch8(dim3 grid, const std::uint8_t* A, int lda, const std::uint8_t* W, int M, int N, int K, int kt_per, float* partial,
             const Ep8& ep) {
  constexpr int smem = ST * (BM + kBN) * kPitch;
  static const bool opted = cudaFuncSetAttribute(gemm_w8a8_kernel<Resid, BM, ST, PR>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                 smem) == cudaSuccess;
  (void)opted;
  gemm_w8a8_kernel<Resid, BM, ST, PR><<<grid, kThreads, smem>>>(A, lda, W, M, N, K, kt_per, partial, ep);
}
struct Variant {
  int bm, st, pr;
};
template <bool Resid>
void gemm8(const Variant& v, const std::uint8_t* A, int lda, const std::uint8_t* W, int M, int N, int K, float* ws,
           std::size_t ws_bytes, const Ep8& ep) {
  // Split-K plan identical to prefill_gemm's plan_gemm (decided from the 64-row geometry; 16-row tile below kSmallM is not
  // modelled: chunks are >= 467 rows here).
  const int gm0 = (M + 63) / 64, gn = (N + kBN - 1) / kBN, ktiles = K / kBK;
  int splits = 1;
  if (ws != nullptr && gm0 * gn < kTargetBlocks) {
    splits = std::min({kMaxSplits, (kTargetBlocks + gm0 * gn - 1) / (gm0 * gn), std::max(1, ktiles / kMinKTilesPerSplit)});
    while (splits > 1 && static_cast<std::size_t>(splits) * M * N * sizeof(float) > ws_bytes) --splits;
  }
  const int kt_per = (ktiles + splits - 1) / splits;
  splits = (ktiles + kt_per - 1) / kt_per;
  const dim3 grid(static_cast<unsigned>((M + v.bm - 1) / v.bm), static_cast<unsigned>(gn), static_cast<unsigned>(splits));
  float* const partial = splits > 1 ? ws : nullptr;
#define G8(BMV, STV)                                                                                         \
  if (v.bm == BMV && v.st == STV) {                                                                          \
    if (v.pr == 0) launch8<Resid, BMV, STV, 0>(grid, A, lda, W, M, N, K, kt_per, partial, ep);              \
    else if (v.pr == 1) launch8<Resid, BMV, STV, 1>(grid, A, lda, W, M, N, K, kt_per, partial, ep);         \
    else launch8<Resid, BMV, STV, 2>(grid, A, lda, W, M, N, K, kt_per, partial, ep);                        \
  } else
  G8(64, 3) G8(128, 2) G8(128, 3) G8(128, 4)
  else {
    std::fprintf(stderr, "unregistered FP8 variant bm %d st %d\n", v.bm, v.st);
    std::exit(2);
  }
  if (splits > 1) {
    const std::size_t pairs = static_cast<std::size_t>(M) * N / 2;
    reduce8_kernel<Resid><<<static_cast<unsigned>((pairs + 255) / 256), 256>>>(ws, splits, M, N, ep);
  }
  CK(cudaGetLastError());
}

struct Arm {
  std::string name;
  bool fp8;
  PrefillGemmOptions opts;  // bf16 arms
  Variant var;              // fp8 arms
};
struct WeightSet {
  std::uint8_t *gu, *d;
};
struct Buffers {
  std::uint16_t *hidden, *normed, *act;
  std::uint8_t *normed8, *act8;
  float *nscale, *ascale, *gu, *ws;
  std::size_t ws_bytes;
};
void check(int rc, const char* what) {
  if (rc != 0) {
    std::fprintf(stderr, "%s failed\n", what);
    std::exit(3);
  }
}
void quant(const std::uint16_t* x, int K, int M, std::uint8_t* q, float* s) {
  quant_rows_kernel<<<M, 256>>>(x, K, K, q, K, s);
  CK(cudaGetLastError());
}
// One layer's MLP for M rows. ev (optional) receives 5 events: after quant1, gate|up, silu, quant2, down.
void mlp(const Arm& arm, const WeightSet& w, const Buffers& b, int M, cudaEvent_t* ev) {
  GemmEpilogue gu;
  gu.scale0 = 0.003f;
  gu.scale1 = gu.scale2 = 0.004f;
  gu.seg1 = gu.seg2 = kI;
  gu.out_f32 = b.gu;
  gu.ldc = 2 * kI;
  GemmEpilogue down;
  down.scale0 = down.scale1 = down.scale2 = 0.001f;
  down.out_bf16 = b.hidden;
  down.residual = b.hidden;
  down.ldc = kH;
  if (!arm.fp8) {
    if (ev) CK(cudaEventRecord(ev[0]));  // no quantization stage: its interval is empty
    check(prefill_gemm(GemmOut::kF32, b.normed, kH, w.gu, M, 2 * kI, kH, gu, b.ws, b.ws_bytes, &arm.opts), "gate|up");
    if (ev) CK(cudaEventRecord(ev[1]));
    check(prefill_silu_mul(b.gu, kI, M, b.act), "silu");
    if (ev) { CK(cudaEventRecord(ev[2])); CK(cudaEventRecord(ev[3])); }
    check(prefill_gemm(GemmOut::kResidual, b.act, kI, w.d, M, kH, kI, down, b.ws, b.ws_bytes, &arm.opts), "down");
    if (ev) CK(cudaEventRecord(ev[4]));
    return;
  }
  Ep8 e1;
  e1.scale0 = 0.003f;
  e1.scale1 = 0.004f;
  e1.seg1 = kI;
  e1.a_scale = b.nscale;
  e1.out_f32 = b.gu;
  e1.ldc = 2 * kI;
  Ep8 e2;
  e2.scale0 = e2.scale1 = 0.001f;
  e2.a_scale = b.ascale;
  e2.out_bf16 = b.hidden;
  e2.residual = b.hidden;
  e2.ldc = kH;
  quant(b.normed, kH, M, b.normed8, b.nscale);
  if (ev) CK(cudaEventRecord(ev[0]));
  gemm8<false>(arm.var, b.normed8, kH, w.gu, M, 2 * kI, kH, b.ws, b.ws_bytes, e1);
  if (ev) CK(cudaEventRecord(ev[1]));
  check(prefill_silu_mul(b.gu, kI, M, b.act), "silu");
  if (ev) CK(cudaEventRecord(ev[2]));
  quant(b.act, kI, M, b.act8, b.ascale);
  if (ev) CK(cudaEventRecord(ev[3]));
  gemm8<true>(arm.var, b.act8, kI, w.d, M, kH, kI, b.ws, b.ws_bytes, e2);
  if (ev) CK(cudaEventRecord(ev[4]));
}

std::uint16_t* upload_bf16(const std::vector<std::uint16_t>& h) {
  std::uint16_t* d;
  CK(cudaMalloc(&d, h.size() * 2));
  CK(cudaMemcpy(d, h.data(), h.size() * 2, cudaMemcpyHostToDevice));
  return d;
}
double gauss(Xorshift64& rng) {
  double s = 0;
  for (int i = 0; i < 12; ++i) s += rng.next_float_range(0.5);  // uniform [-0.5, 0.5], variance 1/12 each
  return s;                                                      // sd 1
}
std::vector<std::uint16_t> make_acts(int M, int dist, Xorshift64& rng) {
  std::vector<std::uint16_t> h(static_cast<std::size_t>(M) * kH);
  for (int r = 0; r < M; ++r)
    for (int c = 0; c < kH; ++c) {
      double v = gauss(rng);
      if (dist == 2 && c % 1024 == 7) v *= 20.0;  // 4 outlier channels of 4,096
      h[static_cast<std::size_t>(r) * kH + c] = f32_to_bf16_host(static_cast<float>(v));
    }
  return h;
}
template <typename T>
std::vector<T> download(const T* d, std::size_t n) {
  std::vector<T> h(n);
  CK(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost));
  return h;
}
double rel_rms(const std::vector<float>& a, const std::vector<float>& ref) {
  double num = 0, den = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    const double d = static_cast<double>(a[i]) - ref[i];
    num += d * d;
    den += static_cast<double>(ref[i]) * ref[i];
  }
  return std::sqrt(num / std::max(den, 1e-300));
}
std::vector<float> bf16_vec(const std::vector<std::uint16_t>& v) {
  std::vector<float> o(v.size());
  for (std::size_t i = 0; i < v.size(); ++i) o[i] = bf16_to_f32_host(v[i]);
  return o;
}
}  // namespace

int main(int argc, char** argv) {
  int tokens = 29651, layers = 40, rounds = 20, nsets = 4;
  bool do_error = true, breakdown = false;
  std::vector<int> promos;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--tokens") tokens = std::atoi(next());
    else if (a == "--layers") layers = std::atoi(next());
    else if (a == "--rounds") rounds = std::atoi(next());
    else if (a == "--sets") nsets = std::atoi(next());
    else if (a == "--no-error") do_error = false;
    else if (a == "--promos") {
      for (const char* c = next(); *c; ++c) promos.push_back(*c - '0');
    }
    else if (a == "--breakdown") breakdown = true;
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  const int C = 512;
  if (promos.empty()) promos = {0};
  std::vector<Arm> arms;
  {
    Arm a;
    a.fp8 = false;
    a.name = "bf16_default";
    arms.push_back(a);
    a.name = "bf16_bm128";
    a.opts.bm = 128;
    arms.push_back(a);
    a.fp8 = true;
    a.opts.bm = 0;
    // run 1 (protocol): promotion 0 only. Run 2 (addendum): promotion 1 and 2. --promos selects the set.
    const int tile[4][2] = {{64, 3}, {128, 2}, {128, 3}, {128, 4}};
    for (int pr : promos)
      for (const auto& t : tile) {
        a.var = {t[0], t[1], pr};
        a.name = "fp8" + (pr ? "p" + std::to_string(pr) : std::string()) + "_bm" + std::to_string(t[0]) + "_st" + std::to_string(t[1]);
        arms.push_back(a);
      }
  }
  Xorshift64 rng(0x3c01);
  std::vector<WeightSet> sets(nsets);
  auto rand_fp8 = [&](std::size_t n) {
    std::vector<std::uint8_t> h(n);
    for (auto& x : h) x = fp8_e4m3_encode(rng.next_float_range(2.0), nullptr);
    std::uint8_t* d;
    CK(cudaMalloc(&d, n));
    CK(cudaMemcpy(d, h.data(), n, cudaMemcpyHostToDevice));
    return d;
  };
  for (auto& w : sets) {
    w.gu = rand_fp8(static_cast<std::size_t>(2 * kI) * kH);
    w.d = rand_fp8(static_cast<std::size_t>(kH) * kI);
  }
  Buffers b{};
  {
    std::vector<std::uint16_t> n = make_acts(C, 1, rng);
    b.normed = upload_bf16(n);
  }
  CK(cudaMalloc(&b.hidden, static_cast<std::size_t>(C) * kH * 2));
  CK(cudaMemset(b.hidden, 0, static_cast<std::size_t>(C) * kH * 2));
  CK(cudaMalloc(&b.act, static_cast<std::size_t>(C) * kI * 2));
  CK(cudaMalloc(&b.normed8, static_cast<std::size_t>(C) * kH));
  CK(cudaMalloc(&b.act8, static_cast<std::size_t>(C) * kI));
  CK(cudaMalloc(&b.nscale, C * sizeof(float)));
  CK(cudaMalloc(&b.ascale, C * sizeof(float)));
  CK(cudaMalloc(&b.gu, static_cast<std::size_t>(C) * 2 * kI * 4));
  b.ws_bytes = prefill_gemm_workspace_bytes(64, 2 * kI) / 4;  // the engine's split-K workspace
  CK(cudaMalloc(&b.ws, b.ws_bytes));
  const double per_row = 2.0 * (2.0 * kI * kH + static_cast<double>(kH) * kI);
  const double flops = per_row * tokens * layers;
  std::printf("{\"kind\":\"config\",\"tokens\":%d,\"layers\":%d,\"rounds\":%d,\"sets\":%d,\"chunk\":%d,\"mlp_gemm_flops\":%.6e,"
              "\"H\":%d,\"I\":%d,\"arms\":[",
              tokens, layers, rounds, nsets, C, flops, kH, kI);
  for (std::size_t a = 0; a < arms.size(); ++a) std::printf("%s\"%s\"", a ? "," : "", arms[a].name.c_str());
  std::printf("]}\n");
  CK(cudaDeviceSynchronize());

  // ---- Kernel validity (C2): pre-quantized A with row scale 1 vs prefill_gemm on the decoded values.
  {
    const int M = 512;
    Xorshift64 vr(0x3c02);
    std::vector<std::uint8_t> a8(static_cast<std::size_t>(M) * kI);
    std::vector<std::uint16_t> abf(a8.size());
    for (std::size_t i = 0; i < a8.size(); ++i) {
      a8[i] = fp8_e4m3_encode(vr.next_float_range(2.0), nullptr);
      abf[i] = fp8_e4m3_to_bf16(a8[i]);
    }
    std::uint8_t* d_a8;
    std::uint16_t* d_abf;
    float* d_one;
    std::vector<float> ones(M, 1.0f);
    CK(cudaMalloc(&d_a8, a8.size()));
    CK(cudaMemcpy(d_a8, a8.data(), a8.size(), cudaMemcpyHostToDevice));
    d_abf = upload_bf16(abf);
    CK(cudaMalloc(&d_one, M * 4));
    CK(cudaMemcpy(d_one, ones.data(), M * 4, cudaMemcpyHostToDevice));
    float *d_ref, *d_got;
    CK(cudaMalloc(&d_ref, static_cast<std::size_t>(M) * 2 * kI * 4));
    CK(cudaMalloc(&d_got, static_cast<std::size_t>(M) * 2 * kI * 4));
    // gate|up (K = H: the first M x H bytes of the buffer, row pitch H)
    GemmEpilogue g;
    g.scale0 = g.scale1 = g.scale2 = 0.003f;
    g.out_f32 = d_ref;
    g.ldc = 2 * kI;
    std::vector<std::uint16_t> abf_h(abf.begin(), abf.begin() + static_cast<std::size_t>(M) * kH);
    std::uint16_t* d_abf_h = upload_bf16(abf_h);
    std::vector<std::uint8_t> a8_h(a8.begin(), a8.begin() + static_cast<std::size_t>(M) * kH);
    std::uint8_t* d_a8_h;
    CK(cudaMalloc(&d_a8_h, a8_h.size()));
    CK(cudaMemcpy(d_a8_h, a8_h.data(), a8_h.size(), cudaMemcpyHostToDevice));
    check(prefill_gemm(GemmOut::kF32, d_abf_h, kH, sets[0].gu, M, 2 * kI, kH, g, b.ws, b.ws_bytes, nullptr), "validity ref gate|up");
    for (const int pr : promos) {
    Ep8 e;
    e.scale0 = e.scale1 = 0.003f;
    e.a_scale = d_one;
    e.out_f32 = d_got;
    e.ldc = 2 * kI;
    gemm8<false>({128, 3, pr}, d_a8_h, kH, sets[0].gu, M, 2 * kI, kH, b.ws, b.ws_bytes, e);
    CK(cudaDeviceSynchronize());
    const double r_gu = rel_rms(download(d_got, static_cast<std::size_t>(M) * 2 * kI), download(d_ref, static_cast<std::size_t>(M) * 2 * kI));
    // down (K = I), residual 0: bf16 outputs
    CK(cudaMemset(b.hidden, 0, static_cast<std::size_t>(M) * kH * 2));
    GemmEpilogue dn;
    dn.scale0 = dn.scale1 = dn.scale2 = 0.001f;
    dn.out_bf16 = b.hidden;
    dn.residual = b.hidden;
    dn.ldc = kH;
    check(prefill_gemm(GemmOut::kResidual, d_abf, kI, sets[0].d, M, kH, kI, dn, b.ws, b.ws_bytes, nullptr), "validity ref down");
    const std::vector<float> ref_dn = bf16_vec(download(b.hidden, static_cast<std::size_t>(M) * kH));
    CK(cudaMemset(b.hidden, 0, static_cast<std::size_t>(M) * kH * 2));
    Ep8 e2;
    e2.scale0 = e2.scale1 = 0.001f;
    e2.a_scale = d_one;
    e2.out_bf16 = b.hidden;
    e2.residual = b.hidden;
    e2.ldc = kH;
    gemm8<true>({128, 3, pr}, d_a8, kI, sets[0].d, M, kH, kI, b.ws, b.ws_bytes, e2);
    CK(cudaDeviceSynchronize());
    const double r_dn = rel_rms(bf16_vec(download(b.hidden, static_cast<std::size_t>(M) * kH)), ref_dn);
    std::printf("{\"kind\":\"validity\",\"promo\":%d,\"gate_up_rel_rms\":%.6e,\"down_rel_rms\":%.6e,\"limit\":1e-3}\n", pr, r_gu, r_dn);
    }
    CK(cudaFree(d_a8)); CK(cudaFree(d_abf)); CK(cudaFree(d_one)); CK(cudaFree(d_ref)); CK(cudaFree(d_got));
    CK(cudaFree(d_abf_h)); CK(cudaFree(d_a8_h));
    CK(cudaMemset(b.hidden, 0, static_cast<std::size_t>(C) * kH * 2));
  }

  // ---- Activation-quantization error (C3): one chunk, two input distributions.
  if (do_error) {
    const int M = 512;
    Arm bf = arms[0];
    for (const int pr : promos)
    for (int dist = 1; dist <= 2; ++dist) {
      // fp8_bm128_st3 of promotion pr (the tile variants of one promotion accumulate in the same order)
      const std::string want = "fp8" + (pr ? "p" + std::to_string(pr) : std::string()) + "_bm128_st3";
      Arm f8 = arms[0];
      for (const Arm& x : arms) if (x.name == want) f8 = x;
      Xorshift64 er(0x3c03 + dist);
      std::uint16_t* d_n = upload_bf16(make_acts(M, dist, er));
      CK(cudaMemcpy(b.normed, d_n, static_cast<std::size_t>(M) * kH * 2, cudaMemcpyDeviceToDevice));
      CK(cudaFree(d_n));
      // BF16 reference chain.
      CK(cudaMemset(b.hidden, 0, static_cast<std::size_t>(M) * kH * 2));
      mlp(bf, sets[0], b, M, nullptr);
      CK(cudaDeviceSynchronize());
      const std::vector<float> gu_ref = download(b.gu, static_cast<std::size_t>(M) * 2 * kI);
      const std::vector<float> out_ref = bf16_vec(download(b.hidden, static_cast<std::size_t>(M) * kH));
      // keep the BF16 activation for (b)
      std::uint16_t* d_act_ref;
      CK(cudaMalloc(&d_act_ref, static_cast<std::size_t>(M) * kI * 2));
      CK(cudaMemcpy(d_act_ref, b.act, static_cast<std::size_t>(M) * kI * 2, cudaMemcpyDeviceToDevice));
      // FP8 chain (c) and its gate|up output (a).
      CK(cudaMemset(b.hidden, 0, static_cast<std::size_t>(M) * kH * 2));
      mlp(f8, sets[0], b, M, nullptr);
      CK(cudaDeviceSynchronize());
      const std::vector<float> gu_f8 = download(b.gu, static_cast<std::size_t>(M) * 2 * kI);
      const std::vector<float> out_f8 = bf16_vec(download(b.hidden, static_cast<std::size_t>(M) * kH));
      // (b): FP8 down fed the BF16 path's activation.
      CK(cudaMemset(b.hidden, 0, static_cast<std::size_t>(M) * kH * 2));
      quant(d_act_ref, kI, M, b.act8, b.ascale);
      Ep8 e2;
      e2.scale0 = e2.scale1 = 0.001f;
      e2.a_scale = b.ascale;
      e2.out_bf16 = b.hidden;
      e2.residual = b.hidden;
      e2.ldc = kH;
      gemm8<true>(f8.var, b.act8, kI, sets[0].d, M, kH, kI, b.ws, b.ws_bytes, e2);
      CK(cudaDeviceSynchronize());
      const std::vector<float> down_f8 = bf16_vec(download(b.hidden, static_cast<std::size_t>(M) * kH));
      // (b) reference: BF16 down on the same activation.
      CK(cudaMemset(b.hidden, 0, static_cast<std::size_t>(M) * kH * 2));
      GemmEpilogue dn;
      dn.scale0 = dn.scale1 = dn.scale2 = 0.001f;
      dn.out_bf16 = b.hidden;
      dn.residual = b.hidden;
      dn.ldc = kH;
      check(prefill_gemm(GemmOut::kResidual, d_act_ref, kI, sets[0].d, M, kH, kI, dn, b.ws, b.ws_bytes, nullptr), "error ref down");
      const std::vector<float> down_ref = bf16_vec(download(b.hidden, static_cast<std::size_t>(M) * kH));
      CK(cudaFree(d_act_ref));
      std::printf("{\"kind\":\"error\",\"promo\":%d,\"dist\":\"D%d\",\"gate_up_rel_rms\":%.6e,\"down_rel_rms\":%.6e,\"chained_mlp_rel_rms\":%.6e,\"limit_chained\":0.06}\n",
                  pr, dist, rel_rms(gu_f8, gu_ref), rel_rms(down_f8, down_ref), rel_rms(out_f8, out_ref));
    }
  }

  // ---- Timing.
  auto pass = [&](const Arm& arm, std::vector<cudaEvent_t>* evs) {
    const int nchunks = (tokens + C - 1) / C;
    if (evs) CK(cudaEventRecord((*evs)[0]));
    for (int c = 0; c < nchunks; ++c) {
      const int M = std::min(C, tokens - c * C);
      for (int l = 0; l < layers; ++l) mlp(arm, sets[l % nsets], b, M, nullptr);
      if (evs) CK(cudaEventRecord((*evs)[c + 1]));
    }
  };
  std::vector<cudaEvent_t> ev(256);
  for (auto& e : ev) CK(cudaEventCreate(&e));
  for (int w = 0; w < 2; ++w) {
    pass(arms[0], nullptr);
    CK(cudaDeviceSynchronize());
  }
  const int na = static_cast<int>(arms.size());
  const int nchunks = (tokens + C - 1) / C;
  for (int r = 0; r < rounds; ++r) {
    for (int k = 0; k < na; ++k) {
      const int a = (k + r) % na;
      CK(cudaMemset(b.hidden, 0, static_cast<std::size_t>(C) * kH * 2));
      pass(arms[a], &ev);
      CK(cudaEventSynchronize(ev[nchunks]));
      CK(cudaGetLastError());
      float total = 0.0f;
      for (int c = 0; c < nchunks; ++c) {
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev[c], ev[c + 1]));
        total += ms;
      }
      std::printf("{\"kind\":\"pass\",\"round\":%d,\"pos\":%d,\"arm\":\"%s\",\"total_ms\":%.5f}\n", r, k, arms[a].name.c_str(), total);
    }
  }
  if (breakdown) {
    // Descriptive: event pairs around every stage, summed over a pass (perturbs timing; not used for the decision).
    for (const Arm& arm : arms) {
      std::vector<cudaEvent_t> gev(static_cast<std::size_t>(nchunks) * layers * 5 + 1);
      for (auto& e : gev) CK(cudaEventCreate(&e));
      int g = 0;
      CK(cudaEventRecord(gev.back()));
      for (int c = 0; c < nchunks; ++c) {
        const int M = std::min(C, tokens - c * C);
        for (int l = 0; l < layers; ++l) {
          mlp(arm, sets[l % nsets], b, M, &gev[g]);
          g += 5;
        }
      }
      CK(cudaEventSynchronize(gev[g - 1]));
      double sum[5] = {0, 0, 0, 0, 0};
      cudaEvent_t prev = gev.back();
      for (int i = 0; i < g; ++i) {
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, prev, gev[i]));
        sum[i % 5] += ms;
        prev = gev[i];
      }
      std::printf("{\"kind\":\"breakdown\",\"arm\":\"%s\",\"quant_in_ms\":%.3f,\"gate_up_ms\":%.3f,\"silu_ms\":%.3f,\"quant_act_ms\":%.3f,\"down_ms\":%.3f}\n",
                  arm.name.c_str(), sum[0], sum[1], sum[2], sum[3], sum[4]);
      for (auto& e : gev) CK(cudaEventDestroy(e));
    }
  }
  return 0;
}
