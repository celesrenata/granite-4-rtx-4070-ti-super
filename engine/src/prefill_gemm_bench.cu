// P5.1 Stage 3b: same-harness A/B of the BF16-operand FP8-weight prefill GEMMs at the production shape.
//
//   granite4-prefill-gemm-bench [--tokens N] [--layers L] [--rounds N] [--sets S] [--breakdown]
//                               --arm NAME=SPEC [--arm NAME=SPEC ...]
//
// SPEC is a comma list of chunk=256|512|1024|2048 (default 512), fuse=0|1 (fused gate|up + SiLU*up),
// bm=128, stages=3 (empty = defaults). Granite 4.2 8B: H 4096, I 12800, nq 4096, nqkv 6144.
// One timed pass is the GEMM work of a cold prefill: for every chunk of C rows (the last one ragged), for
// every layer in forward order, q|k|v (K = H), O projection (residual, K = nq), gate|up (K = H, N = 2I, f32
// out + prefill_silu_mul, or the fused epilogue) and down (residual, K = I). S distinct random FP8 weight
// sets are cycled over the layers (each is larger than the L2). Attention, RMSNorm and RoPE are not run.
// Timing is cudaEvent GPU time: one event pair around the pass, one cudaEventSynchronize; per-chunk
// intervals are recorded too. Rounds rotate the arm order; two untimed warm-up passes of the first arm.
// After the timed rounds each arm runs a hash pass (FNV-1a over the final hidden state of every chunk).
// Arms with the same chunk size must hash equal (the other options are bit-identical by design); arms with
// different chunk sizes may differ. --breakdown adds one extra descriptive pass per arm with an event pair
// around every GEMM group (perturbs timing, so it is not used for A/B).
// Output: one JSON object per line on stdout (config, pass records, breakdown records, hash lines).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <cuda_runtime.h>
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
struct Arm {
  std::string name;
  int chunk = 512;
  bool fuse = false;
  PrefillGemmOptions opts;
};
Arm parse_arm(const std::string& kv) {
  Arm a;
  const std::size_t eq = kv.find('=');
  a.name = kv.substr(0, eq);
  const std::string spec = eq == std::string::npos ? "" : kv.substr(eq + 1);
  std::size_t i = 0;
  while (i < spec.size()) {
    std::size_t j = spec.find(',', i);
    if (j == std::string::npos) j = spec.size();
    const std::string item = spec.substr(i, j - i);
    const std::size_t e2 = item.find('=');
    if (e2 != std::string::npos) {
      const std::string k = item.substr(0, e2);
      const int v = std::atoi(item.c_str() + e2 + 1);
      if (k == "chunk") a.chunk = v;
      else if (k == "fuse") a.fuse = v != 0;
      else if (k == "bm") a.opts.bm = v;
      else if (k == "stages") a.opts.stages = v;
      else {
        std::fprintf(stderr, "unknown spec key %s\n", k.c_str());
        std::exit(2);
      }
    }
    i = j + 1;
  }
  return a;
}
constexpr int kH = 4096, kI = 12800, kNq = 4096, kNqkv = 6144;
struct WeightSet {
  std::uint8_t *qkv, *o, *gu, *d;
};
struct Buffers {
  std::uint16_t *hidden, *normed, *attn, *qkv, *act, *hidden0;
  float* gu;
  float* ws;
  std::size_t ws_bytes;
};
// One layer's four GEMM groups for a chunk of M rows. ev (optional) receives 4 events after each group.
void layer(const Arm& arm, const WeightSet& w, const Buffers& b, int M, cudaEvent_t* ev) {
  GemmEpilogue qkv;
  qkv.scale0 = qkv.scale1 = qkv.scale2 = 0.003f;
  qkv.seg1 = qkv.seg2 = kNqkv;
  qkv.out_bf16 = b.qkv;
  qkv.ldc = kNqkv;
  GemmEpilogue o;
  o.scale0 = o.scale1 = o.scale2 = 0.003f;
  o.out_bf16 = b.hidden;
  o.residual = b.hidden;
  o.ldc = kH;
  GemmEpilogue gu;
  gu.scale0 = 0.003f;
  gu.scale1 = gu.scale2 = 0.004f;
  gu.seg1 = gu.seg2 = kI;
  gu.out_f32 = b.gu;
  gu.ldc = 2 * kI;
  GemmEpilogue down = o;
  down.scale0 = down.scale1 = down.scale2 = 0.001f;
  auto chk = [&](int rc, const char* what) {
    if (rc != 0) {
      std::fprintf(stderr, "%s failed (arm %s, M %d)\n", what, arm.name.c_str(), M);
      std::exit(3);
    }
  };
  chk(prefill_gemm(GemmOut::kBf16, b.normed, kH, w.qkv, M, kNqkv, kH, qkv, b.ws, b.ws_bytes, &arm.opts), "qkv");
  if (ev) CK(cudaEventRecord(ev[0]));
  chk(prefill_gemm(GemmOut::kResidual, b.attn, kNq, w.o, M, kH, kNq, o, b.ws, b.ws_bytes, &arm.opts), "o");
  if (ev) CK(cudaEventRecord(ev[1]));
  int fused = 1;
  if (arm.fuse) {
    GemmEpilogue fe;
    fe.scale0 = 0.003f;
    fe.scale1 = 0.004f;
    fe.out_bf16 = b.act;
    fe.ldc = kI;
    fused = prefill_gemm_gate_up_silu(b.normed, kH, w.gu, M, kI, kH, fe, b.ws, b.ws_bytes, &arm.opts);
    if (fused < 0) chk(-1, "fused gate|up");
  }
  if (fused != 0) {
    chk(prefill_gemm(GemmOut::kF32, b.normed, kH, w.gu, M, 2 * kI, kH, gu, b.ws, b.ws_bytes, &arm.opts), "gate|up");
    chk(prefill_silu_mul(b.gu, kI, M, b.act), "silu");
  }
  if (ev) CK(cudaEventRecord(ev[2]));
  chk(prefill_gemm(GemmOut::kResidual, b.act, kI, w.d, M, kH, kI, down, b.ws, b.ws_bytes, &arm.opts), "down");
  if (ev) CK(cudaEventRecord(ev[3]));
}
std::uint16_t* rand_bf16(std::size_t n, Xorshift64& rng, double range) {
  std::vector<std::uint16_t> h(n);
  for (auto& x : h) x = f32_to_bf16_host(rng.next_float_range(range));
  std::uint16_t* d;
  CK(cudaMalloc(&d, n * 2));
  CK(cudaMemcpy(d, h.data(), n * 2, cudaMemcpyHostToDevice));
  return d;
}
}  // namespace
int main(int argc, char** argv) {
  int tokens = 29651, layers = 40, rounds = 15, nsets = 4;
  bool breakdown = false;
  std::vector<Arm> arms;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--tokens") tokens = std::atoi(next());
    else if (a == "--layers") layers = std::atoi(next());
    else if (a == "--rounds") rounds = std::atoi(next());
    else if (a == "--sets") nsets = std::atoi(next());
    else if (a == "--breakdown") breakdown = true;
    else if (a == "--arm") arms.push_back(parse_arm(next()));
    else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (arms.empty()) {
    std::fprintf(stderr, "need at least one --arm\n");
    return 2;
  }
  int cmax = 0;
  for (const Arm& a : arms) {
    if (a.chunk != 256 && a.chunk != 512 && a.chunk != 1024 && a.chunk != 2048) {
      std::fprintf(stderr, "chunk must be 256, 512, 1024 or 2048\n");
      return 2;
    }
    cmax = std::max(cmax, a.chunk);
  }
  Xorshift64 rng(0x3b01);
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
    w.qkv = rand_fp8(static_cast<std::size_t>(kNqkv) * kH);
    w.o = rand_fp8(static_cast<std::size_t>(kH) * kNq);
    w.gu = rand_fp8(static_cast<std::size_t>(2 * kI) * kH);
    w.d = rand_fp8(static_cast<std::size_t>(kH) * kI);
  }
  Buffers b{};
  b.hidden0 = rand_bf16(static_cast<std::size_t>(cmax) * kH, rng, 2.0);
  b.normed = rand_bf16(static_cast<std::size_t>(cmax) * kH, rng, 2.0);
  b.attn = rand_bf16(static_cast<std::size_t>(cmax) * kNq, rng, 2.0);
  CK(cudaMalloc(&b.hidden, static_cast<std::size_t>(cmax) * kH * 2));
  CK(cudaMalloc(&b.qkv, static_cast<std::size_t>(cmax) * kNqkv * 2));
  CK(cudaMalloc(&b.act, static_cast<std::size_t>(cmax) * kI * 2));
  CK(cudaMalloc(&b.gu, static_cast<std::size_t>(cmax) * 2 * kI * 4));
  // The engine's split-K workspace (prefill_ws_bytes): the widest GEMM at a quarter of the maximum split.
  b.ws_bytes = prefill_gemm_workspace_bytes(64, 2 * kI) / 4;
  CK(cudaMalloc(&b.ws, b.ws_bytes));
  CK(cudaMemcpy(b.hidden, b.hidden0, static_cast<std::size_t>(cmax) * kH * 2, cudaMemcpyDeviceToDevice));
  // GEMM FLOPs of one full pass (2 M N K per GEMM, silu excluded), identical for every chunk size.
  const double per_row =
      2.0 * (static_cast<double>(kNqkv) * kH + static_cast<double>(kH) * kNq + 2.0 * kI * kH + static_cast<double>(kH) * kI);
  const double flops = per_row * tokens * layers;
  std::printf("{\"kind\":\"config\",\"tokens\":%d,\"layers\":%d,\"rounds\":%d,\"sets\":%d,\"gemm_flops\":%.6e,"
              "\"H\":%d,\"I\":%d,\"arms\":[",
              tokens, layers, rounds, nsets, flops, kH, kI);
  for (std::size_t a = 0; a < arms.size(); ++a)
    std::printf("%s{\"name\":\"%s\",\"chunk\":%d,\"fuse\":%d,\"bm\":%d,\"stages\":%d}", a ? "," : "",
                arms[a].name.c_str(), arms[a].chunk, arms[a].fuse ? 1 : 0, arms[a].opts.bm, arms[a].opts.stages);
  std::printf("]}\n");
  // One pass of an arm. Hidden is reset from hidden0 (untimed) so every pass computes the same values.
  auto pass = [&](const Arm& arm, std::vector<cudaEvent_t>* evs, std::vector<cudaEvent_t>* gev) {
    const int nchunks = (tokens + arm.chunk - 1) / arm.chunk;
    int g = 0;
    if (evs) CK(cudaEventRecord((*evs)[0]));
    for (int c = 0; c < nchunks; ++c) {
      const int M = std::min(arm.chunk, tokens - c * arm.chunk);
      for (int l = 0; l < layers; ++l) {
        cudaEvent_t* ev = nullptr;
        if (gev) {
          ev = &(*gev)[g];
          g += 4;
        }
        layer(arm, sets[l % nsets], b, M, ev);
      }
      if (evs) CK(cudaEventRecord((*evs)[c + 1]));
    }
  };
  std::vector<cudaEvent_t> ev(512);  // >= chunks + 1 for chunk 256 over 29,651 tokens (117)
  for (auto& e : ev) CK(cudaEventCreate(&e));
  for (int w = 0; w < 2; ++w) {
    pass(arms[0], nullptr, nullptr);
    CK(cudaDeviceSynchronize());
  }
  const int na = static_cast<int>(arms.size());
  for (int r = 0; r < rounds; ++r) {
    for (int k = 0; k < na; ++k) {
      const int a = (k + r) % na;
      const int nchunks = (tokens + arms[a].chunk - 1) / arms[a].chunk;
      pass(arms[a], &ev, nullptr);
      CK(cudaEventSynchronize(ev[nchunks]));
      CK(cudaGetLastError());
      std::printf("{\"kind\":\"pass\",\"round\":%d,\"pos\":%d,\"arm\":\"%s\",\"chunk_ms\":[", r, k, arms[a].name.c_str());
      float total = 0.0f;
      for (int c = 0; c < nchunks; ++c) {
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, ev[c], ev[c + 1]));
        total += ms;
        std::printf("%s%.5f", c ? "," : "", ms);
      }
      std::printf("],\"total_ms\":%.5f}\n", total);
    }
  }
  if (breakdown) {
    // Descriptive: per-group GPU time summed over a pass (event pair around every group; perturbs timing).
    for (int a = 0; a < na; ++a) {
      const int nchunks = (tokens + arms[a].chunk - 1) / arms[a].chunk;
      std::vector<cudaEvent_t> gev(static_cast<std::size_t>(nchunks) * layers * 4 + 1);
      for (auto& e : gev) CK(cudaEventCreate(&e));
      // events: group k of (chunk, layer) = gev[4 * (c * layers + l) + k]; the interval of group k runs from the
      // previous record (group k-1, or the previous layer's last record) to its own record.
      int g = 0;
      CK(cudaEventRecord(gev.back()));
      for (int c = 0; c < nchunks; ++c) {
        const int M = std::min(arms[a].chunk, tokens - c * arms[a].chunk);
        for (int l = 0; l < layers; ++l) {
          layer(arms[a], sets[l % nsets], b, M, &gev[g]);
          g += 4;
        }
      }
      CK(cudaEventSynchronize(gev[g - 1]));
      double sum[4] = {0, 0, 0, 0};
      cudaEvent_t prev = gev.back();
      for (int i = 0; i < g; ++i) {
        float ms = 0.0f;
        CK(cudaEventElapsedTime(&ms, prev, gev[i]));
        sum[i % 4] += ms;
        prev = gev[i];
      }
      std::printf("{\"kind\":\"breakdown\",\"arm\":\"%s\",\"qkv_ms\":%.3f,\"o_ms\":%.3f,\"gate_up_silu_ms\":%.3f,\"down_ms\":%.3f}\n",
                  arms[a].name.c_str(), sum[0], sum[1], sum[2], sum[3]);
      for (auto& e : gev) CK(cudaEventDestroy(e));
    }
  }
  // Hash pass: the hidden state after all layers, per chunk (hidden reset from hidden0 per chunk).
  std::vector<std::uint16_t> hout(static_cast<std::size_t>(cmax) * kH);
  for (const Arm& arm : arms) {
    std::uint64_t h = 1469598103934665603ull;
    const int nchunks = (tokens + arm.chunk - 1) / arm.chunk;
    for (int c = 0; c < nchunks; ++c) {
      const int M = std::min(arm.chunk, tokens - c * arm.chunk);
      CK(cudaMemcpy(b.hidden, b.hidden0, static_cast<std::size_t>(M) * kH * 2, cudaMemcpyDeviceToDevice));
      for (int l = 0; l < layers; ++l) layer(arm, sets[l % nsets], b, M, nullptr);
      CK(cudaMemcpy(hout.data(), b.hidden, static_cast<std::size_t>(M) * kH * 2, cudaMemcpyDeviceToHost));
      for (std::size_t i = 0; i < static_cast<std::size_t>(M) * kH; ++i) {
        h ^= hout[i];
        h *= 1099511628211ull;
      }
    }
    std::printf("{\"kind\":\"hash\",\"arm\":\"%s\",\"chunk\":%d,\"fnv1a\":\"%016llx\"}\n", arm.name.c_str(), arm.chunk,
                static_cast<unsigned long long>(h));
  }
  return 0;
}
