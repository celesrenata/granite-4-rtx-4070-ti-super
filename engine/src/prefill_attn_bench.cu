// P5.1 Stage 3a: same-harness A/B of the prefill-attention kernel variants at the production shape.
//
//   granite4-prefill-attn-bench [--tokens N] [--chunk R] [--layers L] [--rounds N] [--pt identity|shuffled]
//                               [--stride S] --arm NAME=SPEC [--arm NAME=SPEC ...]
//
// SPEC is a comma list of warps=W, contig=0|1, vec=0|1, short_warps=W, short_depth=N (empty = defaults).
// One timed pass is a cold prefill's attention work: for every chunk of R rows (the last one ragged) all L
// layers call prefill_attention (K5:V4 cache behind a page table, Hq 32, Hk 8, d 128), chunk-major as in
// forward_prefill, so each layer's cache is cold in L2 when its turn comes. Each chunk's time is the
// cudaEvent interval around its L launches; the host synchronizes on the last event of the pass, so the
// numbers are GPU time, not launch time. Rounds alternate the arms (the arm order is rotated every round),
// so a drifting clock or temperature hits every arm alike. After the timed rounds each arm runs once more
// with every chunk's output hashed (FNV-1a over the bf16 bits); the hashes must be equal across arms.
// Output: one JSON object per line on stdout (config, one per timed pass, one hash line per arm).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#include <cuda_runtime.h>

#include "kernel_math.h"
#include "prefill_gemm.h"

using namespace granite4;

#define CK(x)                                                                       \
  do {                                                                              \
    const cudaError_t e_ = (x);                                                     \
    if (e_ != cudaSuccess) {                                                        \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
      std::exit(2);                                                                 \
    }                                                                               \
  } while (0)

namespace {
struct Arm {
  std::string name;
  PrefillAttnOptions opts;
};

PrefillAttnOptions parse_spec(const std::string& spec) {
  PrefillAttnOptions o;
  std::size_t i = 0;
  while (i < spec.size()) {
    std::size_t j = spec.find(',', i);
    if (j == std::string::npos) j = spec.size();
    const std::string kv = spec.substr(i, j - i);
    const std::size_t eq = kv.find('=');
    if (eq != std::string::npos) {
      const std::string k = kv.substr(0, eq);
      const int v = std::atoi(kv.c_str() + eq + 1);
      if (k == "warps") o.warps = v;
      else if (k == "contig") o.contig = v != 0;
      else if (k == "vec") o.vec = v != 0;
      else if (k == "short_warps") o.short_warps = v;
      else if (k == "short_depth") o.short_depth = v;
      else {
        std::fprintf(stderr, "unknown spec key %s\n", k.c_str());
        std::exit(2);
      }
    }
    i = j + 1;
  }
  return o;
}

struct Geometry {
  int Hq = 32, Hk = 8, d = 128;
  int tokens = 29651, chunk = 512, layers = 40, stride = 147456;
};
}  // namespace

int main(int argc, char** argv) {
  Geometry g;
  int rounds = 15;
  std::string pt_mode = "identity";
  std::vector<Arm> arms;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> const char* { return i + 1 < argc ? argv[++i] : ""; };
    if (a == "--tokens") g.tokens = std::atoi(next());
    else if (a == "--chunk") g.chunk = std::atoi(next());
    else if (a == "--layers") g.layers = std::atoi(next());
    else if (a == "--rounds") rounds = std::atoi(next());
    else if (a == "--stride") g.stride = std::atoi(next());
    else if (a == "--pt") pt_mode = next();
    else if (a == "--arm") {
      const std::string kv = next();
      const std::size_t eq = kv.find('=');
      arms.push_back({kv.substr(0, eq), parse_spec(eq == std::string::npos ? "" : kv.substr(eq + 1))});
    } else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (arms.empty() || g.tokens + g.chunk > g.stride || (g.stride % 64) != 0) {
    std::fprintf(stderr, "need at least one --arm and tokens + chunk <= stride (stride a multiple of 64)\n");
    return 2;
  }
  const int rows_pop = (g.tokens + 63) / 64 * 64;  // populated rows per head
  Xorshift64 rng(0x5a3a);
  // One head's random K5 / V4 rows and scales, copied to every (layer, head).
  std::vector<std::uint8_t> hk(static_cast<std::size_t>(rows_pop) * kK5RowBytes),
      hv(static_cast<std::size_t>(rows_pop) * 64);
  std::vector<float> hsk(rows_pop), hsv(rows_pop);
  for (auto& b : hk) b = static_cast<std::uint8_t>(rng.next() >> 33);
  for (auto& b : hv) b = static_cast<std::uint8_t>(rng.next() >> 33);
  for (auto& x : hsk) x = 0.01f + 0.02f * (static_cast<float>(rng.next() >> 40) / 16777216.0f);
  for (auto& x : hsv) x = 0.01f + 0.02f * (static_cast<float>(rng.next() >> 40) / 16777216.0f);
  const std::size_t k_layer = static_cast<std::size_t>(g.Hk) * g.stride * kK5RowBytes;
  const std::size_t v_layer = static_cast<std::size_t>(g.Hk) * g.stride * 64;
  const std::size_t s_layer = static_cast<std::size_t>(g.Hk) * g.stride;
  std::vector<std::uint8_t*> dk(g.layers), dv(g.layers);
  std::vector<float*> dsk(g.layers), dsv(g.layers);
  for (int l = 0; l < g.layers; ++l) {
    CK(cudaMalloc(&dk[l], k_layer));
    CK(cudaMalloc(&dv[l], v_layer));
    CK(cudaMalloc(&dsk[l], s_layer * 4));
    CK(cudaMalloc(&dsv[l], s_layer * 4));
    CK(cudaMemset(dk[l], 0, k_layer));
    CK(cudaMemset(dv[l], 0, v_layer));
    CK(cudaMemset(dsk[l], 0, s_layer * 4));
    CK(cudaMemset(dsv[l], 0, s_layer * 4));
    for (int h = 0; h < g.Hk; ++h) {
      CK(cudaMemcpy(dk[l] + static_cast<std::size_t>(h) * g.stride * kK5RowBytes, hk.data(), hk.size(),
                    cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dv[l] + static_cast<std::size_t>(h) * g.stride * 64, hv.data(), hv.size(),
                    cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dsk[l] + static_cast<std::size_t>(h) * g.stride, hsk.data(), hsk.size() * 4,
                    cudaMemcpyHostToDevice));
      CK(cudaMemcpy(dsv[l] + static_cast<std::size_t>(h) * g.stride, hsv.data(), hsv.size() * 4,
                    cudaMemcpyHostToDevice));
    }
  }
  // Page table: position -> arena row, 64-row pages.
  const int npages = g.stride / 64;
  std::vector<int> perm(npages);
  for (int i = 0; i < npages; ++i) perm[i] = i;
  if (pt_mode == "shuffled")
    for (int i = npages - 1; i > 0; --i) std::swap(perm[i], perm[rng.next() % (i + 1)]);
  // The cache rows were written for positions [0, rows_pop) of every head at arena rows [0, rows_pop):
  // under a shuffled table the logical page p must read the rows of physical page perm[p], so copy the
  // populated rows to those places instead of the identity ones.
  std::vector<int> pt(g.tokens + g.chunk);
  for (int j = 0; j < static_cast<int>(pt.size()); ++j) pt[j] = perm[j / 64] * 64 + j % 64;
  if (pt_mode == "shuffled") {
    for (int l = 0; l < g.layers; ++l)
      for (int h = 0; h < g.Hk; ++h)
        for (int p = 0; p < rows_pop / 64; ++p) {
          const std::size_t row = static_cast<std::size_t>(perm[p]) * 64;
          CK(cudaMemcpy(dk[l] + (static_cast<std::size_t>(h) * g.stride + row) * kK5RowBytes,
                        hk.data() + static_cast<std::size_t>(p) * 64 * kK5RowBytes,
                        64 * kK5RowBytes, cudaMemcpyHostToDevice));
          CK(cudaMemcpy(dv[l] + (static_cast<std::size_t>(h) * g.stride + row) * 64,
                        hv.data() + static_cast<std::size_t>(p) * 64 * 64, 64 * 64, cudaMemcpyHostToDevice));
          CK(cudaMemcpy(dsk[l] + static_cast<std::size_t>(h) * g.stride + row, hsk.data() + p * 64, 64 * 4,
                        cudaMemcpyHostToDevice));
          CK(cudaMemcpy(dsv[l] + static_cast<std::size_t>(h) * g.stride + row, hsv.data() + p * 64, 64 * 4,
                        cudaMemcpyHostToDevice));
        }
  }
  int* dpt;
  CK(cudaMalloc(&dpt, pt.size() * 4));
  CK(cudaMemcpy(dpt, pt.data(), pt.size() * 4, cudaMemcpyHostToDevice));
  const std::size_t qn = static_cast<std::size_t>(g.chunk) * g.Hq * g.d;
  std::vector<std::uint16_t> hq(qn);
  for (auto& x : hq) x = f32_to_bf16_host(rng.next_float_range(2.0));
  std::uint16_t *dq, *dout;
  CK(cudaMalloc(&dq, qn * 2));
  CK(cudaMalloc(&dout, qn * 2));
  CK(cudaMemcpy(dq, hq.data(), qn * 2, cudaMemcpyHostToDevice));
  const int nchunks = (g.tokens + g.chunk - 1) / g.chunk;
  auto launch = [&](const Arm& arm, int c, int l) {
    const int base = c * g.chunk, rows = std::min(g.chunk, g.tokens - base);
    const int rc = prefill_attention(dq, nullptr, nullptr, 0.0078125f, g.Hq, g.Hk, g.d, base, rows, g.stride,
                                     dout, nullptr, nullptr, dsk[l], dsv[l], false, dk[l], dv[l], true, dpt, true,
                                     0, &arm.opts);
    if (rc != 0) {
      std::fprintf(stderr, "prefill_attention failed (arm %s chunk %d layer %d)\n", arm.name.c_str(), c, l);
      std::exit(3);
    }
  };
  std::printf("{\"kind\":\"config\",\"tokens\":%d,\"chunk\":%d,\"layers\":%d,\"stride\":%d,\"pt\":\"%s\",\"rounds\":%d,"
              "\"chunks\":%d,\"arms\":[",
              g.tokens, g.chunk, g.layers, g.stride, pt_mode.c_str(), rounds, nchunks);
  for (std::size_t a = 0; a < arms.size(); ++a)
    std::printf("%s{\"name\":\"%s\",\"warps\":%d,\"contig\":%d,\"vec\":%d,\"short_warps\":%d,\"short_depth\":%d}",
                a ? "," : "", arms[a].name.c_str(), arms[a].opts.warps, arms[a].opts.contig ? 1 : 0,
                arms[a].opts.vec ? 1 : 0, arms[a].opts.short_warps, arms[a].opts.short_depth);
  std::printf("]}\n");
  std::vector<cudaEvent_t> ev(nchunks + 1);
  for (auto& e : ev) CK(cudaEventCreate(&e));
  // Warm-up: two untimed passes of the first arm (clocks, instruction cache, L2 state).
  for (int w = 0; w < 2; ++w) {
    for (int c = 0; c < nchunks; ++c)
      for (int l = 0; l < g.layers; ++l) launch(arms[0], c, l);
    CK(cudaDeviceSynchronize());
  }
  const int na = static_cast<int>(arms.size());
  for (int r = 0; r < rounds; ++r) {
    for (int k = 0; k < na; ++k) {
      const int a = (k + r) % na;  // rotated order
      CK(cudaEventRecord(ev[0]));
      for (int c = 0; c < nchunks; ++c) {
        for (int l = 0; l < g.layers; ++l) launch(arms[a], c, l);
        CK(cudaEventRecord(ev[c + 1]));
      }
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
  // Hash pass: every chunk's output of layer 0 and the last layer, FNV-1a over the bf16 bits.
  std::vector<std::uint16_t> hout(qn);
  for (const Arm& arm : arms) {
    std::uint64_t h = 1469598103934665603ull;
    for (int c = 0; c < nchunks; ++c) {
      for (int l = 0; l < g.layers; ++l) {
        launch(arm, c, l);
        if (l == 0 || l == g.layers - 1) {
          CK(cudaMemcpy(hout.data(), dout, qn * 2, cudaMemcpyDeviceToHost));
          const int rows = std::min(g.chunk, g.tokens - c * g.chunk);
          for (std::size_t i = 0; i < static_cast<std::size_t>(rows) * g.Hq * g.d; ++i) {
            h ^= hout[i];
            h *= 1099511628211ull;
          }
        }
      }
    }
    CK(cudaDeviceSynchronize());
    std::printf("{\"kind\":\"hash\",\"arm\":\"%s\",\"fnv1a\":\"%016llx\"}\n", arm.name.c_str(),
                static_cast<unsigned long long>(h));
  }
  return 0;
}
