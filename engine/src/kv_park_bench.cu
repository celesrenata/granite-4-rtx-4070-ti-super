// RAM parking copy-rate benchmark. Emits one JSON object per line:
//   hostalloc   cudaHostAlloc time for 1, 2, 4 GiB
//   contiguous  pinned H2D / D2H of 64 MiB, 256 MiB, 1 GiB (16 reps: min/median/max GB/s)
//   strided     the real page copy (gpu_kv_arena_copy_pages, K5:V4 layout, 131,072-row arena)
//               for 16, 256, 1,563 and 2,048 pages, both directions, 5 reps, main only and
//               main + draft-shaped extra buffers, page ids ascending / descending / shuffled
//   gate        strided median GB/s >= 0.8 x contiguous median GB/s (2,048 pages, ascending,
//               main only, per direction)
//
//   granite4-kv-park-bench [--rows n] [--reps n]
// The window script samples `nvidia-smi -q -d PCIE` while this runs.
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "forward_gpu_api.h"
#include "kv_page_copy.cuh"
#include "model_config.h"

using namespace granite4;
namespace {
#define CK(x)                                                                           \
  do {                                                                                  \
    cudaError_t e_ = (x);                                                               \
    if (e_ != cudaSuccess) {                                                            \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, \
                   __LINE__);                                                           \
      std::exit(1);                                                                     \
    }                                                                                   \
  } while (0)
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}
struct Stat {
  double mn, med, mx;
};
Stat stat_of(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return {v.front(), v[v.size() / 2], v.back()};
}
double gbps(double bytes, double ms) { return bytes / (ms * 1e6); }
constexpr int kPage = 64;
constexpr double kGiB = 1024.0 * 1024.0 * 1024.0;
void bench_hostalloc() {
  for (int gib : {1, 2, 4}) {
    const auto t = Clock::now();
    void* p = nullptr;
    CK(cudaHostAlloc(&p, static_cast<std::size_t>(gib) << 30, cudaHostAllocDefault));
    const double a = ms_since(t);
    const auto t2 = Clock::now();
    CK(cudaFreeHost(p));
    std::printf("{\"bench\":\"hostalloc\",\"gib\":%d,\"alloc_ms\":%.1f,\"free_ms\":%.1f}\n", gib, a,
                ms_since(t2));
    std::fflush(stdout);
  }
}
// Returns the median GB/s per direction (index 0 H2D, 1 D2H) for the 1 GiB size.
void bench_contiguous(int reps, double med_1gib[2]) {
  for (std::size_t mib : {64u, 256u, 1024u}) {
    const std::size_t bytes = mib << 20;
    void *h = nullptr, *d = nullptr;
    CK(cudaHostAlloc(&h, bytes, cudaHostAllocDefault));
    CK(cudaMalloc(&d, bytes));
    std::memset(h, 0x3C, bytes);
    for (int dir = 0; dir < 2; ++dir) {
      std::vector<double> r;
      for (int i = 0; i < reps + 1; ++i) {  // first rep is a warm-up
        const auto t = Clock::now();
        if (dir == 0) CK(cudaMemcpyAsync(d, h, bytes, cudaMemcpyHostToDevice, cudaStreamPerThread));
        else CK(cudaMemcpyAsync(h, d, bytes, cudaMemcpyDeviceToHost, cudaStreamPerThread));
        CK(cudaStreamSynchronize(cudaStreamPerThread));
        if (i > 0) r.push_back(gbps(static_cast<double>(bytes), ms_since(t)));
      }
      const Stat s = stat_of(r);
      if (mib == 1024) med_1gib[dir] = s.med;
      std::printf("{\"bench\":\"contiguous\",\"mib\":%zu,\"dir\":\"%s\",\"reps\":%d,"
                  "\"min_gbps\":%.2f,\"median_gbps\":%.2f,\"max_gbps\":%.2f}\n",
                  mib, dir == 0 ? "h2d" : "d2h", reps, s.mn, s.med, s.mx);
      std::fflush(stdout);
    }
    cudaFreeHost(h);
    cudaFree(d);
  }
}
std::vector<std::size_t> make_ids(const char* order, int n, int total_pages) {
  std::vector<std::size_t> ids(n);
  std::iota(ids.begin(), ids.end(), 0);
  if (!std::strcmp(order, "descending")) std::reverse(ids.begin(), ids.end());
  if (!std::strcmp(order, "shuffled")) {
    std::vector<std::size_t> all(total_pages);
    std::iota(all.begin(), all.end(), 0);
    std::mt19937 g(12345);
    std::shuffle(all.begin(), all.end(), g);
    ids.assign(all.begin(), all.begin() + n);
  }
  return ids;
}
}  // namespace
int main(int argc, char** argv) {
  int rows = 131072, reps = 5;
  for (int i = 1; i + 1 < argc; ++i) {
    if (!std::strcmp(argv[i], "--rows")) rows = std::atoi(argv[++i]);
    else if (!std::strcmp(argv[i], "--reps")) reps = std::atoi(argv[++i]);
  }
  int ndev = 0;
  if (cudaGetDeviceCount(&ndev) != cudaSuccess || ndev == 0) {
    std::fprintf(stderr, "no CUDA device\n");
    return 1;
  }
  bench_hostalloc();
  double contig[2] = {0, 0};
  bench_contiguous(16, contig);
  setenv("G4_KV8", "5", 1);  // K5:V4, the deployed format
  ModelConfig cfg;
  char err[256] = "";
  GpuKvArena* arena = gpu_kv_arena_create(cfg, rows, err, sizeof err);
  if (arena == nullptr) {
    std::fprintf(stderr, "arena create failed: %s\n", err);
    return 1;
  }
  const int total_pages = rows / kPage;
  const std::size_t main_pb = gpu_kv_arena_page_bytes(arena, kPage);
  // Draft-shaped extra buffers (kv4 layout [Hk=8][rows][64 B | 64 B | 4 B | 4 B]).
  constexpr int kHk = 8, kNbuf = 4;
  const std::size_t drb[kNbuf] = {64, 64, 4, 4};
  PageBuf dbufs[kNbuf];
  for (int b = 0; b < kNbuf; ++b) {
    dbufs[b].row_bytes = drb[b];
    CK(cudaMalloc(&dbufs[b].dev, static_cast<std::size_t>(kHk) * rows * drb[b]));
    CK(cudaMemset(dbufs[b].dev, 0x11, static_cast<std::size_t>(kHk) * rows * drb[b]));
  }
  const std::size_t draft_pb = page_record_bytes(dbufs, kNbuf, kHk, kPage);
  const std::size_t rec = ((main_pb + draft_pb + 4095) / 4096) * 4096;
  const int max_pages = std::min(2048, total_pages);
  void* host = nullptr;
  CK(cudaHostAlloc(&host, rec * static_cast<std::size_t>(max_pages), cudaHostAllocDefault));
  std::memset(host, 0x22, rec * static_cast<std::size_t>(max_pages));
  {
    char fe[256] = "";
    std::vector<std::size_t> all(total_pages);
    std::iota(all.begin(), all.end(), 0);
    if (gpu_kv_arena_fill_pages(arena, kPage, all.data(), total_pages, 7, fe, sizeof fe) != 0) {
      std::fprintf(stderr, "fill failed: %s\n", fe);
      return 1;
    }
  }
  std::printf("{\"bench\":\"setup\",\"rows\":%d,\"pages\":%d,\"main_page_bytes\":%zu,"
              "\"draft_page_bytes\":%zu,\"record_bytes\":%zu}\n",
              rows, total_pages, main_pb, draft_pb, rec);
  double strided_med[2] = {0, 0};
  for (const char* order : {"ascending", "descending", "shuffled"}) {
    for (int npages : {16, 256, 1563, 2048}) {
      if (npages > max_pages) continue;
      const std::vector<std::size_t> ids = make_ids(order, npages, total_pages);
      std::vector<void*> ptrs(npages);
      for (int i = 0; i < npages; ++i)
        ptrs[i] = static_cast<std::uint8_t*>(host) + rec * static_cast<std::size_t>(i);
      for (int with_draft = 0; with_draft < 2; ++with_draft) {
        for (int dir = 0; dir < 2; ++dir) {  // 0 = to host (park), 1 = to device (restore)
          std::vector<double> ms;
          for (int r = 0; r < reps + 1; ++r) {
            const auto t = Clock::now();
            char ce[256] = "";
            if (gpu_kv_arena_copy_pages(arena, kPage, ids.data(), npages, ptrs.data(), dir == 0,
                                        ce, sizeof ce) != 0) {
              std::fprintf(stderr, "copy failed: %s\n", ce);
              return 1;
            }
            if (with_draft) {
              const cudaError_t e = copy_pages(dbufs, kNbuf, kHk, static_cast<std::size_t>(rows),
                                               kPage, ids.data(), npages, ptrs.data(), main_pb,
                                               dir == 0);
              if (e != cudaSuccess) {
                std::fprintf(stderr, "draft copy failed: %s\n", cudaGetErrorString(e));
                return 1;
              }
            }
            if (r > 0) ms.push_back(ms_since(t));
          }
          const double bytes = static_cast<double>(npages) * (main_pb + (with_draft ? draft_pb : 0));
          std::vector<double> rate;
          for (double m : ms) rate.push_back(gbps(bytes, m));
          const Stat s = stat_of(rate);
          std::vector<double> sorted = ms;
          std::sort(sorted.begin(), sorted.end());
          std::printf("{\"bench\":\"strided\",\"order\":\"%s\",\"pages\":%d,\"draft\":%s,"
                      "\"dir\":\"%s\",\"reps\":%d,\"bytes\":%.0f,\"median_ms\":%.2f,"
                      "\"min_gbps\":%.2f,\"median_gbps\":%.2f,\"max_gbps\":%.2f}\n",
                      order, npages, with_draft ? "true" : "false", dir == 0 ? "d2h" : "h2d", reps,
                      bytes, sorted[sorted.size() / 2], s.mn, s.med, s.mx);
          std::fflush(stdout);
          if (!std::strcmp(order, "ascending") && npages == 2048 && !with_draft)
            strided_med[dir == 0 ? 1 : 0] = s.med;  // index like contig: 0 h2d, 1 d2h
        }
      }
    }
  }
  bool pass = true;
  for (int dir = 0; dir < 2; ++dir) {
    const bool ok = strided_med[dir] >= 0.8 * contig[dir];
    pass = pass && ok;
    std::printf("{\"bench\":\"gate\",\"dir\":\"%s\",\"strided_median_gbps\":%.2f,"
                "\"contiguous_median_gbps\":%.2f,\"ratio\":%.3f,\"pass\":%s}\n",
                dir == 0 ? "h2d" : "d2h", strided_med[dir], contig[dir],
                contig[dir] > 0 ? strided_med[dir] / contig[dir] : 0.0, ok ? "true" : "false");
  }
  std::printf("G: strided_median_GBps >= 0.8 * contiguous_median_GBps: %s\n", pass ? "PASS" : "FAIL");
  (void)kGiB;
  cudaFreeHost(host);
  for (int b = 0; b < kNbuf; ++b) cudaFree(dbufs[b].dev);
  gpu_kv_arena_free(arena);
  return 0;
}
