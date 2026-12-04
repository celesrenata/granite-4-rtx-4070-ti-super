// RAM parking page copies (kv_page_copy.cuh, gpu_kv_arena_copy_pages): a page copied to
// pinned host memory and back into a DIFFERENT page id must be byte-identical, neighbours
// must not change, and a bad call must fail without touching anything. Every KV mode
// (bf16, int8, int4, K5:V4) on an 8,192-row (128-page) arena, plus a synthetic draft-layout case.
// Needs a GPU; exit 1 on failure.
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "forward_gpu_api.h"
#include "kv_page_copy.cuh"
#include "model_config.h"

using namespace granite4;
namespace {
int g_failures = 0;
void expect(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_failures;
  }
}
constexpr int kPage = 64;
constexpr int kRows = 8192;  // 128 pages (the plan's ids up to 1999 would need a 6 GiB arena)
// Pinned host records, one per page.
struct Recs {
  std::vector<void*> p;
  std::size_t bytes;
  Recs(int n, std::size_t b) : p(n, nullptr), bytes(b) {
    for (auto& x : p) {
      char e[128];
      x = gpu_pinned_alloc(b, e, sizeof e);
      if (x == nullptr) {
        std::fprintf(stderr, "pinned alloc failed: %s\n", e);
        std::exit(1);
      }
      std::memset(x, 0xA5, b);
    }
  }
  ~Recs() {
    for (auto x : p) gpu_pinned_free(x);
  }
  bool same(const Recs& o) const {
    if (p.size() != o.p.size()) return false;
    for (std::size_t i = 0; i < p.size(); ++i)
      if (std::memcmp(p[i], o.p[i], bytes) != 0) return false;
    return true;
  }
};
bool to_host(GpuKvArena* a, const std::vector<std::size_t>& ids, Recs& r) {
  char e[256] = "";
  const int rc = gpu_kv_arena_copy_pages(a, kPage, ids.data(), static_cast<int>(ids.size()),
                                         r.p.data(), true, e, sizeof e);
  if (rc != 0) std::fprintf(stderr, "copy to host: %s\n", e);
  return rc == 0;
}
bool to_dev(GpuKvArena* a, const std::vector<std::size_t>& ids, Recs& r) {
  char e[256] = "";
  const int rc = gpu_kv_arena_copy_pages(a, kPage, ids.data(), static_cast<int>(ids.size()),
                                         r.p.data(), false, e, sizeof e);
  if (rc != 0) std::fprintf(stderr, "copy to device: %s\n", e);
  return rc == 0;
}
bool fill(GpuKvArena* a, const std::vector<std::size_t>& ids, std::uint32_t seed) {
  char e[256] = "";
  const int rc = gpu_kv_arena_fill_pages(a, kPage, ids.data(), static_cast<int>(ids.size()), seed,
                                         e, sizeof e);
  if (rc != 0) std::fprintf(stderr, "fill: %s\n", e);
  return rc == 0;
}
void run_mode(const char* g4kv, const char* name) {
  std::printf("mode %s\n", name);
  setenv("G4_KV8", g4kv, 1);
  ModelConfig cfg;
  char err[256] = "";
  GpuKvArena* a = gpu_kv_arena_create(cfg, kRows, err, sizeof err);
  if (a == nullptr) {
    std::fprintf(stderr, "arena create failed (%s): %s\n", name, err);
    ++g_failures;
    return;
  }
  const std::size_t pb = gpu_kv_arena_page_bytes(a, kPage);
  expect(pb > 0 && pb % 4 == 0, "page bytes positive");
  if (std::strcmp(name, "k5v4") == 0)
    expect(pb == 3040u * 1024u, "K5:V4 page is 3,040 KiB");
  const std::vector<std::size_t> src = {3, 17, 40, 126};
  const std::vector<std::size_t> dst = {5, 6, 80, 81};
  const std::vector<std::size_t> nb = {0, 2, 4, 7, 16, 18, 39, 41, 79, 82, 125, 127};
  expect(fill(a, nb, 11), "fill neighbours");
  Recs n0(static_cast<int>(nb.size()), pb), n1(static_cast<int>(nb.size()), pb);
  expect(to_host(a, nb, n0), "snapshot neighbours");
  expect(fill(a, src, 1), "fill sources seed 1");
  Recs a_rec(4, pb), b_rec(4, pb), s2(4, pb);
  expect(to_host(a, src, a_rec), "park sources");
  expect(fill(a, src, 2), "overwrite sources seed 2");
  expect(to_host(a, src, s2), "read overwritten");
  expect(!a_rec.same(s2), "overwrite changed the pages (fill hook live)");
  expect(to_dev(a, dst, a_rec), "restore into other page ids");
  expect(to_host(a, dst, b_rec), "read restored pages");
  expect(a_rec.same(b_rec), "restored pages byte-identical to parked pages");
  expect(to_host(a, nb, n1), "re-read neighbours");
  expect(n0.same(n1), "neighbour pages unchanged");
  // Restore back into the original page ids from a different seed state.
  expect(to_dev(a, src, a_rec), "restore into the original ids");
  Recs c_rec(4, pb);
  expect(to_host(a, src, c_rec), "read original ids");
  expect(a_rec.same(c_rec), "restore into the source ids identical");
  // Page 0 and the last page.
  {
    const std::vector<std::size_t> edge = {0, kRows / kPage - 1};
    Recs e0(2, pb), e1(2, pb);
    expect(fill(a, edge, 21), "fill edge pages");
    expect(to_host(a, edge, e0), "park edge pages");
    expect(fill(a, edge, 22), "overwrite edge pages");
    expect(to_dev(a, edge, e0), "restore edge pages");
    expect(to_host(a, edge, e1), "read edge pages");
    expect(e0.same(e1), "page 0 and last page round trip");
  }
  // n = 1 and n = 31 batches; the 32-page whole-arena batch below stands in for the n = 64 case.
  for (int n : {1, 31}) {
    std::vector<std::size_t> from, to;
    for (int i = 0; i < n; ++i) {
      from.push_back(static_cast<std::size_t>(32 + i));
      to.push_back(static_cast<std::size_t>(127 - i));  // reversed order
    }
    Recs r0(n, pb), r1(n, pb);
    expect(fill(a, from, 31), "fill batch");
    expect(to_host(a, from, r0), "park batch");
    expect(to_dev(a, to, r0), "restore batch to reversed ids");
    expect(to_host(a, to, r1), "read batch");
    expect(r0.same(r1), n == 1 ? "n=1 batch round trip" : "n=31 batch round trip");
  }
  // A 64-page batch: pages 0..63 parked and restored reversed into 127..64.
  {
    const int n = 64;
    std::vector<std::size_t> from(n), to(n);
    for (int i = 0; i < n; ++i) {
      from[i] = static_cast<std::size_t>(i);
      to[i] = static_cast<std::size_t>(127 - i);
    }
    Recs r0(n, pb), r1(n, pb);
    expect(fill(a, from, 41), "fill 64 pages");
    expect(to_host(a, from, r0), "park 64 pages");
    expect(fill(a, from, 42), "overwrite 64 pages");
    expect(to_dev(a, to, r0), "restore 64 pages reversed");
    expect(to_host(a, to, r1), "read 64 pages");
    expect(r0.same(r1), "n=64 batch round trip");
  }
  // Failing calls return an error and change nothing.
  {
    const std::vector<std::size_t> probe = {50, 51};
    Recs before(2, pb), after(2, pb), good(2, pb);
    expect(fill(a, probe, 51), "fill probe");
    expect(to_host(a, probe, before), "snapshot probe");
    char e[256] = "";
    void* nullp[2] = {good.p[0], nullptr};
    std::size_t ids[2] = {50, 51};
    expect(gpu_kv_arena_copy_pages(a, kPage, ids, 2, nullp, false, e, sizeof e) == -1,
           "null host pointer rejected");
    std::size_t bad[2] = {50, static_cast<std::size_t>(kRows / kPage)};  // out of range
    expect(gpu_kv_arena_copy_pages(a, kPage, bad, 2, good.p.data(), false, e, sizeof e) == -1,
           "page id out of range rejected");
    expect(gpu_kv_arena_copy_pages(a, kPage, bad, 2, good.p.data(), true, e, sizeof e) == -1,
           "page id out of range rejected (to host)");
    expect(gpu_kv_arena_copy_pages(nullptr, kPage, ids, 2, good.p.data(), true, e, sizeof e) ==
               -1,
           "null arena rejected");
    expect(to_host(a, probe, after), "re-read probe");
    expect(before.same(after), "failed calls changed no page");
  }
  gpu_kv_arena_free(a);
}
// The draft KV layout [Hk][stride][row] driven through copy_pages with synthetic buffers.
void draft_layout() {
  std::printf("draft layout\n");
  constexpr int kHk = 8, kStride = 256, kNbuf = 4;
  const std::size_t rb[kNbuf] = {64, 64, 4, 4};
  PageBuf bufs[kNbuf];
  std::vector<std::vector<std::uint8_t>> host(kNbuf);
  for (int b = 0; b < kNbuf; ++b) {
    const std::size_t n = static_cast<std::size_t>(kHk) * kStride * rb[b];
    host[b].resize(n);
    std::uint32_t x = 0x9e3779b9u * (b + 1);
    for (auto& v : host[b]) {
      x ^= x << 13;
      x ^= x >> 17;
      x ^= x << 5;
      v = static_cast<std::uint8_t>(x >> 9);
    }
    void* d = nullptr;
    if (cudaMalloc(&d, n) != cudaSuccess) {
      std::fprintf(stderr, "cudaMalloc failed\n");
      ++g_failures;
      return;
    }
    cudaMemcpy(d, host[b].data(), n, cudaMemcpyHostToDevice);
    bufs[b] = {d, rb[b]};
  }
  const std::size_t rec_bytes = page_record_bytes(bufs, kNbuf, kHk, kPage);
  expect(rec_bytes == static_cast<std::size_t>(kHk) * kPage * (64 + 64 + 4 + 4),
         "draft record bytes");
  const std::size_t off = 4096;  // the draft part sits after the main part of a record
  char* rec = nullptr;
  cudaHostAlloc(reinterpret_cast<void**>(&rec), off + rec_bytes + 64, cudaHostAllocDefault);
  std::memset(rec, 0x5A, off + rec_bytes + 64);
  void* recs[2] = {rec, rec};
  const std::size_t from[1] = {1}, to[1] = {3};
  expect(copy_pages(bufs, kNbuf, kHk, kStride, kPage, from, 1, recs, off, true) == cudaSuccess,
         "draft page to host");
  expect(rec[off - 1] == 0x5A && rec[off + rec_bytes] == 0x5A, "host record outside the draft part untouched");
  expect(copy_pages(bufs, kNbuf, kHk, kStride, kPage, to, 1, recs, off, false) == cudaSuccess,
         "draft page to device");
  bool ok = true;
  for (int b = 0; b < kNbuf; ++b) {
    std::vector<std::uint8_t> back(host[b].size());
    cudaMemcpy(back.data(), bufs[b].dev, back.size(), cudaMemcpyDeviceToHost);
    const std::size_t w = static_cast<std::size_t>(kPage) * rb[b];
    for (int h = 0; h < kHk; ++h) {
      const std::size_t h0 = static_cast<std::size_t>(h) * kStride * rb[b];
      // page 3 now equals the old page 1; page 1 is unchanged; pages 0 and 2 untouched (the stride holds pages 0..3).
      ok &= std::memcmp(back.data() + h0 + 3 * w, host[b].data() + h0 + 1 * w, w) == 0;
      ok &= std::memcmp(back.data() + h0 + 1 * w, host[b].data() + h0 + 1 * w, w) == 0;
      ok &= std::memcmp(back.data() + h0 + 2 * w, host[b].data() + h0 + 2 * w, w) == 0;
      ok &= std::memcmp(back.data() + h0 + 0 * w, host[b].data() + h0 + 0 * w, w) == 0;
    }
  }
  expect(ok, "draft layout page 1 restored into page 3, neighbours unchanged");
  const std::size_t badid[1] = {kStride / kPage};
  expect(copy_pages(bufs, kNbuf, kHk, kStride, kPage, badid, 1, recs, off, true) ==
             cudaErrorInvalidValue,
         "draft layout page id out of range rejected");
  cudaFreeHost(rec);
  for (int b = 0; b < kNbuf; ++b) cudaFree(bufs[b].dev);
}
}  // namespace
int main() {
  int n = 0;
  if (cudaGetDeviceCount(&n) != cudaSuccess || n == 0) {
    std::fprintf(stderr, "no CUDA device\n");
    return 1;
  }
  run_mode("0", "bf16");
  run_mode("1", "int8");
  run_mode("4", "int4");
  run_mode("5", "k5v4");
  draft_layout();
  if (g_failures == 0) std::printf("kv_park_device: all passed\n");
  else std::printf("kv_park_device: %d failure(s)\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
