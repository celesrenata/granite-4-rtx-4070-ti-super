// Strided page copies between a paged KV buffer set and pinned host records.
// Shared by the main arena (forward_gpu.cu) and the draft head (eagle_gpu.cu).
//
// A KV buffer is [heads][stride_rows][row_bytes]. One page is `page_rows`
// consecutive rows of every head, so a page of one buffer is `heads` strided
// segments of width page_rows * row_bytes: exactly one cudaMemcpy2DAsync.
// The host record holds the buffers back to back, each as a dense
// [heads][page_rows * row_bytes] block (host pitch = width).
#pragma once
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace granite4 {
struct PageBuf {
  void* dev = nullptr;
  std::size_t row_bytes = 0;
};
// Bytes one page of `bufs` occupies in a host record.
inline std::size_t page_record_bytes(const PageBuf* bufs, int nbuf, std::size_t heads,
                                     int page_rows) {
  std::size_t total = 0;
  for (int b = 0; b < nbuf; ++b)
    total += heads * static_cast<std::size_t>(page_rows) * bufs[b].row_bytes;
  return total;
}
// Copy `n` device pages `page_ids[i]` to/from host_rec[i] + host_off (the
// buffers of one page are packed back to back from there). Everything is
// enqueued on cudaStreamPerThread and synchronized once. Validation happens
// before the first copy, so a bad argument changes nothing.
// Returns cudaSuccess or the first error (also for bad arguments:
// cudaErrorInvalidValue).
inline cudaError_t copy_pages(const PageBuf* bufs, int nbuf, std::size_t heads,
                              std::size_t stride_rows, int page_rows,
                              const std::size_t* page_ids, int n,
                              void* const* host_rec, std::size_t host_off,
                              bool to_host) {
  if (n == 0) return cudaSuccess;
  if (bufs == nullptr || nbuf <= 0 || heads == 0 || page_rows <= 0 || page_ids == nullptr ||
      host_rec == nullptr || n < 0 || stride_rows % static_cast<std::size_t>(page_rows) != 0)
    return cudaErrorInvalidValue;
  const std::size_t pages_total = stride_rows / static_cast<std::size_t>(page_rows);
  for (int b = 0; b < nbuf; ++b)
    if (bufs[b].dev == nullptr || bufs[b].row_bytes == 0) return cudaErrorInvalidValue;
  for (int i = 0; i < n; ++i)
    if (page_ids[i] >= pages_total || host_rec[i] == nullptr) return cudaErrorInvalidValue;
  const cudaMemcpyKind kind = to_host ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
  cudaError_t first = cudaSuccess;
  for (int i = 0; i < n && first == cudaSuccess; ++i) {
    std::size_t off = host_off;
    for (int b = 0; b < nbuf; ++b) {
      const std::size_t width = static_cast<std::size_t>(page_rows) * bufs[b].row_bytes;
      const std::size_t dpitch = stride_rows * bufs[b].row_bytes;
      std::uint8_t* dev = static_cast<std::uint8_t*>(bufs[b].dev) +
                          page_ids[i] * static_cast<std::size_t>(page_rows) * bufs[b].row_bytes;
      std::uint8_t* host = static_cast<std::uint8_t*>(host_rec[i]) + off;
      const cudaError_t e =
          to_host ? cudaMemcpy2DAsync(host, width, dev, dpitch, width, heads, kind,
                                      cudaStreamPerThread)
                  : cudaMemcpy2DAsync(dev, dpitch, host, width, width, heads, kind,
                                      cudaStreamPerThread);
      if (e != cudaSuccess) {
        first = e;
        break;
      }
      off += width * heads;
    }
  }
  const cudaError_t s = cudaStreamSynchronize(cudaStreamPerThread);
  if (first == cudaSuccess) first = s;
  if (first != cudaSuccess) cudaGetLastError();
  return first;
}
}  // namespace granite4
