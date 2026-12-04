// RAM parking: host-side bookkeeping for idle-session KV pages kept in pinned
// host memory, and the pure policy that decides which pages to park, drop or
// restore when a request needs device pages.
//
// Host-only (no CUDA). The device copies live in the serve loop; this file only
// tracks which host records hold which logical pages and plans the steps.
#pragma once
#include <cstddef>
#include <vector>
namespace granite4 {

constexpr std::size_t kKvPageRows = 64;

// Host page records that fit in `mib` MiB at `record_bytes` each, clamped to
// the most the sessions can ever park: sessions * ceil(max_context / 64).
std::size_t host_records_for_mib(std::size_t mib, std::size_t record_bytes,
                                 std::size_t sessions, std::size_t max_context);

// Allocator of host page records plus, per session slot, the ids of its parked
// pages in logical order. The parked pages of a slot are always the suffix of
// the session, so parking prepends (earlier pages are parked later).
class KvParkTable {
 public:
  KvParkTable(std::size_t host_records, int num_slots);
  std::size_t host_capacity() const { return capacity_; }
  std::size_t host_free() const { return free_.size(); }
  const std::vector<std::size_t>& parked(int slot) const;
  std::size_t parked_total() const;
  // Take `n` free records and prepend them to the slot's list (logical order).
  // Returns false and changes nothing when fewer than `n` are free. `ids`
  // (optional) receives the new ids in logical order.
  bool park_tail(int slot, std::size_t n, std::vector<std::size_t>* ids);
  // Remove the first `k` ids from the slot's list (clamped). The records stay
  // allocated until release().
  std::vector<std::size_t> take_front(int slot, std::size_t k);
  void release(const std::vector<std::size_t>& ids);
  // Free every parked id after the first `keep`; returns how many were freed.
  std::size_t discard_after(int slot, std::size_t keep);
  std::size_t discard_all(int slot);

 private:
  bool slot_ok(int slot) const;
  std::size_t capacity_;
  std::vector<std::size_t> free_;
  std::vector<std::vector<std::size_t>> lists_;
  std::vector<std::size_t> empty_;
};

struct ParkCand {
  int session = -1;
  std::size_t resident = 0;  // device pages held
  std::size_t parked = 0;    // host records held
  bool busy = false;
  long last_used = 0;        // smaller = older
};
struct ParkStep {
  int session = -1;
  std::size_t pages = 0;  // tail pages to park (drop: all resident pages)
  bool drop = false;      // drop the whole session (resident + parked)
};
struct PreparePlan {
  std::size_t restore = 0;  // parked pages to copy back for the requester
  std::size_t discard = 0;  // requester parked pages freed without a copy
  std::vector<ParkStep> steps;
  bool ok = true;
};

// Plan the work for requester `req` (resident/parked as of now) that needs
// `want_pages` device pages and resumes at page `keep_pages`. `others` are the
// other sessions. Execution order: discard, steps, ensure, restore.
PreparePlan plan_prepare(const ParkCand& req, const std::vector<ParkCand>& others,
                         std::size_t want_pages, std::size_t keep_pages,
                         std::size_t free_device, std::size_t free_host,
                         bool park_enabled);
}  // namespace granite4
