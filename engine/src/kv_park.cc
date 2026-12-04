#include "kv_park.h"
#include <algorithm>
namespace granite4 {

std::size_t host_records_for_mib(std::size_t mib, std::size_t record_bytes,
                                 std::size_t sessions, std::size_t max_context) {
  if (record_bytes == 0) return 0;
  const std::size_t by_mib = mib * 1024 * 1024 / record_bytes;
  const std::size_t bound =
      sessions * ((max_context + kKvPageRows - 1) / kKvPageRows);
  return std::min(by_mib, bound);
}

KvParkTable::KvParkTable(std::size_t host_records, int num_slots)
    : capacity_(host_records), lists_(num_slots > 0 ? num_slots : 0) {
  free_.reserve(host_records);
  for (std::size_t i = host_records; i > 0; --i) free_.push_back(i - 1);
}

bool KvParkTable::slot_ok(int slot) const {
  return slot >= 0 && slot < static_cast<int>(lists_.size());
}

const std::vector<std::size_t>& KvParkTable::parked(int slot) const {
  return slot_ok(slot) ? lists_[slot] : empty_;
}

std::size_t KvParkTable::parked_total() const {
  std::size_t n = 0;
  for (const auto& l : lists_) n += l.size();
  return n;
}

bool KvParkTable::park_tail(int slot, std::size_t n, std::vector<std::size_t>* ids) {
  if (!slot_ok(slot) || free_.size() < n) return false;
  std::vector<std::size_t> fresh;
  fresh.reserve(n);
  for (std::size_t i = 0; i < n; ++i) {
    fresh.push_back(free_.back());
    free_.pop_back();
  }
  auto& l = lists_[slot];
  l.insert(l.begin(), fresh.begin(), fresh.end());
  if (ids) *ids = std::move(fresh);
  return true;
}

std::vector<std::size_t> KvParkTable::take_front(int slot, std::size_t k) {
  std::vector<std::size_t> out;
  if (!slot_ok(slot)) return out;
  auto& l = lists_[slot];
  k = std::min(k, l.size());
  out.assign(l.begin(), l.begin() + k);
  l.erase(l.begin(), l.begin() + k);
  return out;
}

void KvParkTable::release(const std::vector<std::size_t>& ids) {
  for (std::size_t id : ids) free_.push_back(id);
}

std::size_t KvParkTable::discard_after(int slot, std::size_t keep) {
  if (!slot_ok(slot)) return 0;
  auto& l = lists_[slot];
  if (l.size() <= keep) return 0;
  const std::size_t n = l.size() - keep;
  for (std::size_t i = keep; i < l.size(); ++i) free_.push_back(l[i]);
  l.resize(keep);
  return n;
}

std::size_t KvParkTable::discard_all(int slot) { return discard_after(slot, 0); }

PreparePlan plan_prepare(const ParkCand& req, const std::vector<ParkCand>& others,
                         std::size_t want_pages, std::size_t keep_pages,
                         std::size_t free_device, std::size_t free_host,
                         bool park_enabled) {
  PreparePlan plan;
  const std::size_t room = keep_pages > req.resident ? keep_pages - req.resident : 0;
  plan.restore = std::min(room, req.parked);
  plan.discard = req.parked - plan.restore;
  free_host += plan.discard;
  const std::size_t missing = want_pages > req.resident ? want_pages - req.resident : 0;
  std::size_t deficit = missing > free_device ? missing - free_device : 0;
  std::vector<ParkCand> pool;
  for (const auto& c : others)
    if (!c.busy && c.session != req.session && c.resident > 0) pool.push_back(c);
  std::sort(pool.begin(), pool.end(), [](const ParkCand& a, const ParkCand& b) {
    return a.last_used < b.last_used;
  });
  for (const auto& v : pool) {
    if (deficit == 0) break;
    ParkStep s;
    s.session = v.session;
    const std::size_t k = std::min(v.resident, deficit);
    if (park_enabled && free_host >= k) {
      s.pages = k;
      free_host -= k;
      deficit -= k;
    } else {
      s.pages = v.resident;
      s.drop = true;
      free_host += v.parked;
      deficit -= std::min(deficit, v.resident);
    }
    plan.steps.push_back(s);
  }
  plan.ok = deficit == 0;
  return plan;
}
}  // namespace granite4
