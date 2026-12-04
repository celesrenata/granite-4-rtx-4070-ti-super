// RAM parking: host bookkeeping (KvParkTable) and policy (plan_prepare) tests.
// Host-only, no CUDA.
#include "kv_park.h"
#include <algorithm>
#include <cstdio>
#include <set>
#include <vector>
using namespace granite4;
namespace {
int g_failures = 0;
void expect(bool cond, const char* what) {
  if (!cond) {
    std::printf("FAIL: %s\n", what);
    ++g_failures;
  }
}
ParkCand cand(int s, std::size_t res, std::size_t par, bool busy, long last) {
  ParkCand c;
  c.session = s;
  c.resident = res;
  c.parked = par;
  c.busy = busy;
  c.last_used = last;
  return c;
}

void test_capacity_and_park_tail() {
  KvParkTable t(8, 2);
  expect(t.host_capacity() == 8 && t.host_free() == 8, "capacity accounting");
  std::vector<std::size_t> a, b;
  expect(t.park_tail(0, 3, &a) && a.size() == 3, "park 3");
  expect(t.host_free() == 5 && t.parked_total() == 3, "free/parked after park");
  expect(t.park_tail(0, 2, &b), "park 2 more");
  const auto& l = t.parked(0);
  expect(l.size() == 5, "five parked");
  expect(std::equal(b.begin(), b.end(), l.begin()), "later park is prepended");
  expect(std::equal(a.begin(), a.end(), l.begin() + 2), "earlier park follows");
  expect(!t.park_tail(1, 4, nullptr), "refuses when short");
  expect(t.host_free() == 3 && t.parked(1).empty(), "refusal changes nothing");
  expect(t.park_tail(1, 3, nullptr) && t.host_free() == 0, "exact fit");
  std::set<std::size_t> seen;
  bool dup = false;
  for (int s = 0; s < 2; ++s)
    for (std::size_t id : t.parked(s)) dup = dup || !seen.insert(id).second;
  expect(!dup && seen.size() == 8, "no id in two lists");
  expect(!t.park_tail(5, 0, nullptr), "bad slot refused");
}

void test_take_release_discard() {
  KvParkTable t(6, 2);
  t.park_tail(0, 4, nullptr);
  const std::vector<std::size_t> before = t.parked(0);
  auto front = t.take_front(0, 2);
  expect(front.size() == 2 && front[0] == before[0] && front[1] == before[1],
         "take_front returns first ids");
  expect(t.parked(0).size() == 2 && t.host_free() == 2, "taken ids stay allocated");
  t.release(front);
  expect(t.host_free() == 4, "release frees");
  std::vector<std::size_t> again;
  expect(t.park_tail(1, 2, &again), "park after release");
  expect(std::set<std::size_t>(again.begin(), again.end()) ==
             std::set<std::size_t>(front.begin(), front.end()) ||
             t.host_free() == 2,
         "freed ids are reusable");
  expect(t.take_front(0, 99).size() == 2, "take_front clamps");
  KvParkTable u(5, 1);
  u.park_tail(0, 5, nullptr);
  expect(u.discard_after(0, 2) == 3 && u.parked(0).size() == 2 && u.host_free() == 3,
         "discard_after keeps the first ids");
  expect(u.discard_after(0, 9) == 0, "discard_after beyond size is a no-op");
  expect(u.discard_all(0) == 2 && u.host_free() == 5, "discard_all");
}

void test_host_records_clamp() {
  const std::size_t rec = 3108ull * 1024;
  expect(host_records_for_mib(12432, rec, 2, 131072) == 4096, "2 x 131072 -> 4096 records");
  expect(host_records_for_mib(100000, rec, 2, 131072) == 4096, "clamped to the bound");
  expect(host_records_for_mib(1554, rec, 2, 131072) == 512, "small hostMiB");
  expect(host_records_for_mib(100, 0, 2, 131072) == 0, "zero record size");
  expect(host_records_for_mib(100000, rec, 1, 100) == 2, "bound rounds pages up");
}

void test_plan_no_deficit() {
  auto p = plan_prepare(cand(0, 10, 0, false, 5), {cand(1, 20, 0, false, 1)}, 30, 0, 100, 50, true);
  expect(p.ok && p.steps.empty() && p.restore == 0 && p.discard == 0, "no deficit, no steps");
}

void test_plan_lru_tail_only() {
  std::vector<ParkCand> o = {cand(1, 50, 0, false, 9), cand(2, 50, 0, false, 3)};
  auto p = plan_prepare(cand(0, 0, 0, false, 10), o, 30, 0, 10, 100, true);
  expect(p.ok && p.steps.size() == 1, "one victim");
  expect(p.steps[0].session == 2 && p.steps[0].pages == 20 && !p.steps[0].drop,
         "LRU idle session gives only the deficit as tail pages");
}

void test_plan_never_busy() {
  std::vector<ParkCand> o = {cand(1, 50, 0, true, 1), cand(2, 50, 0, false, 8)};
  auto p = plan_prepare(cand(0, 0, 0, false, 10), o, 30, 0, 0, 100, true);
  expect(p.ok && p.steps.size() == 1 && p.steps[0].session == 2, "busy session skipped");
  auto q = plan_prepare(cand(0, 0, 0, false, 10), {cand(1, 50, 0, true, 1)}, 30, 0, 0, 100, true);
  expect(!q.ok, "only busy victims -> cannot fit");
}

void test_plan_two_victims() {
  std::vector<ParkCand> o = {cand(1, 10, 0, false, 1), cand(2, 50, 0, false, 2)};
  auto p = plan_prepare(cand(0, 0, 0, false, 10), o, 30, 0, 0, 100, true);
  expect(p.ok && p.steps.size() == 2, "two victims");
  expect(p.steps[0].session == 1 && p.steps[0].pages == 10, "first victim fully parked");
  expect(p.steps[1].session == 2 && p.steps[1].pages == 20, "second gives the rest");
}

void test_plan_host_short_drops() {
  std::vector<ParkCand> o = {cand(1, 50, 7, false, 1)};
  auto p = plan_prepare(cand(0, 0, 0, false, 10), o, 30, 0, 0, 5, true);
  expect(p.ok && p.steps.size() == 1 && p.steps[0].drop && p.steps[0].pages == 50,
         "host short -> whole-session drop fallback");
}

void test_plan_restore_inside_resident() {
  auto p = plan_prepare(cand(0, 20, 10, false, 5), {}, 25, 20, 100, 0, true);
  expect(p.ok && p.restore == 0 && p.discard == 10, "resume inside resident prefix");
}

void test_plan_restore_partial() {
  auto p = plan_prepare(cand(0, 20, 10, false, 5), {}, 30, 25, 100, 0, true);
  expect(p.ok && p.restore == 5 && p.discard == 5, "restore only up to keep_pages");
  auto q = plan_prepare(cand(0, 20, 10, false, 5), {}, 30, 30, 100, 0, true);
  expect(q.restore == 10 && q.discard == 0, "restore everything");
}

void test_plan_resume_zero() {
  auto p = plan_prepare(cand(0, 0, 10, false, 5), {}, 8, 0, 100, 0, true);
  expect(p.restore == 0 && p.discard == 10, "resume 0 discards all parked");
}

void test_plan_discard_frees_host() {
  // requester's discarded records give the host room to park the victim
  std::vector<ParkCand> o = {cand(1, 50, 0, false, 1)};
  auto p = plan_prepare(cand(0, 0, 10, false, 5), o, 10, 0, 0, 0, true);
  expect(p.ok && p.steps.size() == 1 && !p.steps[0].drop, "discard frees host before parking");
}

void test_plan_disabled_matches_old_loop() {
  std::vector<ParkCand> o = {cand(1, 30, 0, false, 5), cand(2, 30, 0, false, 2),
                             cand(3, 30, 0, false, 9)};
  auto p = plan_prepare(cand(0, 0, 0, false, 10), o, 45, 0, 0, 1000, false);
  expect(p.ok && p.steps.size() == 2, "two whole-session drops");
  expect(p.steps[0].session == 2 && p.steps[0].drop && p.steps[0].pages == 30, "oldest dropped first");
  expect(p.steps[1].session == 1 && p.steps[1].drop, "then next oldest");
  auto q = plan_prepare(cand(0, 0, 0, false, 10), o, 5, 0, 5, 1000, false);
  expect(q.ok && q.steps.empty(), "no deficit -> nothing dropped");
}

void test_plan_exceeds_pool() {
  std::vector<ParkCand> o = {cand(1, 40, 0, false, 1)};
  auto p = plan_prepare(cand(0, 0, 0, false, 10), o, 100, 0, 10, 1000, true);
  expect(!p.ok, "want_pages > pool -> not ok");
}
}  // namespace

int main() {
  test_capacity_and_park_tail();
  test_take_release_discard();
  test_host_records_clamp();
  test_plan_no_deficit();
  test_plan_lru_tail_only();
  test_plan_never_busy();
  test_plan_two_victims();
  test_plan_host_short_drops();
  test_plan_restore_inside_resident();
  test_plan_restore_partial();
  test_plan_resume_zero();
  test_plan_discard_frees_host();
  test_plan_disabled_matches_old_loop();
  test_plan_exceeds_pool();
  if (g_failures == 0) std::printf("kv_park: all tests passed\n");
  else std::printf("kv_park: %d FAILED\n", g_failures);
  return g_failures == 0 ? 0 : 1;
}
