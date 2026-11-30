// Fail-closed readiness policy for the prefill scratch (P5.0). Pure host code.
// ensure_prefill_scratch() warns and falls back to a per-position forward when
// its cudaMalloc fails. With G4_REQUIRE_PREFILL_SCRATCH=1 the serve command
// instead refuses to start. Unset = today's behaviour.
#ifndef GRANITE_READINESS_H
#define GRANITE_READINESS_H
#include <cstdio>
#include <cstdlib>
#include <string>
namespace granite4 {
inline bool require_prefill_scratch_from(const char* v) { return v != nullptr && v[0] == '1'; }
// Empty string = ready (or not required); otherwise the startup error.
inline std::string prefill_readiness_error(bool require, bool alloc_ok, double need_mib,
                                           double free_mib) {
  if (!require || alloc_ok) return std::string();
  char buf[256];
  std::snprintf(buf, sizeof buf,
                "prefill scratch does not fit (needs about %.0f MiB, %.0f MiB free); "
                "G4_REQUIRE_PREFILL_SCRATCH=1 refuses the slow per-position fallback. "
                "Lower --kv-pool-tokens / --max-context / --sessions.",
                need_mib, free_mib);
  return buf;
}
// P5.1 startup self-check (G4_SELFCHECK_PREFILL=1, default off): one real multi-chunk prefill per
// session through the production path, then the reserve is reported and checked.
inline bool selfcheck_from(const char* v) { return v != nullptr && v[0] == '1'; }
// G4_MIN_RESERVE_MIB: refuse to start when the free memory after the self-check is below it.
// 0 (unset, invalid or negative) = report only.
inline long min_reserve_mib_from(const char* v) {
  if (v == nullptr) return 0;
  char* end = nullptr;
  const long x = std::strtol(v, &end, 10);
  return end != v && *end == '\0' && x > 0 ? x : 0;
}
// G4_SELFCHECK_TOKENS: prompt length of the self-check. Default 2,049 (more than one 512-row chunk
// and more than one 2,048-row catch-up piece). Allowed 513..max_context.
inline int selfcheck_tokens_from(const char* v, int max_context) {
  int n = 2049;
  if (v != nullptr) {
    char* end = nullptr;
    const long x = std::strtol(v, &end, 10);
    if (end != v && *end == '\0' && x > 512) n = static_cast<int>(x);
  }
  return n > max_context - 8 ? max_context - 8 : n;
}
// Empty = pass. A failed self-check prefill always refuses; a reserve below the minimum refuses.
inline std::string selfcheck_error(bool prefill_ok, const std::string& detail, double reserve_mib,
                                   long min_reserve_mib) {
  char buf[320];
  if (!prefill_ok) {
    std::snprintf(buf, sizeof buf, "startup self-check: real prefill failed: %s", detail.c_str());
    return buf;
  }
  if (min_reserve_mib > 0 && reserve_mib < static_cast<double>(min_reserve_mib)) {
    std::snprintf(buf, sizeof buf,
                  "startup self-check: reserve %.0f MiB after a real prefill is below "
                  "G4_MIN_RESERVE_MIB=%ld. Lower --kv-pool-tokens / --max-context / --sessions.",
                  reserve_mib, min_reserve_mib);
    return buf;
  }
  return std::string();
}
}  // namespace granite4
#endif  // GRANITE_READINESS_H
