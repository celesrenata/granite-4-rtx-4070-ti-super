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
}  // namespace granite4
#endif  // GRANITE_READINESS_H
