// Resumable chunked prefill (P5.1 stage 2): pure host arithmetic and phase rules for the serve
// scheduler. G4_PREFILL_BUDGET=N makes the scheduler run at most N target rows of one job's
// prefill per loop iteration and decode the other sessions in between. 0 or unset = today's
// synchronous admit.
//
// Bit-identity rule: every step starts on the same 512-row chunk grid the unsplit forward uses
// (a step ends on a chunk boundary, or at the end of its piece), and a step never leaves a
// remainder of kMaxVerifyRows rows or fewer, because forward() sends such a call down the
// batched-verify path instead of the prefill path (different rounding).
#ifndef GRANITE_PREFILL_SCHED_H
#define GRANITE_PREFILL_SCHED_H
#include <algorithm>
#include <cstdlib>
#include <string>
namespace granite4 {
// G4_PREFILL_CHUNK (P5.1 stage 3b): rows per tensor-core prefill chunk. Unset = 512 (today). Allowed
// 256, 512, 1024, 2048; anything else returns 0 (the caller warns and uses 512). Not bit-identical to
// the 512 grid in general (split-K and the 16-row tile depend on M).
inline int prefill_chunk_from(const char* v) {
  if (v == nullptr) return 512;
  char* end = nullptr;
  const long n = std::strtol(v, &end, 10);
  if (end == v || *end != '\0') return 0;
  return (n == 256 || n == 512 || n == 1024 || n == 2048) ? static_cast<int>(n) : 0;
}
// G4_PREFILL_BUDGET: tokens per scheduler iteration, rounded up to a multiple of `chunk`.
// Unset, invalid, zero or negative = 0 (synchronous).
inline int prefill_budget_from(const char* v, int chunk) {
  if (v == nullptr || chunk <= 0) return 0;
  char* end = nullptr;
  const long n = std::strtol(v, &end, 10);
  if (end == v || *end != '\0' || n <= 0) return 0;
  const long cap = 1L << 20;
  const long b = std::min(n, cap);
  return static_cast<int>(((b + chunk - 1) / chunk) * chunk);
}
// EAGLE target pieces (see GpuSession::kCatchupPiece = C): from s0 a piece of C rows while more
// than 2C rows remain, otherwise the last piece to plen (up to 2C rows).
inline int eagle_piece_end(int s0, int plen, int C) { return plen - s0 > 2 * C ? s0 + C : plen; }
// End of the next target step inside a piece [.., piece_end): at most `budget` rows from `cur`;
// a remainder of min_rows rows or fewer is absorbed so the last call stays on the prefill path.
// budget <= 0 = the whole piece (the synchronous call).
inline int step_end(int cur, int piece_end, int budget, int min_rows) {
  if (budget <= 0 || piece_end - cur <= budget) return piece_end;
  const int end = cur + budget;
  return piece_end - end <= min_rows ? piece_end : end;
}
enum class JobPhase { kQueued, kPrefill, kDecode, kDone };
// A cancel line while the job is in phase p.
enum class CancelAction {
  kDropQueued,  // still a pending line: remove it, reply cancelled, nothing to release
  kRelease,     // owns a session: empty its KV and head, free its pages, reply cancelled
  kIgnore       // already finished: nothing to do
};
inline CancelAction cancel_action(JobPhase p) {
  switch (p) {
    case JobPhase::kQueued: return CancelAction::kDropQueued;
    case JobPhase::kPrefill:
    case JobPhase::kDecode: return CancelAction::kRelease;
    default: return CancelAction::kIgnore;
  }
}
// At most one job is in the prefill phase (the prompt-feature buffer and the prefill scratch are
// shared by all sessions); another waits in the FIFO until it is done.
inline bool may_start_prefill(bool prefill_job_active) { return !prefill_job_active; }
// Cheap pre-filter before parsing: only a cancel line contains this key (requests carry token
// ids, never text).
inline bool looks_like_cancel(const std::string& line) {
  return line.find("\"cancel\"") != std::string::npos;
}
}  // namespace granite4
#endif  // GRANITE_PREFILL_SCHED_H
