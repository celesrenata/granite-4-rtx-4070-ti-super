// Per-request and per-round trace lines for the serve loop (P5.0). Pure host
// code, no CUDA. Enabled by G4_REQ_TRACE (unset/0 = off, 1 = one line per
// request, 2 = also one line per EAGLE round); output goes to stderr only and
// no decision in the engine depends on it.
//
// Definitions (the counters are exact integers; ratios are computed by the
// reader from them):
//   proposed   draft tokens (chain) or draft-tree nodes (tree) verified in a round
//   accepted   length of the accepted path in a round
//   committed  tokens actually emitted by a round (accepted + the target's own
//              token, less anything cut off by EOS / max_tokens)
//   acceptance per draft token / per tree node = sum(accepted) / sum(proposed)
//   acceptance per round = sum(accepted) / rounds (mean accepted path length)
//   committed per round = sum(committed) / rounds
//   prompt_tps = prompt_tokens / ((target_prefill_ms + eagle_catchup_ms) / 1000)
#ifndef GRANITE_REQ_TRACE_H
#define GRANITE_REQ_TRACE_H
#include <cstdio>
#include <cstdlib>
#include <string>
namespace granite4 {
// 0 = off, 1 = request lines, 2 = request + round lines.
inline int req_trace_level_from(const char* v) {
  if (v == nullptr || v[0] == '\0') return 0;
  if (v[0] == '2') return 2;
  return v[0] == '1' ? 1 : 0;
}
inline int req_trace_level() {
  static const int level = req_trace_level_from(std::getenv("G4_REQ_TRACE"));
  return level;
}
// Negative values print as null ("not measured").
struct ReqTrace {
  long long id = -1;
  int session = -1;
  int prompt_tokens = 0;
  int target_prefix_matched = 0;   // resume: KV prefix the session already held
  int eagle_written_before = -1;   // head entries before start(); -1 = no head run
  int eagle_resume_position = -1;  // hq0 = min(prefix, eagle_written, plen - 1)
  int target_tokens_recomputed = 0;
  int draft_tokens_recomputed = -1;
  double tokenize_ms = -1;         // host side, not known to the engine
  double queue_ms = -1;
  double target_prefill_ms = -1;
  double eagle_catchup_ms = -1;
  double decode_ms = -1;
  long long evicted_pages = 0;
  int generated_tokens = 0;
  long rounds = 0;
  long proposed = 0;
  long accepted = 0;
  long committed = 0;
};
struct RoundTrace {
  long long id = -1;
  long round = 0;
  int proposed = 0;
  int depth = 0;      // chain: proposed; tree: max depth
  int accepted = 0;
  int committed = 0;
};
inline void trace_append_num(std::string* s, const char* key, double v) {
  char buf[64];
  if (v < 0) {
    std::snprintf(buf, sizeof buf, "\"%s\":null", key);
  } else {
    std::snprintf(buf, sizeof buf, "\"%s\":%.3f", key, v);
  }
  if (s->back() != '{') s->push_back(',');
  s->append(buf);
}
inline void trace_append_int(std::string* s, const char* key, long long v, bool null_if_neg = false) {
  char buf[96];
  if (null_if_neg && v < 0) {
    std::snprintf(buf, sizeof buf, "\"%s\":null", key);
  } else {
    std::snprintf(buf, sizeof buf, "\"%s\":%lld", key, v);
  }
  if (s->back() != '{') s->push_back(',');
  s->append(buf);
}
inline std::string format_req_trace(const ReqTrace& t) {
  std::string s = "{";
  trace_append_int(&s, "id", t.id, true);
  trace_append_int(&s, "session", t.session, true);
  trace_append_int(&s, "prompt_tokens", t.prompt_tokens);
  trace_append_int(&s, "target_prefix_matched", t.target_prefix_matched);
  trace_append_int(&s, "eagle_written_before", t.eagle_written_before, true);
  trace_append_int(&s, "eagle_resume_position", t.eagle_resume_position, true);
  trace_append_int(&s, "target_tokens_recomputed", t.target_tokens_recomputed);
  trace_append_int(&s, "draft_tokens_recomputed", t.draft_tokens_recomputed, true);
  trace_append_num(&s, "tokenize_ms", t.tokenize_ms);
  trace_append_num(&s, "queue_ms", t.queue_ms);
  trace_append_num(&s, "target_prefill_ms", t.target_prefill_ms);
  trace_append_num(&s, "eagle_catchup_ms", t.eagle_catchup_ms);
  trace_append_num(&s, "decode_ms", t.decode_ms);
  trace_append_int(&s, "evicted_pages", t.evicted_pages);
  trace_append_int(&s, "generated_tokens", t.generated_tokens);
  const double pf = (t.target_prefill_ms < 0 ? 0.0 : t.target_prefill_ms) +
                    (t.eagle_catchup_ms < 0 ? 0.0 : t.eagle_catchup_ms);
  trace_append_num(&s, "prompt_tps", t.target_prefill_ms >= 0 && pf > 0 ? t.prompt_tokens / (pf / 1000.0) : -1);
  trace_append_int(&s, "eagle_rounds", t.rounds);
  trace_append_int(&s, "eagle_proposed", t.proposed);
  trace_append_int(&s, "eagle_accepted", t.accepted);
  trace_append_int(&s, "eagle_committed", t.committed);
  s.push_back('}');
  return s;
}
inline std::string format_round_trace(const RoundTrace& r) {
  std::string s = "{";
  trace_append_int(&s, "id", r.id, true);
  trace_append_int(&s, "round", r.round);
  trace_append_int(&s, "proposed", r.proposed);
  trace_append_int(&s, "depth", r.depth);
  trace_append_int(&s, "accepted", r.accepted);
  trace_append_int(&s, "committed", r.committed);
  s.push_back('}');
  return s;
}
}  // namespace granite4
#endif  // GRANITE_REQ_TRACE_H
