// Host test: request/round trace formatting is valid JSON with every field,
// and the flag parser defaults to off.
#include "json.h"
#include "req_trace.h"
#include <cstdio>
#include <string>
namespace gv = granite4;
namespace {
bool check(bool c, const char* what) {
  if (!c) std::fprintf(stderr, "FAIL: %s\n", what);
  return c;
}
}  // namespace
int main() {
  bool ok = true;
  ok = check(gv::req_trace_level_from(nullptr) == 0, "unset is off") && ok;
  ok = check(gv::req_trace_level_from("") == 0, "empty is off") && ok;
  ok = check(gv::req_trace_level_from("0") == 0, "0 is off") && ok;
  ok = check(gv::req_trace_level_from("1") == 1, "1") && ok;
  ok = check(gv::req_trace_level_from("2") == 2, "2") && ok;
  gv::ReqTrace t;
  t.id = 7;
  t.session = 0;
  t.prompt_tokens = 25000;
  t.target_prefix_matched = 24960;
  t.eagle_written_before = 24900;
  t.eagle_resume_position = 24900;
  t.target_tokens_recomputed = 100;
  t.draft_tokens_recomputed = 100;
  t.queue_ms = 1.5;
  t.target_prefill_ms = 80.0;
  t.eagle_catchup_ms = 20.0;
  t.decode_ms = 900.25;
  t.evicted_pages = 3;
  t.generated_tokens = 128;
  t.rounds = 40;
  t.proposed = 160;
  t.accepted = 100;
  t.committed = 140;
  const std::string line = gv::format_req_trace(t);
  gv::json::Value v;
  std::string err;
  ok = check(gv::json::parse(line.data(), line.size(), &v, &err), "request line parses") && ok;
  const char* keys[] = {"id", "session", "prompt_tokens", "target_prefix_matched",
                        "eagle_written_before", "eagle_resume_position",
                        "target_tokens_recomputed", "draft_tokens_recomputed", "tokenize_ms",
                        "queue_ms", "target_prefill_ms", "eagle_catchup_ms", "decode_ms",
                        "evicted_pages", "generated_tokens", "prompt_tps", "eagle_rounds",
                        "eagle_proposed", "eagle_accepted", "eagle_committed"};
  for (const char* k : keys) ok = check(v.find(k) != nullptr, k) && ok;
  ok = check(v.get_int("prompt_tokens", 0) == 25000, "prompt_tokens value") && ok;
  ok = check(v.get_int("eagle_resume_position", 0) == 24900, "hq0 value") && ok;
  ok = check(v.get_int("evicted_pages", 0) == 3, "evicted value") && ok;
  ok = check(v.find("tokenize_ms")->kind == gv::json::Value::Kind::Null, "tokenize_ms null") && ok;
  // 25000 tokens / 0.1 s = 250000 tok/s
  ok = check(line.find("\"prompt_tps\":250000.000") != std::string::npos, "prompt_tps") && ok;
  gv::RoundTrace r;
  r.id = 7;
  r.round = 3;
  r.proposed = 8;
  r.depth = 4;
  r.accepted = 2;
  r.committed = 3;
  const std::string rl = gv::format_round_trace(r);
  gv::json::Value rv;
  ok = check(gv::json::parse(rl.data(), rl.size(), &rv, &err), "round line parses") && ok;
  ok = check(rv.get_int("accepted", -1) == 2 && rv.get_int("committed", -1) == 3, "round values") && ok;
  return ok ? 0 : 1;
}
