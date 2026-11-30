// Host test: chunked-prefill step arithmetic and phase rules (P5.1 stage 2).
#include "prefill_sched.h"
#include <cstdio>
#include <vector>
namespace gv = granite4;
int main() {
  bool ok = true;
  auto check = [&](bool c, const char* w) {
    if (!c) std::fprintf(stderr, "FAIL: %s\n", w);
    ok = ok && c;
  };
  check(gv::prefill_budget_from(nullptr, 512) == 0, "unset = synchronous");
  check(gv::prefill_budget_from("0", 512) == 0 && gv::prefill_budget_from("-3", 512) == 0 &&
            gv::prefill_budget_from("abc", 512) == 0 && gv::prefill_budget_from("", 512) == 0 &&
            gv::prefill_budget_from("12x", 512) == 0,
        "zero, negative and invalid = synchronous");
  check(gv::prefill_budget_from("1024", 512) == 1024, "multiple kept");
  check(gv::prefill_budget_from("1", 512) == 512 && gv::prefill_budget_from("513", 512) == 1024,
        "rounded up to a chunk");
  check(gv::prefill_budget_from("999999999", 512) == (1 << 20), "capped");
  check(gv::prefill_chunk_from(nullptr) == 512 && gv::prefill_chunk_from("512") == 512, "chunk default 512");
  check(gv::prefill_chunk_from("256") == 256 && gv::prefill_chunk_from("1024") == 1024 &&
            gv::prefill_chunk_from("2048") == 2048,
        "chunk allowed values");
  check(gv::prefill_chunk_from("128") == 0 && gv::prefill_chunk_from("4096") == 0 &&
            gv::prefill_chunk_from("") == 0 && gv::prefill_chunk_from("512x") == 0 &&
            gv::prefill_chunk_from("-512") == 0 && gv::prefill_chunk_from("abc") == 0,
        "chunk invalid values = 0 (caller uses 512)");
  check(gv::prefill_budget_from("1000", 1024) == 1024 && gv::prefill_budget_from("1000", 256) == 1024,
        "budget rounds up to the chunk");
  check(gv::eagle_piece_end(0, 4096, 2048) == 4096, "2C rows remaining = last piece");
  check(gv::eagle_piece_end(0, 4097, 2048) == 2048, "more than 2C rows = a C piece");
  check(gv::eagle_piece_end(2048, 4097, 2048) == 4097, "then the last piece");
  check(gv::eagle_piece_end(7, 8, 2048) == 8, "short prompt = one piece");
  check(gv::step_end(0, 2048, 0, 16) == 2048, "budget 0 = whole piece");
  check(gv::step_end(0, 2048, 1024, 16) == 1024, "budget splits the piece");
  check(gv::step_end(1024, 2048, 1024, 16) == 2048, "second half ends the piece");
  check(gv::step_end(0, 4000, 512, 16) == 512, "step of one chunk");
  check(gv::step_end(3584, 3592, 512, 16) == 3592, "short tail is one step");
  check(gv::step_end(3072, 3592, 512, 16) == 3592, "remainder 8 rows is absorbed");
  check(gv::step_end(3072, 3600, 512, 16) == 3600, "remainder of exactly min_rows is absorbed");
  check(gv::step_end(3072, 3601, 512, 16) == 3584, "remainder above min_rows is a step");
  // Walk a piece: every step starts on the chunk grid and no step is a small call.
  for (int plen : {1, 5, 16, 17, 511, 512, 513, 528, 529, 1000, 4096, 4097, 29651, 32001}) {
    for (int budget : {0, 512, 1024, 2048}) {
      int s0 = 0, steps = 0;
      bool grid = true, small = true;
      while (s0 < plen) {
        const int pe = gv::eagle_piece_end(s0, plen, 2048);
        int cur = s0;
        while (cur < pe) {
          const int e = gv::step_end(cur, pe, budget, 16);
          if ((cur - s0) % 512 != 0) grid = false;
          if (plen > 16 && e - cur <= 16) small = false;
          cur = e;
          ++steps;
        }
        s0 = pe;
      }
      check(s0 == plen && grid && small, "walk covers the prompt on the chunk grid");
      if (budget == 512 && plen == 29651) check(steps >= 58, "29,651 tokens take 58 or more steps");
    }
  }
  // P6 stage 5: the budget grid follows G4_PREFILL_CHUNK. With every allowed chunk, a budget rounded to that chunk
  // starts each step on the chunk grid of the unsplit forward (a fixed 512 would break this for 1024 and 2048
  // when the budget is not a multiple of the chunk).
  for (int chunk : {256, 512, 1024, 2048}) {
    for (const char* b : {"1", "300", "1000", "1024", "3000"}) {
      const int budget = gv::prefill_budget_from(b, chunk);
      check(budget > 0 && budget % chunk == 0, "budget is a multiple of the chunk");
      for (int plen : {1, 17, 600, 2049, 4097, 32001}) {
        int s0 = 0;
        bool grid = true;
        while (s0 < plen) {
          const int pe = gv::eagle_piece_end(s0, plen, 2048);
          int cur = s0;
          while (cur < pe) {
            if ((cur - s0) % chunk != 0) grid = false;
            cur = gv::step_end(cur, pe, budget, 16);
          }
          s0 = pe;
        }
        check(grid, "every step starts on the chunk grid for this chunk size");
      }
    }
  }
  check(gv::cancel_action(gv::JobPhase::kQueued) == gv::CancelAction::kDropQueued, "queued drop");
  check(gv::cancel_action(gv::JobPhase::kPrefill) == gv::CancelAction::kRelease, "prefill release");
  check(gv::cancel_action(gv::JobPhase::kDecode) == gv::CancelAction::kRelease, "decode release");
  check(gv::cancel_action(gv::JobPhase::kDone) == gv::CancelAction::kIgnore, "done ignored");
  check(gv::may_start_prefill(false) && !gv::may_start_prefill(true), "one prefill at a time");
  check(gv::looks_like_cancel("{\"cancel\":7}") &&
            !gv::looks_like_cancel("{\"id\":7,\"tokens\":[1,2,3],\"max_tokens\":4}"),
        "cancel line detection");
  return ok ? 0 : 1;
}
