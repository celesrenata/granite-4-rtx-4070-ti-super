// Host test: the fail-closed prefill-scratch policy.
#include "readiness.h"
#include <cstdio>
namespace gv = granite4;
int main() {
  bool ok = true;
  auto check = [&](bool c, const char* w) {
    if (!c) std::fprintf(stderr, "FAIL: %s\n", w);
    ok = ok && c;
  };
  check(!gv::prefill_readiness_error(true, false, 700, 100).empty(), "require + fail errors");
  check(gv::prefill_readiness_error(true, true, 700, 900).empty(), "require + ok is ready");
  check(gv::prefill_readiness_error(false, false, 700, 100).empty(), "not required ignores failure");
  check(gv::prefill_readiness_error(false, true, 700, 900).empty(), "not required + ok");
  check(gv::prefill_readiness_error(true, false, 700, 100).find("700") != std::string::npos,
        "message names the need");
  check(!gv::require_prefill_scratch_from(nullptr), "unset = off");
  check(!gv::require_prefill_scratch_from("0"), "0 = off");
  check(gv::require_prefill_scratch_from("1"), "1 = on");
  check(!gv::selfcheck_from(nullptr) && !gv::selfcheck_from("0") && gv::selfcheck_from("1"),
        "selfcheck flag: unset/0 off, 1 on");
  check(gv::min_reserve_mib_from(nullptr) == 0 && gv::min_reserve_mib_from("abc") == 0 &&
            gv::min_reserve_mib_from("-5") == 0 && gv::min_reserve_mib_from("512") == 512,
        "min reserve parse: default 0, invalid 0");
  check(gv::selfcheck_tokens_from(nullptr, 65536) == 2049, "selfcheck tokens default 2049");
  check(gv::selfcheck_tokens_from("30000", 65536) == 30000, "selfcheck tokens override");
  check(gv::selfcheck_tokens_from("100", 65536) == 2049, "selfcheck tokens below one chunk ignored");
  check(gv::selfcheck_tokens_from("70000", 65536) == 65528, "selfcheck tokens clamp to max context");
  check(gv::selfcheck_error(true, "", 800, 0).empty(), "reserve reported only when min is 0");
  check(gv::selfcheck_error(true, "", 100, 0).empty(), "min 0 never refuses on reserve");
  check(gv::selfcheck_error(true, "", 600, 512).empty(), "reserve above minimum passes");
  check(gv::selfcheck_error(true, "", 512, 512).empty(), "reserve equal to minimum passes");
  check(!gv::selfcheck_error(true, "", 511, 512).empty(), "reserve below minimum refuses");
  check(gv::selfcheck_error(true, "", 511, 512).find("511") != std::string::npos, "message names the reserve");
  check(!gv::selfcheck_error(false, "boom", 9999, 0).empty(), "failed prefill refuses even with min 0");
  check(gv::selfcheck_error(false, "boom", 9999, 0).find("boom") != std::string::npos, "message carries the cause");
  return ok ? 0 : 1;
}
