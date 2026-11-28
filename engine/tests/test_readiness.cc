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
  return ok ? 0 : 1;
}
