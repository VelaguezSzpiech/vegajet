// SPDX-License-Identifier: AGPL-3.0-only
// The three prefill levers are default-off and independent: unset is off, "1"/"true"/"on" is on, anything else
// ("0", "yes", empty) is off, and setting one never enables another.
#include "core/prefill_toggles.hpp"
#include "tests/test_common.hpp"

#include <cstdlib>

using namespace vegajet::toggles;

namespace {
struct Env {
    const char* name;
    explicit Env(const char* n) : name(n) { unsetenv(name); }
    ~Env() { unsetenv(name); }
    void set(const char* v) { setenv(name, v, 1); }
};

bool all_off() { return !prefill_w4a8() && !ple_pregather() && !dual_splitk(); }
} // namespace

int main() {
    Env a("VEGAJET_PREFILL_W4A8"), b("VEGAJET_PLE_PREGATHER"), c("VEGAJET_DUAL_SPLITK");
    VJ_CHECK(all_off());                                  // default: every lever inert

    a.set("1");
    VJ_CHECK(prefill_w4a8() && !ple_pregather() && !dual_splitk());
    a.set("0");
    VJ_CHECK(all_off());
    a.set("true");
    VJ_CHECK(prefill_w4a8());
    a.set("on");
    VJ_CHECK(prefill_w4a8());
    a.set("yes");                                        // only the documented spellings count
    VJ_CHECK(all_off());
    a.set("");
    VJ_CHECK(all_off());

    b.set("1");
    c.set("1");
    VJ_CHECK(ple_pregather() && dual_splitk() && !prefill_w4a8());
    VJ_CHECK(env_on("yes") == false && env_on("0") == false && env_on("on"));
    VJ_CHECK(env_on(nullptr) == false);
    std::printf("test_prefill_toggles: default-off, independent, literal spellings OK\nPASS\n");
    return 0;
}
