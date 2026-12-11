#include "core/doctor_dispatch.hpp"
#include <array>
#include <cstdio>

int main() {
    // Fail each enqueue or wait in turn. Never abandon the other submitted ranks.
    for (int fail_submit = 0; fail_submit <= 3; ++fail_submit) {
        for (int fail_wait = 0; fail_wait <= 3; ++fail_wait) {
            std::array<int, 3> outstanding{};
            int submissions = 0;
            const bool ok = vegajet::doctor::dispatch_group(3, [&](int g) {
                ++submissions;
                if (g == fail_submit) return false;
                ++outstanding[g];
                return true;
            }, [&](int g) {
                --outstanding[g];
                return g != fail_wait;
            });
            if (ok != (fail_submit == 3 && fail_wait == 3) || submissions != (fail_submit < 3 ? fail_submit + 1 : 3)
                || outstanding != std::array<int, 3>{}) {
                std::fprintf(stderr, "incomplete drain: submit=%d wait=%d\n", fail_submit, fail_wait);
                return 1;
            }
        }
    }
    return 0;
}
