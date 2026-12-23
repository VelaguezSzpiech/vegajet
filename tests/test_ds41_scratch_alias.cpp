// SPDX-License-Identifier: AGPL-3.0-only
// Unit checks for the VJ_DS41_SCRATCH_ALIAS=1 lifetime/size guard (core/ds41_scratch_alias.hpp):
// default-off env parsing and the strict alias predicates (disjoint phases, byte fit, reserved barrier range).
#include "core/ds41_scratch_alias.hpp"

#include <cstdio>
#include <cstdlib>

using namespace vegajet::ds41_scratch_alias;
static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

int main() {
    ::unsetenv("VJ_DS41_SCRATCH_ALIAS");
    CHECK(!env_on());
    ::setenv("VJ_DS41_SCRATCH_ALIAS", "0", 1);
    CHECK(!env_on());
    ::setenv("VJ_DS41_SCRATCH_ALIAS", "1", 1);
    CHECK(env_on());
    ::setenv("VJ_DS41_SCRATCH_ALIAS", "off", 1);
    CHECK(!env_on());

    // decode-only values vs prefill-only descriptor staging are disjoint; attention vs MoE sub-phases too.
    CHECK(phases_disjoint(kDecode, kPrefill));
    CHECK(phases_disjoint(kAttn, kMoe));
    CHECK(!phases_disjoint(kDecode | kPrefill, kPrefill));
    CHECK(slice_fits(1024, 4096, 8192));
    CHECK(!slice_fits(4096, 4097, 8192));
    CHECK(ranges_overlap(100, 200, 150, 250));
    CHECK(!ranges_overlap(100, 200, 200, 300));

    Slot values{"values", 0, 4096, kDecode};
    Slot desc{"fast_desc", 0, 65536, kPrefill};
    Slot snap{"snapshot", 0, 4096, kVerify};
    Slot persist{"kv_cache", 0, 4096, kPersistent};
    Slot attn{"csa_ws", 0, 4096, kDecode | kAttn};
    Slot moe{"moe_scratch", 0, 4096, kPrefill | kMoe};
    CHECK(can_alias(values, snap, 8192));
    CHECK(can_alias(desc, values, 65536 + 4096));
    CHECK(can_alias(attn, moe, 4096));
    CHECK(!can_alias(values, persist, 8192));       // persistent state is never aliased
    CHECK(!can_alias(attn, values, 8192));          // both touch the decode phase
    CHECK(!can_alias(desc, snap, 4096));            // 65536 does not fit [0, 4096)
    CHECK(can_alias(attn, moe, 946176, 4096));       // ends exactly at the barrier boundary: allowed
    Slot moe_tail{"moe_tail", 4096, 256, kPrefill | kMoe};
    CHECK(!can_alias(attn, moe_tail, 946176, 4096)); // lands in the barrier region: rejected
    std::printf(fails ? "test_ds41_scratch_alias FAIL\n" : "test_ds41_scratch_alias PASS\n");
    return fails ? 1 : 0;
}
