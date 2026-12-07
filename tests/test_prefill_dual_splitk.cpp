// SPDX-License-Identifier: AGPL-3.0-only
// Dual Split-K prefill planner: the ceil(N_out / w) < 240 rule, the smallest filling power-of-two split, the
// k-chunk guards, and the toggle (allow_split=false keeps the plain 1-D grid even when the projection is skinny).
#include "core/launch_planner.hpp"
#include "tests/test_common.hpp"

#include <cstdio>

using namespace vegajet::planner;

int main() {
    // 1. Skinny projection (TP=3 / hc_*): 96 row tiles < 240 -> engaged, but the toggle off keeps Split-K at 1.
    {
        const PrefillSplitKPlan off = plan_prefill_dual_splitk(6144, 3072, 64, 240, 8, 64, false);
        VJ_CHECK(off.row_wgs == 96 && off.engaged && off.split_k == 1 && off.total_wgs == 96 && !off.dual);
        VJ_CHECK(off.fill > 0.0 && off.fill < 1.0);
        const PrefillSplitKPlan on = plan_prefill_dual_splitk(6144, 3072, 64, 240, 8, 64, true);
        VJ_CHECK(on.split_k == 4 && on.total_wgs == 384 && on.dual && on.k_chunk == 768);
        VJ_CHECK(on.fill == 0.8);                              // 384 / (2 waves * 240)
    }
    // 2. Exactly one full grid: not engaged (the rule is strict <), so even the toggle cannot split.
    {
        const PrefillSplitKPlan p = plan_prefill_dual_splitk(240 * 64, 3072, 64, 240, 8, 64, true);
        VJ_CHECK(p.row_wgs == 240 && !p.engaged && p.split_k == 1 && !p.dual);
        const PrefillSplitKPlan q = plan_prefill_dual_splitk(239 * 64, 3072, 64, 240, 8, 64, true);
        VJ_CHECK(q.row_wgs == 239 && q.engaged && q.split_k == 2);  // 239 * 2 = 478 >= 240
    }
    // 3. Very skinny: the split caps at max_split even when the grid is still not full.
    {
        const PrefillSplitKPlan p = plan_prefill_dual_splitk(1280, 3072, 64, 240, 8, 64, true);
        VJ_CHECK(p.row_wgs == 20 && p.split_k == 8 && p.total_wgs == 160 && p.dual);
        VJ_CHECK(p.fill < 1.0);                                // honest: 160 WGs on 240 slots
        const PrefillSplitKPlan cap = plan_prefill_dual_splitk(1280, 3072, 64, 240, 2, 64, true);
        VJ_CHECK(cap.split_k == 2);
    }
    // 4. k guards: the last partition must be non-empty and every chunk >= min_k_chunk.
    {
        const PrefillSplitKPlan p = plan_prefill_dual_splitk(128, 256, 64, 240, 8, 64, true);
        VJ_CHECK(p.row_wgs == 2 && p.split_k == 4 && p.k_chunk == 64);   // 8 -> chunk 32 < 64
        const PrefillSplitKPlan tiny = plan_prefill_dual_splitk(128, 64, 64, 240, 8, 64, true);
        VJ_CHECK(tiny.engaged && tiny.split_k == 1 && !tiny.dual);         // no legal split
        const PrefillSplitKPlan odd = plan_prefill_dual_splitk(128, 300, 64, 240, 8, 64, true);
        VJ_CHECK(odd.split_k == 4 && odd.k_chunk == 96);                   // aligned up to a 32 multiple
    }
    // 5. Degenerate inputs never divide by zero.
    {
        const PrefillSplitKPlan p = plan_prefill_dual_splitk(0, 0, 0, 0);
        VJ_CHECK(p.row_wgs == 0 && p.split_k == 1 && p.total_wgs == 0 && p.fill == 0.0);
    }
    // 6. Deterministic and monotone in the split.
    {
        const PrefillSplitKPlan a = plan_prefill_dual_splitk(4096, 4096, 128, 240, 8, 64, true);
        const PrefillSplitKPlan b = plan_prefill_dual_splitk(4096, 4096, 128, 240, 8, 64, true);
        VJ_CHECK(a.row_wgs == 32 && a.split_k == 8 && a.total_wgs == 256);
        VJ_CHECK(a.split_k == b.split_k && a.k_chunk == b.k_chunk && a.fill == b.fill);
    }
    std::printf("test_prefill_dual_splitk: rule, guards, toggle and determinism OK\nPASS\n");
    return 0;
}
