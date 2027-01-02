// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hy41_q8_plan.hpp"
#include "ops/kernels/hy41/vj_hy41_head_abi.hpp"

namespace vegajet::hy41 {
// This selector is for a single token and the unmodified h1 logits only.
// raw_k=0 requests all scores (also use for penalties, masks or full-distribution sampling).
// Screen storage is optional, never alias any of the five spans.
enum class HeadPath { invalid, full_scores, full_storage, screened };
struct HeadPlan {
    HeadPath path = HeadPath::invalid;
    Q8Args full{};
    uint32_t groups = 0;
    HeadArgs screen{};
};
inline HeadPlan head_plan(HeadArgs a, uint64_t qb, uint64_t wb, uint64_t hb, uint64_t tb, uint64_t xb,
                          uint32_t raw_k) {
    HeadPlan p;
    if (!a.rows || a.rows > 40320 || !a.w || !a.x || !a.hi || ((a.w | a.x) & 15) || (a.hi & 3) ||
        wb < a.rows*kHeadCols*2ull || xb < kHeadCols*4 || hb < a.rows*4ull) return p;
    if (raw_k && raw_k <= 64 && qb && tb) {
        a.k = raw_k;
        if (!head_prove(a,qb,wb,hb,tb,xb)) return p;
        p.screen = a;
        p.path = HeadPath::screened;
        return p;
    }
    if (!q8_plan({{a.rows,1,kQ8Store,kFmtBf16,a.w,a.x,a.hi}},12,480,p.full,p.groups)) return p;
    p.path = !raw_k || raw_k > 64 ? HeadPath::full_scores : HeadPath::full_storage;
    return p;
}
} // namespace vegajet::hy41
