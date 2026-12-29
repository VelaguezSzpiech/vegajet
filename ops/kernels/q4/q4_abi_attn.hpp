// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/q4/q4_abi.hpp"
namespace vegajet::q4 {
// State = last materialized matrix followed by zero to three FP32
// rank-one updates. One record: K[128], delta[128], decay, tag, padding.
constexpr uint32_t kGdnRecord = 260, kGdnPeriod = 4;
constexpr uint32_t kGdnLength = (kGdnPeriod - 1) * kGdnRecord;
struct GdnReplayKA { LinAttnStepKA a; uint64_t saved; };
struct GdnFlushKA {
    uint64_t ssm_table, saved, ids, starts, positions;
    uint32_t heads, slots;
};
// VJ_Q4_GDN_HALF: cells [layers, slots, heads, 128, 128] f16. Word 258 of a head's records says that they hold its matrix.
struct GdnHalfKA { LinAttnStepKA a; uint64_t saved, half; };
struct GdnHalfBackKA { GdnFlushKA f; uint64_t half; };
struct IndexState {
    uint32_t sid[kMaxBatch], next[kMaxBatch], skip[kMaxBatch];
    uint32_t scan[kMaxBatch], borrow[kMaxBatch], visible[kMaxBatch];
    void invalidate() { for (auto& n : next) n = 0; }
};
inline bool index_plain(bool single, bool verify, bool pend, bool logits) {
    return single && !verify && !pend && logits;
}
struct IndexProjectKA {
    uint64_t q, k, x, y;
    uint32_t m, first, count, pad;
};
struct IndexPlanKA {
    uint64_t state, positions, ids;
    uint32_t rows, budget, stride, decode;
};
struct IndexCopyKA {
    uint64_t mask, src, dst;
    uint32_t count, pad;
};
}
