// SPDX-License-Identifier: AGPL-3.0-only
// split_first2 and split_pick2 of one row in ONE launch (vj_hy41_split_last): the last group collects the cells and chooses the experts while the others still work.
// Groups 0..wg_end[0]-1 router rows, ..wg_end[1]-1 routed_down rows, ..wg_end[2]-1 shared gate/up; group wg_end[2] is the choice. Only that group waits, and
// every other group has a lower number, so all of them are placed before it.
// This card's own router rows go through its own box (from = this card, unused before), so the choice needs no counter: a valid cell is a complete cell.
#pragma once
#include "core/hy41_split_abi.hpp"
namespace vegajet::hy41 {
struct alignas(8) SplitLastKA {
    uint64_t x, w[3], y[3];                          // router, routed_down, shared product: this card's first row, as in SplitFirstKA
    uint64_t tx[2], box;                             // boxes on the two peers; this card's three boxes of the layer: from f at box + f * kSplitRBox
    uint64_t status, bias, ids, wt, slots, gate, up, down;      // as in SplitPickKA
    uint32_t gate_stride, up_stride, down_stride;
    float scale;
    uint32_t wg_end[3], q[3], rem, rows[2];          // q[0], q[1]: 8 rows a group or 4 (a block of 8 cut into 3 and 5 rows); q[2], rem as in Q8Seg; rows of router and routed_down
    uint32_t card, tag, abi;
};
static_assert(sizeof(SplitLastKA) == 208);
constexpr uint32_t kSplitLastThreads = 192u, kSplitLastRows = 20u;
static_assert(split_router(0).count / 8u * 3u + split_router(1).count / 8u * 3u + split_router(2).count / 8u * 3u == kSplitLastThreads);   // one router cell a lane
}  // namespace vegajet::hy41
