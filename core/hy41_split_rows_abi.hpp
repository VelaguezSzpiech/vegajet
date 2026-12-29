// SPDX-License-Identifier: AGPL-3.0-only
// split_first2 and split_pick2 for 1..4 rows of a verify pass in one launch. Every row runs the source of the one-row kernel on its own buffers, so
// every row has the bits of a launch of its own. Row m of a buffer lies m steps (bytes) behind row 0; a step of 0 means shared by all rows.
//   vj_hy41_split_first2_rows   groups g * rows + m: the same rows of weights for the tokens m = 0..rows-1 side by side, so the weights are read from card
//                               memory once and from level 2 after that. Sends as before, each row into its own box with its own tag.
//   vj_hy41_split_pick2_rows    group m: collects and chooses for row m.
#pragma once
#include "core/hy41_split_abi.hpp"
namespace vegajet::hy41 {
constexpr uint32_t kSplitRowsMax = 4u;
struct alignas(8) SplitFirstRowsKA {
    Q8Seg s[4];                                      // as SplitFirstKA, addresses of row 0
    uint32_t nseg, abi;
    uint64_t tx[2];
    uint32_t rows, x_step, y_step[3], tx_step;
    uint16_t tag[kSplitRowsMax];
#ifdef __HIPCC__
    __host__ __device__
#endif
    operator Q8Args() const { Q8Args q; __builtin_memcpy(&q, this, sizeof q); return q; }
};
static_assert(sizeof(SplitFirstRowsKA) == 248 && offsetof(SplitFirstRowsKA, nseg) == offsetof(Q8Args, nseg) && offsetof(SplitFirstRowsKA, tx) == sizeof(Q8Args));
struct SplitPickRowsKA {
    SplitPickKA a;                                   // row 0; a.tag unused
    uint32_t rows, logits_step, u_step, rx_step, status_step, ids_step, w_step, slots_step;
    uint16_t tag[kSplitRowsMax];
};
static_assert(sizeof(SplitPickRowsKA) == 160);
// The same launch also makes the list of distinct experts (words of vj_hy41_rows_list). done: u32, 0 between launches. status: of the step, for illegal choices.
struct SplitPickListKA { SplitPickRowsKA r; uint64_t list, done, status; };
static_assert(sizeof(SplitPickListKA) == 184);
HY41_HD constexpr SplitPickKA split_pick_row(const SplitPickRowsKA& r, uint32_t m) {
    SplitPickKA a = r.a;
    a.logits += uint64_t(m) * r.logits_step, a.u += uint64_t(m) * r.u_step, a.rx[0] += uint64_t(m) * r.rx_step, a.rx[1] += uint64_t(m) * r.rx_step;
    a.status += uint64_t(m) * r.status_step, a.ids += uint64_t(m) * r.ids_step, a.w += uint64_t(m) * r.w_step, a.slots += uint64_t(m) * r.slots_step;
    a.tag = r.tag[m];
    return a;
}
// The launch of row m alone: what the k launches would have been.
HY41_HD constexpr SplitFirstKA split_first_row(const SplitFirstRowsKA& r, uint32_t m) {
    SplitFirstKA a{};
    for (uint32_t i = 0; i < 4u; ++i) a.s[i] = r.s[i];
    for (uint32_t i = 0; i < 3u; ++i) a.s[i].x += uint64_t(m) * r.x_step, a.s[i].y += uint64_t(m) * r.y_step[i];
    a.nseg = r.nseg, a.abi = r.abi, a.tx[0] = r.tx[0] + uint64_t(m) * r.tx_step, a.tx[1] = r.tx[1] + uint64_t(m) * r.tx_step, a.tag = r.tag[m];
    return a;
}
}  // namespace vegajet::hy41
