// SPDX-License-Identifier: AGPL-3.0-only
// Row owners (VJ_Q4_ROW_OWNER): the four residual streams of a row live on one card only. That card adds up the parts of the three cards,
// mixes the streams for the next site, chooses the experts and gives the other cards just the quantized input of the site.
#pragma once
#include "ops/kernels/q4/q4_abi.hpp"
namespace vegajet::q4 {
// Cells of one row, [1024] uint64_t, in memory of their own. Reduce: 0..259 and 512..771 hold the two halves of a part.
// Share: 0..259 input bytes, 260..519 index queries, 520..779 scales, choice of the experts, index keys.
struct RowReduceKA {
    ArHcCombineKA a;       // full buffers, not shifted to the first own row. ar.half = 0: card 1 has no part here
    uint32_t bound[4];     // rows bound[r] .. bound[r+1]-1 belong to card r
};
struct RowShareKA {
    uint64_t tx[3], rx[3], status;
    uint64_t xq, xd, xs;   // [M, 2048] int8, [M, 64] float, [M, 64] two int16 sums
    uint64_t top_idx, top_w, sh_gate;  // or 0
    uint64_t idx_qk;       // [M, 640] float or 0
    uint32_t bound[4], scan[4];        // scan: whose query is needed where; all zero: every card needs all
    uint32_t M, me, tag, pad;
};
struct RowClearKA {
    uint64_t out;          // [M, 2048] float
    uint32_t first, count; // rows that this card does not compute
};
constexpr uint32_t kStreamCells = 16u * 260u;  // 16 parts of 256 cells and four checks
struct RowStreamsKA {
    uint64_t tx[3], rx[3], status, res;  // res [M, 8192] float
    uint32_t bound[4];
    uint32_t M, me, tag, pad;
};
}  // namespace vegajet::q4
