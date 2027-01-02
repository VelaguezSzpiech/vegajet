// SPDX-License-Identifier: AGPL-3.0-only
// Lane plain: the first products of a half beside the mixing site in front of it.
// A site ends with  out = (sum_c pre_c S_c + k * post_norm * (y_0 + y_1 + y_2)) * next_norm / rms : linear in the four old streams S_c, which every card has, and in
// the partials y_p of the cards. So W . out = (sum_c pre_c P_c + k * (Q_0 + Q_1 + Q_2)) / rms with P_c = W . (next_norm * S_c) and Q_p = W . (next_norm * post_norm * y_p).
// While the partials travel, each card makes P_0..3 and its own Q for ALL rows in one pass over W and sends Q. Only the six numbers pre_c, k, 1/rms come from the site.
#pragma once
#include "core/hy41_ffn_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_q8_abi.hpp"
namespace vegajet::hy41 {
constexpr uint32_t kAheadVecs = 5u, kAheadBlocks = 12u, kAheadThreads = 256u;      // 256 lanes with 12 columns each hold a row of 3072: four equal waves, as the site has
#ifndef AHEAD_ROWS_P
#define AHEAD_ROWS_P 8u
#endif
constexpr uint32_t ahead_rows(uint32_t vecs) { return vecs == 1u ? 20u : AHEAD_ROWS_P; }      // rows of a group, a multiple of 4 (the last one of a matrix may have fewer). Beside the site only 120 groups fit
constexpr uint32_t kAheadGroupCells = 7u;                         // cells a group of the own partial sends: three rows each
struct AheadSeg { uint64_t w; uint32_t rows, groups, first, fmt; };   // group g takes rows ahead_rows * g .. ; first: the matrix's first row in the result
// What the launch needs beside the arguments of the site, which has the streams, the norm that ends the half, the one that opens the next and the partial.
struct AheadKA {
    uint64_t out;                                        // f32[rows][8]: P_0..3, Q
    uint64_t tx[2];                                      // this card's box on the lower and the higher peer; 0: no sending
    uint64_t streams2;                                   // the site writes the new streams here, never over the old ones: a late group still reads those. Behind them kAheadScalars floats
    AheadSeg s[2];
};
constexpr uint32_t kAheadScalars = 8u;                   // pre_0..3, k, 1/rms, 0, 0
struct SiteAheadKA { SiteKA site; AheadKA a; };
static_assert(sizeof(AheadSeg) == 24 && sizeof(AheadKA) == 80 && sizeof(SiteAheadKA) == 248);
}  // namespace vegajet::hy41
