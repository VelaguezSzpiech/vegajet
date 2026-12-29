// SPDX-License-Identifier: AGPL-3.0-only
// Arguments of the hyper-connection kernels for 9 to 32 rows (vj_q4_hc_down_quarter, vj_q4_hc_up_rows).
#pragma once
#include "ops/kernels/q4/q4_abi.hpp"

namespace vegajet::q4 {

// One launch: product with down_inject, then silu + Q8 of the 256 low-rank values and the four injection gates.
// Grid: (ceil(M / tile), kHcQuarters * ceil(rows / 16)), block 1024; up: (ceil(M / tile), 64). Groups that share weights run together, so the
// weights are read all through the launch and not all at its start.
constexpr uint32_t kHcQuarters = 4, kHcDownSets = 9;  // sets: 8 x 32 outputs + the injection rows
// Rows per group, 8 to 12. Two groups fit on a compute unit. Four tiles of eight are more than the card holds twice, so a few units
// would work a third round while the others wait: 25 to 32 rows go in three tiles.
constexpr uint32_t hc_tile_rows(uint32_t M) { return M <= 24u || M > 32u ? 8u : (M + 2u) / 3u; }
struct HcDownQuarterKA {
    uint64_t wq, wd;       // down_inject [rows, 8192] int8, [rows, 256] fp16
    uint64_t xq, xd;       // [M, 8192] int8, [M, 256] float
    uint64_t part;         // [M, 4, 260] float: sums over 2048 columns each
    uint64_t done;         // [tiles, kHcDownSets] uint32_t, zero before and after every launch
    uint64_t lo_xq, lo_xd; // [M, 256] int8, [M, 8] float
    uint64_t inject;       // [M, 4] float, or 0
    uint32_t rows, M, tile, pad0;
};
struct HcUpRowsKA {
    uint64_t wq, wd;       // up [8192, 256] int8, [8192, 8] fp16
    uint64_t lo_xq, lo_xd;
    uint64_t xn;           // [M, 8192] float
    uint64_t out_f32, out_xq, out_xd, out_xs;
    uint32_t M, tile;
};

}  // namespace vegajet::q4
