// SPDX-License-Identifier: AGPL-3.0-only
// Dense products of k = 1..4 rows of a verify step in one launch, k fixed per kernel. Weights lie in memory exactly as for the one-row kernels.
// Every sum keeps the order and the split of the one-row kernel, so row m has the bits of a one-row launch on activation vector m.
#pragma once
#include "ops/kernels/hy41/vj_hy41_q8_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_q8s_abi.hpp"
namespace vegajet::hy41 {
constexpr uint32_t kMaxRowsK = 4u;
// q8s layout, one to four matrices with the same input: out (one matrix), attn_gate, q_a | kv_a (| index_k). A group is a tile of 64 matrix rows,
// its W waves share the records as in vj_hy41_q8s_one_l*, q8s_in4 (q8s4), q8s_in8 = q8s_in_sub8 (q8s8a), q8s_site*: wave j takes q + (j < rem) records.
struct alignas(8) RowsQ8sKA {
    uint64_t w[4], y[4], x;      // x: f32[k][x_step], y: f32[k][y_step of the matrix]
    uint32_t wg_end[4], y_step[4];
    uint32_t nseg, recs, q, rem, x_step, pad;   // x_step: 3072 (q8s4) or 5632 (q8s8, q8s16)
};
static_assert(sizeof(RowsQ8sKA) == 128);
// Layout of vj_hy41_q8_row1: ffn_in without the choice of the experts, ffn_out without the sites. A group = 64 matrix rows, a lane = one row. y as the one-row kernel stores it (SwiGLU: rows alternate gate, up).
struct alignas(8) RowsLaneKA {
    uint64_t w[3], y[3], x;
    uint32_t wg_end[3], y_step[3], fmt[3], mode[3];
    uint32_t nseg, x_step;
};
static_assert(sizeof(RowsLaneKA) == 112);
// The live layout and walk of vj_hy41_q8_row1 for k rows: segments as there (their groups planned for walk_grid(k) groups), y of row m lies y_step floats further.
struct alignas(8) RowsWalkKA { Q8Args q; uint32_t x_step, y_step; };
static_assert(sizeof(RowsWalkKA) == 208);
constexpr uint32_t walk_grid(uint32_t k) { return k <= 2u ? 240u : 120u; }     // 12 waves per compute unit
}
