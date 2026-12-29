// SPDX-License-Identifier: AGPL-3.0-only
// The choice of the experts (group 0, vj_hy41_split_pick2 unchanged) and the shared gate/up product (groups 1..) in one launch.
#pragma once
#include "core/hy41_split_abi.hpp"
namespace vegajet::hy41 {
#ifndef VJ_GLU_DEEP
#define VJ_GLU_DEEP 4u
#endif
constexpr uint32_t kGluDeep = VJ_GLU_DEEP, kGluParts = 2u, kGluRows = kGluDeep * kGluParts;   // matrix rows a part of three waves goes down; parts a group; matrix rows (gate, up, gate, ..) a group
struct SplitPickGluKA {
    SplitPickKA a;
    uint64_t x, w, y;                                // activations, rows gate 0, up 0, gate 1, .. (Q8), result
    uint32_t rows, abi;                              // rows of the result; kQ8Abi
};
static_assert(sizeof(SplitPickGluKA) == 152);
constexpr uint32_t split_glu_groups(uint32_t rows) { return 1u + 2u * rows / kGluRows; }
}  // namespace vegajet::hy41
