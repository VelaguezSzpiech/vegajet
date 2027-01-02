// SPDX-License-Identifier: AGPL-3.0-only
// Best token of a draft slot without reading the whole output matrix. The int8 copy with row bounds E is the one of the plain step's head
// screen (vj_hy41_head_abi.hpp): |L[r] - A[r]| <= E[r] |h| for L = FP32 dot of BF16 row r and h in any order of up to n + 12 roundings, which
// covers the order of vj_hy41_draft_shlds2 (24 x 8 steps and 4 levels). The score of a slot is S[r] = L[r] + c[r], c = the low-rank correction as
// vj_hy41_draft_headp sums it. Rows whose upper bound lies below the largest lower bound cannot be best and cannot tie; the others are computed
// from their BF16 weights in shlds2's order, plus the same c. So the token of a slot is that of shlds2 + headp.
#pragma once
#include "ops/kernels/hy41/vj_hy41_head_abi.hpp"
#include <cstdint>
namespace vegajet::hy41 {
constexpr uint32_t kHsPickGroups = 60u, kHsRowsPerGroup = 256u;
struct HsRowsKA { uint64_t q, x, y; uint32_t rows, pad; };                               // A: y f32[3][rows] from x f32[3][3072]
struct HsBoundKA { uint64_t q, a, out, low, x, c, hi, thr; uint32_t rows, pad; };        // one slot: c, hi f32[rows], thr f32[groups of 256 rows]
struct HsPickKA { uint64_t w, x, c, hi, thr, part; uint32_t rows, first; };              // part Best[kHsPickGroups]
static_assert(sizeof(HsRowsKA) == 32 && sizeof(HsBoundKA) == 72 && sizeof(HsPickKA) == 56);
}  // namespace vegajet::hy41
