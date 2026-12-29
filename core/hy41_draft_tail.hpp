// SPDX-License-Identifier: AGPL-3.0-only
// Cheaper tail of the DFly2.1 draft step ("half", "screen"): kernel arguments, shared by the program, the address check and the kernels.
// half    The logit correction multiplies gate/up (6144 columns) with [hidden row m | embedding of the token before]. The hidden halves of all
//         slots are known when the block is done: one product with M rows. Each slot then reads only the embedding half and adds the two.
// screen  Base logits from the int8 copy of the output matrix that the verify step already keeps on the card (vj_hy41_head_abi.hpp). For slot m,
//         with s = correction of row r (always complete, BF16):  |exact - (A[r] + s)| <= E[r] |h|. Rows whose upper value reaches the best lower
//         value of the card are computed from BF16 in the order of vj_hy41_draft_shlds2 and vj_hy41_draft_headp: same token, same bits.
#pragma once
#include <stdint.h>
namespace vegajet::hy41::draft {
struct SiluHalfKA { uint64_t gh, uh, ge, ue, a; uint32_t n, pad; };           // a = silu(gh + ge) * (uh + ue)
struct ScreenKA { uint64_t q, x, y, nrm; uint32_t tiles, M, x_stride, y_stride; };   // y f32[M][y_stride], y_stride >= tiles * 64; nrm f32[M], |x| rounded up
struct HeadUpKA { uint64_t base, q, out, low, nrm, hi, thr; uint32_t nvocab, pad; };  // 256 rows a group: hi f32[rows], thr f32[groups]
struct HeadExactKA { uint64_t w, x, out, low, hi, thr, part; uint32_t nvocab, first, groups, thrs; };   // one wave a group: part Best[groups]
static_assert(sizeof(SiluHalfKA) == 48 && sizeof(ScreenKA) == 48 && sizeof(HeadUpKA) == 64 && sizeof(HeadExactKA) == 72);
constexpr uint32_t kExactGroups = 160u;
}
