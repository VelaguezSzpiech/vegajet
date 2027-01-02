// SPDX-License-Identifier: AGPL-3.0-only
// @trips2: three large kernels of the one-row step with shorter chains: the cells for the choice of experts leave earlier and the choice has fewer operations
// one after the other (vj_hy41_split_last_t), ffn_out asks for six rows ahead instead of two, q_b+k_b+norm reads no weights nobody uses.
// Same groups, arguments and bits. Last change of a list, behind @last; in any order with @trips.
#pragma once
#include "core/hy41_lin.hpp"
#include "core/hy41_split_last.hpp"
#include "ops/kernels/hy41/vj_hy41_q8_abi.hpp"
#include <cstring>
namespace vegajet::hy41 {
struct Trips2Name { const char *base, *trips; uint32_t block, bytes; };
inline const Trips2Name* trips2_names(uint32_t& n) {
    static const Trips2Name all[] = {{"vj_hy41_split_last", "vj_hy41_split_last_t", kSplitLastThreads, sizeof(SplitLastKA)},
        {"vj_hy41_q8_row1_nb8", "vj_hy41_q8_row1_nb8_t", 128u, sizeof(Q8Args)}, {"vj_hy41_lin_qk", "vj_hy41_lin_qk_t", 512u, sizeof(LinQkKA)}};
    n = 3u; return all;
}
inline const char* trips2_base(const char* k) {                   // the kernel that a new one stands for, or null: every check of the old one holds for it
    uint32_t n; const Trips2Name* t = trips2_names(n);
    for (uint32_t i = 0; i < n; ++i) if (!std::strcmp(k, t[i].trips)) return t[i].base;
    return nullptr;
}
// The shapes the two new products are built for; the kernels leave without a result for any other.
inline bool trips2_out(const Launch& x) {
    Q8Args a; std::memcpy(&a, x.ka, sizeof a);
    return a.abi == kQ8Abi && a.nseg == 1u && a.s[0].q == 12u && a.s[0].rem <= a.s[0].wg_end && a.s[0].wg_end == x.gx && a.s[0].rows == 12u * a.s[0].wg_end + a.s[0].rem && a.s[0].shape == (8u | 1u << 8 | uint32_t(kQ8Store) << 16 | uint32_t(kFmtQ8) << 24);
}
inline bool trips2_last(const Launch& x) {
    SplitLastKA a; std::memcpy(&a, x.ka, sizeof a);
    return a.q[0] == kSplitLastQ0 && a.q[1] == kSplitLastQ1 && a.q[2] == kInterShare / kSplitLastShared && a.rem == kInterShare % kSplitLastShared && a.wg_end[2] + 1u == x.gx;
}
// parts: bit 0 split_last, 1 ffn_out, 2 lin_qk.
// False and the list untouched: not one split_last and one ffn_out for every layer but the first, one lin_qk for every layer, or another shape.
template <class List> inline bool trips2_patch(List& target, uint32_t layers, uint32_t parts = 7u) {
    List list = target;
    uint32_t n, seen[3] = {}; const Trips2Name* t = trips2_names(n);
    for (auto& p : list) for (uint32_t i = 0; i < n; ++i) if ((parts >> i & 1u) && p.x.kernel && !std::strcmp(p.x.kernel, t[i].base)) {
        if (i == 1u && std::strcmp(p.x.what, "ffn out")) break;
        if (p.x.block != t[i].block || p.x.bytes != t[i].bytes || p.x.gy != 1u || (i == 0u && !trips2_last(p.x)) || (i == 1u && !trips2_out(p.x))) return false;
        p.x.kernel = t[i].trips, ++seen[i];
        break;
    }
    for (uint32_t i = 0; i < n; ++i) if (seen[i] != ((parts >> i & 1u) ? (i == 2u ? layers : layers - 1u) : 0u)) return false;
    target = std::move(list);
    return true;
}
}  // namespace vegajet::hy41
