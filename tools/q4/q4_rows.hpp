// SPDX-License-Identifier: AGPL-3.0-only
// VJ_Q4_ROW_OWNER=N: from N rows per step on, each card keeps the residual streams of its own rows only, see q4_abi_rows.hpp. Same bits as the
// split exchange, which must be on. 0 at startup loads the kernels for switching within one load. VJ_Q4_ROW_MID: share of card 1 in percent.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include "ops/kernels/q4/q4_abi_rows.hpp"
#include "tools/q4/q4_scan.hpp"
namespace vegajet::q4 {
inline bool rows_provisioned() {
    static const bool have = std::getenv("VJ_Q4_ROW_OWNER") != nullptr;
    return have;
}
struct RowBounds {
    uint32_t at[4]{};
    uint32_t first(uint32_t r) const { return at[r]; }
    uint32_t count(uint32_t r) const { return at[r + 1] - at[r]; }
};
inline RowBounds row_bounds(uint32_t M) {
    const char* e = std::getenv("VJ_Q4_ROW_MID");
    const uint32_t share = e && *e ? std::min(100u, uint32_t(std::atoi(e))) : 33u;
    const uint32_t mid = std::min(M, (M * share + 50u) / 100u), low = (M - mid + 1u) / 2u;
    return {{0u, low, low + mid, M}};
}
// Buffers of a card shifted to its first own row, for launches that see only the own rows. Scratch of the mixers starts at 0 and is not shifted.
template<class Rank> struct RowView {
    Rank& R;
    uint64_t xn, xq, xd, xs, inject, mixed, mix_xq, mix_xd, mix_xs, rlog, top_idx, top_w, sh_gate, idx_qk;
    RowView(Rank& r, uint32_t first) : R(r), xn(r.xn), xq(r.xq), xd(r.xd), xs(r.xs), inject(r.inject), mixed(r.mixed), mix_xq(r.mix_xq), mix_xd(r.mix_xd),
        mix_xs(r.mix_xs), rlog(r.rlog), top_idx(r.top_idx), top_w(r.top_w), sh_gate(r.sh_gate), idx_qk(r.idx_qk) {
        const uint64_t n = first;
        R.xn += n * kHcDim * 4u, R.xq += n * kHcDim, R.xd += n * kHcDim / 8u, R.xs += n * kHcDim / 8u, R.inject += n * kHc * 4u;
        R.mixed += n * kD * 4u, R.mix_xq += n * kD, R.mix_xd += n * kD / 8u, R.mix_xs += n * kD / 8u;
        R.rlog += n * 256u * 4u, R.top_idx += n * 32u, R.top_w += n * 32u, R.sh_gate += n * 4u, R.idx_qk += n * 640u * 4u;
    }
    ~RowView() {
        R.xn = xn, R.xq = xq, R.xd = xd, R.xs = xs, R.inject = inject, R.mixed = mixed, R.mix_xq = mix_xq, R.mix_xd = mix_xd, R.mix_xs = mix_xs;
        R.rlog = rlog, R.top_idx = top_idx, R.top_w = top_w, R.sh_gate = sh_gate, R.idx_qk = idx_qk;
    }
    RowView(const RowView&) = delete;
};
}  // namespace vegajet::q4
