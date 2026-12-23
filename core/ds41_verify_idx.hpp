// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/vj_ds41_verify_idx.hpp"
#include "ops/kernels/vj_ds41_verify_m12.hpp"
#include <algorithm>
#include <cstring>
#include <string_view>

namespace vjidx {
enum Op { Fp4, Pool, Score, Select, Unknown };
// Cached packets cover every start in a 256-position bucket. M and tree ancestry
// are separate key fields, so each scalar row retains its own position delta.
inline constexpr uint32_t score_bucket_end(uint32_t pos0) { return pos0 | 255u; }
inline uint32_t score_grid(uint32_t capacity_grid, uint32_t pos0, uint32_t count, uint32_t ratio) {
    if (!ratio || capacity_grid < 256u) return capacity_grid;
    const uint64_t visible = (uint64_t(pos0) + count) / ratio;
    return 256u * uint32_t(std::clamp<uint64_t>(visible, 1, capacity_grid / 256u));
}
inline Op classify(std::string_view symbol) {
    if (symbol == "vj_ds41_fp4_row_fast") return Fp4;
    if (symbol == "vj_ds41_pool") return Pool;
    if (symbol == "vj_ds41_idx_score") return Score;
    if (symbol == "vj_ds41_idx_select_fast") return Select;
    // VJ_DS41_IKEY_MXFP4=1 scalar twins: same kernarg images, packed MXFP4 ikey rows.
    if (symbol == "vj_ds41_ikey_mx4_write") return Fp4;
    if (symbol == "vj_ds41_idx_score_mx4") return Score;
    return Unknown;
}
// True for the scalar MXFP4 ikey twins; their batched kernels are mx4_symbols / mx4_wide_symbols.
inline bool ikey_mx4(std::string_view symbol) {
    return symbol == "vj_ds41_ikey_mx4_write" || symbol == "vj_ds41_idx_score_mx4";
}
inline const char* batched_symbol(Op op, bool wide, bool mx4) {
    return mx4 ? (wide ? mx4_wide_symbols[op] : mx4_symbols[op]) : (wide ? wide_symbols[op] : symbols[op]);
}
// Probe scalar images at position zero: token rebasing is independent of
// position. Only compressed destinations and visible lengths depend on pos0.
template<class Probe>
bool pack(Op op, uint32_t M, uint32_t pos0, uint32_t ratio, uint64_t append,
          Probe probe, Args& a, uint32_t& grid_y, bool inline_undo = false) {
    if (op == Unknown || M < 1 || M > vjburst::width || pos0 > UINT32_MAX-M) return false;
    constexpr unsigned ptrs[] = {2,5,4,3};
    const unsigned n = ptrs[op], bytes = n*8 + (op == Score ? 12 : 16);
    a = {};
    a.pos0 = pos0;
    a.ratio = ratio;
    grid_y = M;
    // For M=1 derive strides from the next allocated arena slot's descriptor only.
    // No second token, ring write or dispatch: grid_y and Pool's count stay M.
    for (unsigned m = 0; m < (M == 1 ? 2u : M); ++m) {
        uint64_t p[5]{};
        uint32_t params[4]{};
        if (!probe(m,bytes,p,n,params)) return false;
        if (!m) {
            std::memcpy(a.base,p,sizeof p);
            std::memcpy(a.param,params,sizeof params);
        } else {
            if (std::memcmp(a.param,params,sizeof params)) return false;
            for (unsigned i = 0; i < n; ++i) {
                if (p[i] < a.base[i]) return false;
                if (m == 1) a.stride[i] = p[i]-a.base[i];
                if (a.row(i,m) != p[i]) return false;
            }
        }
    }
    switch (op) {
    case Fp4:
        if (append) {
            if (!ratio || a.stride[1] || a.param[0] != 1) return false;
            a.stride[1] = append;
        } else if (ratio) return false;
        return a.stride[0] && a.stride[1];
    case Pool:
        // Only the wide PoolArgs kernel saves each overwritten slot in order.
        if (!a.param[1] || (a.param[1] > 1 && ((M <= 6 && !inline_undo && M > a.param[1]) || !a.stride[1]))) return false;
        if (a.param[1] > 1) grid_y = 1;
        a.param[0] = M;
        return a.stride[0] && a.stride[4] && !a.stride[2] && !a.stride[3];
    case Score: return ratio && a.stride[0] && !a.stride[1] && a.stride[2] && a.stride[3];
    case Select: return ratio && a.stride[0] && a.stride[1] && (!a.base[2] || a.stride[2]);
    default: return false;
    }
}
} // namespace vjidx
