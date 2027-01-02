// SPDX-License-Identifier: AGPL-3.0-only
// Host side of vj_hy41_q8_row1.hip: splits the workgroups over the matrices of one launch and proves every address of every lane.
#pragma once
#include "ops/kernels/hy41/vj_hy41_q8_abi.hpp"

#include <algorithm>
#include <initializer_list>
#include <vector>

namespace vegajet::hy41 {
// One matrix of a launch. rows = matrix rows (kQ8SwiGlu: gate + up rows, interleaved), sub = matrix rows per unit.
struct Q8Mat {
    uint32_t rows, sub, mode;
    uint32_t fmt = kFmtQ8;
    uint64_t w = 0, x = 0, y = 0;  // device addresses, for q8_plan's caller that wants them filled in
};
inline uint32_t q8_mat_units(const Q8Mat& m) { return (m.rows + m.sub - 1u) / m.sub; }
inline uint64_t q8_mat_bytes(const Q8Mat& m, uint32_t nb) { return uint64_t(q8_mat_units(m)) * dense_unit_bytes(nb, m.fmt); }
// Groups in proportion to the bytes. false: a group would get more rows than its local memory holds (take more groups).
inline bool q8_plan(const std::vector<Q8Mat>& ms, uint32_t nb, uint32_t groups, Q8Args& a, uint32_t& used) {
    a = {};
    if (ms.empty() || ms.size() > 4u || !groups) return false;
    uint32_t wg = 0, si = 0;
    uint64_t total = 0;
    for (const auto& m : ms) total += q8_mat_bytes(m, nb);
    for (const auto& m : ms) {
        const uint32_t k = m.mode == kQ8SwiGlu ? 1u : 0u, un = q8_mat_units(m), steps = un >> k;
        uint32_t g = std::max(1u, uint32_t((uint64_t(groups) * q8_mat_bytes(m, nb) + total / 2u) / total));
        g = std::min(g, steps);
        Q8Seg& q = a.s[si++];
        q.w = m.w;
        q.x = m.x;
        q.y = m.y;
        q.rows = m.rows >> k;
        q.q = steps / g;
        q.rem = steps % g;
        q.wg_end = wg += g;
        q.shape = nb | m.sub << 8 | m.mode << 16 | m.fmt << 24;
        const uint32_t most = (q.q + (q.rem ? 1u : 0u)) << k;
        if ((most + 1u) * nb > kQ8PartFloats || (k ? most / 2u : most * m.sub) > nb * 16u) return false;
    }
    a.nseg = si;
    a.abi = kQ8Abi;
    used = wg;
    return true;
}
// Each row read once, each output written once, no byte outside a matrix (depth: fetches beyond the last row, repeats of it).
inline bool q8_prove(const std::vector<Q8Mat>& ms, const Q8Args& a, uint32_t groups, uint32_t depth) {
    uint32_t si = 0;
    std::vector<std::vector<uint8_t>> seen, wrote;
    for (uint32_t i = 0; i < a.nseg; ++i) {
        seen.emplace_back(q8_mat_units(ms[i]));
        wrote.emplace_back(a.s[i].rows);
    }
    for (uint32_t g = 0; g < groups; ++g) {
        while (si + 1u < a.nseg && g >= a.s[si].wg_end) ++si;
        const Q8Seg& q = a.s[si];
        const uint32_t nb = q.shape & 255u, sub = (q.shape >> 8) & 255u, mode = (q.shape >> 16) & 255u, fmt = q.shape >> 24;
        const uint32_t cb = nb / sub, ub = dense_unit_bytes(nb, fmt);
        const Q8Span u = q8_units(g - (si ? a.s[si - 1].wg_end : 0u), q.q, q.rem, mode);
        const uint64_t wb = uint64_t(q8_mat_units(ms[si])) * ub, base = uint64_t(u.first) * ub;
        if (!u.n || (u.n + 1u) * nb > kQ8PartFloats) return false;
        for (uint32_t i = 0; i < u.n; ++i) {
            if (u.first + i >= seen[si].size()) return false;
            ++seen[si][u.first + i];
        }
        for (uint32_t blk = 0; blk < nb; ++blk)
            for (uint32_t l = 0; l < 16u; ++l) {
                if (q8_x_index(blk, cb, sub, l) + 16u > cb * 256u) return false;
                if (fmt != kFmtQ8) {  // the fetch beyond the last row repeats its first step
                    for (uint32_t p = 0; p < dense_steps(fmt); ++p)
                        if (dense_off(blk, l, p, fmt) + 16u > ub) return false;
                    if (base + uint64_t(u.n) * ub > wb) return false;
                    for (uint32_t c = 0; c < 4u; ++c)
                        if (q8_x_index(blk, cb, sub, l) - l * 16u + dense_x_chunk(l, c, fmt) + 4u > cb * 256u) return false;
                    continue;
                }
                uint32_t left = u.n - 1u, qo = q8_off(blk, l), so = q8_scale_off(nb, blk, l);
                for (uint32_t f = 0; f < u.n + depth; ++f) {
                    if (base + qo + 16u > wb || base + so + 2u > wb) return false;
                    if (f < u.n && (qo != f * ub + q8_off(blk, l) || so != f * ub + q8_scale_off(nb, blk, l))) return false;
                    const uint32_t st = left ? ub : 0u;
                    left -= left ? 1u : 0u;
                    qo += st;
                    so += st;
                }
            }
        const uint32_t outs = mode == kQ8SwiGlu ? u.n / 2u : u.n * sub, row0 = mode == kQ8SwiGlu ? u.first / 2u : u.first * sub;
        if (outs > nb * 16u) return false;
        for (uint32_t t = 0; t < outs; ++t)
            if (row0 + t < q.rows) ++wrote[si][row0 + t];
    }
    for (const auto* all : {&seen, &wrote})
        for (const auto& v : *all)
            for (auto c : v)
                if (c != 1) return false;
    return true;
}
}  // namespace vegajet::hy41
