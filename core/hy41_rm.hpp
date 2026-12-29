// SPDX-License-Identifier: AGPL-3.0-only
// k token rows in one launch ("rm"): the one-row kernels of the live arm, unchanged, with one row per group of the first grid dimension.
// Grid: x = rows (1..4), y = the groups of the one-row launch. x runs fastest, so the rows of one tile start next to each other: the first
// one brings the weights from card memory, the others find them in the L2. k is the grid; only the core also has it as an argument (`rows`).
// Every buffer that belongs to a token row has its own distance to the same buffer of the row before, a multiple of 64 bytes. Weights, caches,
// raw ring and pool keys are shared. Results: bit for bit those of k one-row launches, row after row.
// Order inside a step: all cache rows are written by rm_qk before rm_core reads the first one (barrier between them, as today).
#pragma once
#include <stdint.h>
#include "core/hy41_lin.hpp"
namespace vegajet::hy41 {
constexpr uint32_t kRmRows = 4u;
// Distance of a buffer to the same buffer of the next row, in units of 64 bytes (rows of one buffer need not lie as far apart as those of another).
struct RmInKA { LinInKA a; uint32_t x, qd, y[kQ8sMaxSeg]; };
struct RmQkKA { LinQkKA a; uint32_t qd, rope, part, kv, qa, qr; };
struct RmCoreKA { BesideKA a; uint32_t qh, lat, sel, tmp, done, x, gate_y, ik, pool_rope, unused; uint64_t closed; };      // a.pad: rows. closed: u32, zero once: index_store groups that have left their member in the raw ring
struct RmValKA { ValuesKA a; uint32_t lat, gate, o, unused; };
static_assert(sizeof(RmCoreKA) == 256 && sizeof(RmInKA) <= 256 && sizeof(RmQkKA) <= 256);

HY41_HD inline void rm_shift(uint64_t& p, uint32_t step, uint32_t r) { if (p) p += uint64_t(step) * r * 64u; }
HY41_HD inline LinInKA rm_row(const RmInKA& k, uint32_t r) {
    LinInKA a = k.a;
    rm_shift(a.in.x, k.x, r); rm_shift(a.qd, k.qd, r);
    for (uint32_t i = 0; i < kQ8sMaxSeg; ++i) rm_shift(a.in.y[i], k.y[i], r);
    return a;
}
HY41_HD inline LinQkKA rm_row(const RmQkKA& k, uint32_t r) {
    LinQkKA a = k.a;
    rm_shift(a.qd, k.qd, r); rm_shift(a.rope, k.rope, r); rm_shift(a.part, k.part, r); rm_shift(a.kv, k.kv, r); rm_shift(a.qa, k.qa, r); rm_shift(a.qr, k.qr, r);
    a.pos += r;
    return a;
}
// The plan of beside_plan for another position (the same numbers, see test): everything that follows from pos.
HY41_HD inline void rm_plan(BesideKA& b, uint32_t pos) {
    const uint32_t first = !b.sparse && pos >= kWindow ? pos + 1u - kWindow : 0u;
    const uint32_t n = b.sel ? kTopPositions - kPool + 1u + pos % kPool : pos + 1u - first, blocks = (n + kBesideBlock - 1u) / kBesideBlock;
    uint32_t s = 0u;                                          // sub = 1 << s
    if (b.want_sub) while ((1u << s) < b.want_sub) ++s;
    else while (s < 2u && ((blocks + (1u << s) - 1u) >> s) * b.chunks > 100u) ++s;
    while (((blocks + (1u << s) - 1u) >> s) > kBesideRows) ++s;
    b.first = first; b.n = n; b.blocks = blocks; b.sub = 1u << s; b.rows = (blocks + (1u << s) - 1u) >> s; b.core = b.rows * b.chunks; b.pos = pos;
}
// One role at a time (0 core, 1 index store, 2 gate): the kernel asks only for the addresses of its role, else they do not fit into the scalar registers.
HY41_HD inline void rm_role(BesideKA& a, const RmCoreKA& k, uint32_t r, uint32_t role) {
    if (role == 0u) { rm_shift(a.qh, k.qh, r); rm_shift(a.lat, k.lat, r); rm_shift(a.sel, k.sel, r); rm_shift(a.tmp, k.tmp, r); rm_shift(a.done, k.done, r); }
    if (role == 1u) { rm_shift(a.ik, k.ik, r); rm_shift(a.pool_rope, k.pool_rope, r); }
    if (role == 2u) { rm_shift(a.x, k.x, r); rm_shift(a.gate_y, k.gate_y, r); }
}
HY41_HD inline BesideKA rm_row(const RmCoreKA& k, uint32_t r) {
    BesideKA a = k.a;
    rm_plan(a, a.pos + r);
    for (uint32_t role = 0; role < 3u; ++role) rm_role(a, k, r, role);
    return a;
}
HY41_HD inline ValuesKA rm_row(const RmValKA& k, uint32_t r) {
    ValuesKA a = k.a;
    rm_shift(a.lat, k.lat, r); rm_shift(a.gate, k.gate, r); rm_shift(a.o, k.o, r);
    return a;
}
// Groups in y that k rows need: the widest row decides, the others return at once.
inline uint32_t rm_core_groups(const RmCoreKA& k, uint32_t rows) {
    uint32_t most = 0;
    for (uint32_t r = 0; r < rows; ++r) { const BesideKA a = rm_row(k, r); const uint32_t n = a.core + a.store + a.gate_tiles; most = n > most ? n : most; }
    return most;
}
// vj_hy41_rmk_*: one weight read for all rows. Rows lie kDim floats apart, and the core kernel takes the first gate group of row 0 in `unused`.
inline bool rmk_fits(uint32_t x_apart) { return x_apart * 16u == kDim; }
inline uint32_t rmk_gate_from(const RmCoreKA& k) { const BesideKA a = rm_row(k, 0u); return a.core + a.store; }
// vj_hy41_rmc_{sp,win}_k*: compact 1D launch (block 512, 8 waves, <= 40 VGPR, 3 groups/CU = 180 slots) with 1 head/wave, single-read gate, core-first order, and shared KV cache across k = 2..4 rows.
inline bool rmc_same_sub(const RmCoreKA& k, uint32_t rows) {
    const uint32_t s0 = rm_row(k, 0u).sub;
    for (uint32_t r = 1u; r < rows; ++r) if (rm_row(k, r).sub != s0) return false;
    return true;
}
HY41_HD inline uint32_t rmc_chunks(uint32_t nh, uint32_t k) { const uint32_t h = k == 2u ? 4u : 2u; return (nh + h - 1u) / h; }
inline uint32_t rmc_max_rows(const RmCoreKA& k, uint32_t rows) {
    uint32_t m = 0u;
    for (uint32_t r = 0u; r < rows; ++r) { const uint32_t n = rm_row(k, r).rows; if (n > m) m = n; }
    return m;
}
inline bool rmc_fits(const RmCoreKA& k, uint32_t rows) {
    const bool gt_ok = k.a.sparse ? (k.a.gate_tiles <= 56u) : (rows < 4u || k.a.sub < 2u || (k.a.gate_tiles > 60u && k.a.gate_tiles <= 120u));
    return rows >= 2u && rows <= kRmRows && !k.a.sel && rmk_fits(k.x) && rmc_same_sub(k, rows) && gt_ok;
}
HY41_HD inline uint32_t rmc_gate_groups(uint32_t gate_tiles, uint32_t rows, bool sparse, uint32_t sub = 1u) {
    if (sparse) return rows >= 3u ? gate_tiles : (gate_tiles + 1u) / 2u;
    if (rows == 4u && sub >= 2u && gate_tiles > 60u && gate_tiles <= 120u) return 60u;
    return (gate_tiles + 1u) / 2u;
}
inline uint32_t rmc_groups(const RmCoreKA& k, uint32_t rows) {
    const uint32_t nsg = (k.a.store ? rows : 0u) + rmc_gate_groups(k.a.gate_tiles, rows, k.a.sparse != 0u, k.a.sub);
    const uint32_t tot = nsg + rmc_max_rows(k, rows) * rmc_chunks(k.a.nh, rows);
    return tot <= 180u ? tot : 180u;
}
// vj_hy41_rmq_k*: 1-read-per-weight k-row attention Q/K/norm kernel (ops/kernels/vj_hy41_rmq.hip, replaces vj_hy41_rm_qk).
inline bool rmq_fits(const RmQkKA& k, uint32_t rows) {
    return rows >= 2u && rows <= kRmRows && k.a.nh > 0u && k.a.nh <= 32u;
}
// vj_hy41_rmi_*: q_a+kv_a and values, two rows a group (ops/kernels/vj_hy41_rmi.hip). Grid: groups of one row x pairs. The rows' activations have to lie at fixed distances.
constexpr uint32_t kRmLatRow = 11264u;                          // floats between the attention results of two rows
inline bool rmi_val_fits(uint32_t lat_apart) { return lat_apart * 16u == kRmLatRow; }
inline uint32_t rmi_pairs(uint32_t rows) { return (rows + 1u) / 2u; }
inline uint32_t rmq_groups(const RmQkKA& k, uint32_t rows) {
    const uint32_t heavy = 3u * k.a.nh;
    const uint32_t split = (rows == 4u && heavy > 60u) ? (heavy - 60u) : 0u;
    return 4u * k.a.nh + split + rows;
}
}  // namespace vegajet::hy41
