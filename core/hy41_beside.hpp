// SPDX-License-Identifier: AGPL-3.0-only
// Attention core beside the gate matrix: one launch, three independent roles by workgroup id (block 256, no group waits).
//   [0, core)            scores, softmax with the sink and latent sums of the heads: qh, cache -> lat
//   [core, core+store)   index_store of a sparse layer (bit for bit the plain kernel, weights stored transposed)
//   the rest             rows of attn_gate in the q8s layout, 64 per group: x -> gate
// Core groups: chunk of 4 heads (a wave per head) x row of `sub` blocks of 16 positions. A row leaves its partial sums in tmp and counts
// done[chunk]; the last row of a chunk folds them. Rows 1: written straight to lat, no tmp and no counter.
#pragma once
#include <stddef.h>
#include "core/hy41_step_abi.hpp"
namespace vegajet::hy41 {
constexpr uint32_t kBesideBlock = 16u, kBesideHeads = 4u, kBesideStride = 516u, kBesideRows = 32u;
constexpr uint32_t kBesideTmpBytes = 32u * kBesideRows * kBesideStride * 4u, kBesideDoneBytes = 64u;   // done: u32[16], zero once
constexpr uint32_t kBesideTrBytes = 2u * kIdxDim * kIdxDim * 4u;                                       // value | gate, [i][c], per sparse layer
struct BesideKA {
    uint64_t qh, cache, sinks, lat, sel, tmp, done;
    uint32_t nh, sparse, first, n, blocks, sub, rows, chunks;   // blocks = ceil(n/16), rows = ceil(blocks/sub), chunks = ceil(nh/4)
    uint32_t core, store;                                       // workgroups of the first two roles
    uint64_t gate_w, x, gate_y;
    uint32_t gate_tiles, pad;
    uint64_t ik, k_norm, tr, ape, c_norm, pool_rope, raw, keys, screen;   // IndexStoreKA with value|gate replaced by tr
    uint32_t pos, want_sub;                                     // want_sub: the request behind `sub` (host only, for beside_move)
};
static_assert(sizeof(BesideKA) == 208);
struct TransposeKA { uint64_t value, gate, dst; };              // one group of 256: [c][i] -> [i][c]
// sub 0: chosen so that at most about 100 groups run beside the gate rows
inline bool beside_plan(const AttendKA& a, uint64_t tmp, uint64_t done, uint32_t sub, BesideKA& b) {
    const uint32_t want = sub;
    if (!a.qh || !a.lat || !a.sinks || !a.cache || !a.nh || a.nh > 32u || a.sparse > 1u || a.pos >= kMaxContext ||
        (a.sparse && a.pos >= kMirrored) || bool(a.sel) != bool(a.sparse && a.pos >= kTopPositions) || !tmp || !done) return false;
    const uint32_t first = !a.sparse && a.pos >= kWindow ? a.pos + 1u - kWindow : 0u;
    const uint32_t n = a.sel ? kTopPositions - kPool + 1u + a.pos % kPool : a.pos + 1u - first;
    const uint32_t blocks = (n + kBesideBlock - 1u) / kBesideBlock, chunks = (a.nh + kBesideHeads - 1u) / kBesideHeads;
    if (!sub) { sub = 1u; while (sub < 4u && ((blocks + sub - 1u) / sub) * chunks > 100u) sub *= 2u; }
    while ((blocks + sub - 1u) / sub > kBesideRows) sub *= 2u;
    const uint32_t rows = (blocks + sub - 1u) / sub;
    b = {};
    b.qh = a.qh; b.cache = a.cache; b.sinks = a.sinks; b.lat = a.lat; b.sel = a.sel; b.tmp = tmp; b.done = done;
    b.nh = a.nh; b.sparse = a.sparse; b.first = first; b.n = n; b.blocks = blocks; b.sub = sub; b.rows = rows; b.chunks = chunks;
    b.core = rows * chunks; b.pos = a.pos; b.want_sub = want;
    return true;
}
// The same record for another position (launch cache). The caller keeps to one side of kTopPositions. Returns the new grid, 0: refused.
inline uint32_t beside_move(BesideKA& b, uint32_t pos) {
    const AttendKA a{b.qh, b.cache, b.sinks, b.lat, b.sel, pos, b.nh, b.sparse, 0};
    BesideKA n;
    if (!beside_plan(a, b.tmp, b.done, b.want_sub, n)) return 0;
    b.first = n.first; b.n = n.n; b.blocks = n.blocks; b.sub = n.sub; b.rows = n.rows; b.core = n.core; b.pos = pos;
    return b.core + b.store + b.gate_tiles;
}
// Every span the launch touches, for the host check against the card's allocations. need(va, bytes, name) -> bool. sel_ids: the 512 pools or null.
template <class Need> inline bool beside_spans(const BesideKA& b, uint32_t gx, uint64_t cache_bytes, Need need) {
    if (gx != b.core + b.store + b.gate_tiles || b.core != b.rows * b.chunks || b.store > 1u || !b.sub || b.rows > kBesideRows ||
        b.chunks != (b.nh + 3u) / 4u || !b.nh || b.nh > 32u || b.blocks != (b.n + 15u) / 16u || b.rows != (b.blocks + b.sub - 1u) / b.sub) return false;
    const uint64_t most = b.sparse ? (b.sel ? uint64_t(b.pos / kPool + 1u) : uint64_t((b.n + 3u) / 4u)) * kKvRow * kPool * 2u : uint64_t(kWindowRing) * kCacheRowBytes;
    if (most > cache_bytes || !need(b.cache, most, "cache") || !need(b.qh, b.nh * uint64_t(kKvRow) * 4u, "qh") || !need(b.sinks, b.nh * 4ull, "sinks") ||
        !need(b.lat, b.nh * uint64_t(kKvRank) * 4u, "lat") || !need(b.done, kBesideDoneBytes, "done") ||
        !need(b.tmp, uint64_t(b.nh) * b.rows * kBesideStride * 4u, "tmp") || (b.sel && !need(b.sel, kTopPools * 4ull, "sel"))) return false;
    if (b.gate_tiles && (!need(b.gate_w, b.gate_tiles * 64ull * q8_stride(kDim), "gate_w") || !need(b.x, kDim * 4ull, "x") ||
        !need(b.gate_y, b.gate_tiles * 256ull, "gate_y"))) return false;
    if (!b.store) return true;
    return b.sparse && need(b.ik, kIdxDim * 4ull, "ik") && need(b.k_norm, kIdxDim * 4ull, "k_norm") && need(b.tr, kBesideTrBytes, "tr") &&
        need(b.ape, 4ull * kIdxDim * 4u, "ape") && need(b.c_norm, kIdxDim * 4ull, "c_norm") && need(b.pool_rope, kRot * 4ull, "pool_rope") &&
        need(b.raw, uint64_t(kRawRing) * 512u, "raw") &&
        (!b.keys || need(b.keys + uint64_t(key_row(b.pos / kPool)) * kIdxDim * 4u, kIdxDim * 4ull, "keys")) &&
        (!b.screen || need(b.screen + uint64_t(key_row(b.pos / kPool)) * kScreenBytes, kScreenBytes, "screen"));
}
}  // namespace vegajet::hy41
