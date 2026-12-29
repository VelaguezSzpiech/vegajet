// SPDX-License-Identifier: AGPL-3.0-only
// Host side of ops/kernels/vj_hy41_prefill_split.hip: arguments, launches, sizes. Same bytes as the structs there.
#pragma once
#include "core/hy41_prefill.hpp"
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>
namespace vegajet::hy41::prefill {
enum MoveKind : uint32_t { kMoveTokenMajor = 1u, kMoveBySender = 2u, kMoveAdd = 4u };
struct MoveSeg { uint64_t src, more, dst; uint32_t cols, kind, g0[3], ng[3], c0[3], nc[3]; };
struct MoveKA { uint64_t tx[3], rx[3], status; MoveSeg seg[3]; uint32_t card, tag, n_seg, pad; };
struct GemmCutKA { GemmKA g; uint32_t cut, pad; };
struct GemmMultiCutKA {
    uint64_t x, scratch, count, w[3], y[3];
    uint32_t rows[3], cut[3], y_rows[3], flags[3];
    uint32_t cols, groups, stride, chunk, chunks, n_out, tx_rows, pad;
    MoveKA mv;
};
inline uint32_t move_floats(const MoveKA& a, uint32_t s, uint32_t r) {
    uint32_t n = 0; for (uint32_t i = 0; i < a.n_seg; ++i) n += a.seg[i].ng[a.seg[i].kind & kMoveBySender ? s : r] * a.seg[i].nc[s] * 32u; return n;
}
inline uint32_t move_cells(const MoveKA& a, uint32_t s, uint32_t r) { const uint32_t n = move_floats(a, s, r); return n ? (n + 14u) / 15u * 4u : 4u; }   // cells of 16 bytes, whole lines of four
inline uint32_t move_blocks(const MoveKA& a, bool rx) {
    uint32_t n = 0; for (uint32_t p = 0; p < 3u; ++p) if (p != a.card) n = std::max(n, rx ? move_cells(a, p, a.card) : move_cells(a, a.card, p)); return (n + 63u) / 64u;
}
// An inbox holds [sender 3][parity of the tag 2][cap cells]. A slot is written again two exchanges later; by then its reader has sent the exchange
// between them, which it only does after it has read this one (every exchange sends at least one cell to everybody).
constexpr uint64_t move_inbox_bytes(uint32_t cap) { return 6ull * cap * 16ull; }
inline void move_route(MoveKA& a, uint32_t card, uint32_t tag, uint64_t inbox, const uint64_t peers[3], uint32_t cap, uint64_t status) {
    a.card = card; a.tag = tag; a.status = status; a.pad = 0;
    for (uint32_t p = 0; p < 3u; ++p) {
        a.tx[p] = p == card ? 0ull : peers[p] + (card * 2ull + (tag & 1u)) * cap * 16ull;
        a.rx[p] = p == card ? 0ull : inbox + (p * 2ull + (tag & 1u)) * cap * 16ull;
    }
}
inline void group_split(uint32_t N, uint32_t g0[3], uint32_t ng[3]) { const uint32_t G = N / 32u; for (uint32_t c = 0; c < 3u; ++c) g0[c] = c * G / 3u, ng[c] = (c + 1u) * G / 3u - g0[c]; }
template <class KA> Launch make_launch(const char* k, uint32_t gx, uint32_t gy, const KA& ka, const char* what) {
    static_assert(sizeof(KA) <= sizeof(Launch::ka)); Launch l{}; l.kernel = k; l.gx = gx; l.gy = gy; l.block = 64; l.bytes = sizeof(KA); l.barrier = true; std::memcpy(l.ka, &ka, sizeof ka); l.what = what; return l;
}
inline Launch move_tx(const MoveKA& a, const char* what = "send") { return make_launch("vj_hy41_pre_move_tx", move_blocks(a, false), 1, a, what); }
inline Launch move_rx(const MoveKA& a, const char* what = "receive") { return make_launch("vj_hy41_pre_move_rx", move_blocks(a, true), 1, a, what); }
// mv: block of the other half batch that this launch sends as well, or nullptr
inline Launch gemm_multi_cut(GemmMultiCutKA a, const MoveKA* mv, const char* what) {
    const uint32_t gx = (a.rows[0] + a.rows[1] + a.rows[2]) / 64u; a.pad = 0;
    if (mv) a.mv = *mv, a.tx_rows = (move_blocks(*mv, false) + gx - 1u) / gx; else a.mv = MoveKA{}, a.tx_rows = 0;
    return make_launch("vj_hy41_pre_gemm_multi_cut", gx, a.tx_rows + a.groups * a.chunks, a, what);
}
// Products with two rows per lane (ops/kernels/vj_hy41_prefill_rows2.hip). fmt: kQ8_0, kF32 or kBF16.
struct Rows2KA { uint64_t x, scratch, count, w[3], y[3]; uint32_t rows[3], y_rows[3], flags[3], cols, groups, stride, chunk, chunks, mats, x_cols; };
inline uint32_t rows2_units(const Rows2KA& a) { return (a.rows[0] + 127u) / 128u + (a.rows[1] + 127u) / 128u + (a.rows[2] + 127u) / 128u; }
inline Launch rows2(const Rows2KA& a, uint32_t fmt, const char* what) {
    return make_launch(fmt == kF32 ? "vj_hy41_pre_rows2_f32" : fmt == kBF16 ? "vj_hy41_pre_rows2_bf16" : "vj_hy41_pre_rows2_q8", rows2_units(a), 2u * a.groups * a.chunks, a, what);
}
}  // namespace vegajet::hy41::prefill
