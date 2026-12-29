// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 batched prefill, every matrix split over the cards by rows and every token row owned by one card (core/hy41_prefill_split.hpp).
//   move_tx / move_rx   blocks of values between the cards: own rows to everybody, matrix rows to everybody, partial sums to the owner
//   gemm_*_cut          products whose number of rows is no multiple of 64
//   gemm_multi_cut      up to three Q8 products of one x; its first groups may send a block of the OTHER half batch at the same time
// Values travel in lines of 64 bytes: 15 floats and one check word over all of them and the tag. Four lanes hold a line, 16 bytes ("cell") each.
// Nothing promises that the four arrive together, the check covers all of them: a torn or old line is refused.
#define VJ_HY41_GEMM_BODIES
#include "vj_hy41_prefill_gemm.hip"
#ifndef VJ_FI
#define VJ_FI __device__ __forceinline__
#endif
// Block from card s to card r: groups of 32 tokens [g0, g0 + ng) of card s (kBySender) or r, columns [c0[s], c0[s] + nc[s]).
// src, dst: [group][cols][32], or [token][cols] with kMoveTokenMajor. more: a second summand at the same place, or 0.
enum { kMoveTokenMajor = 1u, kMoveBySender = 2u, kMoveAdd = 4u };
struct VjMoveSeg { uint64_t src, more, dst; uint32_t cols, kind, g0[3], ng[3], c0[3], nc[3]; };
// Segments with kMoveAdd come first: they have the same size for every sender.
struct VjMoveArgs { uint64_t tx[3], rx[3], status; VjMoveSeg seg[3]; uint32_t card, tag, n_seg, pad; };
struct VjGemmCutArgs { VjHy41GemmArgs g; uint32_t cut, pad; };
struct VjGemmMultiCutArgs {
    uint64_t x, scratch, count, w[3], y[3];
    uint32_t rows[3], cut[3], y_rows[3], flags[3];
    uint32_t cols, groups, stride, chunk, chunks, n_out, tx_rows, pad;       // tx_rows: lines of the grid before the products, 0 = nothing to send
    VjMoveArgs mv;
};
VJ_FI uint32_t vj_mv_bits(float f) { uint32_t u; __builtin_memcpy(&u, &f, 4); return u; }
VJ_FI float vj_mv_float(uint32_t u) { float f; __builtin_memcpy(&f, &u, 4); return f; }
// Check of a line, same arithmetic as core/hy41_line.hpp: one word per quarter, their xor and the tag times an odd number.
VJ_FI uint32_t vj_mv_mix(uint32_t h, uint32_t w) { h = (h ^ w) * 0xCC9E2D51u; return h ^ h >> 15; }
VJ_FI uint32_t vj_mv_part(uint32_t q, VjU4 u) {                                   // the word of the check itself (quarter 3, word 3) counts as zero
    uint32_t h = vj_mv_mix(vj_mv_mix(vj_mv_mix(vj_mv_mix(0x1B873593u * (2u * q + 1u), u[0]), u[1]), u[2]), q == 3u ? 0u : u[3]);
    h *= 0x85EBCA6Bu; h ^= h >> 13; h *= 0xC2B2AE35u; return h ^ h >> 16;
}
// xor over the four lanes of a line. All four must take part. The emulator runs lanes one after the other: there others(i) gives the word of quarter i.
template <class F> VJ_FI uint32_t vj_mv_quad(uint32_t v, uint32_t q, F others) {
#ifdef VJ_EMU
    for (uint32_t i = 0; i < 4u; ++i) if (i != q) v ^= others(i);
    return v;
#else
    v ^= (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0xB1, 15, 15, false);        // quad_perm 1 0 3 2, then 2 3 0 1
    return v ^ (uint32_t)__builtin_amdgcn_update_dpp(0, (int)v, 0x4E, 15, 15, false);
#endif
}
VJ_FI uint32_t vj_mv_groups(const VjMoveSeg& g, uint32_t s, uint32_t r) { return g.kind & kMoveBySender ? s : r; }
VJ_FI uint32_t vj_mv_size(const VjMoveArgs& a, uint32_t i, uint32_t s, uint32_t r) { return i < a.n_seg ? a.seg[i].ng[vj_mv_groups(a.seg[i], s, r)] * a.seg[i].nc[s] * 32u : 0u; }
VJ_FI uint32_t vj_mv_floats(const VjMoveArgs& a, uint32_t s, uint32_t r) { return vj_mv_size(a, 0, s, r) + vj_mv_size(a, 1, s, r) + vj_mv_size(a, 2, s, r); }
VJ_FI uint32_t vj_mv_cells(uint32_t floats) { return floats ? (floats + 14u) / 15u * 4u : 4u; }   // whole lines, one even for an empty block: the slots depend on it
VJ_FI uint32_t vj_mv_first(uint32_t k) { return (k >> 2) * 15u + (k & 3u) * 4u; }                  // first float of cell k; quarter 3 has three
// Place of float e of the block s -> r: segment and offset in bytes. False behind the end.
VJ_FI bool vj_mv_find(const VjMoveArgs& a, uint32_t s, uint32_t r, uint32_t e, uint32_t& seg, uint64_t& off) {
    const uint32_t n0 = vj_mv_size(a, 0, s, r), n1 = n0 + vj_mv_size(a, 1, s, r), n2 = n1 + vj_mv_size(a, 2, s, r);
    if (e >= n2) return false;
    seg = e < n0 ? 0u : e < n1 ? 1u : 2u; e -= seg == 0u ? 0u : seg == 1u ? n0 : n1;
    const uint32_t kind = seg == 0u ? a.seg[0].kind : seg == 1u ? a.seg[1].kind : a.seg[2].kind, cols = seg == 0u ? a.seg[0].cols : seg == 1u ? a.seg[1].cols : a.seg[2].cols;
    const uint32_t nc = seg == 0u ? a.seg[0].nc[s] : seg == 1u ? a.seg[1].nc[s] : a.seg[2].nc[s], c0 = seg == 0u ? a.seg[0].c0[s] : seg == 1u ? a.seg[1].c0[s] : a.seg[2].c0[s];
    const uint32_t gi = kind & kMoveBySender ? s : r, g0 = seg == 0u ? a.seg[0].g0[gi] : seg == 1u ? a.seg[1].g0[gi] : a.seg[2].g0[gi];
    if (kind & kMoveTokenMajor) { const uint32_t t = e / nc; off = ((uint64_t)(g0 * 32u + t) * cols + c0 + (e - t * nc)) * 4u; }
    else { const uint32_t q = e >> 5, g = q / nc; off = (((uint64_t)(g0 + g) * cols + c0 + (q - g * nc)) * 32u + (e & 31u)) * 4u; }
    return true;
}
VJ_FI uint64_t vj_mv_src(const VjMoveArgs& a, uint32_t i) { return i == 0u ? a.seg[0].src : i == 1u ? a.seg[1].src : a.seg[2].src; }
VJ_FI uint64_t vj_mv_more(const VjMoveArgs& a, uint32_t i) { return i == 0u ? a.seg[0].more : i == 1u ? a.seg[1].more : a.seg[2].more; }
VJ_FI uint64_t vj_mv_dst(const VjMoveArgs& a, uint32_t i) { return i == 0u ? a.seg[0].dst : i == 1u ? a.seg[1].dst : a.seg[2].dst; }
VJ_FI bool vj_mv_add(const VjMoveArgs& a, uint32_t i) { return ((i == 0u ? a.seg[0].kind : i == 1u ? a.seg[1].kind : a.seg[2].kind) & kMoveAdd) != 0u; }
VJ_FI float vj_mv_own(const VjMoveArgs& a, uint32_t seg, uint64_t off) {
    float v = vj_ld<float>(vj_mv_src(a, seg) + off); const uint64_t m = vj_mv_more(a, seg); if (m) v += vj_ld<float>(m + off); return v;
}
VJ_FI VjU4 vj_mv_values(const VjMoveArgs& a, uint32_t r, uint32_t k) {
    uint32_t b[4];
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) { uint32_t seg = 0; uint64_t off = 0; b[i] = (i < 3u || (k & 3u) != 3u) && vj_mv_find(a, a.card, r, vj_mv_first(k) + i, seg, off) ? vj_mv_bits(vj_mv_own(a, seg, off)) : 0u; }
    return VjU4{b[0], b[1], b[2], b[3]};
}
VJ_FI VjU4 vj_mv_pack(const VjMoveArgs& a, uint32_t r, uint32_t k) {
    const uint32_t q = k & 3u; VjU4 u = vj_mv_values(a, r, k);
    const uint32_t all = vj_mv_quad(vj_mv_part(q, u), q, [&](uint32_t i) { return vj_mv_part(i, vj_mv_values(a, r, (k & ~3u) + i)); });
    if (q == 3u) u[3] = all ^ a.tag * 0x9E3779B1u;
    return u;
}
// u: cell k of the box at rx. The same answer in all four lanes of the line.
VJ_FI bool vj_mv_good(const VjMoveArgs& a, uint64_t rx, uint32_t k, VjU4 u) {
    const uint32_t q = k & 3u, check = a.tag * 0x9E3779B1u;
    const auto word = [&](uint32_t i, VjU4 v) { return i == 3u ? vj_mv_part(3u, v) ^ v[3] ^ check : vj_mv_part(i, v); };
    return vj_mv_quad(word(q, u), q, [&](uint32_t i) { return word(i, vj_ld<VjU4>(rx + ((k & ~3u) + i) * 16ull)); }) == 0u;
}
// Cell k of both other cards (u from p0, v from p1, p0 < p1) into its places.
VJ_FI void vj_mv_place(const VjMoveArgs& a, uint32_t p0, uint32_t p1, uint32_t k, VjU4 u, VjU4 v) {
#pragma unroll
    for (uint32_t i = 0; i < 4u; ++i) {
        if (i == 3u && (k & 3u) == 3u) continue;                                    // the check
        const float x = vj_mv_float(u[i]), y = vj_mv_float(v[i]); uint32_t seg = 0; uint64_t off = 0;
        if (vj_mv_find(a, p0, a.card, vj_mv_first(k) + i, seg, off)) {
            if (vj_mv_add(a, seg)) { const float m = vj_mv_own(a, seg, off); vj_st<float>(vj_mv_dst(a, seg) + off, a.card == 0u ? (m + x) + y : a.card == 1u ? (x + m) + y : (x + y) + m); }
            else vj_st<float>(vj_mv_dst(a, seg) + off, x);
        }
        if (vj_mv_find(a, p1, a.card, vj_mv_first(k) + i, seg, off) && !vj_mv_add(a, seg)) vj_st<float>(vj_mv_dst(a, seg) + off, y);
    }
}
// The CPU test defines these three itself: a clock that runs, 64 lanes that vote together, and cells that arrive while the loop waits.
#ifndef VJ_EMU
#define VJ_MV_CLOCK() __builtin_amdgcn_s_memrealtime()
#define VJ_MV_ANY(c) (__ballot(c) != 0ull)
#define VJ_MV_READ(u, v, r0, r1) asm volatile("global_load_dwordx4 %0, %2, off glc slc\n\tglobal_load_dwordx4 %1, %3, off glc slc\n\ts_waitcnt vmcnt(0)" : "=&v"(u), "=&v"(v) : "v"(r0), "v"(r1) : "memory")
#endif
// grid: blocks of 64 cells. Waits at most 0.2 s, then writes status 1 and zeros, so that every later address stays valid.
VJ_FI void vj_mv_receive(const VjMoveArgs& a) {
    const uint32_t me = a.card, p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u, k = blockIdx.x * 64u + threadIdx.x;
    if (!a.rx[p0]) return;
    const bool h0 = k < vj_mv_cells(vj_mv_floats(a, p0, me)), h1 = k < vj_mv_cells(vj_mv_floats(a, p1, me));
    const uint64_t r0 = a.rx[p0] + (h0 ? k : threadIdx.x & 3u) * 16ull, r1 = a.rx[p1] + (h1 ? k : threadIdx.x & 3u) * 16ull;
    VjU4 u{0, 0, 0, 0}, v{0, 0, 0, 0}; bool dead = VJ_MV_ANY(vj_ld<uint32_t>(a.status) != 0u);
    if (!dead) {
        const uint64_t start = VJ_MV_CLOCK();
        for (;;) {
            VJ_MV_READ(u, v, r0, r1);
            const uint32_t k0 = h0 ? k : threadIdx.x & 3u, k1 = h1 ? k : threadIdx.x & 3u;       // lanes behind the end look at the first line, as r0 and r1 do
            const bool g0 = vj_mv_good(a, a.rx[p0], k0, u), g1 = vj_mv_good(a, a.rx[p1], k1, v);
            if (!VJ_MV_ANY((h0 && !g0) || (h1 && !g1))) break;
            if (VJ_MV_CLOCK() - start > 5000000ull) { dead = true; break; }
        }
        if (dead && threadIdx.x == 0u) vj_st<uint32_t>(a.status, 1u);
    }
    if (dead) { u = VjU4{0, 0, 0, 0}; v = VjU4{0, 0, 0, 0}; }
    vj_mv_place(a, p0, p1, k, u, v);
}
VJ_FI VjHy41GemmArgs vj_gemm_multi_cut_sub(const VjGemmMultiCutArgs& m, uint32_t bx, uint32_t& local, uint32_t& cut) {
    const uint32_t b0 = m.rows[0] >> 6, b1 = b0 + (m.rows[1] >> 6), i = bx >= b1 ? 2u : bx >= b0 ? 1u : 0u, first = i == 2u ? b1 : i == 1u ? b0 : 0u;
    local = bx - first; cut = m.cut[i];
    return VjHy41GemmArgs{m.w[i], m.x, m.y[i], m.scratch + (uint64_t)m.groups * first * m.chunks * 8192ull, m.count + (uint64_t)m.groups * first * 4ull,
                          m.cols, m.rows[i], m.groups, m.stride, m.chunk, m.chunks, m.flags[i], 1u, m.cols, m.y_rows[i]};
}
#ifndef VJ_EMU
// One wave sends one block of 64 cells to both cards and ends: every load comes before the first peer store and none after it (COMMON.md, read
// first, send afterwards). Blocks behind the end do nothing.
VJ_FI void vj_mv_send(const VjMoveArgs& a, uint32_t block) {
    const uint32_t me = a.card, p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u, k = block * 64u + threadIdx.x;
    if (!a.tx[p0] || vj_ld<uint32_t>(a.status)) return;
    const bool h0 = k < vj_mv_cells(vj_mv_floats(a, me, p0)), h1 = k < vj_mv_cells(vj_mv_floats(a, me, p1));
    if (!h0 && !h1) return;
    VjU4 u{0, 0, 0, 0}, v{0, 0, 0, 0};
    if (h0) u = vj_mv_pack(a, p0, k);
    if (h1) v = vj_mv_pack(a, p1, k);
    const uint64_t d0 = a.tx[p0] + k * 16ull, d1 = a.tx[p1] + k * 16ull;
    asm volatile("s_waitcnt vmcnt(0)" : : "v"(u), "v"(v), "v"(d0), "v"(d1) : "memory");
    if (h0) asm volatile("global_store_dwordx4 %1, %0, off glc slc" : : "v"(u), "v"(d0) : "memory");
    if (h1) asm volatile("global_store_dwordx4 %1, %0, off glc slc" : : "v"(v), "v"(d1) : "memory");
}
extern "C" __global__ VJ_WAVE void vj_hy41_pre_move_tx(VjMoveArgs a) { vj_mv_send(a, blockIdx.x); }
extern "C" __global__ VJ_WAVE void vj_hy41_pre_move_rx(VjMoveArgs a) { vj_mv_receive(a); }
extern "C" __global__ VJ_WAVE void vj_hy41_pre_gemm_q8_cut(VjGemmCutArgs a) { vj_gemm_bx<1>(a.g, blockIdx.x, a.cut); }
extern "C" __global__ VJ_WAVE void vj_hy41_pre_gemm_f32_cut(VjGemmCutArgs a) { vj_gemm_bx<0>(a.g, blockIdx.x, a.cut); }
extern "C" __global__ VJ_WAVE void vj_hy41_pre_gemm_bf16_cut(VjGemmCutArgs a) { vj_gemm_bx<2>(a.g, blockIdx.x, a.cut); }
// grid: x = all rows / 64, y = tx_rows + groups * chunks. The sending groups come first, so they start first.
extern "C" __global__ VJ_WAVE void vj_hy41_pre_gemm_multi_cut(VjGemmMultiCutArgs m) {
    if (blockIdx.y < m.tx_rows) {
        vj_mv_send(m.mv, blockIdx.y * ((m.rows[0] + m.rows[1] + m.rows[2]) >> 6) + blockIdx.x);
        return;
    }
    uint32_t local = 0, cut = 0; const VjHy41GemmArgs a = vj_gemm_multi_cut_sub(m, blockIdx.x, local, cut);
    vj_gemm_bx<1>(a, local, cut, blockIdx.y - m.tx_rows);
}
#endif
