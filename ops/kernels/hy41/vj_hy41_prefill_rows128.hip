// SPDX-License-Identifier: AGPL-3.0-only
// Plan of the batched prefill for 128 rows (way rows128). From vj_hy41_pre_plan_s of lane ffn (eac65895, one lane per token and choice); same lists as vj_hy41_pre_plan_v2, slot by slot.
//   plan_mix:  the 128 tokens of the batch together, for layers without IQ4_XS: there tiles of 8, 4, 2 and 1 give the same bits
//   plan_keep: for layers with IQ4_XS. Tiles of 8 and 4 add all low nibbles before the high ones, tiles of 2 and 1 take turns, so their bits differ. A batch of 64 rows puts the last 1 or 2 tokens of an
//              expert into the second group (count mod 8 = 1 or 2) and all others into the first. Here every token stays in the group it has in its own 64 rows:
//              first group A (both halves behind each other): tiles of 8, the rest (1 to 4) in a tile of 4 with empty slots; second group B (0 to 4 tokens): tiles of 2, an odd one in a tile of 1
// Compile like the modules beside it (-ffp-contract=fast).
#define VJ_MOE_LIB
#include "vj_hy41_prefill_moe.hip"
#define VJ_UNROLL _Pragma("unroll")
struct VjR128Plan { uint32_t bits[kPreE][4], own[2][kPreE][2], first[kPreE][2]; };      // own: tiles of 8 | of 4 << 16, of 2 | of 1 << 16
struct VjR128Split { uint32_t a[2], b[2]; };      // tokens of group A and B in each half
VJ_FI uint32_t vj_r128_rest(uint32_t n) { const uint32_t m = n & 7u; return m == 1u || m == 2u ? m : 0u; }
VJ_FI VjR128Split vj_r128_split(const uint32_t* m) {
    const uint32_t x = __builtin_popcount(m[0]) + __builtin_popcount(m[1]), y = __builtin_popcount(m[2]) + __builtin_popcount(m[3]), p = vj_r128_rest(x), q = vj_r128_rest(y);
    return {{x - p, y - q}, {p, q}};
}
template <bool KEEP> VJ_FI void vj_r128_read(const VjHy41MoeArgs& a, uint32_t e, VjR128Plan& p, uint32_t& n, uint32_t* pc) {
    const VjU4 v = vj_ld<VjU4>(a.bitmap + (uint64_t)e * 16u); const uint32_t m[4] = {v.x, v.y, v.z, v.w};
    VJ_UNROLL for (int i = 0; i < 4; ++i) p.bits[e][i] = m[i];
    if constexpr (KEEP) {
        const VjR128Split s = vj_r128_split(m); const uint32_t two = s.b[0] + s.b[1]; n = s.a[0] + s.a[1];
        const uint32_t rem = n & 7u; pc[0] = n / 8u + (rem > 4u), pc[1] = (uint32_t)(rem != 0u && rem <= 4u), pc[2] = two >> 1, pc[3] = two & 1u;
    } else {
        n = 0; VJ_UNROLL for (int i = 0; i < 4; ++i) n += __builtin_popcount(m[i]);
        const uint32_t rem = n & 7u; pc[0] = n / 8u + (rem > 4u), pc[1] = (uint32_t)(rem == 3u || rem == 4u), pc[2] = (uint32_t)(rem == 2u), pc[3] = (uint32_t)(rem == 1u);
    }
    p.own[0][e][0] = pc[0] | pc[1] << 16, p.own[0][e][1] = pc[2] | pc[3] << 16;
}
// running sums, step h of 1, 8, 64: own and seven before it
VJ_FI void vj_r128_step(uint32_t e, VjR128Plan& p, uint32_t from, uint32_t h) {
    uint32_t x = p.own[from][e][0], y = p.own[from][e][1];
    VJ_UNROLL for (uint32_t i = 1; i < 8u; ++i) if (e >= i * h) x += p.own[from][e - i * h][0], y += p.own[from][e - i * h][1];
    p.own[from ^ 1u][e][0] = x, p.own[from ^ 1u][e][1] = y;
}
// lists of the experts, empty slots of their last tile, totals, bitmap back to zero. at: sums with this expert, n: tokens in tiles of 8 and 4 (KEEP) or all
template <bool KEEP> VJ_FI void vj_r128_lists(const VjHy41MoeArgs& a, uint32_t e, VjR128Plan& p, uint32_t x, uint32_t y, uint32_t n, const uint32_t* pc) {
    const uint32_t rem = n & 7u, upto[4] = {x & 0xffffu, x >> 16, y & 0xffffu, y >> 16};
    uint32_t first[4];
    VJ_UNROLL for (int c = 0; c < 4; ++c) first[c] = upto[c] - pc[c];
    p.first[e][0] = first[0] | first[1] << 16, p.first[e][1] = first[2] | first[3] << 16;
    if (e == kPreE - 1u) {
        VJ_UNROLL for (int c = 0; c < 4; ++c) vj_st<uint32_t>(a.count + (uint64_t)c * 4u, upto[c] < a.cap[c] ? upto[c] : a.cap[c]);
        vj_st<uint32_t>(a.count + 16u, 0u);
    }
#pragma nounroll
    for (uint32_t i = 0; i < pc[0]; ++i) if (first[0] + i < a.cap[0]) vj_st<uint32_t>(a.expert[0] + (uint64_t)(first[0] + i) * 4u, e);
    VJ_UNROLL for (uint32_t c = 1; c < 4u; ++c) if (pc[c] && first[c] < a.cap[c]) vj_st<uint32_t>(a.expert[c] + (uint64_t)first[c] * 4u, e);
    if constexpr (KEEP) if (pc[2] == 2u && first[2] + 1u < a.cap[2]) vj_st<uint32_t>(a.expert[2] + (uint64_t)(first[2] + 1u) * 4u, e);
    vj_st<VjU4>(a.bitmap + (uint64_t)e * 16u, VjU4{0u, 0u, 0u, 0u});
    if (rem > 4u) { const uint32_t task = first[0] + pc[0] - 1u; if (task < a.cap[0]) {
#pragma nounroll
        for (uint32_t s = rem; s < 8u; ++s) vj_st<uint32_t>(a.token[0] + ((uint64_t)task * 8u + s) * 4u, kPreNone); } }
    if (pc[1] && first[1] < a.cap[1]) {
#pragma nounroll
        for (uint32_t s = rem; s < 4u; ++s) vj_st<uint32_t>(a.token[1] + ((uint64_t)first[1] * 4u + s) * 4u, kPreNone); }
}
// choice i = token * 16 + rank: which tile and slot its expert gives this token
template <bool KEEP> VJ_FI void vj_r128_choice(const VjHy41MoeArgs& a, const VjR128Plan& p, uint32_t i) {
    const uint32_t t = i >> 4, w = t >> 5, h = t >> 6, e = vj_ld<uint32_t>(a.ids + (uint64_t)i * 4u) & (kPreE - 1u); uint32_t m[4], all = 0;
    VJ_UNROLL for (uint32_t j = 0; j < 4u; ++j) { m[j] = p.bits[e][j]; const uint32_t below = j < w ? 0xffffffffu : j == w ? (1u << (t & 31u)) - 1u : 0u; all += __builtin_popcount(m[j] & below); }
    uint32_t c, slot, more = 0;
    if constexpr (KEEP) {
        const VjR128Split s = vj_r128_split(m); const uint32_t k = h ? all - (s.a[0] + s.b[0]) : all, mine = h ? s.a[1] : s.a[0], n = s.a[0] + s.a[1], two = s.b[0] + s.b[1];      // k: place among the tokens of the own half
        const uint32_t ka = (h ? s.a[0] : 0u) + k, kb = (h ? s.b[0] : 0u) + k - mine, rem = n & 7u, full = rem > 4u ? n : n & ~7u;
        if (k < mine) { c = ka < full ? 0u : 1u, slot = c ? ka - full : ka & 7u, more = c ? 0u : ka >> 3; }
        else { c = kb < (two & ~1u) ? 2u : 3u, slot = c == 2u ? kb & 1u : 0u, more = c == 2u ? kb >> 1 : 0u; }
    } else {
        uint32_t n = 0; VJ_UNROLL for (int j = 0; j < 4; ++j) n += __builtin_popcount(m[j]);
        const uint32_t rem = n & 7u, full = rem > 4u ? n : n & ~7u; c = all < full ? 0u : rem == 1u ? 3u : rem == 2u ? 2u : 1u, slot = c ? all - full : all & 7u, more = c ? 0u : all >> 3;
    }
    const uint32_t two = p.first[e][c >> 1], task = (c & 1u ? two >> 16 : two & 0xffffu) + more, cap = c == 0u ? a.cap[0] : c == 1u ? a.cap[1] : c == 2u ? a.cap[2] : a.cap[3];
    if (task >= cap) return;
    const uint64_t tok = c == 0u ? a.token[0] : c == 1u ? a.token[1] : c == 2u ? a.token[2] : a.token[3];
    vj_st<uint32_t>(tok + ((uint64_t)task * (8u >> c) + slot) * 4u, t); vj_st<uint32_t>(a.map + (uint64_t)i * 4u, vj_map(c, task, slot));
}
#ifndef VJ_EMU
template <bool KEEP> VJ_FI void vj_r128_plan(const VjHy41MoeArgs& a, VjR128Plan& p) {
    const uint32_t t = threadIdx.x; const bool ex = __builtin_amdgcn_readfirstlane(t) < kPreE; uint32_t n = 0, pc[4] = {};
    if (ex) vj_r128_read<KEEP>(a, t, p, n, pc);
    __syncthreads(); if (ex) vj_r128_step(t, p, 0u, 1u);
    __syncthreads(); if (ex) vj_r128_step(t, p, 1u, 8u);
    __syncthreads(); if (ex) vj_r128_step(t, p, 0u, 64u);
    if (ex) vj_r128_lists<KEEP>(a, t, p, p.own[1][t][0], p.own[1][t][1], n, pc);      // its own cells, written by this lane
    __syncthreads();
    vj_r128_choice<KEEP>(a, p, t); vj_r128_choice<KEEP>(a, p, t + 1024u);      // 128 tokens x 16
}
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(1024, 1024))) void vj_hy41_pre_plan_mix(VjHy41MoeArgs a) { __shared__ VjR128Plan p; if (a.N == 128u) vj_r128_plan<false>(a, p); }
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(1024, 1024))) void vj_hy41_pre_plan_keep(VjHy41MoeArgs a) { __shared__ VjR128Plan p; if (a.N == 128u) vj_r128_plan<true>(a, p); }
#endif
