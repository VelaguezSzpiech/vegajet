// SPDX-License-Identifier: AGPL-3.0-only
// Four small launches of the batched prefill that take time without having work (switch pf::small_launches, off by default). Same results, bit for bit, as
// vj_hy41_pre_index_store, _pre_query, _pre_router_v2 and _pre_plan_v2: the same sums in the same order, only spread and waited for differently.
//   index_store_s: the four tokens of a pool run through the matrices together, eight reads in flight (before: 4 x 128 single reads, one after the other)
//   query_s:       a group has 8 of the 32 tokens, 4 waves instead of 16 on one unit; a lane is a section of 32 columns of one token as before
//   router_s:      a wave finds the best expert of a round with one maximum over the wave; ties go to the lowest expert, a used key becomes NaN, which no maximum sees
//   plan_s:        one lane per (token, choice) instead of one lane per expert that walks through all its tokens
// Compile like the modules beside it (-ffp-contract=fast).
#include "vj_hy41_prefill_common.hiph"
#include "core/hy41_layout.hpp"
#ifndef VJ_SMALL_LIB      // the emulator has both files already
#define VJ_ATTN_LIB
#define VJ_MOE_LIB
#include "vj_hy41_prefill_attn.hip"
#undef VJ_FI
#undef VJ_WG
#include "vj_hy41_prefill_moe.hip"
#endif
#define VJ_UNROLL _Pragma("unroll")
#ifdef VJ_EMU
#define VJ_ORDER() ((void)0)
#define VJ_PIN(a, b) ((void)0)
#else
#define VJ_ORDER() __builtin_amdgcn_sched_barrier(0)
#define VJ_PIN(a, b) asm volatile("" : "+v"(a), "+v"(b))      // the sums up to here are formed here, not after all reads
#endif

// ---------------- index store. grid N / 4, 256 threads; thread = row of the value (0..127) or gate matrix (128..255)
struct VjSmallIndexArgs { uint64_t ik, k_norm, value, gate, ape, c_norm, pool_rope, raw, keys; uint32_t pos, N, real_n, pad; };
constexpr uint32_t kSmIx = 128, kSmAhead = 8;           // columns; reads of 4 columns in flight
VJ_FI float vj_sm_rsqrt(float x) { return 1.f / sqrtf(x); }
// the products of one matrix row with the four tokens
VJ_FI void vj_sm_ix_dots(const VjSmallIndexArgs& a, const float (*ik)[kSmIx], uint32_t t, float (&s)[4]) {
    const uint64_t w = (t < kSmIx ? a.value : a.gate) + (uint64_t)(t & 127u) * kSmIx * 4u;
    VJ_UNROLL for (int o = 0; o < 4; ++o) s[o] = 0.f;
#pragma nounroll
    for (uint32_t b = 0; b < kSmIx; b += 4u * kSmAhead) {
        VjF4 v[kSmAhead];
        VJ_UNROLL for (uint32_t i = 0; i < kSmAhead; ++i) v[i] = vj_ld<VjF4>(w + (b + 4u * i) * 4u);
        VJ_ORDER();
        VJ_UNROLL for (uint32_t i = 0; i < kSmAhead; ++i) {
            VJ_UNROLL for (int o = 0; o < 4; ++o) {
                const VjF4 x = *(const VjF4*)(ik[o] + b + 4u * i);
                VJ_UNROLL for (int q = 0; q < 4; ++q) s[o] += v[i][q] * x[q];
            }
            VJ_ORDER();
        }
    }
}
VJ_FI float vj_sm_ix_pool(const float (&iv)[4], const float (&gg)[4], const float (&ape)[4]) {
    float g[4], top = -INFINITY, z = 0.f, v = 0.f;
    VJ_UNROLL for (uint32_t k = 0; k < 4u; ++k) { g[k] = gg[k] + ape[k]; top = fmaxf(top, g[k]); }
    VJ_UNROLL for (uint32_t k = 0; k < 4u; ++k) { const float e = expf(g[k] - top); z += e; v += e * iv[k]; }
    return v / z;
}

// ---------------- query and cache row. grid G * 4, 256 threads: thread / 8 = section of 32 (latent: 16) columns, thread % 8 = token of the quarter
struct VjSmSec { uint32_t G, S, t, k; };
VJ_FI VjSmSec vj_sm_sec() { const uint32_t i = threadIdx.x; return {blockIdx.x >> 2, i >> 3, (blockIdx.x & 3u) * 8u + (i & 7u), i & 7u}; }
VJ_FI void vj_sm_query_read(const VjHy41PreQueryArgs& a, float (*part)[2][8]) {
    const VjSmSec s = vj_sm_sec(); float s0 = 0, s1 = 0, x[48];
    const uint64_t q = a.qa + (((uint64_t)s.G * 1024 + s.S * 32) * 32 + s.t) * 4, k = a.kv + (((uint64_t)s.G * 576 + s.S * 16) * 32 + s.t) * 4;
    VJ_UNROLL for (int i = 0; i < 32; ++i) x[i] = vj_ld<float>(q + i * 128);
    VJ_UNROLL for (int i = 0; i < 16; ++i) x[32 + i] = vj_ld<float>(k + i * 128);
    VJ_ORDER();
    VJ_UNROLL for (int i = 0; i < 32; ++i) s0 += x[i] * x[i];
    VJ_UNROLL for (int i = 0; i < 16; ++i) s1 += x[32 + i] * x[32 + i];
    part[s.S][0][s.k] = s0; part[s.S][1][s.k] = s1;
}
VJ_FI void vj_sm_query_write(const VjHy41PreQueryArgs& a, const float (*part)[2][8]) {
    const VjSmSec s = vj_sm_sec(); const uint32_t pos = a.pos + s.G * 32 + s.t; float s0 = 0, s1 = 0;
    VJ_UNROLL for (int w = 0; w < 32; ++w) { s0 += part[w][0][s.k]; s1 += part[w][1][s.k]; if ((w & 3) == 3) VJ_PIN(s0, s1); }
    const float qi = vj_rinv(s0 / 1024.f + 1e-5f), li = vj_rinv(s1 / 512.f + 1e-5f); const uint32_t c = s.S * 32, d = s.S * 16, p = s.S;
    const uint64_t at = (((uint64_t)s.G * 1024 + c) * 32 + s.t) * 4;
    VJ_UNROLL for (int b = 0; b < 32; b += 16) {
        float x[16]; VjF4 n[4];
        VJ_UNROLL for (int i = 0; i < 16; ++i) x[i] = vj_ld<float>(a.qa + at + (b + i) * 128);
        VJ_UNROLL for (int i = 0; i < 4; ++i) n[i] = vj_ld<VjF4>(a.qa_norm + (c + b + 4 * i) * 4);
        VJ_ORDER();
        VJ_UNROLL for (int i = 0; i < 16; ++i) vj_st<float>(a.qr + at + (b + i) * 128, x[i] * qi * n[i >> 2][i & 3]);
        VJ_ORDER();
    }
    {
        float x[16]; VjF4 n[4]; const uint64_t l = a.kv + (((uint64_t)s.G * 576 + d) * 32 + s.t) * 4;
        VJ_UNROLL for (int i = 0; i < 16; ++i) x[i] = vj_ld<float>(l + i * 128);
        VJ_UNROLL for (int i = 0; i < 4; ++i) n[i] = vj_ld<VjF4>(a.kv_norm + (d + 4 * i) * 4);
        VJ_ORDER();
        const uint64_t cell = a.cache + vj_cell(pos, d, a.sparse) * 2;
        VJ_UNROLL for (int i = 0; i < 16; ++i) x[i] = x[i] * li * n[i >> 2][i & 3];
        if (a.sparse) VJ_UNROLL for (int i = 0; i < 16; ++i) vj_st<uint16_t>(cell + i * 8, (uint16_t)vj_f2h(x[i]));      // four positions side by side
        else VJ_UNROLL for (int i = 0; i < 16; ++i) vj_st<uint16_t>(cell + i * 2, (uint16_t)vj_f2h(x[i]));
        VJ_ORDER();
    }
    const uint64_t k = a.kv + (((uint64_t)s.G * 576 + 512 + 2 * p) * 32 + s.t) * 4; const VjF2 cs = vj_ld<VjF2>(a.rope + ((uint64_t)(s.G * 32 + s.t) * 64 + 2 * p) * 4);
    const float u = vj_ld<float>(k), y = vj_ld<float>(k + 128);
    vj_st<uint16_t>(a.cache + vj_cell(pos, 512 + 2 * p, a.sparse) * 2, (uint16_t)vj_f2h(u * cs[0] - y * cs[1])); vj_st<uint16_t>(a.cache + vj_cell(pos, 513 + 2 * p, a.sparse) * 2, (uint16_t)vj_f2h(y * cs[0] + u * cs[1]));
}

// ---------------- plan. One group, 1024 threads; the first 512 are the experts too. Up to 128 tokens.
constexpr uint32_t kSmW = 4;
struct VjSmPlan { uint32_t bits[kPreE][kSmW], own[2][kPreE][2], first[kPreE][2]; };      // own: tiles of 8 | of 4 << 16, of 2 | of 1 << 16
VJ_FI void vj_sm_plan_read(const VjHy41MoeArgs& a, uint32_t e, VjSmPlan& p, uint32_t& n, uint32_t* pc) {
    const uint32_t W = a.N / 32u; const uint64_t b = a.bitmap + (uint64_t)e * W * 4u; n = 0;
    VJ_UNROLL for (uint32_t i = 0; i < kSmW; ++i) { const uint32_t m = i < W ? vj_ld<uint32_t>(b + (uint64_t)i * 4u) : 0u; p.bits[e][i] = m; n += __builtin_popcount(m); }
    const uint32_t rem = n & 7u;
    pc[0] = n / 8u + (rem > 4u), pc[1] = (uint32_t)(rem == 3u || rem == 4u), pc[2] = (uint32_t)(rem == 2u), pc[3] = (uint32_t)(rem == 1u);
    p.own[0][e][0] = pc[0] | pc[1] << 16, p.own[0][e][1] = pc[2] | pc[3] << 16;
}
// running sums, step h of 1, 8, 64: own and seven before it
VJ_FI void vj_sm_plan_step(uint32_t e, VjSmPlan& p, uint32_t from, uint32_t h) {
    uint32_t x = p.own[from][e][0], y = p.own[from][e][1];
    VJ_UNROLL for (uint32_t i = 1; i < 8u; ++i) if (e >= i * h) x += p.own[from][e - i * h][0], y += p.own[from][e - i * h][1];
    p.own[from ^ 1u][e][0] = x, p.own[from ^ 1u][e][1] = y;
}
// lists of the experts, empty slots of their last tile, totals, bitmap back to zero. at: sums with this expert
VJ_FI void vj_sm_plan_lists(const VjHy41MoeArgs& a, uint32_t e, VjSmPlan& p, const uint32_t* at, uint32_t n, const uint32_t* pc) {
    const uint32_t W = a.N / 32u, rem = n & 7u, x = at[0], y = at[1];
    const uint32_t upto[4] = {x & 0xffffu, x >> 16, y & 0xffffu, y >> 16};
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
    VJ_UNROLL for (uint32_t i = 0; i < kSmW; ++i) if (i < W) vj_st<uint32_t>(a.bitmap + ((uint64_t)e * W + i) * 4u, 0u);
    if (rem > 4u) { const uint32_t task = first[0] + pc[0] - 1u; if (task < a.cap[0]) {
#pragma nounroll
        for (uint32_t s = rem; s < 8u; ++s) vj_st<uint32_t>(a.token[0] + ((uint64_t)task * 8u + s) * 4u, kPreNone); } }
    if (rem == 3u && first[1] < a.cap[1]) vj_st<uint32_t>(a.token[1] + ((uint64_t)first[1] * 4u + 3u) * 4u, kPreNone);
}
// choice i = token * 16 + rank: which tile and slot its expert gives this token
VJ_FI void vj_sm_plan_choice(const VjHy41MoeArgs& a, const VjSmPlan& p, uint32_t i) {
    const uint32_t t = i >> 4, e = vj_ld<uint32_t>(a.ids + (uint64_t)i * 4u) & (kPreE - 1u); uint32_t n = 0, k = 0;
    VJ_UNROLL for (uint32_t w = 0; w < kSmW; ++w) {
        const uint32_t m = p.bits[e][w], below = w < (t >> 5) ? 0xffffffffu : w == (t >> 5) ? (1u << (t & 31u)) - 1u : 0u;
        n += __builtin_popcount(m), k += __builtin_popcount(m & below);
    }
    const uint32_t rem = n & 7u, full = rem > 4u ? n : n & ~7u, c = k < full ? 0u : rem == 1u ? 3u : rem == 2u ? 2u : 1u, slot = c ? k - full : k & 7u;
    const uint32_t two = p.first[e][c >> 1], task = (c & 1u ? two >> 16 : two & 0xffffu) + (c ? 0u : k >> 3), cap = c == 0u ? a.cap[0] : c == 1u ? a.cap[1] : c == 2u ? a.cap[2] : a.cap[3];
    if (task >= cap) return;
    const uint64_t tok = c == 0u ? a.token[0] : c == 1u ? a.token[1] : c == 2u ? a.token[2] : a.token[3];
    vj_st<uint32_t>(tok + ((uint64_t)task * vj_c4_t(c) + slot) * 4u, t); vj_st<uint32_t>(a.map + (uint64_t)i * 4u, vj_map(c, task, slot));
}

#ifndef VJ_EMU
VJ_FI float vj_sm_wsum(float v) { VJ_UNROLL for (int s = 1; s < 64; s *= 2) v += __shfl_xor(v, s, 64); return v; }
// Largest value of the wave, NaN counts as nothing. All lanes on.
VJ_FI float vj_sm_max(float v) {
    asm volatile("s_nop 4\n\tv_max_f32_dpp %0, %0, %0 quad_perm:[1,0,3,2] row_mask:0xf bank_mask:0xf\n\ts_nop 1\n\tv_max_f32_dpp %0, %0, %0 quad_perm:[2,3,0,1] row_mask:0xf bank_mask:0xf\n\t"
                 "s_nop 1\n\tv_max_f32_dpp %0, %0, %0 row_ror:4 row_mask:0xf bank_mask:0xf\n\ts_nop 1\n\tv_max_f32_dpp %0, %0, %0 row_ror:8 row_mask:0xf bank_mask:0xf\n\t"
                 "s_nop 1\n\tv_max_f32_dpp %0, %0, %0 row_bcast:15 row_mask:0xa bank_mask:0xf\n\ts_nop 1\n\tv_max_f32_dpp %0, %0, %0 row_bcast:31 row_mask:0xc bank_mask:0xf" : "+v"(v));
    return __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, v), 63));
}
VJ_FI uint32_t vj_sm_lane(uint32_t v, uint32_t l) { return (uint32_t)__builtin_amdgcn_readlane((int)v, (int)l); }
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(64))) void vj_hy41_pre_index_store_s(VjSmallIndexArgs a) {
    __shared__ __align__(16) float ik[4][kSmIx]; __shared__ float part[4][2], hv[4][kSmIx], pk[kSmIx];
    const uint32_t t = threadIdx.x, lane = t & 63u, wave = t >> 6, m0 = blockIdx.x * 4u, c = t & 127u; const bool low = t < kSmIx;
    float x[4], ape[4];
    VJ_UNROLL for (uint32_t o = 0; o < 4u; ++o) x[o] = vj_ld<float>(a.ik + ((uint64_t)(m0 + o) * kSmIx + c) * 4u);
    const float kn = vj_ld<float>(a.k_norm + c * 4u);
    VJ_ORDER();
    VJ_UNROLL for (uint32_t o = 0; o < 4u; ++o) { const float ss = vj_sm_wsum(x[o] * x[o]); if (lane == 0u && low) part[o][wave] = ss; }
    __syncthreads();
    if (low) VJ_UNROLL for (uint32_t o = 0; o < 4u; ++o) ik[o][t] = x[o] * vj_sm_rsqrt((part[o][0] + part[o][1]) / 128.f + 1e-5f) * kn;
    __syncthreads();
    float s[4]; vj_sm_ix_dots(a, ik, t, s);
    VJ_ORDER();
    VJ_UNROLL for (uint32_t o = 0; o < 4u; ++o) ape[o] = vj_ld<float>(a.ape + (o * kSmIx + c) * 4u);
    const float cn = vj_ld<float>(a.c_norm + c * 4u); const VjF2 cs = vj_ld<VjF2>(a.pool_rope + ((uint64_t)blockIdx.x * 64u + (c & 62u)) * 4u);
    VJ_ORDER();
    const uint32_t rn = a.real_n ? a.real_n : a.N;
    VJ_UNROLL for (uint32_t o = 0; o < 4u; ++o) {
        const _Float16 h = (_Float16)s[o]; uint16_t b; __builtin_memcpy(&b, &h, 2); const uint32_t m = m0 + o;
        if (m < rn && m + 64u >= rn) vj_st<uint16_t>(a.raw + ((uint64_t)((a.pos + m) & 63u) * 256u + t) * 2u, b);
        s[o] = (float)h;
        if (!low) hv[o][c] = s[o];
    }
    __syncthreads();
    if (low) { float g[4]; VJ_UNROLL for (uint32_t o = 0; o < 4u; ++o) g[o] = hv[o][c]; x[0] = vj_sm_ix_pool(s, g, ape); } else x[0] = 0.f;
    const float ss = vj_sm_wsum(x[0] * x[0]);
    if (lane == 0u && low) part[0][wave] = ss;
    __syncthreads();
    if (low) pk[t] = x[0] * vj_sm_rsqrt((part[0][0] + part[0][1]) / 128.f + 1e-5f) * cn;
    __syncthreads();
    if (!low) return;
    float out = pk[t];
    if (t >= 64u) { const uint32_t b = 64u + (t & 62u); out = (t & 1u) ? pk[b + 1u] * cs[0] + pk[b] * cs[1] : pk[b] * cs[0] - pk[b + 1u] * cs[1]; }
    const uint32_t pool = (a.pos >> 2) + blockIdx.x;
    vj_st<float>(a.keys + ((uint64_t)(vegajet::hy41::cache_row(pool * 4u) / 4u) * kSmIx + t) * 4u, out);
}
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(256, 256), amdgpu_num_vgpr(64))) void vj_hy41_pre_query_s(VjHy41PreQueryArgs a) {
    __shared__ float part[32][2][8];
    vj_sm_query_read(a, part); __syncthreads(); vj_sm_query_write(a, part);
}
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(64, 64))) void vj_hy41_pre_router_s(VjHy41MoeArgs a) {
    const uint32_t t = blockIdx.x, lane = threadIdx.x; float p[8], key[8];
    VjF4 l[2], b[2];
    VJ_UNROLL for (int i = 0; i < 2; ++i) l[i] = vj_ld<VjF4>(a.logits + ((uint64_t)t * kPreE + lane * 8u + 4u * i) * 4u), b[i] = vj_ld<VjF4>(a.bias + (uint64_t)(lane * 8u + 4u * i) * 4u);
    VJ_UNROLL for (int i = 0; i < 8; ++i) {
        p[i] = 1.f / (1.f + expf(-l[i >> 2][i & 3]));
        const float k = p[i] + b[i >> 2][i & 3];
        if (__builtin_isnan(k)) p[i] = k;
        key[i] = __builtin_isnan(k) ? __builtin_inff() : k;
    }
    uint32_t id = 0; float mine = 0.f, sum = 0.f;
#pragma nounroll
    for (uint32_t r = 0; r < kPreK; ++r) {
        float bk = key[0];
        VJ_UNROLL for (int i = 1; i < 8; ++i) bk = __builtin_fmaxf(bk, key[i]);
        bk = vj_sm_max(bk);
        uint32_t at = 8u; float q = 0.f;
        VJ_UNROLL for (int i = 7; i >= 0; --i) { const bool is = key[i] == bk; at = is ? (uint32_t)i : at; q = is ? p[i] : q; }
        const uint32_t win = (uint32_t)__builtin_ctzll(__builtin_amdgcn_uicmp(at, 8u, 36));      // lowest lane that has it (36: less than, unsigned)
        const uint32_t idx = vj_sm_lane(at, win), e = win * 8u + idx; const float top = __builtin_bit_cast(float, vj_sm_lane(__builtin_bit_cast(uint32_t, q), win));
        VJ_UNROLL for (uint32_t i = 0; i < 8u; ++i) key[i] = lane * 8u + i == e ? __builtin_nanf("") : key[i];
        sum += top; id = lane == r ? e : id; mine = lane == r ? top : mine;
    }
    if (lane >= kPreK) return;
    vj_st<uint32_t>(a.ids + ((uint64_t)t * kPreK + lane) * 4u, id);
    __hip_atomic_fetch_or(VJ_G(uint32_t, a.bitmap) + id * (a.N / 32u) + (t >> 5), 1u << (t & 31u), __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    vj_st<float>(a.w + ((uint64_t)t * kPreK + lane) * 4u, mine / fmaxf(sum, 6.103515625e-5f) * a.scale);
}
extern "C" __global__ __attribute__((amdgpu_flat_work_group_size(1024, 1024))) void vj_hy41_pre_plan_s(VjHy41MoeArgs a) {
    __shared__ VjSmPlan p; const uint32_t t = threadIdx.x; const bool ex = __builtin_amdgcn_readfirstlane(t) < kPreE; uint32_t n = 0, pc[4] = {};
    if (ex) vj_sm_plan_read(a, t, p, n, pc);
    __syncthreads(); if (ex) vj_sm_plan_step(t, p, 0u, 1u);
    __syncthreads(); if (ex) vj_sm_plan_step(t, p, 1u, 8u);
    __syncthreads(); if (ex) vj_sm_plan_step(t, p, 0u, 64u);
    if (ex) { const uint32_t at[2] = {p.own[1][t][0], p.own[1][t][1]}; vj_sm_plan_lists(a, t, p, at, n, pc); }      // its own cells, written by this lane
    __syncthreads();
#pragma nounroll
    for (uint32_t i = t; i < a.N * kPreK; i += 1024u) vj_sm_plan_choice(a, p, i);
}
#endif
