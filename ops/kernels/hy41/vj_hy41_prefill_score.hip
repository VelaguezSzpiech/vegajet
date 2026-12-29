// SPDX-License-Identifier: AGPL-3.0-only
// Scores of the attention core ("attend") without scalar loads of the queries. Same sums in the same order as vj_hy41_pre_score_v2, so the same bits. A module of its own: the source of vj_hy41_prefill_attn stays as it is.
// One wave = 64 positions, 16 tokens. Lane 16 g + k: position of its own; accumulator i holds token (k + i) mod 16, whose query number comes from its lane inside the product (DPP row rotation).
// One load of x is one cache line, 16 tokens of a column. At the end every lane turns its registers by k. A wave without a visible position writes its constants and is done.
//   buffers e, mz, f and count as in vj_hy41_pre_score_v2; count: one word per (group, head), zero before the first use and left at zero, 2 W waves per head
//   grid: head x W (fastest), then group of 32 tokens x 2 halves
// vj_hy41_pre_attend_window32: 32 tokens a wave, grid as in vj_hy41_pre_score_v2, for window layers from position 512 on. Two halves that both read the same keys pull 205 MB through level 2 at position 1536, today's kernel 65,
// this form 93 (simulator); level 2 gives about 550 bytes a cycle here (fitted to attend64a). MEASURED, card 0 (attend64a), us, today -> 16 tokens: window at 0 278 -> 141, at 1536 283 -> 241; sparse at 0 290 -> 126, at 1856 360 -> 318
#define VJ_ATTN_LIB
#include "vj_hy41_prefill_attn.hip"
#ifndef VJ_EMU
#define UNR _Pragma("unroll")
#define BAR() __builtin_amdgcn_sched_barrier(0)
namespace vj_attend {
template <int N> VJ_FI void mac(float& a, float x, float w) {
    if constexpr (N == 0) __asm__("v_fmac_f32_e32 %0, %1, %2" : "+v"(a) : "v"(x), "v"(w));
    else __asm__("v_fmac_f32_dpp %0, %1, %2 row_ror:%c3 row_mask:0xf bank_mask:0xf" : "+v"(a) : "v"(x), "v"(w), "n"(16 - N));
}
template <class T> VJ_FI T ldv(uint64_t base, uint32_t v, uint32_t imm = 0) { typedef T __attribute__((aligned(4))) U; return *reinterpret_cast<const __attribute__((address_space(1))) U*>(base + v + imm); }
VJ_FI uint32_t own(uint32_t) { uint32_t v; __asm__ volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\tv_mbcnt_hi_u32_b32 %0, -1, %0" : "=&v"(v)); return v; }     // the lane, made again where it is used
template <int I = 0> VJ_FI void diag(float* acc, float x, float w) { if constexpr (I < 16) { mac<I>(acc[I], x, w); diag<I + 1>(acc, x, w); } }
// half HI of a word as FP32, read by the instruction that reads it in vj_hy41_pre_score_v2: half * 1 + (-0), exact
template <int HI> VJ_FI float half_of(uint32_t q) { float r; if constexpr (HI) __asm__("v_fma_mix_f32 %0, %1, 1.0, %2 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "=v"(r) : "v"(q), "s"(-0.f)); else __asm__("v_fma_mix_f32 %0, %1, 1.0, %2 op_sel_hi:[1,0,0]" : "=v"(r) : "v"(q), "s"(-0.f)); return r; }
template <int SP> VJ_FI void ask_k(uint32_t* q, uint64_t row, uint32_t off, uint32_t d) {       // keys of eight columns, two halves in a word
    if constexpr (SP) { typedef const __attribute__((address_space(1))) uint16_t* P; const uint64_t r = row + d * 8ull;
UNR     for (int i = 0; i < 4; ++i) q[i] = (uint32_t)*(P)(r + off + i * 16) | (uint32_t)*(P)(r + off + i * 16 + 8) << 16; }
    else { const VjU4 v = ldv<VjU4>(row + d * 2ull, off); q[0] = v[0], q[1] = v[1], q[2] = v[2], q[3] = v[3]; }
}
// DPP may read w only two steps after it was written: the product without rotation and one s_nop
template <int C, class F> VJ_FI void columns(float* acc, float* xs, uint32_t* qa, uint32_t* qb, const F& ask) {
    if constexpr (C < 16) {
        BAR(); const float w = half_of<C & 1>((C < 8 ? qa : qb)[(C >> 1) & 3]); BAR();
        mac<0>(acc[0], xs[C], w); BAR(); __asm__ volatile("s_nop 0"); BAR(); diag<1>(acc, xs[C], w); BAR(); ask(C); BAR(); columns<C + 1>(acc, xs, qa, qb, ask);
    }
}
// register t of the 16 gets what stood in register (t - k) mod 16, one bit of k after the other
template <int J> VJ_FI void turn(float* v) {
    { const bool on = own(0) >> J & 1u;
#define VJ_PICK(T) const float o##T = on ? v[(T - (1 << J)) & 15] : v[T];
      VJ_PICK(0) VJ_PICK(1) VJ_PICK(2) VJ_PICK(3) VJ_PICK(4) VJ_PICK(5) VJ_PICK(6) VJ_PICK(7) VJ_PICK(8) VJ_PICK(9) VJ_PICK(10) VJ_PICK(11) VJ_PICK(12) VJ_PICK(13) VJ_PICK(14) VJ_PICK(15)
#undef VJ_PICK
      v[0] = o0, v[1] = o1, v[2] = o2, v[3] = o3, v[4] = o4, v[5] = o5, v[6] = o6, v[7] = o7, v[8] = o8, v[9] = o9, v[10] = o10, v[11] = o11, v[12] = o12, v[13] = o13, v[14] = o14, v[15] = o15; }
    BAR(); if constexpr (J < 3) turn<J + 1>(v);
}
// Largest value and sum of a wave as in vj_wmax and vj_wsum: after the first two steps a quad holds one value, so the mirrored lane (0x141 half a row, 0x140 a row) holds what lane ^ 4 (^ 8) holds. Same bits, four of six steps without LDS.
template <int D> VJ_FI float lane_of(float v) { int i; __builtin_memcpy(&i, &v, 4); i = __builtin_amdgcn_update_dpp(i, i, D, 15, 15, false); __builtin_memcpy(&v, &i, 4); return v; }
VJ_FI float wmax(float v) { v = fmaxf(v, lane_of<0xB1>(v)); v = fmaxf(v, lane_of<0x4E>(v)); v = fmaxf(v, lane_of<0x141>(v)); v = fmaxf(v, lane_of<0x140>(v)); v = fmaxf(v, __shfl_xor(v, 16, 64)); return fmaxf(v, __shfl_xor(v, 32, 64)); }
VJ_FI float wsum(float v) { v += lane_of<0xB1>(v); v += lane_of<0x4E>(v); v += lane_of<0x141>(v); v += lane_of<0x140>(v); v += __shfl_xor(v, 16, 64); return v + __shfl_xor(v, 32, 64); }
// s[t] = q(token) . key(position), columns 0 to 575 upwards; b: first position of the wave, end: first one behind the batch
template <int SP> VJ_FI void dots(const VjHy41PreScoreArgs& a, uint64_t x, uint32_t b, uint32_t end, float* s) {
UNR for (int t = 0; t < 16; ++t) s[t] = 0.f;
    // rows behind the batch may lie outside the cache: such a lane reads the first row of the block, its scores are thrown away later
    const auto off = [&]() __attribute__((always_inline)) { const uint32_t l = own(0), p = b + l < end ? l : 0u; return SP ? (p >> 2) * 4608u + (p & 3u) * 2u : ((b + p) & 1023u) * 1152u; };       // the ring may turn inside a block
    const uint64_t row = a.cache + (SP ? (uint64_t)(b >> 2) * 4608u : 0ull);
    float xs[16]; uint32_t qa[4], qb[4];
    { const uint32_t v = (own(0) & 15u) * 4u;
UNR for (int c = 0; c < 16; ++c) xs[c] = ldv<float>(x, v, c * 128); }
    { const uint32_t o = off(); ask_k<SP>(qa, row, o, 0); ask_k<SP>(qb, row, o, 8); }
#pragma nounroll
    for (uint32_t d = 0; d < 576; d += 16)
        columns<0>(s, xs, qa, qb, [&](int C) __attribute__((always_inline)) {
            if (C % 8 == 7) { const uint32_t z = d + C + 9u, n = z < 576u ? z : 0u, v = (own(0) & 15u) * 4u; const uint64_t xn = x + n * 128ull;       // past the end: any lines of ours
UNR             for (int i = 0; i < 8; ++i) xs[(C + 9 + i) & 15] = ldv<float>(xn, v, i * 128);
                ask_k<SP>(C < 8 ? qa : qb, row, off(), n); }
        });
    turn<0>(s);
}
// 32 tokens a wave: the keys are read once for both halves. Window: a line of keys is 32 columns, asked for in two halves of two requests each; sparse: a line is 8 columns of 4 positions, asked for at once.
// Half the waves of the form with 16 tokens and much less traffic through the caches. Same sums in the same order.
template <int C, int L, class F> VJ_FI void columns32(float* acc, float* ac2, float* xa, float* xb, uint32_t* q, const F& ask) {
    if constexpr (C < L) {
        BAR(); const float w = half_of<C & 1>(q[C >> 1]); BAR();
        mac<0>(acc[0], xa[C & 15], w); BAR(); mac<0>(ac2[0], xb[C & 15], w); BAR(); diag<1>(acc, xa[C & 15], w); diag<1>(ac2, xb[C & 15], w); BAR(); ask(C); BAR(); columns32<C + 1, L>(acc, ac2, xa, xb, q, ask);
    }
}
constexpr int LAG = 4, kE = 4;                                             // columns between the request and the use of x; columns of x asked for at once, 12 held
template <int SP> VJ_FI void dots32(const VjHy41PreScoreArgs& a, uint64_t x, uint32_t b, uint32_t end, float* s, float* s2) {
UNR for (int t = 0; t < 16; ++t) s[t] = 0.f, s2[t] = 0.f;
    const auto off = [&]() __attribute__((always_inline)) { const uint32_t l = own(0), p = b + l < end ? l : 0u; return SP ? (p >> 2) * 4608u + (p & 3u) * 2u : ((b + p) & 1023u) * 1152u; };
    const uint64_t row = a.cache + (SP ? (uint64_t)(b >> 2) * 4608u : 0ull);
    constexpr int L = SP ? 16 : 32; float xa[16], xb[16]; uint32_t q[L / 2];
    { const uint32_t v = (own(0) & 15u) * 4u;
UNR for (int c = 0; c < 16 - LAG; ++c) xa[c] = ldv<float>(x, v, c * 128), xb[c] = ldv<float>(x, v, c * 128 + 64); }
    { const uint32_t o = off();
UNR for (int i = 0; i < L; i += 8) ask_k<SP>(q + i / 2, row, o, i); }
#pragma nounroll
    for (uint32_t d = 0; d < 576; d += L)
        columns32<0, L>(s, s2, xa, xb, q, [&](int C) __attribute__((always_inline)) {
            if (C % kE == kE - 1) { const uint32_t z = d + C + 17u - kE - LAG, n = z < 576u ? z : 0u, v = (own(0) & 15u) * 4u; const uint64_t xn = x + n * 128ull;       // past the end: any lines of ours
UNR             for (int i = 0; i < kE; ++i) xa[(C + 17 - kE - LAG + i) & 15] = ldv<float>(xn, v, i * 128), xb[(C + 17 - kE - LAG + i) & 15] = ldv<float>(xn, v, i * 128 + 64); }
            constexpr int A = L / 2; if (C % A == A - 1) { const uint32_t z = d + C + 1u + A, n = z < 576u ? z : 0u, o = off(); const int at = C < A ? 0 : A / 2;
UNR             for (int i = 0; i < A; i += 8) ask_k<SP>(q + at + i / 2, row, o, n + i); }
        });
}
template <int SP> VJ_FI void score32(const VjHy41PreScoreArgs& a) {
    const uint32_t G = blockIdx.y, h = blockIdx.x / a.W, w = blockIdx.x - h * a.W, p0 = a.pos + G * 32, b = vj_first(a, G) + w * 64;
    const uint64_t g = (uint64_t)G * a.nh + h, q = a.mz + (g * a.W + w) * 256, o = a.e + (g * a.W + w) * 8192;
    float s[16], s2[16];
    if (b >= p0 + 32) {
UNR     for (int t = 0; t < 16; ++t) s[t] = 0.f, s2[t] = 0.f;
        const uint32_t l = own(0); if (l < 32u) { vj_st<float>(q + l * 4u, kVjUnseen); vj_st<float>(q + 128 + l * 4u, 0.f); }
    } else {
        dots32<SP>(a, a.qh + g * 576 * 128, b, p0 + 32, s, s2);
    }
    typedef VjF4 __attribute__((aligned(4))) U; typedef __attribute__((address_space(1))) U* P; const bool seen = b < p0 + 32;
#pragma nounroll
    for (uint32_t t0 = 0; t0 < 32u; t0 += 16u) {                          // the two halves of 16 tokens one after the other, one piece of code
        if (seen) { turn<0>(s); const uint32_t pos = b + own(0);
UNR     for (int t = 0; t < 16; ++t) {
            const uint32_t tok = p0 + t0 + t; const float v = pos <= tok && (a.sparse || pos + 512 > tok) ? s[t] * (1.f / 16.f) : kVjUnseen;
            const float mt = wmax(v), et = v > kVjUnseen ? expf(v - mt) : 0.f, zt = wsum(et); s[t] = et;
            if (own(0) == 0) { vj_st<float>(q + 4 * (t0 + t), mt); vj_st<float>(q + 128 + 4 * (t0 + t), zt); }
        } }
        const uint32_t v = own(0) * 128u;
UNR     for (int t = 0; t < 16; t += 4) *reinterpret_cast<P>(o + t0 * 4 + v + 4 * t) = VjF4{s[t], s[t + 1], s[t + 2], s[t + 3]};
UNR     for (int t = 0; t < 16; ++t) s[t] = s2[t];
    }
    uint32_t n = 0; auto* cnt = (__attribute__((address_space(1))) uint32_t*)a.count + g; __syncthreads();
    if (own(0) == 0) n = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    n = __builtin_amdgcn_readfirstlane(n); if (n != a.W) return;                       // the last wave of the head joins
    vj_score_join(a); if (own(0) == 0) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
template <int SP> VJ_FI void score(const VjHy41PreScoreArgs& a) {
    const uint32_t by = blockIdx.y, G = by >> 1, half = by & 1u, h = blockIdx.x / a.W, w = blockIdx.x - h * a.W, p0 = a.pos + G * 32, b = vj_first(a, G) + w * 64;
    const uint64_t g = (uint64_t)G * a.nh + h, q = a.mz + (g * a.W + w) * 256 + half * 64, o = a.e + (g * a.W + w) * 8192 + half * 64;
    float s[16];
    if (b >= p0 + 32) {
UNR     for (int t = 0; t < 16; ++t) { s[t] = 0.f; if (own(0) == 0) { vj_st<float>(q + 4 * t, kVjUnseen); vj_st<float>(q + 128 + 4 * t, 0.f); } }
    } else {
        dots<SP>(a, a.qh + g * 576 * 128 + half * 64, b, p0 + 32, s); const uint32_t pos = b + own(0);
UNR     for (int t = 0; t < 16; ++t) {
            const uint32_t tok = p0 + half * 16 + t; const float v = pos <= tok && (a.sparse || pos + 512 > tok) ? s[t] * (1.f / 16.f) : kVjUnseen;
            const float mt = wmax(v), et = v > kVjUnseen ? expf(v - mt) : 0.f, zt = wsum(et); s[t] = et;
            if (own(0) == 0) { vj_st<float>(q + 4 * t, mt); vj_st<float>(q + 128 + 4 * t, zt); }
        }
    }
    { const uint32_t v = own(0) * 128u; typedef VjF4 __attribute__((aligned(4))) U;
UNR for (int t = 0; t < 16; t += 4) *reinterpret_cast<__attribute__((address_space(1))) U*>(o + v + 4 * t) = VjF4{s[t], s[t + 1], s[t + 2], s[t + 3]}; }
    uint32_t n = 0; auto* cnt = (__attribute__((address_space(1))) uint32_t*)a.count + g; __syncthreads();
    if (own(0) == 0) n = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    n = __builtin_amdgcn_readfirstlane(n); if (n != 2u * a.W) return;                  // the last wave of the head joins, both halves
    // today's code for the join takes the group from blockIdx.y, which counts halves here: its buffers start earlier by the difference
    const uint64_t back = (uint64_t)(by - G) * a.nh * a.W; vj_score_join(VjHy41PreScoreArgs{a.qh, a.cache, a.sinks, a.e, a.mz - back * 256, a.f - back * 128, a.count, a.pos, a.nh, a.W, a.sparse});
    if (own(0) == 0) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
}  // namespace vj_attend
#define VJ_ATTEND_WAVE __attribute__((amdgpu_flat_work_group_size(64, 64), amdgpu_num_vgpr(84)))
extern "C" __global__ VJ_ATTEND_WAVE void vj_hy41_pre_attend_window(VjHy41PreScoreArgs a) { vj_attend::score<0>(a); }
extern "C" __global__ VJ_ATTEND_WAVE void vj_hy41_pre_attend_sparse(VjHy41PreScoreArgs a) { vj_attend::score<1>(a); }
extern "C" __global__ VJ_ATTEND_WAVE void vj_hy41_pre_attend_window32(VjHy41PreScoreArgs a) { vj_attend::score32<0>(a); }
#undef UNR
#undef BAR
#endif
