// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash, routed experts gate and up for the k = 1..4 rows of a verify step: vj_hy41_gu_s64_rows.hip in the form "once" (switch @once, kernels
// vj_hy41_gu_s64_rows_*_o). The same arguments, products, order of additions and bits; what is different and why:
//  - Every weight is read and decoded once, also for three and four served rows (two passes before: 42.6 MB from card memory for 35.1 MB of weights).
//  - One task (64 rows x 256 columns of gate and up of one expert) a group, the card hands them out. 960 groups shared 48 D tasks in fixed steps, some had one
//    more than the others, and the launch ended half empty. No barrier in a loop any more, and one scalar word decides who leaves before the first one.
//  - One and two rows: two steps a turn, no copies of the weights asked for ahead; the first product of a sum adds to a zero in the instruction.
//  Tried and left out: 27 to 35 registers by making the lane number again (7 to 9 waves a SIMD). Simulator: nothing gained, 1 to 2 us lost in IQ3_S and IQ4_XS.
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "core/ggml_iq_tables.hpp"
#include "ops/kernels/hy41/vj_hy41_gu_s64_rows_abi.hpp"

#ifndef VJ_HY_FMT
#define VJ_HY_FMT 23
#endif
#ifndef VJ_HY_GFMT
#define VJ_HY_GFMT VJ_HY_FMT
#endif
#ifndef VJ_HY_UFMT
#define VJ_HY_UFMT VJ_HY_GFMT
#endif
#ifndef VJ_HY_VGPR
#define VJ_HY_VGPR 48
#endif
#ifndef VJ_HY_OVERLAP_U
#define VJ_HY_OVERLAP_U 1
#endif
#ifndef VJ_HY_NAME
#define VJ_HY_NAME vj_hy41_gu_s64_rows_23
#endif

#ifdef HY41_EMU
#include <atomic>
#include <cmath>
#include <cstring>
#endif

namespace {
using namespace vegajet::hy41;
using namespace vegajet::hy41::simd;

constexpr uint32_t kGFmt = VJ_HY_GFMT;
constexpr uint32_t kUFmt = VJ_HY_UFMT;
constexpr bool kMixed = (kGFmt != kUFmt);
constexpr uint32_t kThreads = 128u;
constexpr uint32_t kChunks = 6u;
constexpr uint32_t kRsrcFlags = 0x27facu;

constexpr uint32_t f16_of(int v) {
    if (v == 0) return 0u;
    const uint32_t s = v < 0 ? 0x8000u : 0u;
    uint32_t m = v < 0 ? uint32_t(-v) : uint32_t(v), e = 0u;
    while ((m >> e) > 1u) ++e;
    return s | (e + 15u) << 10 | ((m << (10u - e)) & 0x3ffu);
}

#ifdef HY41_EMU
using CPtrF = const float*;
using CPtr32 = const uint32_t*;
inline uint32_t wave_uniform(uint32_t x) { return uint32_t(::emu::wave_exchange(x)[0]); }
inline uint32_t soff(uint32_t v) { return v; }
inline void fence_l2_release() { std::atomic_thread_fence(std::memory_order_release); }
inline uint32_t atomic_add_rel(uint32_t* p, uint32_t v) { return __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL); }
inline void atomic_store_rel(uint32_t* p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
inline uint32_t v_bfi(uint32_t m, uint32_t a, uint32_t b) { return (m & a) | (~m & b); }
inline void fma_mix2(uint32_t w, float sx0, float sx1, float& acc) {
    acc = fmaf(half(w), sx0, acc);
    acc = fmaf(half(w >> 16), sx1, acc);
}
inline void fma_mix2_first(uint32_t w, float sx0, float sx1, float& acc) { acc = 0.f; fma_mix2(w, sx0, sx1, acc); }
inline void sched_bar() {}
inline float swizzle_xor4(float v) { return row_get<16u>(v, int((::emu::g_cur % 16u) ^ 4u)); }
inline float swizzle_xor8(float v) { return row_get<16u>(v, int((::emu::g_cur % 16u) ^ 8u)); }
inline uint64_t wave_ballot(bool pred) {
    auto arr = ::emu::wave_exchange(pred ? 1u : 0u);
    uint64_t m = 0ull;
    for (uint32_t i = 0; i < 64u; ++i) if (arr[i]) m |= (1ull << i);
    return m;
}
struct BufRsrc { const uint8_t* p; };
inline BufRsrc make_rsrc(uint64_t base, uint32_t) { return {reinterpret_cast<const uint8_t*>(base)}; }
inline uint32_t rbuf_b32(BufRsrc r, uint32_t voff, uint32_t so) { uint32_t v; std::memcpy(&v, r.p + voff + so, 4); return v; }
inline uint32_t rbuf_b32_glc(BufRsrc r, uint32_t voff, uint32_t so) {
    std::atomic_thread_fence(std::memory_order_acquire);
    uint32_t v; std::memcpy(&v, r.p + voff + so, 4); return v;
}
inline uint16_t rbuf_b16(BufRsrc r, uint32_t voff, uint32_t so) { uint16_t v; std::memcpy(&v, r.p + voff + so, 2); return v; }
struct F8 { float v[8]; float operator[](int i) const { return v[i]; } };
struct F16 { float v[16]; float operator[](int i) const { return v[i]; } };
inline F8 load_f8(CPtrF p) { F8 r; std::memcpy(r.v, p, sizeof(r.v)); return r; }
inline F16 load_f16(CPtrF p) { F16 r; std::memcpy(r.v, p, sizeof(r.v)); return r; }
#else
using CPtrF = const float __attribute__((address_space(4)))*;
using CPtr32 = const uint32_t __attribute__((address_space(4)))*;
__device__ __forceinline__ uint32_t wave_uniform(uint32_t x) { return __builtin_amdgcn_readfirstlane(x); }
__device__ __forceinline__ uint32_t soff(uint32_t v) { asm volatile("" : "+s"(v)); return v; }
__device__ __forceinline__ void fence_l2_release() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
__device__ __forceinline__ uint32_t atomic_add_rel(G<uint32_t> p, uint32_t v) {
    return __hip_atomic_fetch_add((uint32_t*)p, v, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ void atomic_store_rel(G<uint32_t> p, uint32_t v) {
    __hip_atomic_store((uint32_t*)p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
}
__device__ __forceinline__ uint32_t v_bfi(uint32_t m, uint32_t a, uint32_t b) {
    uint32_t out;
    asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(out) : "s"(m), "v"(a), "v"(b));
    return out;
}
__device__ __forceinline__ void fma_mix2(uint32_t w, float sx0, float sx1, float& acc) {
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "+v"(acc) : "v"(w), "s"(sx0));
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(acc) : "v"(w), "s"(sx1));
}
// The first two products of a sum: the same instruction, the zero stands in it instead of in a register.
__device__ __forceinline__ void fma_mix2_first(uint32_t w, float sx0, float sx1, float& acc) {
    asm("v_fma_mix_f32 %0, %1, %2, 0 op_sel:[0,0,0] op_sel_hi:[1,0,0]" : "=v"(acc) : "v"(w), "s"(sx0));
    asm("v_fma_mix_f32 %0, %1, %2, %0 op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "+v"(acc) : "v"(w), "s"(sx1));
}
__device__ __forceinline__ void sched_bar() { __builtin_amdgcn_sched_barrier(0); }
__device__ __forceinline__ float swizzle_xor4(float v) { return flt(__builtin_amdgcn_ds_swizzle(bits(v), 0x101f)); }
__device__ __forceinline__ float swizzle_xor8(float v) { return flt(__builtin_amdgcn_ds_swizzle(bits(v), 0x201f)); }
__device__ __forceinline__ uint64_t wave_ballot(bool pred) { return __ballot(pred); }
using BufRsrc = __amdgpu_buffer_rsrc_t;
__device__ __forceinline__ BufRsrc make_rsrc(uint64_t base, uint32_t bytes) {
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(base), 0, bytes, kRsrcFlags);
}
__device__ __forceinline__ uint32_t rbuf_b32(BufRsrc r, uint32_t voff, uint32_t so) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, voff, so, 0);
}
__device__ __forceinline__ uint32_t rbuf_b32_glc(BufRsrc r, uint32_t voff, uint32_t so) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, voff, so, 1);
}
__device__ __forceinline__ uint16_t rbuf_b16(BufRsrc r, uint32_t voff, uint32_t so) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, voff, so, 0);
}
typedef float F8 __attribute__((ext_vector_type(8), aligned(4)));
typedef float F16 __attribute__((ext_vector_type(16), aligned(4)));
__device__ __forceinline__ F8 load_f8(CPtrF p) {
    return *reinterpret_cast<const F8 __attribute__((address_space(4)))*>(p);
}
__device__ __forceinline__ F16 load_f16(CPtrF p) {
    return *reinterpret_cast<const F16 __attribute__((address_space(4)))*>(p);
}
#endif

__device__ __forceinline__ uint32_t parity_sign_mask(uint32_t s7) {
#ifdef HY41_EMU
    const uint32_t s8 = s7 | ((__builtin_popcount(s7) & 1u) << 7);
    return (s8 << 9) | (s8 << 24);
#else
    uint32_t p, hi, m;
    asm("v_bcnt_u32_b32 %0, %1, 0" : "=v"(p) : "v"(s7));
    asm("v_lshlrev_b32 %0, 24, %1" : "=v"(hi) : "v"(s7));
    asm("v_lshl_or_b32 %0, %1, 31, %2" : "=v"(hi) : "v"(p), "v"(hi));
    asm("v_lshl_or_b32 %0, %1, 9, %2" : "=v"(m) : "v"(s7), "v"(hi));
    return m;
#endif
}


template <uint32_t F> constexpr uint32_t tab_words() {
    return F == 23u ? 256u : F == 21u ? 1024u : F == 22u ? 688u : F == 16u ? 1024u : F == 18u ? 512u : 0u;
}
template <uint32_t F> struct FmtTab { uint32_t w[tab_words<F>()]; };

template <uint32_t F> constexpr FmtTab<F> make_fmt_tab() {
    namespace t = vegajet::ggml_tables;
    FmtTab<F> tab{};
    if constexpr (F == 23u) {
        for (uint32_t i = 0; i < 256u; ++i)
            tab.w[i] = f16_of(t::kvalues_iq4nl[i & 15u]) | (f16_of(t::kvalues_iq4nl[i >> 4]) << 16);
    } else if constexpr (F == 21u) {
        for (uint32_t i = 0; i < 512u; ++i) {
            const uint32_t g = t::iq3s_grid[i];
            tab.w[2u * i]      = f16_of(int(g & 255u))         | (f16_of(int((g >> 8)  & 255u)) << 16);
            tab.w[2u * i + 1u] = f16_of(int((g >> 16) & 255u)) | (f16_of(int((g >> 24) & 255u)) << 16);
        }
    } else if constexpr (F == 22u) {
        uint32_t dict[82][2]{};
        uint32_t n = 0u;
        for (uint32_t i = 0; i < 1024u; ++i) {
            const uint64_t g = t::iq2s_grid[i];
            for (uint32_t j = 0; j < 2u; ++j) {
                const uint32_t half_g = uint32_t(g >> (32u * j));
                const uint32_t tup[2] = {
                    f16_of(int(half_g & 255u))         | (f16_of(int((half_g >> 8)  & 255u)) << 16),
                    f16_of(int((half_g >> 16) & 255u)) | (f16_of(int((half_g >> 24) & 255u)) << 16),
                };
                uint32_t id = 0u;
                while (id < n && (dict[id][0] != tup[0] || dict[id][1] != tup[1])) ++id;
                if (id == n) { dict[n][0] = tup[0]; dict[n][1] = tup[1]; ++n; }
                tab.w[i / 2u] |= id << (16u * (i % 2u) + 8u * j);
                tab.w[512u + 2u * id] = tup[0];
                tab.w[513u + 2u * id] = tup[1];
            }
        }
    } else if constexpr (F == 16u) {
        for (uint32_t i = 0; i < 256u; ++i) {
            const uint64_t g = t::iq2xxs_grid[i];
            tab.w[2u * i]             = f16_of(int(g & 255u))         | (f16_of(int((g >> 8)  & 255u)) << 16);
            tab.w[2u * i + 1u]        = f16_of(int((g >> 16) & 255u)) | (f16_of(int((g >> 24) & 255u)) << 16);
            tab.w[512u + 2u * i]      = f16_of(int((g >> 32) & 255u)) | (f16_of(int((g >> 40) & 255u)) << 16);
            tab.w[512u + 2u * i + 1u] = f16_of(int((g >> 48) & 255u)) | (f16_of(int((g >> 56) & 255u)) << 16);
        }
    } else if constexpr (F == 18u) {
        for (uint32_t i = 0; i < 256u; ++i) {
            const uint32_t g = t::iq3xxs_grid[i];
            tab.w[2u * i]      = f16_of(int(g & 255u))         | (f16_of(int((g >> 8)  & 255u)) << 16);
            tab.w[2u * i + 1u] = f16_of(int((g >> 16) & 255u)) | (f16_of(int((g >> 24) & 255u)) << 16);
        }
    }
    return tab;
}

constexpr uint32_t kGTabWords = tab_words<kGFmt>();
constexpr uint32_t kUTabWords = kMixed ? tab_words<kUFmt>() : 0u;
constexpr uint32_t kTotalTabWords = kGTabWords + kUTabWords;
constexpr uint32_t kTotalTabQuads = kTotalTabWords / 4u;

struct alignas(16) AllTab { uint32_t w[kTotalTabWords]; };
constexpr AllTab make_all_tab() {
    AllTab a{};
    const auto tg = make_fmt_tab<kGFmt>();
    for (uint32_t i = 0; i < kGTabWords; ++i) a.w[i] = tg.w[i];
    if constexpr (kMixed) {
        const auto tu = make_fmt_tab<kUFmt>();
        for (uint32_t i = 0; i < kUTabWords; ++i) a.w[kGTabWords + i] = tu.w[i];
    }
    return a;
}
alignas(16) __constant__ constexpr AllTab kAllTab = make_all_tab();

struct alignas(16) Shared {
    uint32_t tab[kTotalTabWords];
};

// Apply 8 decoded signed weight pairs w[0..7] against F16 x (16 weights) into acc.
__device__ __forceinline__ void mac16(const uint32_t (&w)[8], const F16& x, float& acc) {
    fma_mix2(w[0], x[0],  x[1],  acc);
    fma_mix2(w[1], x[2],  x[3],  acc);
    fma_mix2(w[2], x[4],  x[5],  acc);
    fma_mix2(w[3], x[6],  x[7],  acc);
    fma_mix2(w[4], x[8],  x[9],  acc);
    fma_mix2(w[5], x[10], x[11], acc);
    fma_mix2(w[6], x[12], x[13], acc);
    fma_mix2(w[7], x[14], x[15], acc);
}

// Apply 8 decoded IQ4_XS signed weight pairs w[0..7] against split (xl[0..7], xh[0..7]) into acc.
__device__ __forceinline__ void mac16_iq4(const uint32_t (&w)[8], const F8& xl, const F8& xh, float& acc) {
    fma_mix2(w[0], xl[0], xh[0], acc);
    fma_mix2(w[1], xl[1], xh[1], acc);
    fma_mix2(w[2], xl[2], xh[2], acc);
    fma_mix2(w[3], xl[3], xh[3], acc);
    fma_mix2(w[4], xl[4], xh[4], acc);
    fma_mix2(w[5], xl[5], xh[5], acc);
    fma_mix2(w[6], xl[6], xh[6], acc);
    fma_mix2(w[7], xl[7], xh[7], acc);
}

// Single-pass superblock decoder + multi-row FMA for P in {1, 2, 4} served rows.
// Decodes every weight superblock ONCE into 8 signed 16-bit pairs w[0..7] per half-group,
// then runs double-buffered scalar s_load_dwordx16 FMA across all P served rows.
// Bit-identical per row to GuS64 v4b (vj_hy41_gu_s64.hip).
// Inputs of the served rows: pointers, or for three and four rows what they are made of.
template <uint32_t P, bool = (P > 2u)> struct RowPtrs { CPtrF p[P]; __device__ __forceinline__ CPtrF operator[](uint32_t j) const { return p[j]; } };
template <uint32_t P> struct RowPtrs<P, true> {
    uint64_t base; uint32_t pos, step;
    __device__ __forceinline__ CPtrF operator[](uint32_t j) const {
        uint32_t q = pos;
#ifndef HY41_EMU
        asm volatile("" : "+s"(q));
#endif
        return reinterpret_cast<CPtrF>(base + ((q >> (8u * j)) & 3u) * step);
    }
};

template <uint32_t F, uint32_t P>
__device__ __forceinline__ void decode_sb_p(BufRsrc r, const RowPtrs<P>& u_sb,
                                            uint32_t voff4, uint32_t voff2, Lds tab,
                                            float (&out)[P]) {
    constexpr float kFmtMult = (F == 18u) ? 0.5f : (F == 16u || F == 22u) ? 0.25f : 1.0f;
    float sb_acc[P];
#pragma unroll
    for (uint32_t j = 0; j < P; ++j) sb_acc[j] = 0.f;
    uint16_t dh = 0u;

    if constexpr (F == 23u) {
        struct Q4 { uint32_t c0, c1, c2, c3; };
        auto fetch = [&](uint32_t gg, Q4& q) {
            const uint32_t s0 = soff(512u + gg * 1024u);
            q.c0 = rbuf_b32(r, voff4 + 0u,   s0);
            q.c1 = rbuf_b32(r, voff4 + 256u, s0);
            q.c2 = rbuf_b32(r, voff4 + 512u, s0);
            q.c3 = rbuf_b32(r, voff4 + 768u, s0);
        };
        Q4 cur;
        fetch(0u, cur);
        const uint16_t sh16 = rbuf_b16(r, voff2, soff(128u));
        const uint32_t sl_u = rbuf_b32(r, voff4, soff(256u));
        const uint32_t two = 2u;
        F8 xl_cur = load_f8(u_sb[0] + 0u);
        F8 xh_cur = load_f8(u_sb[0] + 16u);
        auto step_g = [&](uint32_t g, bool has_next) {
            Q4 nxt{};
            if (has_next) fetch(g + 1u, nxt);
            else dh = rbuf_b16(r, voff2, soff(0u));
            sched_bar();
            float sub[P];
#pragma unroll
            for (uint32_t j = 0; j < P; ++j) sub[j] = 0.f;
            uint32_t w[8], uw[8];
            w[0] = lds_at<uint32_t>(tab, byte_shl<0>(cur.c0, two));
            w[1] = lds_at<uint32_t>(tab, byte_shl<1>(cur.c0, two));
            w[2] = lds_at<uint32_t>(tab, byte_shl<2>(cur.c0, two));
            w[3] = lds_at<uint32_t>(tab, byte_shl<3>(cur.c0, two));
            w[4] = lds_at<uint32_t>(tab, byte_shl<0>(cur.c1, two));
            w[5] = lds_at<uint32_t>(tab, byte_shl<1>(cur.c1, two));
            w[6] = lds_at<uint32_t>(tab, byte_shl<2>(cur.c1, two));
            w[7] = lds_at<uint32_t>(tab, byte_shl<3>(cur.c1, two));
            sched_bar();
            // First half (weights 0..7 and 16..23) across P rows
#pragma unroll
            for (uint32_t j = 0; j < P; ++j) {
                fma_mix2_first(w[0], xl_cur[0], xh_cur[0], sub[j]);
                sched_bar();
                const F8 xl_nxt = (j + 1u < P) ? load_f8(u_sb[j + 1u] + g * 32u + 0u) : load_f8(u_sb[0] + g * 32u + 8u);
                const F8 xh_nxt = (j + 1u < P) ? load_f8(u_sb[j + 1u] + g * 32u + 16u) : load_f8(u_sb[0] + g * 32u + 24u);
                if constexpr (VJ_HY_OVERLAP_U && P <= 2u) {
                    if (j + 1u == P) {
                        uw[0] = lds_at<uint32_t>(tab, byte_shl<0>(cur.c2, two));
                        uw[1] = lds_at<uint32_t>(tab, byte_shl<1>(cur.c2, two));
                        uw[2] = lds_at<uint32_t>(tab, byte_shl<2>(cur.c2, two));
                        uw[3] = lds_at<uint32_t>(tab, byte_shl<3>(cur.c2, two));
                        uw[4] = lds_at<uint32_t>(tab, byte_shl<0>(cur.c3, two));
                        uw[5] = lds_at<uint32_t>(tab, byte_shl<1>(cur.c3, two));
                        uw[6] = lds_at<uint32_t>(tab, byte_shl<2>(cur.c3, two));
                        uw[7] = lds_at<uint32_t>(tab, byte_shl<3>(cur.c3, two));
                    }
                }
                sched_bar();
                fma_mix2(w[1], xl_cur[1], xh_cur[1], sub[j]);
                fma_mix2(w[2], xl_cur[2], xh_cur[2], sub[j]);
                fma_mix2(w[3], xl_cur[3], xh_cur[3], sub[j]);
                fma_mix2(w[4], xl_cur[4], xh_cur[4], sub[j]);
                fma_mix2(w[5], xl_cur[5], xh_cur[5], sub[j]);
                fma_mix2(w[6], xl_cur[6], xh_cur[6], sub[j]);
                fma_mix2(w[7], xl_cur[7], xh_cur[7], sub[j]);
                xl_cur = xl_nxt;
                xh_cur = xh_nxt;
            }
            if constexpr (!(VJ_HY_OVERLAP_U && P <= 2u)) {
                sched_bar();
                uw[0] = lds_at<uint32_t>(tab, byte_shl<0>(cur.c2, two));
                uw[1] = lds_at<uint32_t>(tab, byte_shl<1>(cur.c2, two));
                uw[2] = lds_at<uint32_t>(tab, byte_shl<2>(cur.c2, two));
                uw[3] = lds_at<uint32_t>(tab, byte_shl<3>(cur.c2, two));
                uw[4] = lds_at<uint32_t>(tab, byte_shl<0>(cur.c3, two));
                uw[5] = lds_at<uint32_t>(tab, byte_shl<1>(cur.c3, two));
                uw[6] = lds_at<uint32_t>(tab, byte_shl<2>(cur.c3, two));
                uw[7] = lds_at<uint32_t>(tab, byte_shl<3>(cur.c3, two));
            }
            sched_bar();
            // Second half (weights 8..15 and 24..31) across P rows
#pragma unroll
            for (uint32_t j = 0; j < P; ++j) {
                fma_mix2(uw[0], xl_cur[0], xh_cur[0], sub[j]);
                sched_bar();
                F8 xl_nxt = xl_cur, xh_nxt = xh_cur;
                if (j + 1u < P) {
                    xl_nxt = load_f8(u_sb[j + 1u] + g * 32u + 8u);
                    xh_nxt = load_f8(u_sb[j + 1u] + g * 32u + 24u);
                } else if (has_next) {
                    xl_nxt = load_f8(u_sb[0] + (g + 1u) * 32u + 0u);
                    xh_nxt = load_f8(u_sb[0] + (g + 1u) * 32u + 16u);
                }
                sched_bar();
                fma_mix2(uw[1], xl_cur[1], xh_cur[1], sub[j]);
                fma_mix2(uw[2], xl_cur[2], xh_cur[2], sub[j]);
                fma_mix2(uw[3], xl_cur[3], xh_cur[3], sub[j]);
                fma_mix2(uw[4], xl_cur[4], xh_cur[4], sub[j]);
                fma_mix2(uw[5], xl_cur[5], xh_cur[5], sub[j]);
                fma_mix2(uw[6], xl_cur[6], xh_cur[6], sub[j]);
                fma_mix2(uw[7], xl_cur[7], xh_cur[7], sub[j]);
                xl_cur = xl_nxt;
                xh_cur = xh_nxt;
            }
            const uint32_t ls = ((sl_u >> (4u * g)) & 15u) | (((uint32_t(sh16) >> (2u * g)) & 3u) << 4);
            const float sc = static_cast<float>(static_cast<int>(ls) - 32);
#pragma unroll
            for (uint32_t j = 0; j < P; ++j) sb_acc[j] = fmaf(sc, sub[j], sb_acc[j]);
            if (has_next) cur = nxt;
        };
        // One and two rows: two steps a turn, so that the weights asked for ahead need not be copied to the registers of the present ones.
        uint32_t g_from = 0u;
        if constexpr (!kMixed && P <= 2u) {
#pragma nounroll
            for (; g_from < 6u; g_from += 2u) { step_g(g_from, true); step_g(g_from + 1u, true); }
        }
#pragma nounroll
        for (uint32_t g = g_from; g < 7u; ++g) step_g(g, true);
        step_g(7u, false);

    } else if constexpr (F == 21u) {
        struct Q3 { uint32_t q0, q1, sg; };
        auto fetch = [&](uint32_t gg, Q3& q) {
            const uint32_t s0 = soff(896u + gg * 768u);
            q.q0 = rbuf_b32(r, voff4 + 0u,   s0);
            q.q1 = rbuf_b32(r, voff4 + 256u, s0);
            q.sg = rbuf_b32(r, voff4 + 512u, s0);
        };
        const uint32_t qh0  = rbuf_b32(r, voff4, soff(384u));
        Q3 cur;
        fetch(0u, cur);
        const uint32_t qh1  = rbuf_b32(r, voff4, soff(640u));
        const uint32_t sc_u = rbuf_b32(r, voff4, soff(128u));
        constexpr uint32_t kMagMask = 0x7fff7fffu;
        const uint32_t three = 3u;
        F16 x_cur = load_f16(u_sb[0] + 0u);
        auto step_g = [&](uint32_t g, bool has_next) {
            Q3 nxt{};
            if (has_next) fetch(g + 1u, nxt);
            else dh = rbuf_b16(r, voff2, soff(0u));
            sched_bar();
            const uint32_t qhb = (((g < 4u) ? qh0 : qh1) >> (8u * (g & 3u))) & 255u;
            float sub[P];
#pragma unroll
            for (uint32_t j = 0; j < P; ++j) sub[j] = 0.f;
            const uint64_t t0 = lds_at<uint64_t>(tab, byte_shl<0>(cur.q0, three) | ((qhb << 11) & 0x800u));
            const uint64_t t1 = lds_at<uint64_t>(tab, byte_shl<1>(cur.q0, three) | ((qhb << 10) & 0x800u));
            const uint64_t t2 = lds_at<uint64_t>(tab, byte_shl<2>(cur.q0, three) | ((qhb << 9)  & 0x800u));
            const uint64_t t3 = lds_at<uint64_t>(tab, byte_shl<3>(cur.q0, three) | ((qhb << 8)  & 0x800u));
            sched_bar();
            uint32_t w[8];
            w[0] = v_bfi(kMagMask, uint32_t(t0),       cur.sg);
            fma_mix2_first(w[0], x_cur[0], x_cur[1], sub[0]);
            sched_bar();
            F16 x_nxt = (P > 1u) ? load_f16(u_sb[1u < P ? 1u : 0u] + g * 32u + 0u) : load_f16(u_sb[0] + g * 32u + 16u);
            uint64_t u0, u1, u2, u3;
            if constexpr (VJ_HY_OVERLAP_U && P == 1u) {
                const uint32_t qh_hi = qhb >> 4;
                u0 = lds_at<uint64_t>(tab, byte_shl<0>(cur.q1, three) | ((qh_hi << 11) & 0x800u));
                u1 = lds_at<uint64_t>(tab, byte_shl<1>(cur.q1, three) | ((qh_hi << 10) & 0x800u));
                u2 = lds_at<uint64_t>(tab, byte_shl<2>(cur.q1, three) | ((qh_hi << 9)  & 0x800u));
                u3 = lds_at<uint64_t>(tab, byte_shl<3>(cur.q1, three) | ((qh_hi << 8)  & 0x800u));
            }
            sched_bar();
            w[1] = v_bfi(kMagMask, uint32_t(t0 >> 32), cur.sg << 1u); fma_mix2(w[1], x_cur[2],  x_cur[3],  sub[0]);
            w[2] = v_bfi(kMagMask, uint32_t(t1),       cur.sg << 2u); fma_mix2(w[2], x_cur[4],  x_cur[5],  sub[0]);
            w[3] = v_bfi(kMagMask, uint32_t(t1 >> 32), cur.sg << 3u); fma_mix2(w[3], x_cur[6],  x_cur[7],  sub[0]);
            w[4] = v_bfi(kMagMask, uint32_t(t2),       cur.sg << 4u); fma_mix2(w[4], x_cur[8],  x_cur[9],  sub[0]);
            w[5] = v_bfi(kMagMask, uint32_t(t2 >> 32), cur.sg << 5u); fma_mix2(w[5], x_cur[10], x_cur[11], sub[0]);
            w[6] = v_bfi(kMagMask, uint32_t(t3),       cur.sg << 6u); fma_mix2(w[6], x_cur[12], x_cur[13], sub[0]);
            w[7] = v_bfi(kMagMask, uint32_t(t3 >> 32), cur.sg << 7u); fma_mix2(w[7], x_cur[14], x_cur[15], sub[0]);
            x_cur = x_nxt;
#pragma unroll
            for (uint32_t j = 1u; j < P; ++j) {
                fma_mix2_first(w[0], x_cur[0], x_cur[1], sub[j]);
                sched_bar();
                x_nxt = (j + 1u < P) ? load_f16(u_sb[j + 1u] + g * 32u + 0u) : load_f16(u_sb[0] + g * 32u + 16u);
                if constexpr (VJ_HY_OVERLAP_U && P <= 2u) {
                    if (j + 1u == P) {
                        const uint32_t qh_hi = qhb >> 4;
                        u0 = lds_at<uint64_t>(tab, byte_shl<0>(cur.q1, three) | ((qh_hi << 11) & 0x800u));
                        u1 = lds_at<uint64_t>(tab, byte_shl<1>(cur.q1, three) | ((qh_hi << 10) & 0x800u));
                        u2 = lds_at<uint64_t>(tab, byte_shl<2>(cur.q1, three) | ((qh_hi << 9)  & 0x800u));
                        u3 = lds_at<uint64_t>(tab, byte_shl<3>(cur.q1, three) | ((qh_hi << 8)  & 0x800u));
                    }
                }
                sched_bar();
                fma_mix2(w[1], x_cur[2],  x_cur[3],  sub[j]);
                fma_mix2(w[2], x_cur[4],  x_cur[5],  sub[j]);
                fma_mix2(w[3], x_cur[6],  x_cur[7],  sub[j]);
                fma_mix2(w[4], x_cur[8],  x_cur[9],  sub[j]);
                fma_mix2(w[5], x_cur[10], x_cur[11], sub[j]);
                fma_mix2(w[6], x_cur[12], x_cur[13], sub[j]);
                fma_mix2(w[7], x_cur[14], x_cur[15], sub[j]);
                x_cur = x_nxt;
            }
            if constexpr (!(VJ_HY_OVERLAP_U && P <= 2u)) {
                sched_bar();
                const uint32_t qh_hi = qhb >> 4;
                u0 = lds_at<uint64_t>(tab, byte_shl<0>(cur.q1, three) | ((qh_hi << 11) & 0x800u));
                u1 = lds_at<uint64_t>(tab, byte_shl<1>(cur.q1, three) | ((qh_hi << 10) & 0x800u));
                u2 = lds_at<uint64_t>(tab, byte_shl<2>(cur.q1, three) | ((qh_hi << 9)  & 0x800u));
                u3 = lds_at<uint64_t>(tab, byte_shl<3>(cur.q1, three) | ((qh_hi << 8)  & 0x800u));
            }
            sched_bar();
            w[0] = v_bfi(kMagMask, uint32_t(u0),       cur.sg << 8u);
            fma_mix2(w[0], x_cur[0], x_cur[1], sub[0]);
            sched_bar();
            if constexpr (P > 1u) x_nxt = load_f16(u_sb[1u < P ? 1u : 0u] + g * 32u + 16u);
            else if (has_next) x_nxt = load_f16(u_sb[0] + (g + 1u) * 32u + 0u);
            sched_bar();
            w[1] = v_bfi(kMagMask, uint32_t(u0 >> 32), cur.sg << 9u);  fma_mix2(w[1], x_cur[2],  x_cur[3],  sub[0]);
            w[2] = v_bfi(kMagMask, uint32_t(u1),       cur.sg << 10u); fma_mix2(w[2], x_cur[4],  x_cur[5],  sub[0]);
            w[3] = v_bfi(kMagMask, uint32_t(u1 >> 32), cur.sg << 11u); fma_mix2(w[3], x_cur[6],  x_cur[7],  sub[0]);
            w[4] = v_bfi(kMagMask, uint32_t(u2),       cur.sg << 12u); fma_mix2(w[4], x_cur[8],  x_cur[9],  sub[0]);
            w[5] = v_bfi(kMagMask, uint32_t(u2 >> 32), cur.sg << 13u); fma_mix2(w[5], x_cur[10], x_cur[11], sub[0]);
            w[6] = v_bfi(kMagMask, uint32_t(u3),       cur.sg << 14u); fma_mix2(w[6], x_cur[12], x_cur[13], sub[0]);
            w[7] = v_bfi(kMagMask, uint32_t(u3 >> 32), cur.sg << 15u); fma_mix2(w[7], x_cur[14], x_cur[15], sub[0]);
            x_cur = x_nxt;
#pragma unroll
            for (uint32_t j = 1u; j < P; ++j) {
                fma_mix2(w[0], x_cur[0], x_cur[1], sub[j]);
                sched_bar();
                if (j + 1u < P) x_nxt = load_f16(u_sb[j + 1u] + g * 32u + 16u);
                else if (has_next) x_nxt = load_f16(u_sb[0] + (g + 1u) * 32u + 0u);
                sched_bar();
                fma_mix2(w[1], x_cur[2],  x_cur[3],  sub[j]);
                fma_mix2(w[2], x_cur[4],  x_cur[5],  sub[j]);
                fma_mix2(w[3], x_cur[6],  x_cur[7],  sub[j]);
                fma_mix2(w[4], x_cur[8],  x_cur[9],  sub[j]);
                fma_mix2(w[5], x_cur[10], x_cur[11], sub[j]);
                fma_mix2(w[6], x_cur[12], x_cur[13], sub[j]);
                fma_mix2(w[7], x_cur[14], x_cur[15], sub[j]);
                x_cur = x_nxt;
            }
            const float sc = static_cast<float>(2u * ((sc_u >> (4u * g)) & 15u) + 1u);
#pragma unroll
            for (uint32_t j = 0; j < P; ++j) sb_acc[j] = fmaf(sc, sub[j], sb_acc[j]);
            if (has_next) cur = nxt;
        };
        // One and two rows: two steps a turn, so that the weights asked for ahead need not be copied to the registers of the present ones.
        uint32_t g_from = 0u;
        if constexpr (!kMixed && P <= 2u) {
#pragma nounroll
            for (; g_from < 6u; g_from += 2u) { step_g(g_from, true); step_g(g_from + 1u, true); }
        }
#pragma nounroll
        for (uint32_t g = g_from; g < 7u; ++g) step_g(g, true);
        step_g(7u, false);

    } else if constexpr (F == 22u) {
        struct Q2S { uint32_t qs, sg; uint16_t qh; };
        auto fetch = [&](uint32_t gg, Q2S& q) {
            const uint32_t s0 = soff(128u + gg * 640u);
            q.qs = rbuf_b32(r, voff4 + 0u,   s0);
            q.sg = rbuf_b32(r, voff4 + 256u, s0);
            q.qh = rbuf_b16(r, voff2 + 512u, s0);
        };
        Q2S cur;
        fetch(0u, cur);
        constexpr uint32_t kMagMask = 0x7fff7fffu;
        const uint32_t one = 1u, three = 3u;
        const Lds tab_d = tab + 2048u;
        F16 x_cur = load_f16(u_sb[0] + 0u);
        auto step_g = [&](uint32_t g, bool has_next) {
            Q2S nxt{};
            if (has_next) fetch(g + 1u, nxt);
            else dh = rbuf_b16(r, voff2, soff(0u));
            sched_bar();
            const uint32_t ids0 = lds_at<uint16_t>(tab, byte_shl<0>(cur.qs, one) | ((uint32_t(cur.qh) << 9) & 0x600u));
            const uint32_t ids1 = lds_at<uint16_t>(tab, byte_shl<1>(cur.qs, one) | ((uint32_t(cur.qh) << 7) & 0x600u));
            const uint32_t ids2 = lds_at<uint16_t>(tab, byte_shl<2>(cur.qs, one) | ((uint32_t(cur.qh) << 5) & 0x600u));
            const uint32_t ids3 = lds_at<uint16_t>(tab, byte_shl<3>(cur.qs, one) | ((uint32_t(cur.qh) << 3) & 0x600u));
            sched_bar();
            const uint64_t t0 = lds_at<uint64_t>(tab_d, byte_shl<0>(ids0, three));
            const uint64_t t1 = lds_at<uint64_t>(tab_d, byte_shl<1>(ids0, three));
            const uint64_t t2 = lds_at<uint64_t>(tab_d, byte_shl<0>(ids1, three));
            const uint64_t t3 = lds_at<uint64_t>(tab_d, byte_shl<1>(ids1, three));
            sched_bar();
            float h0[P], h1[P];
#pragma unroll
            for (uint32_t j = 0; j < P; ++j) { h0[j] = 0.f; h1[j] = 0.f; }
            uint32_t w[8];
            w[0] = v_bfi(kMagMask, uint32_t(t0), cur.sg);
            fma_mix2_first(w[0], x_cur[0], x_cur[1], h0[0]);
            sched_bar();
            F16 x_nxt = (P > 1u) ? load_f16(u_sb[1u < P ? 1u : 0u] + g * 32u + 0u) : load_f16(u_sb[0] + g * 32u + 16u);
            uint64_t u0, u1, u2, u3;
            if constexpr (VJ_HY_OVERLAP_U && P == 1u) {
                u0 = lds_at<uint64_t>(tab_d, byte_shl<0>(ids2, three));
                u1 = lds_at<uint64_t>(tab_d, byte_shl<1>(ids2, three));
                u2 = lds_at<uint64_t>(tab_d, byte_shl<0>(ids3, three));
                u3 = lds_at<uint64_t>(tab_d, byte_shl<1>(ids3, three));
            }
            sched_bar();
            w[1] = v_bfi(kMagMask, uint32_t(t0 >> 32), cur.sg << 1u); fma_mix2(w[1], x_cur[2],  x_cur[3],  h0[0]);
            w[2] = v_bfi(kMagMask, uint32_t(t1),       cur.sg << 2u); fma_mix2(w[2], x_cur[4],  x_cur[5],  h0[0]);
            w[3] = v_bfi(kMagMask, uint32_t(t1 >> 32), cur.sg << 3u); fma_mix2(w[3], x_cur[6],  x_cur[7],  h0[0]);
            w[4] = v_bfi(kMagMask, uint32_t(t2),       cur.sg << 4u); fma_mix2(w[4], x_cur[8],  x_cur[9],  h0[0]);
            w[5] = v_bfi(kMagMask, uint32_t(t2 >> 32), cur.sg << 5u); fma_mix2(w[5], x_cur[10], x_cur[11], h0[0]);
            w[6] = v_bfi(kMagMask, uint32_t(t3),       cur.sg << 6u); fma_mix2(w[6], x_cur[12], x_cur[13], h0[0]);
            w[7] = v_bfi(kMagMask, uint32_t(t3 >> 32), cur.sg << 7u); fma_mix2(w[7], x_cur[14], x_cur[15], h0[0]);
            x_cur = x_nxt;
#pragma unroll
            for (uint32_t j = 1u; j < P; ++j) {
                fma_mix2_first(w[0], x_cur[0], x_cur[1], h0[j]);
                sched_bar();
                x_nxt = (j + 1u < P) ? load_f16(u_sb[j + 1u] + g * 32u + 0u) : load_f16(u_sb[0] + g * 32u + 16u);
                if constexpr (VJ_HY_OVERLAP_U && P <= 2u) {
                    if (j + 1u == P) {
                        u0 = lds_at<uint64_t>(tab_d, byte_shl<0>(ids2, three));
                        u1 = lds_at<uint64_t>(tab_d, byte_shl<1>(ids2, three));
                        u2 = lds_at<uint64_t>(tab_d, byte_shl<0>(ids3, three));
                        u3 = lds_at<uint64_t>(tab_d, byte_shl<1>(ids3, three));
                    }
                }
                sched_bar();
                fma_mix2(w[1], x_cur[2],  x_cur[3],  h0[j]);
                fma_mix2(w[2], x_cur[4],  x_cur[5],  h0[j]);
                fma_mix2(w[3], x_cur[6],  x_cur[7],  h0[j]);
                fma_mix2(w[4], x_cur[8],  x_cur[9],  h0[j]);
                fma_mix2(w[5], x_cur[10], x_cur[11], h0[j]);
                fma_mix2(w[6], x_cur[12], x_cur[13], h0[j]);
                fma_mix2(w[7], x_cur[14], x_cur[15], h0[j]);
                x_cur = x_nxt;
            }
            if constexpr (!(VJ_HY_OVERLAP_U && P <= 2u)) {
                sched_bar();
                u0 = lds_at<uint64_t>(tab_d, byte_shl<0>(ids2, three));
                u1 = lds_at<uint64_t>(tab_d, byte_shl<1>(ids2, three));
                u2 = lds_at<uint64_t>(tab_d, byte_shl<0>(ids3, three));
                u3 = lds_at<uint64_t>(tab_d, byte_shl<1>(ids3, three));
            }
            sched_bar();
            w[0] = v_bfi(kMagMask, uint32_t(u0), cur.sg << 8u);
            fma_mix2_first(w[0], x_cur[0], x_cur[1], h1[0]);
            sched_bar();
            if constexpr (P > 1u) x_nxt = load_f16(u_sb[1u < P ? 1u : 0u] + g * 32u + 16u);
            else if (has_next) x_nxt = load_f16(u_sb[0] + (g + 1u) * 32u + 0u);
            sched_bar();
            w[1] = v_bfi(kMagMask, uint32_t(u0 >> 32), cur.sg << 9u);  fma_mix2(w[1], x_cur[2],  x_cur[3],  h1[0]);
            w[2] = v_bfi(kMagMask, uint32_t(u1),       cur.sg << 10u); fma_mix2(w[2], x_cur[4],  x_cur[5],  h1[0]);
            w[3] = v_bfi(kMagMask, uint32_t(u1 >> 32), cur.sg << 11u); fma_mix2(w[3], x_cur[6],  x_cur[7],  h1[0]);
            w[4] = v_bfi(kMagMask, uint32_t(u2),       cur.sg << 12u); fma_mix2(w[4], x_cur[8],  x_cur[9],  h1[0]);
            w[5] = v_bfi(kMagMask, uint32_t(u2 >> 32), cur.sg << 13u); fma_mix2(w[5], x_cur[10], x_cur[11], h1[0]);
            w[6] = v_bfi(kMagMask, uint32_t(u3),       cur.sg << 14u); fma_mix2(w[6], x_cur[12], x_cur[13], h1[0]);
            w[7] = v_bfi(kMagMask, uint32_t(u3 >> 32), cur.sg << 15u); fma_mix2(w[7], x_cur[14], x_cur[15], h1[0]);
            x_cur = x_nxt;
#pragma unroll
            for (uint32_t j = 1u; j < P; ++j) {
                fma_mix2_first(w[0], x_cur[0], x_cur[1], h1[j]);
                sched_bar();
                if (j + 1u < P) x_nxt = load_f16(u_sb[j + 1u] + g * 32u + 16u);
                else if (has_next) x_nxt = load_f16(u_sb[0] + (g + 1u) * 32u + 0u);
                sched_bar();
                fma_mix2(w[1], x_cur[2],  x_cur[3],  h1[j]);
                fma_mix2(w[2], x_cur[4],  x_cur[5],  h1[j]);
                fma_mix2(w[3], x_cur[6],  x_cur[7],  h1[j]);
                fma_mix2(w[4], x_cur[8],  x_cur[9],  h1[j]);
                fma_mix2(w[5], x_cur[10], x_cur[11], h1[j]);
                fma_mix2(w[6], x_cur[12], x_cur[13], h1[j]);
                fma_mix2(w[7], x_cur[14], x_cur[15], h1[j]);
                x_cur = x_nxt;
            }
            const float s0 = static_cast<float>((cur.qh >> 8) & 15u) + 0.5f;
            const float s1 = static_cast<float>(cur.qh >> 12) + 0.5f;
#pragma unroll
            for (uint32_t j = 0; j < P; ++j) sb_acc[j] = fmaf(s0, h0[j], fmaf(s1, h1[j], sb_acc[j]));
            if (has_next) cur = nxt;
        };
        // One and two rows: two steps a turn, so that the weights asked for ahead need not be copied to the registers of the present ones.
        uint32_t g_from = 0u;
        if constexpr (!kMixed && P <= 2u) {
#pragma nounroll
            for (; g_from < 6u; g_from += 2u) { step_g(g_from, true); step_g(g_from + 1u, true); }
        }
#pragma nounroll
        for (uint32_t g = g_from; g < 7u; ++g) step_g(g, true);
        step_g(7u, false);

    } else if constexpr (F == 16u) {
        struct Q2X { uint32_t qs, aux; };
        auto fetch = [&](uint32_t gg, Q2X& q) {
            const uint32_t s0 = soff(128u + gg * 512u);
            q.qs  = rbuf_b32(r, voff4 + 0u,   s0);
            q.aux = rbuf_b32(r, voff4 + 256u, s0);
        };
        Q2X cur;
        fetch(0u, cur);
        constexpr uint32_t kMagMask = 0x7fff7fffu;
        const uint32_t three = 3u;
        const Lds tab_hi = tab + 2048u;
        F16 x_cur = load_f16(u_sb[0] + 0u);
        auto step_g = [&](uint32_t g, bool has_next) {
            Q2X nxt{};
            if (has_next) fetch(g + 1u, nxt);
            else dh = rbuf_b16(r, voff2, soff(0u));
            sched_bar();
            float sub[P];
#pragma unroll
            for (uint32_t j = 0; j < P; ++j) sub[j] = 0.f;
            const uint32_t o0 = byte_shl<0>(cur.qs, three), o1 = byte_shl<1>(cur.qs, three);
            const uint64_t t0 = lds_at<uint64_t>(tab, o0), t1 = lds_at<uint64_t>(tab_hi, o0);
            const uint64_t t2 = lds_at<uint64_t>(tab, o1), t3 = lds_at<uint64_t>(tab_hi, o1);
            const uint32_t sg0 = parity_sign_mask(cur.aux & 127u);
            const uint32_t sg1 = parity_sign_mask((cur.aux >> 7) & 127u);
            sched_bar();
            uint32_t w[8];
            w[0] = v_bfi(kMagMask, uint32_t(t0), sg0 << 6u);
            fma_mix2_first(w[0], x_cur[0], x_cur[1], sub[0]);
            sched_bar();
            F16 x_nxt = (P > 1u) ? load_f16(u_sb[1u < P ? 1u : 0u] + g * 32u + 0u) : load_f16(u_sb[0] + g * 32u + 16u);
            uint64_t u0, u1, u2, u3;
            if constexpr (VJ_HY_OVERLAP_U && P == 1u) {
                const uint32_t o2 = byte_shl<2>(cur.qs, three), o3 = byte_shl<3>(cur.qs, three);
                u0 = lds_at<uint64_t>(tab, o2); u1 = lds_at<uint64_t>(tab_hi, o2);
                u2 = lds_at<uint64_t>(tab, o3); u3 = lds_at<uint64_t>(tab_hi, o3);
            }
            sched_bar();
            w[1] = v_bfi(kMagMask, uint32_t(t0 >> 32), sg0 << 4u); fma_mix2(w[1], x_cur[2],  x_cur[3],  sub[0]);
            w[2] = v_bfi(kMagMask, uint32_t(t1),       sg0 << 2u); fma_mix2(w[2], x_cur[4],  x_cur[5],  sub[0]);
            w[3] = v_bfi(kMagMask, uint32_t(t1 >> 32), sg0);       fma_mix2(w[3], x_cur[6],  x_cur[7],  sub[0]);
            w[4] = v_bfi(kMagMask, uint32_t(t2),       sg1 << 6u); fma_mix2(w[4], x_cur[8],  x_cur[9],  sub[0]);
            w[5] = v_bfi(kMagMask, uint32_t(t2 >> 32), sg1 << 4u); fma_mix2(w[5], x_cur[10], x_cur[11], sub[0]);
            w[6] = v_bfi(kMagMask, uint32_t(t3),       sg1 << 2u); fma_mix2(w[6], x_cur[12], x_cur[13], sub[0]);
            w[7] = v_bfi(kMagMask, uint32_t(t3 >> 32), sg1);       fma_mix2(w[7], x_cur[14], x_cur[15], sub[0]);
            x_cur = x_nxt;
#pragma unroll
            for (uint32_t j = 1u; j < P; ++j) {
                fma_mix2_first(w[0], x_cur[0], x_cur[1], sub[j]);
                sched_bar();
                x_nxt = (j + 1u < P) ? load_f16(u_sb[j + 1u] + g * 32u + 0u) : load_f16(u_sb[0] + g * 32u + 16u);
                if constexpr (VJ_HY_OVERLAP_U && P <= 2u) {
                    if (j + 1u == P) {
                        const uint32_t o2 = byte_shl<2>(cur.qs, three), o3 = byte_shl<3>(cur.qs, three);
                        u0 = lds_at<uint64_t>(tab, o2); u1 = lds_at<uint64_t>(tab_hi, o2);
                        u2 = lds_at<uint64_t>(tab, o3); u3 = lds_at<uint64_t>(tab_hi, o3);
                    }
                }
                sched_bar();
                fma_mix2(w[1], x_cur[2],  x_cur[3],  sub[j]);
                fma_mix2(w[2], x_cur[4],  x_cur[5],  sub[j]);
                fma_mix2(w[3], x_cur[6],  x_cur[7],  sub[j]);
                fma_mix2(w[4], x_cur[8],  x_cur[9],  sub[j]);
                fma_mix2(w[5], x_cur[10], x_cur[11], sub[j]);
                fma_mix2(w[6], x_cur[12], x_cur[13], sub[j]);
                fma_mix2(w[7], x_cur[14], x_cur[15], sub[j]);
                x_cur = x_nxt;
            }
            if constexpr (!(VJ_HY_OVERLAP_U && P <= 2u)) {
                sched_bar();
                const uint32_t o2 = byte_shl<2>(cur.qs, three), o3 = byte_shl<3>(cur.qs, three);
                u0 = lds_at<uint64_t>(tab, o2); u1 = lds_at<uint64_t>(tab_hi, o2);
                u2 = lds_at<uint64_t>(tab, o3); u3 = lds_at<uint64_t>(tab_hi, o3);
            }
            const uint32_t sg2 = parity_sign_mask((cur.aux >> 14) & 127u);
            const uint32_t sg3 = parity_sign_mask((cur.aux >> 21) & 127u);
            sched_bar();
            w[0] = v_bfi(kMagMask, uint32_t(u0), sg2 << 6u);
            fma_mix2(w[0], x_cur[0], x_cur[1], sub[0]);
            sched_bar();
            if constexpr (P > 1u) x_nxt = load_f16(u_sb[1u < P ? 1u : 0u] + g * 32u + 16u);
            else if (has_next) x_nxt = load_f16(u_sb[0] + (g + 1u) * 32u + 0u);
            sched_bar();
            w[1] = v_bfi(kMagMask, uint32_t(u0 >> 32), sg2 << 4u); fma_mix2(w[1], x_cur[2],  x_cur[3],  sub[0]);
            w[2] = v_bfi(kMagMask, uint32_t(u1),       sg2 << 2u); fma_mix2(w[2], x_cur[4],  x_cur[5],  sub[0]);
            w[3] = v_bfi(kMagMask, uint32_t(u1 >> 32), sg2);       fma_mix2(w[3], x_cur[6],  x_cur[7],  sub[0]);
            w[4] = v_bfi(kMagMask, uint32_t(u2),       sg3 << 6u); fma_mix2(w[4], x_cur[8],  x_cur[9],  sub[0]);
            w[5] = v_bfi(kMagMask, uint32_t(u2 >> 32), sg3 << 4u); fma_mix2(w[5], x_cur[10], x_cur[11], sub[0]);
            w[6] = v_bfi(kMagMask, uint32_t(u3),       sg3 << 2u); fma_mix2(w[6], x_cur[12], x_cur[13], sub[0]);
            w[7] = v_bfi(kMagMask, uint32_t(u3 >> 32), sg3);       fma_mix2(w[7], x_cur[14], x_cur[15], sub[0]);
            x_cur = x_nxt;
#pragma unroll
            for (uint32_t j = 1u; j < P; ++j) {
                fma_mix2(w[0], x_cur[0], x_cur[1], sub[j]);
                sched_bar();
                if (j + 1u < P) x_nxt = load_f16(u_sb[j + 1u] + g * 32u + 16u);
                else if (has_next) x_nxt = load_f16(u_sb[0] + (g + 1u) * 32u + 0u);
                sched_bar();
                fma_mix2(w[1], x_cur[2],  x_cur[3],  sub[j]);
                fma_mix2(w[2], x_cur[4],  x_cur[5],  sub[j]);
                fma_mix2(w[3], x_cur[6],  x_cur[7],  sub[j]);
                fma_mix2(w[4], x_cur[8],  x_cur[9],  sub[j]);
                fma_mix2(w[5], x_cur[10], x_cur[11], sub[j]);
                fma_mix2(w[6], x_cur[12], x_cur[13], sub[j]);
                fma_mix2(w[7], x_cur[14], x_cur[15], sub[j]);
                x_cur = x_nxt;
            }
            const float sc = static_cast<float>(cur.aux >> 28) + 0.5f;
#pragma unroll
            for (uint32_t j = 0; j < P; ++j) sb_acc[j] = fmaf(sc, sub[j], sb_acc[j]);
            if (has_next) cur = nxt;
        };
        // One and two rows: two steps a turn, so that the weights asked for ahead need not be copied to the registers of the present ones.
        uint32_t g_from = 0u;
        if constexpr (!kMixed && P <= 2u) {
#pragma nounroll
            for (; g_from < 6u; g_from += 2u) { step_g(g_from, true); step_g(g_from + 1u, true); }
        }
#pragma nounroll
        for (uint32_t g = g_from; g < 7u; ++g) step_g(g, true);
        step_g(7u, false);

    } else if constexpr (F == 18u) {
        struct Q3X { uint32_t q0, q1, aux; };
        auto fetch = [&](uint32_t gg, Q3X& q) {
            const uint32_t s0 = soff(128u + gg * 768u);
            q.q0  = rbuf_b32(r, voff4 + 0u,   s0);
            q.q1  = rbuf_b32(r, voff4 + 256u, s0);
            q.aux = rbuf_b32(r, voff4 + 512u, s0);
        };
        Q3X cur;
        fetch(0u, cur);
        constexpr uint32_t kMagMask = 0x7fff7fffu;
        const uint32_t three = 3u;
        F16 x_cur = load_f16(u_sb[0] + 0u);
        auto step_g = [&](uint32_t g, bool has_next) {
            Q3X nxt{};
            if (has_next) fetch(g + 1u, nxt);
            else dh = rbuf_b16(r, voff2, soff(0u));
            sched_bar();
            float sub[P];
#pragma unroll
            for (uint32_t j = 0; j < P; ++j) sub[j] = 0.f;
            const uint64_t t0 = lds_at<uint64_t>(tab, byte_shl<0>(cur.q0, three));
            const uint64_t t1 = lds_at<uint64_t>(tab, byte_shl<1>(cur.q0, three));
            const uint64_t t2 = lds_at<uint64_t>(tab, byte_shl<2>(cur.q0, three));
            const uint64_t t3 = lds_at<uint64_t>(tab, byte_shl<3>(cur.q0, three));
            const uint32_t sg0 = parity_sign_mask(cur.aux & 127u);
            const uint32_t sg1 = parity_sign_mask((cur.aux >> 7) & 127u);
            sched_bar();
            uint32_t w[8];
            w[0] = v_bfi(kMagMask, uint32_t(t0), sg0 << 6u);
            fma_mix2_first(w[0], x_cur[0], x_cur[1], sub[0]);
            sched_bar();
            F16 x_nxt = (P > 1u) ? load_f16(u_sb[1u < P ? 1u : 0u] + g * 32u + 0u) : load_f16(u_sb[0] + g * 32u + 16u);
            uint64_t u0, u1, u2, u3;
            if constexpr (VJ_HY_OVERLAP_U && P == 1u) {
                u0 = lds_at<uint64_t>(tab, byte_shl<0>(cur.q1, three));
                u1 = lds_at<uint64_t>(tab, byte_shl<1>(cur.q1, three));
                u2 = lds_at<uint64_t>(tab, byte_shl<2>(cur.q1, three));
                u3 = lds_at<uint64_t>(tab, byte_shl<3>(cur.q1, three));
            }
            sched_bar();
            w[1] = v_bfi(kMagMask, uint32_t(t0 >> 32), sg0 << 4u); fma_mix2(w[1], x_cur[2],  x_cur[3],  sub[0]);
            w[2] = v_bfi(kMagMask, uint32_t(t1),       sg0 << 2u); fma_mix2(w[2], x_cur[4],  x_cur[5],  sub[0]);
            w[3] = v_bfi(kMagMask, uint32_t(t1 >> 32), sg0);       fma_mix2(w[3], x_cur[6],  x_cur[7],  sub[0]);
            w[4] = v_bfi(kMagMask, uint32_t(t2),       sg1 << 6u); fma_mix2(w[4], x_cur[8],  x_cur[9],  sub[0]);
            w[5] = v_bfi(kMagMask, uint32_t(t2 >> 32), sg1 << 4u); fma_mix2(w[5], x_cur[10], x_cur[11], sub[0]);
            w[6] = v_bfi(kMagMask, uint32_t(t3),       sg1 << 2u); fma_mix2(w[6], x_cur[12], x_cur[13], sub[0]);
            w[7] = v_bfi(kMagMask, uint32_t(t3 >> 32), sg1);       fma_mix2(w[7], x_cur[14], x_cur[15], sub[0]);
            x_cur = x_nxt;
#pragma unroll
            for (uint32_t j = 1u; j < P; ++j) {
                fma_mix2_first(w[0], x_cur[0], x_cur[1], sub[j]);
                sched_bar();
                x_nxt = (j + 1u < P) ? load_f16(u_sb[j + 1u] + g * 32u + 0u) : load_f16(u_sb[0] + g * 32u + 16u);
                if constexpr (VJ_HY_OVERLAP_U && P <= 2u) {
                    if (j + 1u == P) {
                        u0 = lds_at<uint64_t>(tab, byte_shl<0>(cur.q1, three));
                        u1 = lds_at<uint64_t>(tab, byte_shl<1>(cur.q1, three));
                        u2 = lds_at<uint64_t>(tab, byte_shl<2>(cur.q1, three));
                        u3 = lds_at<uint64_t>(tab, byte_shl<3>(cur.q1, three));
                    }
                }
                sched_bar();
                fma_mix2(w[1], x_cur[2],  x_cur[3],  sub[j]);
                fma_mix2(w[2], x_cur[4],  x_cur[5],  sub[j]);
                fma_mix2(w[3], x_cur[6],  x_cur[7],  sub[j]);
                fma_mix2(w[4], x_cur[8],  x_cur[9],  sub[j]);
                fma_mix2(w[5], x_cur[10], x_cur[11], sub[j]);
                fma_mix2(w[6], x_cur[12], x_cur[13], sub[j]);
                fma_mix2(w[7], x_cur[14], x_cur[15], sub[j]);
                x_cur = x_nxt;
            }
            if constexpr (!(VJ_HY_OVERLAP_U && P <= 2u)) {
                sched_bar();
                u0 = lds_at<uint64_t>(tab, byte_shl<0>(cur.q1, three));
                u1 = lds_at<uint64_t>(tab, byte_shl<1>(cur.q1, three));
                u2 = lds_at<uint64_t>(tab, byte_shl<2>(cur.q1, three));
                u3 = lds_at<uint64_t>(tab, byte_shl<3>(cur.q1, three));
            }
            const uint32_t sg2 = parity_sign_mask((cur.aux >> 14) & 127u);
            const uint32_t sg3 = parity_sign_mask((cur.aux >> 21) & 127u);
            sched_bar();
            w[0] = v_bfi(kMagMask, uint32_t(u0), sg2 << 6u);
            fma_mix2(w[0], x_cur[0], x_cur[1], sub[0]);
            sched_bar();
            if constexpr (P > 1u) x_nxt = load_f16(u_sb[1u < P ? 1u : 0u] + g * 32u + 16u);
            else if (has_next) x_nxt = load_f16(u_sb[0] + (g + 1u) * 32u + 0u);
            sched_bar();
            w[1] = v_bfi(kMagMask, uint32_t(u0 >> 32), sg2 << 4u); fma_mix2(w[1], x_cur[2],  x_cur[3],  sub[0]);
            w[2] = v_bfi(kMagMask, uint32_t(u1),       sg2 << 2u); fma_mix2(w[2], x_cur[4],  x_cur[5],  sub[0]);
            w[3] = v_bfi(kMagMask, uint32_t(u1 >> 32), sg2);       fma_mix2(w[3], x_cur[6],  x_cur[7],  sub[0]);
            w[4] = v_bfi(kMagMask, uint32_t(u2),       sg3 << 6u); fma_mix2(w[4], x_cur[8],  x_cur[9],  sub[0]);
            w[5] = v_bfi(kMagMask, uint32_t(u2 >> 32), sg3 << 4u); fma_mix2(w[5], x_cur[10], x_cur[11], sub[0]);
            w[6] = v_bfi(kMagMask, uint32_t(u3),       sg3 << 2u); fma_mix2(w[6], x_cur[12], x_cur[13], sub[0]);
            w[7] = v_bfi(kMagMask, uint32_t(u3 >> 32), sg3);       fma_mix2(w[7], x_cur[14], x_cur[15], sub[0]);
            x_cur = x_nxt;
#pragma unroll
            for (uint32_t j = 1u; j < P; ++j) {
                fma_mix2(w[0], x_cur[0], x_cur[1], sub[j]);
                sched_bar();
                if (j + 1u < P) x_nxt = load_f16(u_sb[j + 1u] + g * 32u + 16u);
                else if (has_next) x_nxt = load_f16(u_sb[0] + (g + 1u) * 32u + 0u);
                sched_bar();
                fma_mix2(w[1], x_cur[2],  x_cur[3],  sub[j]);
                fma_mix2(w[2], x_cur[4],  x_cur[5],  sub[j]);
                fma_mix2(w[3], x_cur[6],  x_cur[7],  sub[j]);
                fma_mix2(w[4], x_cur[8],  x_cur[9],  sub[j]);
                fma_mix2(w[5], x_cur[10], x_cur[11], sub[j]);
                fma_mix2(w[6], x_cur[12], x_cur[13], sub[j]);
                fma_mix2(w[7], x_cur[14], x_cur[15], sub[j]);
                x_cur = x_nxt;
            }
            const float sc = static_cast<float>(cur.aux >> 28) + 0.5f;
#pragma unroll
            for (uint32_t j = 0; j < P; ++j) sb_acc[j] = fmaf(sc, sub[j], sb_acc[j]);
            if (has_next) cur = nxt;
        };
        // One and two rows: two steps a turn, so that the weights asked for ahead need not be copied to the registers of the present ones.
        uint32_t g_from = 0u;
        if constexpr (!kMixed && P <= 2u) {
#pragma nounroll
            for (; g_from < 6u; g_from += 2u) { step_g(g_from, true); step_g(g_from + 1u, true); }
        }
#pragma nounroll
        for (uint32_t g = g_from; g < 7u; ++g) step_g(g, true);
        step_g(7u, false);
    }

    const float d_scale = half(dh) * kFmtMult;
#pragma unroll
    for (uint32_t j = 0; j < P; ++j) out[j] = sb_acc[j] * d_scale;
}

#ifdef HY41_EMU
using LateKA = const GuS64RowsKA*;
#else
using LateKA = const volatile __attribute__((address_space(4))) GuS64RowsKA*;
#endif

template <uint32_t P>
__device__ __forceinline__ void eval_pair_p(LateKA ka, uint32_t wave, uint32_t eid,
                                            uint32_t tg, uint32_t chunk, uint32_t pos,
                                            uint32_t voff4, uint32_t voff2, Shared& m,
                                            float (&out)[P]) {
    constexpr uint32_t kGTb = gu_lut_tile_bytes(kGFmt);
    constexpr uint32_t kUTb = gu_lut_tile_bytes(kUFmt);
    constexpr uint32_t kSbBytes = gu_lut_sb_bytes(kGFmt, kUFmt);
    const uint64_t u_base = ka->u;
    const uint32_t u_step = ka->u_step;
    RowPtrs<P> u_sb;
    if constexpr (P > 2u) {                                                  // made again at every use: four pointers would take eight scalar registers
        u_sb.base = u_base + uint64_t(chunk) * 1024u;
        u_sb.pos = pos >> 4, u_sb.step = u_step * 4u;
    } else {
#pragma unroll
        for (uint32_t j = 0; j < P; ++j) {
            const uint32_t row_j = ((pos >> (8u * j)) >> 4) & 3u;
            u_sb.p[j] = reinterpret_cast<CPtrF>(u_base + (uint64_t(row_j) * u_step + uint64_t(chunk) * 256u) * 4u);
        }
    }
    const uint64_t w_base = ka->w + uint64_t(eid) * ka->stride + uint64_t(chunk) * kSbBytes;
    if constexpr (!kMixed) {
        const uint64_t w_tile = w_base + uint64_t(wave * 8u + tg) * kGTb;
        decode_sb_p<kGFmt, P>(make_rsrc(w_tile, kGTb), u_sb, voff4, voff2, lds_ptr(m.tab), out);
    } else {
        if (wave == 0u) {
            const uint64_t w_tile = w_base + uint64_t(tg) * kGTb;
            decode_sb_p<kGFmt, P>(make_rsrc(w_tile, kGTb), u_sb, voff4, voff2, lds_ptr(m.tab), out);
        } else {
            const uint64_t w_tile = w_base + uint64_t(8u) * kGTb + uint64_t(tg) * kUTb;
            decode_sb_p<kUFmt, P>(make_rsrc(w_tile, kUTb), u_sb, voff4, voff2, lds_ptr(m.tab + kGTabWords), out);
        }
    }
}

__device__ __forceinline__ void run_gu_s64_rows(LateKA ka, uint32_t group, uint32_t tid, Shared& m) {
    const uint32_t k_rows = ka->rows;
    const uint32_t gx = ka->grid_wgs;
    const auto lp0 = reinterpret_cast<CPtr32>(ka->list);
    const uint32_t counts = wave_uniform(lp0[0]);
    const uint32_t list_rows = wave_uniform(lp0[1]);
    const uint32_t D  = counts & 255u;
    const uint32_t n2 = (counts >> 8) & 255u;
    const uint32_t n3 = (counts >> 16) & 255u;
    const uint32_t n4 = counts >> 24;
    const uint32_t total_tasks = D * 48u;
    // One word, equal for the whole group, before the first barrier. The launch must have a group for every task; those behind the last task leave here.
    uint32_t leave = (ka->abi ^ kGuS64RowsAbi) | uint32_t(k_rows - 1u >= kGuS64RowsMaxK) | (gx ^ gu_s64_once_grid(k_rows)) | (list_rows ^ k_rows) | uint32_t(D > k_rows * 16u) | uint32_t(n4 > n3)
                   | uint32_t(n3 > n2) | uint32_t(n2 > D) | uint32_t(group >= total_tasks);
#ifdef HY41_EMU
    if (wave_uniform(leave) != 0u) return;
#else
    asm volatile("v_readfirstlane_b32 %0, %1" : "=s"(leave) : "v"(leave));      // the compiler folds its own first-lane read away; this one stays a scalar number
    if (leave != 0u) return;
#endif

    const uint32_t wave = wave_uniform(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t voff4 = lane * 4u;
    const uint32_t voff2 = lane * 2u;

    // Load kTab into LDS ONCE for the entire persistent lifetime of this WG
    constexpr uint32_t kIters = (kTotalTabQuads + kThreads - 1u) / kThreads;
    static_assert(kIters <= 4u);
    const auto tw = gp<const WideQ>(reinterpret_cast<uint64_t>(kAllTab.w));
    auto lm = reinterpret_cast<WideQ*>(m.tab);
    WideQ tv0{}, tv1{}, tv2{}, tv3{};
    if constexpr (kIters >= 1u) if (tid < kTotalTabQuads) tv0 = tw[tid];
    if constexpr (kIters >= 2u) if (kThreads + tid < kTotalTabQuads) tv1 = tw[kThreads + tid];
    if constexpr (kIters >= 3u) if (2u * kThreads + tid < kTotalTabQuads) tv2 = tw[2u * kThreads + tid];
    if constexpr (kIters >= 4u) if (3u * kThreads + tid < kTotalTabQuads) tv3 = tw[3u * kThreads + tid];
    if constexpr (kIters >= 1u) if (tid < kTotalTabQuads) lm[tid] = tv0;
    if constexpr (kIters >= 2u) if (kThreads + tid < kTotalTabQuads) lm[kThreads + tid] = tv1;
    if constexpr (kIters >= 3u) if (2u * kThreads + tid < kTotalTabQuads) lm[2u * kThreads + tid] = tv2;
    if constexpr (kIters >= 4u) if (3u * kThreads + tid < kTotalTabQuads) lm[3u * kThreads + tid] = tv3;
    __syncthreads();

    {
        const uint32_t task_idx = group;                                     // no loop, so no barrier in a loop
        const uint32_t ei = wave_uniform(task_idx / 48u);
        const uint32_t rem = wave_uniform(task_idx - ei * 48u);
        const uint32_t tg_raw = wave_uniform(rem / 6u);
        const uint32_t chunk = wave_uniform(rem - tg_raw * 6u);
        const uint32_t tg = wave_uniform((tg_raw + ei + chunk) & 7u);

        const auto lp = reinterpret_cast<CPtr32>(ka->list);
        const uint32_t eid = wave_uniform(lp[2u + ei * 2u]);
        const uint32_t pos = wave_uniform(lp[2u + ei * 2u + 1u]);
        const uint32_t c_word = wave_uniform(lp[0]);
        const uint32_t p = (ei < (c_word >> 24)) ? 4u : (ei < ((c_word >> 16) & 255u)) ? 3u : (ei < ((c_word >> 8) & 255u)) ? 2u : 1u;

        const uint32_t row_off = (wave * 8u + tg) * 64u + lane;
        const uint64_t part_chunk = ka->part + uint64_t(chunk) * 64u * 1024u * 4u;

        // Only P=1 and P=2 specializations (<=40 VGPR, <=68 SGPR, ~5 KB .text);
        // rare P=3/P=4 experts run a 2nd L1/L2-hot pass (identical to ffn's down_rows strategy).
        uint32_t p_rem = p;
        uint32_t cur_pos = pos;
#pragma nounroll
        while (p_rem > 0u) {
            // Three and four rows: the weights are read and decoded once.
            if (p_rem >= 3u) {
                const auto wide = [&](auto& v) {
                    constexpr uint32_t P = sizeof(v) / sizeof(float);
                    eval_pair_p<P>(ka, wave, eid, tg, chunk, cur_pos, voff4, voff2, m, v);
#pragma unroll
                    for (uint32_t j = 0; j < P; ++j) gp<float>(part_chunk)[uint64_t((cur_pos >> (8u * j)) & 63u) * 1024u + row_off] = v[j];
                };
                if constexpr (kMixed) { float v[4]; wide(v); }             // two formats, no room for a form of three: the fourth byte of pos repeats the first row, written twice alike
                else if (p_rem == 4u) { float v[4]; wide(v); }
                else { float v[3]; wide(v); }
                p_rem = 0u;
            } else
            if (p_rem >= 2u) {
                float v[2];
                eval_pair_p<2u>(ka, wave, eid, tg, chunk, cur_pos, voff4, voff2, m, v);
                gp<float>(part_chunk)[uint64_t(cur_pos & 63u) * 1024u + row_off] = v[0];
                gp<float>(part_chunk)[uint64_t((cur_pos >> 8) & 63u) * 1024u + row_off] = v[1];
                p_rem -= 2u;
                cur_pos >>= 16;
            } else {
                float v[1];
                eval_pair_p<1u>(ka, wave, eid, tg, chunk, cur_pos, voff4, voff2, m, v);
                gp<float>(part_chunk)[uint64_t(cur_pos & 63u) * 1024u + row_off] = v[0];
                p_rem = 0u;
            }
        }

        fence_l2_release();
        __syncthreads();  // uniform loop count -> both waves always meet here

        if (wave == 0u) {
            uint32_t winner = 0u;
            if (lane == 0u) {
                auto sp = gp<uint32_t>(ka->sync + kGuS64RowsSyncChunkOff) + ei * 8u + tg;
                const uint32_t cur = atomic_add_rel(sp, 1u) + 1u;
                if (cur == kChunks) {
                    atomic_store_rel(sp, 0u);
                    winner = 1u;
                }
            }
            if (wave_uniform(winner)) {
                const uint32_t rr = tg * 64u + lane;
                const BufRsrc pr = make_rsrc(ka->part, kGuS64RowsPartBytes);
                const uint32_t rv = rr * 4u;
                const uint32_t chunk_stride = 64u * 1024u * 4u;
                const float clamp_v = ka->clamp;

#pragma nounroll
                for (uint32_t j = 0u; j < p; ++j) {
                    const uint32_t rs = wave_uniform((pos >> (8u * j)) & 63u);
                    const uint32_t rs_off = rs * 4096u;
                    float gv[kChunks], uv[kChunks];
#pragma unroll
                    for (uint32_t c = 0; c < kChunks; ++c)
                        gv[c] = flt(rbuf_b32_glc(pr, rv, rs_off + c * chunk_stride));
#pragma unroll
                    for (uint32_t c = 0; c < kChunks; ++c)
                        uv[c] = flt(rbuf_b32_glc(pr, rv + 2048u, rs_off + c * chunk_stride));
                    float gs = gv[0], us = uv[0];
#pragma unroll
                    for (uint32_t c = 1; c < kChunks; ++c) {
                        gs += gv[c];
                        us += uv[c];
                    }
                    gs = fminf(gs, clamp_v);
                    us = fminf(fmaxf(us, -clamp_v), clamp_v);
                    const float a_val = gs / (1.f + expf1(-gs)) * us;
                    const uint64_t a_ptr = ka->a;
                    if (a_ptr != 0u) gp<float>(a_ptr)[uint64_t(rs) * 512u + rr] = a_val;

                    const uint64_t x_ptr = ka->x;
                    if (x_ptr != 0u) {
                        const float wt_val = reinterpret_cast<CPtrF>(ka->wt)[rs];
                        const float v_scaled = a_val * wt_val;
                        float pk = fabsf(v_scaled);
                        pk = fmaxf(pk, dpp<0xb1>(pk));
                        pk = fmaxf(pk, dpp<0x4e>(pk));
                        pk = fmaxf(pk, swizzle_xor4(pk));
                        pk = fmaxf(pk, swizzle_xor8(pk));
                        const bool up = (pk < 0.5f);
                        const float f = v_scaled * (up ? 65536.f : 1.f);
                        const float f_odd = dpp<0xb1>(f);
                        const uint64_t bm = wave_ballot(up);
                        if ((lane & 1u) == 0u) {
                            const uint32_t hi = pkrtz(f, f_odd);
                            const float r0 = (f - half(hi)) * 1024.f;
                            const float r1 = (f_odd - half(hi >> 16)) * 1024.f;
                            const uint32_t lo = pkrtz(r0, r1);
                            const uint32_t x_off = rs * 512u + (tg * 4u + (lane >> 4)) * 16u + ((lane & 15u) >> 1);
                            gp<uint32_t>(x_ptr)[x_off]      = hi;
                            gp<uint32_t>(x_ptr)[x_off + 8u] = lo;
                        }
                        if (lane == 0u) {
                            const uint32_t nib = uint32_t((bm & 1ull)
                                | (((bm >> 16) & 1ull) << 1)
                                | (((bm >> 32) & 1ull) << 2)
                                | (((bm >> 48) & 1ull) << 3));
                            const uint64_t sync_base = ka->sync;
                            gp<uint32_t>(sync_base + kGuS64RowsNibBoostOff)[rs * 8u + tg] = nib;
                            fence_l2_release();
                            auto sb = gp<uint32_t>(sync_base + kGuS64RowsSyncBoostOff) + rs;
                            if (atomic_add_rel(sb, 1u) + 1u == 8u) {
                                atomic_store_rel(sb, 0u);
                                const BufRsrc nr = make_rsrc(sync_base + kGuS64RowsNibBoostOff, 512u * 4u);
                                uint32_t b_mask = 0u;
#pragma unroll
                                for (uint32_t t = 0; t < 8u; ++t)
                                    b_mask |= rbuf_b32_glc(nr, 0u, (rs * 8u + t) * 4u) << (4u * t);
                                gp<uint32_t>(ka->boost)[rs] = b_mask;
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace

#ifndef HY41_EMU
extern "C" __global__ __launch_bounds__(128, 1) __attribute__((amdgpu_num_vgpr(VJ_HY_VGPR)))
void VJ_HY_NAME(GuS64RowsKA k) {
    (void)k;
    __shared__ Shared m;
    run_gu_s64_rows((LateKA)__builtin_amdgcn_kernarg_segment_ptr(), blockIdx.x, threadIdx.x, m);
}
#endif
