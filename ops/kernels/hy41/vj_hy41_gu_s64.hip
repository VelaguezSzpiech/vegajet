// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash routed experts Gate+Up (one row): GuS64 v4
//   - Direct FP32 v_fma_mix_f32 on plain f32[1536] u via s_load_dwordx16 (ZERO USplitSb, ZERO split2, exact FP32 FMA).
//   - Paired Wave-0 = Gate / Wave-1 = Up (THREADS=128, 768 WGs): ZERO m.flag, ZERO 2nd __syncthreads(),
//     half atomics (cur==6) with winner self-reset to 0 (stateless static-replay safe across odd layer counts!),
//     exact power-of-2 LDS (32 waves/CU on IQ3_S & IQ2_XXS), and native Mixed L15 (22+18)!
//   - Waitcnt-safe parallel L2 epilogue via LLVM-tracked raw_buffer_load_b32(GLC=1) (fixes inline-asm missing s_waitcnt).
//   - Overlapped u-half LDS prefetch (VJ_HY_OVERLAP_U=1) + deferred dh load at g==7 (<=31 VGPR, 7+ waves/SIMD).
//   - raw_buffer_load_b32/b16 with single 32-bit v_off + scalar s_off (ZERO 64-bit VGPR address adds).
//   - SoA bank-deconflicted LDS (IQ2_XXS) + zero-LDS 4-op parity signs (IQ2_XXS & IQ3_XXS, 0 MUL32).
//   - 4 KB HBM channel rotation across (slot, chunk, tile).
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "core/ggml_iq_tables.hpp"
#include "ops/kernels/hy41/vj_hy41_gu_lut_abi.hpp"
#ifdef VJ_GU_SL
#include "ops/kernels/hy41/vj_hy41_down_sl_abi.hpp"
#endif

#ifndef VJ_HY_FMT
#define VJ_HY_FMT 23
#endif
#ifndef VJ_HY_GFMT
#define VJ_HY_GFMT VJ_HY_FMT
#endif
#ifndef VJ_HY_UFMT
#define VJ_HY_UFMT VJ_HY_GFMT
#endif
#ifndef VJ_HY_CHUNKS
#define VJ_HY_CHUNKS 6
#endif
#ifndef VJ_HY_THREADS
#define VJ_HY_THREADS 128
#endif
#ifndef VJ_HY_PAIRED
#if VJ_HY_THREADS == 128 || (VJ_HY_GFMT != VJ_HY_UFMT)
#define VJ_HY_PAIRED 1
#else
#define VJ_HY_PAIRED 0
#endif
#endif
#ifndef VJ_HY_VGPR
#define VJ_HY_VGPR 40
#endif
#ifndef VJ_HY_OVERLAP_U
#define VJ_HY_OVERLAP_U 1
#endif
#ifndef VJ_HY_NAME
#define VJ_HY_NAME vj_hy41_gu_s64_23
#endif

#ifdef HY41_EMU
#include <atomic>
#include <cmath>
#include <cstring>
#endif

// Fused use (vj_hy41_join.hip): VJ_GU_ROLE a namespace, VJ_GU_ARGS arguments with these fields, VJ_GU_ENDED(slot, tile) after 64 activations are stored. No kernel then.
#ifndef VJ_GU_ROLE
#define VJ_GU_ROLE
#define VJ_GU_KERNEL 1
#endif
#ifndef VJ_GU_ARGS
#define VJ_GU_ARGS GuLutArgs
#endif
namespace VJ_GU_ROLE {
using namespace vegajet::hy41;
using namespace vegajet::hy41::simd;

constexpr uint32_t kGFmt = VJ_HY_GFMT;
constexpr uint32_t kUFmt = VJ_HY_UFMT;
constexpr bool kMixed = (kGFmt != kUFmt);
constexpr bool kPaired = (VJ_HY_PAIRED != 0);
#ifdef VJ_GU_SHARE
#ifndef VJ_GU_SL
#error "Chunk sharing requires paired one-row SL outputs"
#endif
// Consecutive chunks of a tile use a common decode table. With all six
// in one group, all 12 partial rows fit in LDS and no atomic is needed.
constexpr uint32_t kShare = VJ_GU_SHARE;
static_assert(kPaired && (kShare == 2 || kShare == 3 || kShare == 6) && VJ_HY_CHUNKS == 6);
#else
constexpr uint32_t kShare = 1u;
#endif
constexpr uint32_t kThreads = kPaired ? 128u * kShare : uint32_t(VJ_HY_THREADS);
constexpr uint32_t kWavesPerWg = kThreads / 64u;
constexpr uint32_t kChunks = VJ_HY_CHUNKS;       // 6 (1 sb/WG) or 3 (2 sb/WG)
constexpr uint32_t kSbsPerChunk = 6u / kChunks;
constexpr uint32_t kTileGroups = kPaired ? 8u : (16u / kWavesPerWg);
constexpr uint32_t kHalfGroups = kPaired ? 8u : (8u / kWavesPerWg);
constexpr uint32_t kSyncBank = 16u * kHalfGroups;
constexpr uint32_t kRsrcFlags = 0x27facu;

static_assert(!kMixed || kPaired, "Mixed GFMT/UFMT requires paired 128-thread mode");
static_assert(kSyncBank <= kGuLutSyncBank, "Sync bank exceeds kGuLutSyncBank");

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
inline void wait_lgkm0() {}
inline float load_l2_f32(const float* p) { std::atomic_thread_fence(std::memory_order_acquire); return *p; }
inline uint32_t atomic_add_rel(uint32_t* p, uint32_t v) { return __atomic_fetch_add(p, v, __ATOMIC_ACQ_REL); }
inline void atomic_store_rel(uint32_t* p, uint32_t v) { __atomic_store_n(p, v, __ATOMIC_RELEASE); }
inline uint32_t v_bfi(uint32_t m, uint32_t a, uint32_t b) { return (m & a) | (~m & b); }
inline void fma_mix2(uint32_t w, float sx0, float sx1, float& acc) {
    acc = fmaf(half(w), sx0, acc);
    acc = fmaf(half(w >> 16), sx1, acc);
}
inline void sched_bar() {}
struct BufRsrc { const uint8_t* p; };
inline BufRsrc make_rsrc(uint64_t base, uint32_t) { return {reinterpret_cast<const uint8_t*>(base)}; }
inline uint32_t rbuf_b32(BufRsrc r, uint32_t voff, uint32_t so) { uint32_t v; std::memcpy(&v, r.p + voff + so, 4); return v; }
inline uint32_t rbuf_b32_glc(BufRsrc r, uint32_t voff, uint32_t so) {
    std::atomic_thread_fence(std::memory_order_acquire);
    uint32_t v; std::memcpy(&v, r.p + voff + so, 4); return v;
}
inline uint16_t rbuf_b16(BufRsrc r, uint32_t voff, uint32_t so) { uint16_t v; std::memcpy(&v, r.p + voff + so, 2); return v; }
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
__device__ __forceinline__ void sched_bar() { __builtin_amdgcn_sched_barrier(0); }
using BufRsrc = __amdgpu_buffer_rsrc_t;
__device__ __forceinline__ BufRsrc make_rsrc(uint64_t base, uint32_t bytes) {
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(base), 0, bytes, kRsrcFlags);
}
__device__ __forceinline__ uint32_t rbuf_b32(BufRsrc r, uint32_t voff, uint32_t so) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, voff, so, 0);
}
__device__ __forceinline__ uint32_t rbuf_b32_glc(BufRsrc r, uint32_t voff, uint32_t so) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, voff, so, 1);  // GLC=1, 100% waitcnt-tracked by LLVM
}
__device__ __forceinline__ uint16_t rbuf_b16(BufRsrc r, uint32_t voff, uint32_t so) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, voff, so, 0);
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
            tab.w[2u * i]          = f16_of(int(g & 255u))         | (f16_of(int((g >> 8)  & 255u)) << 16);
            tab.w[2u * i + 1u]     = f16_of(int((g >> 16) & 255u)) | (f16_of(int((g >> 24) & 255u)) << 16);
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
#if VJ_GU_SHARE == 6
    float sums[12][64];
#endif
#if !VJ_HY_PAIRED && (VJ_HY_THREADS > 64)
    uint32_t flag;
#endif
};

#ifdef HY41_EMU
struct F8 { float v[8]; float operator[](int i) const { return v[i]; } };
struct F16 { float v[16]; float operator[](int i) const { return v[i]; } };
inline F8 load_f8(CPtrF p) { F8 r; std::memcpy(r.v, p, sizeof(r.v)); return r; }
inline F16 load_f16(CPtrF p) { F16 r; std::memcpy(r.v, p, sizeof(r.v)); return r; }
#else
typedef float F8 __attribute__((ext_vector_type(8), aligned(4)));
typedef float F16 __attribute__((ext_vector_type(16), aligned(4)));
__device__ __forceinline__ F8 load_f8(CPtrF p) {
    return *reinterpret_cast<const F8 __attribute__((address_space(4)))*>(p);
}
__device__ __forceinline__ F16 load_f16(CPtrF p) {
    return *reinterpret_cast<const F16 __attribute__((address_space(4)))*>(p);
}
#endif

// Issue block 1 alongside block 0. While consuming g, return the previously
// requested successor and request g+2. The scale replaces the last request.
template<class Record> struct GuStream {
    Record queued{};
    template<class Fetch>
    __device__ __forceinline__ void first(Fetch& fetch, Record& cur) {
        fetch(0u, cur);
#ifdef VJ_GU_TWO
        fetch(1u, queued);
#endif
    }
    template<class Fetch>
    __device__ __forceinline__ Record next(Fetch& fetch, uint32_t g, bool more,
                                           uint16_t& dh, BufRsrc r, uint32_t voff2) {
        Record nxt{};
#ifdef VJ_GU_TWO
        if (more) {
            nxt = queued;
            if (g < 6u) fetch(g + 2u, queued);
#ifndef VJ_GU_EARLY_DH
            else dh = rbuf_b16(r, voff2, soff(0u));
#endif
        }
#else
        if (more) fetch(g + 1u, nxt);
#ifndef VJ_GU_EARLY_DH
        else dh = rbuf_b16(r, voff2, soff(0u));
#endif
#endif
        return nxt;
    }
};
struct ReadyTab { __device__ __forceinline__ void operator()() const {} };
template <uint32_t F, class Publish = ReadyTab>
__device__ __forceinline__ float decode_sb(BufRsrc r, CPtrF u_sb, uint32_t voff4, uint32_t voff2, Lds tab, const Publish& publish = {}) {
    constexpr float kFmtMult = (F == 18u) ? 0.5f : (F == 16u || F == 22u) ? 0.25f : 1.0f;
    float sb_acc = 0.f;
    uint16_t dh = 0u;
#ifdef VJ_GU_EARLY_DH
    dh = rbuf_b16(r, voff2, soff(0u));
#endif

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
        GuStream<Q4> stream;
        stream.first(fetch, cur);
        const uint16_t sh16 = rbuf_b16(r, voff2, soff(128u));
        const uint32_t sl_u = rbuf_b32(r, voff4, soff(256u));
        const uint32_t two = 2u;
        F8 xl0 = load_f8(u_sb + 0u);
        F8 xh0 = load_f8(u_sb + 16u);
        publish();
        auto step_g = [&](uint32_t g, bool has_next) {
            const Q4 nxt = stream.next(fetch, g, has_next, dh, r, voff2);
            sched_bar();
            float sub = 0.f;
            const uint32_t t0 = lds_at<uint32_t>(tab, byte_shl<0>(cur.c0, two));
            const uint32_t t1 = lds_at<uint32_t>(tab, byte_shl<1>(cur.c0, two));
            const uint32_t t2 = lds_at<uint32_t>(tab, byte_shl<2>(cur.c0, two));
            const uint32_t t3 = lds_at<uint32_t>(tab, byte_shl<3>(cur.c0, two));
            const uint32_t t4 = lds_at<uint32_t>(tab, byte_shl<0>(cur.c1, two));
            const uint32_t t5 = lds_at<uint32_t>(tab, byte_shl<1>(cur.c1, two));
            const uint32_t t6 = lds_at<uint32_t>(tab, byte_shl<2>(cur.c1, two));
            const uint32_t t7 = lds_at<uint32_t>(tab, byte_shl<3>(cur.c1, two));
            sched_bar();
            fma_mix2(t0, xl0[0], xh0[0], sub);
            sched_bar();
            const F8 xl1 = load_f8(u_sb + g * 32u + 8u);
            const F8 xh1 = load_f8(u_sb + g * 32u + 24u);
            uint32_t u0, u1, u2, u3, u4, u5, u6, u7;
            if constexpr (VJ_HY_OVERLAP_U) {
                u0 = lds_at<uint32_t>(tab, byte_shl<0>(cur.c2, two));
                u1 = lds_at<uint32_t>(tab, byte_shl<1>(cur.c2, two));
                u2 = lds_at<uint32_t>(tab, byte_shl<2>(cur.c2, two));
                u3 = lds_at<uint32_t>(tab, byte_shl<3>(cur.c2, two));
                u4 = lds_at<uint32_t>(tab, byte_shl<0>(cur.c3, two));
                u5 = lds_at<uint32_t>(tab, byte_shl<1>(cur.c3, two));
                u6 = lds_at<uint32_t>(tab, byte_shl<2>(cur.c3, two));
                u7 = lds_at<uint32_t>(tab, byte_shl<3>(cur.c3, two));
            }
            sched_bar();
            fma_mix2(t1, xl0[1], xh0[1], sub);
            fma_mix2(t2, xl0[2], xh0[2], sub);
            fma_mix2(t3, xl0[3], xh0[3], sub);
            fma_mix2(t4, xl0[4], xh0[4], sub);
            fma_mix2(t5, xl0[5], xh0[5], sub);
            fma_mix2(t6, xl0[6], xh0[6], sub);
            fma_mix2(t7, xl0[7], xh0[7], sub);
            if constexpr (!VJ_HY_OVERLAP_U) {
                sched_bar();
                u0 = lds_at<uint32_t>(tab, byte_shl<0>(cur.c2, two));
                u1 = lds_at<uint32_t>(tab, byte_shl<1>(cur.c2, two));
                u2 = lds_at<uint32_t>(tab, byte_shl<2>(cur.c2, two));
                u3 = lds_at<uint32_t>(tab, byte_shl<3>(cur.c2, two));
                u4 = lds_at<uint32_t>(tab, byte_shl<0>(cur.c3, two));
                u5 = lds_at<uint32_t>(tab, byte_shl<1>(cur.c3, two));
                u6 = lds_at<uint32_t>(tab, byte_shl<2>(cur.c3, two));
                u7 = lds_at<uint32_t>(tab, byte_shl<3>(cur.c3, two));
            }
            sched_bar();
            fma_mix2(u0, xl1[0], xh1[0], sub);
            sched_bar();
            if (has_next) {
                xl0 = load_f8(u_sb + (g + 1u) * 32u + 0u);
                xh0 = load_f8(u_sb + (g + 1u) * 32u + 16u);
            }
            sched_bar();
            fma_mix2(u1, xl1[1], xh1[1], sub);
            fma_mix2(u2, xl1[2], xh1[2], sub);
            fma_mix2(u3, xl1[3], xh1[3], sub);
            fma_mix2(u4, xl1[4], xh1[4], sub);
            fma_mix2(u5, xl1[5], xh1[5], sub);
            fma_mix2(u6, xl1[6], xh1[6], sub);
            fma_mix2(u7, xl1[7], xh1[7], sub);
            const uint32_t ls = ((sl_u >> (4u * g)) & 15u) | (((uint32_t(sh16) >> (2u * g)) & 3u) << 4);
            sb_acc = fmaf(static_cast<float>(static_cast<int>(ls) - 32), sub, sb_acc);
            if (has_next) cur = nxt;
        };
#pragma nounroll
        for (uint32_t g = 0; g < 7u; ++g) step_g(g, true);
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
        GuStream<Q3> stream;
        stream.first(fetch, cur);
        const uint32_t qh1  = rbuf_b32(r, voff4, soff(640u));
        const uint32_t sc_u = rbuf_b32(r, voff4, soff(128u));
        constexpr uint32_t kMagMask = 0x7fff7fffu;
        const uint32_t three = 3u;
        F16 x0 = load_f16(u_sb + 0u);
        publish();
        auto step_g = [&](uint32_t g, bool has_next) {
            const Q3 nxt = stream.next(fetch, g, has_next, dh, r, voff2);
            sched_bar();
            const uint32_t qhb = (((g < 4u) ? qh0 : qh1) >> (8u * (g & 3u))) & 255u;
            float sub = 0.f;
            const uint64_t t0 = lds_at<uint64_t>(tab, byte_shl<0>(cur.q0, three) | ((qhb << 11) & 0x800u));
            const uint64_t t1 = lds_at<uint64_t>(tab, byte_shl<1>(cur.q0, three) | ((qhb << 10) & 0x800u));
            const uint64_t t2 = lds_at<uint64_t>(tab, byte_shl<2>(cur.q0, three) | ((qhb << 9)  & 0x800u));
            const uint64_t t3 = lds_at<uint64_t>(tab, byte_shl<3>(cur.q0, three) | ((qhb << 8)  & 0x800u));
            sched_bar();
            fma_mix2(v_bfi(kMagMask, uint32_t(t0),       cur.sg),        x0[0],  x0[1],  sub);
            sched_bar();
            const F16 x1 = load_f16(u_sb + g * 32u + 16u);
            uint64_t u0, u1, u2, u3;
            if constexpr (VJ_HY_OVERLAP_U) {
                const uint32_t qh_hi = qhb >> 4;
                u0 = lds_at<uint64_t>(tab, byte_shl<0>(cur.q1, three) | ((qh_hi << 11) & 0x800u));
                u1 = lds_at<uint64_t>(tab, byte_shl<1>(cur.q1, three) | ((qh_hi << 10) & 0x800u));
                u2 = lds_at<uint64_t>(tab, byte_shl<2>(cur.q1, three) | ((qh_hi << 9)  & 0x800u));
                u3 = lds_at<uint64_t>(tab, byte_shl<3>(cur.q1, three) | ((qh_hi << 8)  & 0x800u));
            }
            sched_bar();
            fma_mix2(v_bfi(kMagMask, uint32_t(t0 >> 32), cur.sg << 1u),  x0[2],  x0[3],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t1),       cur.sg << 2u),  x0[4],  x0[5],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t1 >> 32), cur.sg << 3u),  x0[6],  x0[7],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t2),       cur.sg << 4u),  x0[8],  x0[9],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t2 >> 32), cur.sg << 5u),  x0[10], x0[11], sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t3),       cur.sg << 6u),  x0[12], x0[13], sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t3 >> 32), cur.sg << 7u),  x0[14], x0[15], sub);
            if constexpr (!VJ_HY_OVERLAP_U) {
                sched_bar();
                const uint32_t qh_hi = qhb >> 4;
                u0 = lds_at<uint64_t>(tab, byte_shl<0>(cur.q1, three) | ((qh_hi << 11) & 0x800u));
                u1 = lds_at<uint64_t>(tab, byte_shl<1>(cur.q1, three) | ((qh_hi << 10) & 0x800u));
                u2 = lds_at<uint64_t>(tab, byte_shl<2>(cur.q1, three) | ((qh_hi << 9)  & 0x800u));
                u3 = lds_at<uint64_t>(tab, byte_shl<3>(cur.q1, three) | ((qh_hi << 8)  & 0x800u));
            }
            sched_bar();
            fma_mix2(v_bfi(kMagMask, uint32_t(u0),       cur.sg << 8u),  x1[0],  x1[1],  sub);
            sched_bar();
            if (has_next) x0 = load_f16(u_sb + (g + 1u) * 32u + 0u);
            sched_bar();
            fma_mix2(v_bfi(kMagMask, uint32_t(u0 >> 32), cur.sg << 9u),  x1[2],  x1[3],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u1),       cur.sg << 10u), x1[4],  x1[5],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u1 >> 32), cur.sg << 11u), x1[6],  x1[7],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u2),       cur.sg << 12u), x1[8],  x1[9],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u2 >> 32), cur.sg << 13u), x1[10], x1[11], sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u3),       cur.sg << 14u), x1[12], x1[13], sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u3 >> 32), cur.sg << 15u), x1[14], x1[15], sub);
            sb_acc = fmaf(static_cast<float>(2u * ((sc_u >> (4u * g)) & 15u) + 1u), sub, sb_acc);
            if (has_next) cur = nxt;
        };
#pragma nounroll
        for (uint32_t g = 0; g < 7u; ++g) step_g(g, true);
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
        GuStream<Q2S> stream;
        stream.first(fetch, cur);
        constexpr uint32_t kMagMask = 0x7fff7fffu;
        const uint32_t one = 1u, three = 3u;
        const Lds tab_d = tab + 2048u;
        F16 x0 = load_f16(u_sb + 0u);
        publish();
        auto step_g = [&](uint32_t g, bool has_next) {
            const Q2S nxt = stream.next(fetch, g, has_next, dh, r, voff2);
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
            float h0 = 0.f;
            fma_mix2(v_bfi(kMagMask, uint32_t(t0),       cur.sg),        x0[0],  x0[1],  h0);
            sched_bar();
            const F16 x1 = load_f16(u_sb + g * 32u + 16u);
            uint64_t u0, u1, u2, u3;
            if constexpr (VJ_HY_OVERLAP_U) {
                u0 = lds_at<uint64_t>(tab_d, byte_shl<0>(ids2, three));
                u1 = lds_at<uint64_t>(tab_d, byte_shl<1>(ids2, three));
                u2 = lds_at<uint64_t>(tab_d, byte_shl<0>(ids3, three));
                u3 = lds_at<uint64_t>(tab_d, byte_shl<1>(ids3, three));
            }
            sched_bar();
            fma_mix2(v_bfi(kMagMask, uint32_t(t0 >> 32), cur.sg << 1u),  x0[2],  x0[3],  h0);
            fma_mix2(v_bfi(kMagMask, uint32_t(t1),       cur.sg << 2u),  x0[4],  x0[5],  h0);
            fma_mix2(v_bfi(kMagMask, uint32_t(t1 >> 32), cur.sg << 3u),  x0[6],  x0[7],  h0);
            fma_mix2(v_bfi(kMagMask, uint32_t(t2),       cur.sg << 4u),  x0[8],  x0[9],  h0);
            fma_mix2(v_bfi(kMagMask, uint32_t(t2 >> 32), cur.sg << 5u),  x0[10], x0[11], h0);
            fma_mix2(v_bfi(kMagMask, uint32_t(t3),       cur.sg << 6u),  x0[12], x0[13], h0);
            fma_mix2(v_bfi(kMagMask, uint32_t(t3 >> 32), cur.sg << 7u),  x0[14], x0[15], h0);
            if constexpr (!VJ_HY_OVERLAP_U) {
                sched_bar();
                u0 = lds_at<uint64_t>(tab_d, byte_shl<0>(ids2, three));
                u1 = lds_at<uint64_t>(tab_d, byte_shl<1>(ids2, three));
                u2 = lds_at<uint64_t>(tab_d, byte_shl<0>(ids3, three));
                u3 = lds_at<uint64_t>(tab_d, byte_shl<1>(ids3, three));
            }
            sched_bar();
            float h1 = 0.f;
            fma_mix2(v_bfi(kMagMask, uint32_t(u0),       cur.sg << 8u),  x1[0],  x1[1],  h1);
            sched_bar();
            if (has_next) x0 = load_f16(u_sb + (g + 1u) * 32u + 0u);
            sched_bar();
            fma_mix2(v_bfi(kMagMask, uint32_t(u0 >> 32), cur.sg << 9u),  x1[2],  x1[3],  h1);
            fma_mix2(v_bfi(kMagMask, uint32_t(u1),       cur.sg << 10u), x1[4],  x1[5],  h1);
            fma_mix2(v_bfi(kMagMask, uint32_t(u1 >> 32), cur.sg << 11u), x1[6],  x1[7],  h1);
            fma_mix2(v_bfi(kMagMask, uint32_t(u2),       cur.sg << 12u), x1[8],  x1[9],  h1);
            fma_mix2(v_bfi(kMagMask, uint32_t(u2 >> 32), cur.sg << 13u), x1[10], x1[11], h1);
            fma_mix2(v_bfi(kMagMask, uint32_t(u3),       cur.sg << 14u), x1[12], x1[13], h1);
            fma_mix2(v_bfi(kMagMask, uint32_t(u3 >> 32), cur.sg << 15u), x1[14], x1[15], h1);
            sb_acc = fmaf(static_cast<float>((cur.qh >> 8) & 15u) + 0.5f, h0,
                          fmaf(static_cast<float>(cur.qh >> 12) + 0.5f, h1, sb_acc));
            if (has_next) cur = nxt;
        };
#pragma nounroll
        for (uint32_t g = 0; g < 7u; ++g) step_g(g, true);
        step_g(7u, false);

    } else if constexpr (F == 16u) {
        struct Q2X { uint32_t qs, aux; };
        auto fetch = [&](uint32_t gg, Q2X& q) {
            const uint32_t s0 = soff(128u + gg * 512u);
            q.qs  = rbuf_b32(r, voff4 + 0u,   s0);
            q.aux = rbuf_b32(r, voff4 + 256u, s0);
        };
        Q2X cur;
        GuStream<Q2X> stream;
        stream.first(fetch, cur);
        constexpr uint32_t kMagMask = 0x7fff7fffu;
        const uint32_t three = 3u;
        const Lds tab_hi = tab + 2048u;
        F16 x0 = load_f16(u_sb + 0u);
        publish();
        auto step_g = [&](uint32_t g, bool has_next) {
            const Q2X nxt = stream.next(fetch, g, has_next, dh, r, voff2);
            sched_bar();
            float sub = 0.f;
            const uint32_t o0 = byte_shl<0>(cur.qs, three), o1 = byte_shl<1>(cur.qs, three);
            const uint64_t t0 = lds_at<uint64_t>(tab, o0), t1 = lds_at<uint64_t>(tab_hi, o0);
            const uint64_t t2 = lds_at<uint64_t>(tab, o1), t3 = lds_at<uint64_t>(tab_hi, o1);
            const uint32_t sg0 = parity_sign_mask(cur.aux & 127u);
            const uint32_t sg1 = parity_sign_mask((cur.aux >> 7) & 127u);
            sched_bar();
            fma_mix2(v_bfi(kMagMask, uint32_t(t0),       sg0 << 6u), x0[0],  x0[1],  sub);
            sched_bar();
            const F16 x1 = load_f16(u_sb + g * 32u + 16u);
            uint64_t u0, u1, u2, u3;
            if constexpr (VJ_HY_OVERLAP_U) {
                const uint32_t o2 = byte_shl<2>(cur.qs, three), o3 = byte_shl<3>(cur.qs, three);
                u0 = lds_at<uint64_t>(tab, o2); u1 = lds_at<uint64_t>(tab_hi, o2);
                u2 = lds_at<uint64_t>(tab, o3); u3 = lds_at<uint64_t>(tab_hi, o3);
            }
            sched_bar();
            fma_mix2(v_bfi(kMagMask, uint32_t(t0 >> 32), sg0 << 4u), x0[2],  x0[3],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t1),       sg0 << 2u), x0[4],  x0[5],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t1 >> 32), sg0),       x0[6],  x0[7],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t2),       sg1 << 6u), x0[8],  x0[9],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t2 >> 32), sg1 << 4u), x0[10], x0[11], sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t3),       sg1 << 2u), x0[12], x0[13], sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t3 >> 32), sg1),       x0[14], x0[15], sub);
            if constexpr (!VJ_HY_OVERLAP_U) {
                sched_bar();
                const uint32_t o2 = byte_shl<2>(cur.qs, three), o3 = byte_shl<3>(cur.qs, three);
                u0 = lds_at<uint64_t>(tab, o2); u1 = lds_at<uint64_t>(tab_hi, o2);
                u2 = lds_at<uint64_t>(tab, o3); u3 = lds_at<uint64_t>(tab_hi, o3);
            }
            const uint32_t sg2 = parity_sign_mask((cur.aux >> 14) & 127u);
            const uint32_t sg3 = parity_sign_mask((cur.aux >> 21) & 127u);
            sched_bar();
            fma_mix2(v_bfi(kMagMask, uint32_t(u0),       sg2 << 6u), x1[0],  x1[1],  sub);
            sched_bar();
            if (has_next) x0 = load_f16(u_sb + (g + 1u) * 32u + 0u);
            sched_bar();
            fma_mix2(v_bfi(kMagMask, uint32_t(u0 >> 32), sg2 << 4u), x1[2],  x1[3],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u1),       sg2 << 2u), x1[4],  x1[5],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u1 >> 32), sg2),       x1[6],  x1[7],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u2),       sg3 << 6u), x1[8],  x1[9],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u2 >> 32), sg3 << 4u), x1[10], x1[11], sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u3),       sg3 << 2u), x1[12], x1[13], sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u3 >> 32), sg3),       x1[14], x1[15], sub);
            sb_acc = fmaf(static_cast<float>(cur.aux >> 28) + 0.5f, sub, sb_acc);
            if (has_next) cur = nxt;
        };
#pragma nounroll
        for (uint32_t g = 0; g < 7u; ++g) step_g(g, true);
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
        GuStream<Q3X> stream;
        stream.first(fetch, cur);
        constexpr uint32_t kMagMask = 0x7fff7fffu;
        const uint32_t three = 3u;
        F16 x0 = load_f16(u_sb + 0u);
        publish();
        auto step_g = [&](uint32_t g, bool has_next) {
            const Q3X nxt = stream.next(fetch, g, has_next, dh, r, voff2);
            sched_bar();
            float sub = 0.f;
            const uint64_t t0 = lds_at<uint64_t>(tab, byte_shl<0>(cur.q0, three));
            const uint64_t t1 = lds_at<uint64_t>(tab, byte_shl<1>(cur.q0, three));
            const uint64_t t2 = lds_at<uint64_t>(tab, byte_shl<2>(cur.q0, three));
            const uint64_t t3 = lds_at<uint64_t>(tab, byte_shl<3>(cur.q0, three));
            const uint32_t sg0 = parity_sign_mask(cur.aux & 127u);
            const uint32_t sg1 = parity_sign_mask((cur.aux >> 7) & 127u);
            sched_bar();
            fma_mix2(v_bfi(kMagMask, uint32_t(t0),       sg0 << 6u), x0[0],  x0[1],  sub);
            sched_bar();
            const F16 x1 = load_f16(u_sb + g * 32u + 16u);
            uint64_t u0, u1, u2, u3;
            if constexpr (VJ_HY_OVERLAP_U) {
                u0 = lds_at<uint64_t>(tab, byte_shl<0>(cur.q1, three));
                u1 = lds_at<uint64_t>(tab, byte_shl<1>(cur.q1, three));
                u2 = lds_at<uint64_t>(tab, byte_shl<2>(cur.q1, three));
                u3 = lds_at<uint64_t>(tab, byte_shl<3>(cur.q1, three));
            }
            sched_bar();
            fma_mix2(v_bfi(kMagMask, uint32_t(t0 >> 32), sg0 << 4u), x0[2],  x0[3],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t1),       sg0 << 2u), x0[4],  x0[5],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t1 >> 32), sg0),       x0[6],  x0[7],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t2),       sg1 << 6u), x0[8],  x0[9],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t2 >> 32), sg1 << 4u), x0[10], x0[11], sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t3),       sg1 << 2u), x0[12], x0[13], sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(t3 >> 32), sg1),       x0[14], x0[15], sub);
            if constexpr (!VJ_HY_OVERLAP_U) {
                sched_bar();
                u0 = lds_at<uint64_t>(tab, byte_shl<0>(cur.q1, three));
                u1 = lds_at<uint64_t>(tab, byte_shl<1>(cur.q1, three));
                u2 = lds_at<uint64_t>(tab, byte_shl<2>(cur.q1, three));
                u3 = lds_at<uint64_t>(tab, byte_shl<3>(cur.q1, three));
            }
            const uint32_t sg2 = parity_sign_mask((cur.aux >> 14) & 127u);
            const uint32_t sg3 = parity_sign_mask((cur.aux >> 21) & 127u);
            sched_bar();
            fma_mix2(v_bfi(kMagMask, uint32_t(u0),       sg2 << 6u), x1[0],  x1[1],  sub);
            sched_bar();
            if (has_next) x0 = load_f16(u_sb + (g + 1u) * 32u + 0u);
            sched_bar();
            fma_mix2(v_bfi(kMagMask, uint32_t(u0 >> 32), sg2 << 4u), x1[2],  x1[3],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u1),       sg2 << 2u), x1[4],  x1[5],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u1 >> 32), sg2),       x1[6],  x1[7],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u2),       sg3 << 6u), x1[8],  x1[9],  sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u2 >> 32), sg3 << 4u), x1[10], x1[11], sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u3),       sg3 << 2u), x1[12], x1[13], sub);
            fma_mix2(v_bfi(kMagMask, uint32_t(u3 >> 32), sg3),       x1[14], x1[15], sub);
            sb_acc = fmaf(static_cast<float>(cur.aux >> 28) + 0.5f, sub, sb_acc);
            if (has_next) cur = nxt;
        };
#pragma nounroll
        for (uint32_t g = 0; g < 7u; ++g) step_g(g, true);
        step_g(7u, false);
    }
    return sb_acc * (half(dh) * kFmtMult);
}

#ifdef VJ_GU_SL
template <int I> __device__ __forceinline__ float sl_rest(float x, float boost, uint32_t h) {
#ifdef HY41_EMU
    return x * boost - half(h >> (16 * I));
#else
    float o;
    if constexpr (I) asm("v_fma_mix_f32 %0, %1, %2, -%3 op_sel:[0,0,1] op_sel_hi:[0,0,1]" : "=v"(o) : "v"(x), "v"(boost), "v"(h));
    else asm("v_fma_mix_f32 %0, %1, %2, -%3 op_sel_hi:[0,0,1]" : "=v"(o) : "v"(x), "v"(boost), "v"(h));
    return o;
#endif
}
__device__ __forceinline__ void emit_sl_halves(float act, uint32_t slot, uint32_t tg, uint32_t lane, float wt, uint64_t qa_va) {
    const float x = act * wt;
    float peak = __builtin_fabsf(x);
#ifdef HY41_EMU
    auto ex = ::emu::wave_exchange(bits(peak));
    const uint32_t g16 = lane & ~15u;
    for (uint32_t j = 0; j < 16u; ++j) peak = fmaxf(peak, flt(uint32_t(ex[g16 + j])));
    const float y = flt(uint32_t(::emu::wave_exchange(bits(x))[lane ^ 1u]));
#else
    peak = fmaxf(peak, flt(__builtin_amdgcn_mov_dpp(bits(peak), 0xb1, 0xf, 0xf, true)));
    peak = fmaxf(peak, flt(__builtin_amdgcn_mov_dpp(bits(peak), 0x4e, 0xf, 0xf, true)));
    peak = fmaxf(peak, flt(__builtin_amdgcn_mov_dpp(bits(peak), 0x141, 0xf, 0xf, true)));
    peak = fmaxf(peak, flt(__builtin_amdgcn_mov_dpp(bits(peak), 0x140, 0xf, 0xf, true)));
    const float y = flt(__builtin_amdgcn_mov_dpp(bits(x), 0xb1, 0xf, 0xf, true));
#endif
    const float boost = peak < .5f ? 65536.f : 1.f;
    const float restore = peak < .5f ? 1.f / 65536.f : 1.f;
    const uint32_t h = pkrtz(x * boost, y * boost);
    const uint32_t r = pkrtz(sl_rest<0>(x, boost, h) * 1024.f, sl_rest<1>(y, boost, h) * 1024.f);
    const uint32_t q = tg >> 1, hq = tg & 1u;
    const uint64_t qb = qa_va + uint64_t(slot * 4u + q) * kDownSlQuarterBytes;
    if ((lane & 1u) == 0u) {
        const uint32_t idx = hq * 32u + (lane >> 1);
        gp<uint32_t>(qb)[idx] = h;
        gp<uint32_t>(qb + 256u)[idx] = r;
    }
    if ((lane & 15u) == 0u) {
        gp<float>(qb + 512u)[hq * 4u + (lane >> 4)] = restore;
    }
}
using GuRunArgs = GuLutSlArgs;
constexpr uint32_t kGuRunAbi = kGuLutSlAbi;
#else
using GuRunArgs = VJ_GU_ARGS;
constexpr uint32_t kGuRunAbi = kGuLutAbi;
#endif

__device__ __forceinline__ void run_gu_s64(const GuRunArgs& k, uint32_t group, uint32_t tid, Shared& m) {
#ifdef VJ_GU_BURST
    // Request the by-value fields together; no pointer is dereferenced until
    // the ABI and group checks succeed.
    asm volatile("" : : "s"(k.w), "s"(k.ids), "s"(k.u), "s"(k.part), "s"(k.sync),
                 "s"(k.stride), "s"(k.clamp), "s"(k.abi), "s"(k.wt), "s"(k.qa));
#endif
#ifdef VJ_GU_KERNEL                                        // else the caller has checked both
    if (k.abi != kGuRunAbi) return;
#endif

    const uint32_t slot = wave_uniform(group & 15u);
    const uint32_t g16 = wave_uniform(group >> 4);
    constexpr uint32_t arrivals = kChunks / kShare;
    const uint32_t tg_raw = wave_uniform(g16 / arrivals);
    const uint32_t packet = wave_uniform(g16 - tg_raw * arrivals);
    const uint32_t chunk = kShare == 1u ? packet : packet * kShare + wave_uniform(tid >> 7);
#ifdef VJ_GU_KERNEL
    if (tg_raw >= kTileGroups) return;
#endif
#ifdef VJ_GU_TOGETHER
    const uint32_t tg = wave_uniform((tg_raw + slot) & (kTileGroups - 1u));
#else
    const uint32_t tg = wave_uniform((tg_raw + slot + packet) & (kTileGroups - 1u));
#endif

    const uint32_t wave = (kWavesPerWg == 1u) ? 0u : wave_uniform(kShare == 1u ? tid >> 6 : (tid >> 6) & 1u);
    const uint32_t lane = tid & 63u;
    const uint32_t eid = reinterpret_cast<CPtr32>(k.ids)[slot];
#ifdef VJ_GU_EARLY_WT
    const float early_wt = reinterpret_cast<CPtrF>(k.wt)[slot];
    asm volatile("" : : "s"(early_wt), "s"(eid));
#endif

    // Hoisted register-buffered kTab -> LDS copy (single vmcnt batch, zero stack alloca)
    constexpr uint32_t kIters = (kTotalTabQuads + kThreads - 1u) / kThreads;
    static_assert(kIters <= 4u);
    const auto tw = gp<const WideQ>(reinterpret_cast<uint64_t>(kAllTab.w));
    auto lm = reinterpret_cast<WideQ*>(m.tab);
    WideQ tv0{}, tv1{}, tv2{}, tv3{};
    if constexpr (kIters >= 1u) if (tid < kTotalTabQuads) tv0 = tw[tid];
    if constexpr (kIters >= 2u) if (kThreads + tid < kTotalTabQuads) tv1 = tw[kThreads + tid];
    if constexpr (kIters >= 3u) if (2u * kThreads + tid < kTotalTabQuads) tv2 = tw[2u * kThreads + tid];
    if constexpr (kIters >= 4u) if (3u * kThreads + tid < kTotalTabQuads) tv3 = tw[3u * kThreads + tid];
#ifdef VJ_GU_PIPE
    static_assert(kPaired && kSbsPerChunk == 1);
    const auto publish = [&] {
        sched_bar();
#endif
    if constexpr (kIters >= 1u) if (tid < kTotalTabQuads) lm[tid] = tv0;
    if constexpr (kIters >= 2u) if (kThreads + tid < kTotalTabQuads) lm[kThreads + tid] = tv1;
    if constexpr (kIters >= 3u) if (2u * kThreads + tid < kTotalTabQuads) lm[2u * kThreads + tid] = tv2;
    if constexpr (kIters >= 4u) if (3u * kThreads + tid < kTotalTabQuads) lm[3u * kThreads + tid] = tv3;
#if defined(VJ_GU_PIPE) && !defined(HY41_EMU)
        asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
#else
    if constexpr (kWavesPerWg > 1u) __syncthreads();
#endif
#ifdef VJ_GU_PIPE
    };
    // Mixed gate and up take distinct branches, so meet before the fork.
    if constexpr (kMixed) publish();
#else
    const ReadyTab publish{};
#endif

    constexpr uint32_t kGTb = gu_lut_tile_bytes(kGFmt);
    constexpr uint32_t kUTb = gu_lut_tile_bytes(kUFmt);
    constexpr uint32_t kSbBytes = gu_lut_sb_bytes(kGFmt, kUFmt);
    const uint32_t sb_start = chunk * kSbsPerChunk;
    const uint32_t voff4 = lane * 4u;
    const uint32_t voff2 = lane * 2u;

    float chunk_sum = 0.f;
    uint32_t row_off = 0u;

    if constexpr (kPaired) {
        // Wave 0 = Gate tile `tg` (0..7), Wave 1 = Up tile `tg` (0..7)
        const uint64_t w_base = k.w + uint64_t(eid) * k.stride;
        row_off = (wave * 8u + tg) * 64u + lane;
        if constexpr (!kMixed) {
            const uint64_t w_tile = w_base + uint64_t(wave * 8u + tg) * kGTb;
            const Lds tab = lds_ptr(m.tab);
#pragma unroll
            for (uint32_t sbi = 0; sbi < kSbsPerChunk; ++sbi) {
                const uint32_t sb = sb_start + sbi;
                chunk_sum += decode_sb<kGFmt>(make_rsrc(w_tile + uint64_t(sb) * kSbBytes, kGTb),
                                              reinterpret_cast<CPtrF>(k.u + uint64_t(sb) * 256u * 4u),
                                              voff4, voff2, tab, publish);
            }
        } else {
            if (wave == 0u) {
                const uint64_t w_tile = w_base + uint64_t(tg) * kGTb;
                const Lds tab = lds_ptr(m.tab);
#pragma unroll
                for (uint32_t sbi = 0; sbi < kSbsPerChunk; ++sbi) {
                    const uint32_t sb = sb_start + sbi;
                    chunk_sum += decode_sb<kGFmt>(make_rsrc(w_tile + uint64_t(sb) * kSbBytes, kGTb),
                                                  reinterpret_cast<CPtrF>(k.u + uint64_t(sb) * 256u * 4u),
                                                  voff4, voff2, tab);
                }
            } else {
                const uint64_t w_tile = w_base + uint64_t(8u) * kGTb + uint64_t(tg) * kUTb;
                const Lds tab = lds_ptr(m.tab + kGTabWords);
#pragma unroll
                for (uint32_t sbi = 0; sbi < kSbsPerChunk; ++sbi) {
                    const uint32_t sb = sb_start + sbi;
                    chunk_sum += decode_sb<kUFmt>(make_rsrc(w_tile + uint64_t(sb) * kSbBytes, kUTb),
                                                  reinterpret_cast<CPtrF>(k.u + uint64_t(sb) * 256u * 4u),
                                                  voff4, voff2, tab);
                }
            }
        }
#if VJ_GU_SHARE == 6
        m.sums[tid >> 6][lane] = chunk_sum;
        __syncthreads();
        if (tid >= 64u) return;
        {
            float gv[kChunks], uv[kChunks];
#pragma unroll
            for (uint32_t c = 0; c < kChunks; ++c) {
                gv[c] = m.sums[2u*c][lane];
                uv[c] = m.sums[2u*c+1u][lane];
            }
#else
#if VJ_GU_PART == 1
        constexpr uint32_t chunk_words = 128u, up_words = 64u;
        const uint32_t part_base = (slot * 8u + tg) * kChunks * chunk_words;
#elif VJ_GU_PART == 2
        constexpr uint32_t chunk_words = 1024u, up_words = 512u;
        const uint32_t part_base = slot * kChunks * chunk_words + tg * 64u;
#endif
#ifdef VJ_GU_PART
        static_assert(VJ_GU_PART == 1 || VJ_GU_PART == 2);
        gp<float>(k.part)[part_base + chunk * chunk_words + wave * up_words + lane] = chunk_sum;
#else
        gp<float>(k.part)[(uint64_t(chunk) * 16u + slot) * 1024u + row_off] = chunk_sum;
#endif
        fence_l2_release();
        __syncthreads();
        if (kShare == 1u ? wave != 0u : tid >= 64u) return;
        uint32_t winner = 0u;
        if (lane == 0u) {
            auto sp = gp<uint32_t>(k.sync) + slot * 8u + tg;
            const uint32_t cur = atomic_add_rel(sp, 1u) + 1u;
            if (cur == arrivals) {
                atomic_store_rel(sp, 0u);
                winner = 1u;
            }
        }
        if (wave_uniform(winner)) {
            const uint32_t rr = tg * 64u + lane;
            const BufRsrc pr = make_rsrc(k.part, kChunks * 16u * 1024u * 4u);
#ifdef VJ_GU_PART
            const uint32_t rv = lane * 4u, sl_off = part_base * 4u;
            constexpr uint32_t cs = chunk_words * 4u, us_off = up_words * 4u;
#else
            const uint32_t rv = rr * 4u, sl_off = slot * 4096u;
            constexpr uint32_t cs = 65536u, us_off = 2048u;
#endif
            float gv[kChunks], uv[kChunks];
#pragma unroll
            for (uint32_t c = 0; c < kChunks; ++c)
                gv[c] = flt(rbuf_b32_glc(pr, rv, sl_off + c * cs));
#pragma unroll
            for (uint32_t c = 0; c < kChunks; ++c)
                uv[c] = flt(rbuf_b32_glc(pr, rv + us_off, sl_off + c * cs));
#endif
            float gs = gv[0], us = uv[0];
#pragma unroll
            for (uint32_t c = 1; c < kChunks; ++c) {
                gs += gv[c];
                us += uv[c];
            }
            gs = fminf(gs, k.clamp);
            us = fminf(fmaxf(us, -k.clamp), k.clamp);
            const float act = gs / (1.f + expf1(-gs)) * us;
#ifdef VJ_GU_SL
#ifdef VJ_GU_EARLY_WT
            emit_sl_halves(act, slot, tg, lane, early_wt, k.qa);
#else
            emit_sl_halves(act, slot, tg, lane, reinterpret_cast<CPtrF>(k.wt)[slot], k.qa);
#endif
#else
            gp<float>(k.a)[slot * 512u + rr] = act;
#endif
#ifdef VJ_GU_ENDED
            VJ_GU_ENDED(slot, tg);
#endif
        }
    } else {
        // Unpaired 1-wave (64 thr) uniform mode
        const uint32_t tile = tg * kWavesPerWg + wave;
        row_off = tile * 64u + lane;
        const uint64_t w_tile = k.w + uint64_t(eid) * k.stride + uint64_t(tile) * kGTb;
        const Lds tab = lds_ptr(m.tab);
#pragma unroll
        for (uint32_t sbi = 0; sbi < kSbsPerChunk; ++sbi) {
            const uint32_t sb = sb_start + sbi;
            chunk_sum += decode_sb<kGFmt>(make_rsrc(w_tile + uint64_t(sb) * kSbBytes, kGTb),
                                          reinterpret_cast<CPtrF>(k.u + uint64_t(sb) * 256u * 4u),
                                          voff4, voff2, tab);
        }
        gp<float>(k.part)[(uint64_t(chunk) * 16u + slot) * 1024u + row_off] = chunk_sum;
        fence_l2_release();
        const uint32_t hgrp = tg & (kHalfGroups - 1u);
        uint32_t winner = 0u;
#if !VJ_HY_PAIRED && (VJ_HY_THREADS > 64)
        __syncthreads();
        if (tid == 0u) {
            auto sp = gp<uint32_t>(k.sync) + slot * kHalfGroups + hgrp;
            const uint32_t cur = atomic_add_rel(sp, 1u) + 1u;
            if (cur == 2u * kChunks) {
                atomic_store_rel(sp, 0u);
                m.flag = 1u;
            } else {
                m.flag = 0u;
            }
        }
        __syncthreads();
        winner = m.flag;
#else
        if (tid == 0u) {
            auto sp = gp<uint32_t>(k.sync) + slot * kHalfGroups + hgrp;
            const uint32_t cur = atomic_add_rel(sp, 1u) + 1u;
            if (cur == 2u * kChunks) {
                atomic_store_rel(sp, 0u);
                winner = 1u;
            }
        }
        winner = wave_uniform(winner);
#endif
        if (winner) {
            const uint32_t rr = hgrp * kThreads + tid;
            const BufRsrc pr = make_rsrc(k.part, kChunks * 16u * 1024u * 4u);
            const uint32_t rv = rr * 4u;
            const uint32_t sl_off = slot * 4096u;
            float gv[kChunks], uv[kChunks];
#pragma unroll
            for (uint32_t c = 0; c < kChunks; ++c)
                gv[c] = flt(rbuf_b32_glc(pr, rv, sl_off + c * 65536u));
#pragma unroll
            for (uint32_t c = 0; c < kChunks; ++c)
                uv[c] = flt(rbuf_b32_glc(pr, rv + 2048u, sl_off + c * 65536u));
            float gs = gv[0], us = uv[0];
#pragma unroll
            for (uint32_t c = 1; c < kChunks; ++c) {
                gs += gv[c];
                us += uv[c];
            }
            gs = fminf(gs, k.clamp);
            us = fminf(fmaxf(us, -k.clamp), k.clamp);
            gp<float>(k.a)[slot * 512u + rr] = gs / (1.f + expf1(-gs)) * us;
        }
    }
}
}  // namespace

#ifdef VJ_GU_KERNEL
#ifdef HY41_EMU
extern "C" __global__ __launch_bounds__(kThreads, 1)
#else
extern "C" __global__ __launch_bounds__(kThreads, 1) __attribute__((amdgpu_num_vgpr(VJ_HY_VGPR)))
#endif
void VJ_HY_NAME(GuRunArgs k) {
    __shared__ Shared scratch;
    run_gu_s64(k, blockIdx.x, threadIdx.x, scratch);
}
#endif
