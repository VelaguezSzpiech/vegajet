// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash, lane decode3 (Race B): expert down for one row in 64-row coalesced tiles with scalar-loaded pre-halved activations.
// Eliminates all 136 v_readlane_b32/wave (-209k VALU), all halves() (-54k VALU), and all k.a VMEM loads by reading the
// 36 KB {xh, xr, restore} buffer (written once per expert at the end of vj_hy41_gu_s64_sl) directly into SGPRs via s_load_dwordx16.
// Uses pure lgkmcnt(0) s_barrier (no vmcnt(0) before s_barrier), single-burst kernarg load, and 64B-padded per-tile k.sync.
// Bit-for-bit equal to vj_hy41_exp_row1 (VJ_HY_DOWN) and vj_hy41_down_x64.
// Compile with -ffp-contract=off -DVJ_HY_FMT={23,21,18} -DVJ_SL_G={768,384} -DVJ_HY_VGPR=32.
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "core/ggml_iq_tables.hpp"
#include "ops/kernels/hy41/vj_hy41_down_sl_abi.hpp"

#ifndef VJ_HY_NAME
#define VJ_HY_NAME vj_hy41_down_sl
#endif
#ifndef VJ_HY_VGPR
#define VJ_HY_VGPR 32
#endif
#ifndef VJ_SL_G
#define VJ_SL_G 768
#endif

namespace {
using namespace vegajet::hy41;
using namespace vegajet::hy41::simd;

constexpr uint32_t kGroups = VJ_SL_G;
static_assert(kGroups == 768u || kGroups == 384u || kGroups == 192u || kGroups == 96u);
constexpr uint32_t kWaves = 1536u / kGroups;
constexpr uint32_t kLanes = 64u * kWaves;
constexpr uint32_t F = VJ_HY_FMT, kTile = down_sl_tile(F);
constexpr uint32_t kWords = F == 23u ? 256u : F == 21u ? 1024u : 512u;

constexpr uint32_t f16_of(int v) {
    if (v == 0) return 0u;
    const uint32_t s = v < 0 ? 0x8000u : 0u;
    uint32_t m = v < 0 ? uint32_t(-v) : uint32_t(v), e = 0u;
    while ((m >> e) > 1u) ++e;
    return s | (e + 15u) << 10 | ((m << (10u - e)) & 0x3ffu);
}
struct Tab { uint32_t w[kWords]; };
constexpr Tab make_tab() {
    namespace t = vegajet::ggml_tables;
    Tab r{};
    if constexpr (F == 23u) {
        for (uint32_t i = 0; i < 256u; ++i)
            r.w[i] = f16_of(t::kvalues_iq4nl[i & 15u]) | f16_of(t::kvalues_iq4nl[i >> 4]) << 16;
    } else {
        for (uint32_t i = 0; i < kWords / 2u; ++i) {
            const uint32_t g = F == 21u ? t::iq3s_grid[i] : t::iq3xxs_grid[i];
            r.w[2u * i] = f16_of(int(g & 255u)) | f16_of(int((g >> 8) & 255u)) << 16;
            r.w[2u * i + 1u] = f16_of(int((g >> 16) & 255u)) | f16_of(int(g >> 24)) << 16;
        }
    }
    return r;
}
alignas(16) __constant__ constexpr Tab kTab = make_tab();
struct alignas(16) Shared {
    uint32_t tab[kWords >= kLanes ? kWords : kLanes];
#ifdef VJ_SL_SEPARATE
    float exchange[kLanes];
#endif
};

#ifdef HY41_EMU
template <class T> using C = const T*;
inline uint32_t uni(uint32_t v) { return uint32_t(::emu::wave_exchange(v)[0]); }
struct Buf { const uint8_t* p; };
inline Buf buf(uint64_t b, uint32_t) { return {reinterpret_cast<const uint8_t*>(b)}; }
inline uint32_t ld4(Buf r, uint32_t v, uint32_t s) { uint32_t x; memcpy(&x, r.p + v + s, 4); return x; }
inline uint32_t ld4_new(Buf r, uint32_t v, uint32_t s) { return ld4(r, v, s); }
inline uint32_t ld2(Buf r, uint32_t v, uint32_t s) { uint16_t x; memcpy(&x, r.p + v + s, 2); return x; }
inline void stored() {}
inline void lds_barrier() { __syncthreads(); }
inline uint32_t count(uint32_t* p) { return (*p)++; }
inline uint32_t bfi(uint32_t m, uint32_t a, uint32_t b) { return (m & a) | (~m & b); }
inline void dot2s(uint32_t w, uint32_t xh, uint32_t xr, float& h, float& r) { dot2(w, xh, xr, h, r); }
struct u32x16 { uint32_t v[16]; uint32_t operator[](uint32_t i) const { return v[i]; } };
struct u32x8  { uint32_t v[8];  uint32_t operator[](uint32_t i) const { return v[i]; } };
inline u32x16 load_s16(uint64_t a) { u32x16 r; memcpy(r.v, reinterpret_cast<const void*>(a), 64); return r; }
inline u32x8  load_s8 (uint64_t a) { u32x8  r; memcpy(r.v, reinterpret_cast<const void*>(a), 32); return r; }
#define KEEP(x) (void)(x)
#else
template <class T> using C = const T __attribute__((address_space(4)))*;
__device__ __forceinline__ uint32_t uni(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }
using Buf = __amdgpu_buffer_rsrc_t;
__device__ __forceinline__ Buf buf(uint64_t b, uint32_t n) { return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(b), 0, n, 0x27facu); }
__device__ __forceinline__ uint32_t ld4(Buf r, uint32_t v, uint32_t s) { asm("" : "+s"(s)); return __builtin_amdgcn_raw_buffer_load_b32(r, v, s, 0); }
__device__ __forceinline__ uint32_t ld4_new(Buf r, uint32_t v, uint32_t s) { return __builtin_amdgcn_raw_buffer_load_b32(r, v, s, 1); }
__device__ __forceinline__ uint32_t ld2(Buf r, uint32_t v, uint32_t s) { asm("" : "+s"(s)); return uint16_t(__builtin_amdgcn_raw_buffer_load_b16(r, v, s, 0)); }
__device__ __forceinline__ void stored() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
__device__ __forceinline__ void lds_barrier() { asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory"); }
#ifdef VJ_SL_WINNER
__device__ __forceinline__ uint32_t count(G<uint32_t> p) { return __hip_atomic_fetch_add((uint32_t*)p, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT); }
#else
__device__ __forceinline__ uint32_t count(G<uint32_t> p) { return __hip_atomic_fetch_add((uint32_t*)p, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT); }
#endif
__device__ __forceinline__ uint32_t bfi(uint32_t m, uint32_t a, uint32_t b) { uint32_t o; asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(o) : "s"(m), "v"(a), "v"(b)); return o; }
__device__ __forceinline__ void dot2s(uint32_t w, uint32_t xh, uint32_t xr, float& h, float& r) {
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(h) : "v"(w), "s"(xh));
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(r) : "v"(w), "s"(xr));
}
using u32x16 = uint32_t __attribute__((ext_vector_type(16)));
using u32x8  = uint32_t __attribute__((ext_vector_type(8)));
__device__ __forceinline__ u32x16 load_s16(uint64_t a) { return *reinterpret_cast<C<u32x16>>(a); }
__device__ __forceinline__ u32x8  load_s8 (uint64_t a) { return *reinterpret_cast<C<u32x8>>(a); }
#define KEEP(x) asm volatile("" : "+v"(x))
#endif
#define UNR _Pragma("unroll")
#define BAR() __builtin_amdgcn_sched_barrier(0)

struct Raw { uint32_t a, b, c, d; };
__device__ __forceinline__ Raw fetch(Buf w, uint32_t v4, uint32_t g) {
    Raw r{};
    if constexpr (F == 23u) {
        const uint32_t s = 512u + g * 1024u;
        r.a = ld4(w, v4, s), r.b = ld4(w, v4 + 256u, s), r.c = ld4(w, v4 + 512u, s), r.d = ld4(w, v4 + 768u, s);
    } else {
        const uint32_t s = (F == 21u ? 896u : 128u) + g * 768u;
        r.a = ld4(w, v4, s), r.b = ld4(w, v4 + 256u, s), r.c = ld4(w, v4 + 512u, s);
    }
    return r;
}

__device__ __forceinline__ uint32_t signs7(uint32_t s) {
#ifdef HY41_EMU
    const uint32_t e = s | (__builtin_popcount(s) & 1u) << 7;
    return (e << 9) | (e << 24);
#else
    uint32_t p, h, m;
    asm("v_bcnt_u32_b32 %0, %1, 0" : "=v"(p) : "v"(s));
    asm("v_lshlrev_b32 %0, 24, %1" : "=v"(h) : "v"(s));
    asm("v_lshl_or_b32 %0, %1, 31, %2" : "=v"(h) : "v"(p), "v"(h));
    asm("v_lshl_or_b32 %0, %1, 9, %2" : "=v"(m) : "v"(s), "v"(h));
    return m;
#endif
}

__device__ __forceinline__ float term_sl(const Raw& r, uint32_t odd, uint32_t bits9, float scale,
                                         const uint32_t* xh, const uint32_t* xr, float rest_s, Lds tab) {
    float h = 0.f, l = 0.f;
    if constexpr (F == 23u) {
        const uint32_t q[2] = {odd ? r.c : r.a, odd ? r.d : r.b};
        uint32_t two = 2u, t[8];
UNR     for (uint32_t i = 0; i < 2u; ++i) {
            t[4u * i + 0u] = lds_at<uint32_t>(tab, byte_shl<0>(q[i], two));
            t[4u * i + 1u] = lds_at<uint32_t>(tab, byte_shl<1>(q[i], two));
            t[4u * i + 2u] = lds_at<uint32_t>(tab, byte_shl<2>(q[i], two));
            t[4u * i + 3u] = lds_at<uint32_t>(tab, byte_shl<3>(q[i], two));
        }
        BAR();
UNR     for (uint32_t k = 0; k < 8u; ++k) dot2s(t[k], xh[k], xr[k], h, l);
    } else {
        const uint32_t q = odd ? r.b : r.a, three = 3u, n = odd ? bits9 >> 4 : bits9;
        uint32_t o[4] = {byte_shl<0>(q, three), byte_shl<1>(q, three), byte_shl<2>(q, three), byte_shl<3>(q, three)}, sg[2];
        if constexpr (F == 21u) {
            o[0] |= (n << 11) & 0x800u;
            o[1] |= (n << 10) & 0x800u;
            o[2] |= (n <<  9) & 0x800u;
            o[3] |= (n <<  8) & 0x800u;
            sg[0] = odd ? r.c << 8 : r.c;
            sg[1] = sg[0] << 4;
        } else {
            sg[0] = signs7((odd ? r.c >> 14 : r.c) & 127u);
            sg[1] = signs7((odd ? r.c >> 21 : r.c >> 7) & 127u);
        }
        uint64_t t[4];
UNR     for (uint32_t i = 0; i < 4u; ++i) t[i] = lds_at<uint64_t>(tab, o[i]);
        BAR();
UNR     for (uint32_t k = 0; k < 8u; ++k) {
            const uint32_t s = F == 21u ? sg[k >> 2] << (k & 3u) : sg[k >> 2] << (6u - 2u * (k & 3u));
            dot2s(bfi(0x7fff7fffu, uint32_t(t[k >> 1] >> (32u * (k & 1u))), s), xh[k], xr[k], h, l);
        }
    }
    const float v = scale * fmaf(l, 1.f / 1024.f, h);
    return v * rest_s;
}

constexpr uint32_t kGridQuads = kWords / 4u;
struct TabLoad {
    WideQ v[(kGridQuads + kLanes - 1u) / kLanes];
    __device__ __forceinline__ void ask(uint32_t tid) {
        const auto t = gp<const WideQ>(reinterpret_cast<uint64_t>(kTab.w));
        if constexpr (kGridQuads <= kLanes) {
            if (uni(tid >> 6) < (kGridQuads + 63u) / 64u) v[0] = t[tid % kGridQuads];
        } else {
            constexpr uint32_t kTurns = (kGridQuads + kLanes - 1u) / kLanes;
UNR         for (uint32_t i = 0; i < kTurns; ++i) v[i] = t[(tid + kLanes * i) % kGridQuads];
        }
    }
    __device__ __forceinline__ void put(uint32_t tid, Shared& m) const {
        auto* t = reinterpret_cast<WideQ*>(m.tab);
        if constexpr (kGridQuads <= kLanes) {
            if (uni(tid >> 6) < (kGridQuads + 63u) / 64u) t[tid % kGridQuads] = v[0];
        } else {
            constexpr uint32_t kTurns = (kGridQuads + kLanes - 1u) / kLanes;
UNR         for (uint32_t i = 0; i < kTurns; ++i) t[(tid + kLanes * i) % kGridQuads] = v[i];
        }
    }
};

__device__ __forceinline__ bool comes_last(uint64_t counter, uint32_t lane, uint32_t all) {
    stored();
    uint32_t last = 0u;
    if (lane == 0u) {
        const auto n = gp<uint32_t>(counter);
        if (count(n) == all - 1u) {
#if defined(VJ_SL_WINNER) && !defined(HY41_EMU)
            // Every preceding increment is a release in this RMW sequence.
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
#endif
            *n = 0u; last = 1u;
        }
    }
    return uni(last) != 0u;
}

__device__ __forceinline__ void run_down_sl(const DownSlArgs& k, uint32_t group, uint32_t tid, Shared& m) {
    uint64_t kw = k.w, kids = k.ids, kqa = k.qa;
    uint32_t kstride = k.stride, kabi = k.abi;
#ifndef HY41_EMU
    asm volatile("" : "+s"(kw), "+s"(kids), "+s"(kqa), "+s"(kstride), "+s"(kabi));
#endif
    if (uni((kabi ^ kDownSlAbi) | (group >= kGroups ? 1u : 0u)) != 0u) return;

#ifdef VJ_SL_STRIPS
    // A permutation only. In round-robin placement groups 60 apart access
    // neighbouring tiles of roughly the same expert, sharing scalar lines.
    static_assert(kGroups == 768u || kGroups == 192u);
    const uint32_t flat = (group % 12u) * (kGroups / 12u) + group / 12u;
    group = uni((flat % 24u) * (kGroups / 24u) + flat / 24u);
#endif
    const uint32_t lane = tid & 63u, v4 = lane * 4u;
    const uint32_t wave = uni(tid >> 6);
    constexpr uint32_t fan = kGroups / 24u;
    const uint32_t place = kGroups <= 192u ? uni((group % fan) * (kWaves / 4u) + wave / 4u) : uni(group & 15u);
    uint32_t blk, w_in_blk, tile;
    if constexpr (kGroups <= 192u) {
        blk = (wave >> 1u) & 1u;
        w_in_blk = wave & 1u;
        tile = (group / fan) + (group % fan) * (24u / fan);
        tile -= tile >= 24u ? 24u : 0u;
    } else if constexpr (kGroups == 768u) {
        blk = uni((group >> 4) & 1u);
        w_in_blk = wave;
        tile = (group >> 5) + (place & 7u) * 3u + blk * 12u;
        tile -= tile >= 48u ? 48u : tile >= 24u ? 24u : 0u;
    } else {
        blk = uni(wave >> 1);
        w_in_blk = uni(wave & 1u);
        tile = (group >> 4) + (place & 7u) * 3u;
        tile -= tile >= 48u ? 48u : tile >= 24u ? 24u : 0u;
    }
    tile = uni(tile);

    TabLoad tab_ld; tab_ld.ask(tid);
    const uint32_t e = reinterpret_cast<C<uint32_t>>(kids)[place];
    const uint64_t qa = kqa + uint64_t(place * 4u + blk * 2u + w_in_blk) * kDownSlQuarterBytes;

    const u32x8 rest_all = load_s8(qa + 512u);
    u32x16 xh_cur = load_s16(qa + 0u);
    u32x16 xr_cur = load_s16(qa + 256u);
#ifdef VJ_SL_EARLY
    BAR();
#endif

    const Buf w = buf(kw + uint64_t(e) * kstride + uint64_t(blk * kDownSlTiles + tile) * kTile, kTile);
    const uint32_t g0 = uni(w_in_blk * 4u);

    uint32_t dw = ld2(w, lane * 2u, 0u), hi = 0u, sc = 0u;
    if constexpr (F == 23u) hi = ld2(w, lane * 2u, 128u), sc = ld4(w, v4, 256u);
    if constexpr (F == 21u) hi = ld4(w, v4, 384u + w_in_blk * 256u), sc = ld4(w, v4, 128u);
    Raw next = fetch(w, v4, g0);
    BAR();
    tab_ld.put(tid, m);
    lds_barrier();

    const Lds tab = lds_ptr(m.tab);
    const float d = half(dw);
    float s2[2], pair_v = 0.f;

UNR for (uint32_t i = 0; i < 4u; ++i) {
        const uint32_t g = g0 + i;
        const Raw r = next;
        if (i + 1u < 4u) next = fetch(w, v4, g + 1u);
        BAR();
        uint32_t xh_a[16], xr_a[16];
UNR     for (uint32_t kk = 0; kk < 16u; ++kk) xh_a[kk] = xh_cur[kk], xr_a[kk] = xr_cur[kk];
        const float rest0 = flt(rest_all[2u * i]);
        const float rest1 = flt(rest_all[2u * i + 1u]);

        const uint32_t n = (F == 21u) ? ((hi >> (8u * i)) & 255u) : 0u;
        float sc_f;
        if constexpr (F == 23u)
            sc_f = d * static_cast<float>(static_cast<int>(((sc >> (4u * g)) & 15u) | ((hi >> (2u * g)) & 3u) << 4) - 32);
        else if constexpr (F == 21u)
            sc_f = d * static_cast<float>(2u * ((sc >> (4u * g)) & 15u) + 1u);
        else
            sc_f = d * ((static_cast<float>(r.c >> 28) + .5f) * .5f);

        const float t0 = term_sl(r, 0u, n, sc_f, xh_a,      xr_a,      rest0, tab);
        const float t1 = term_sl(r, 1u, n, sc_f, xh_a + 8u, xr_a + 8u, rest1, tab);
        if (i + 1u < 4u) {
            xh_cur = load_s16(qa + (i + 1u) * 64u);
            xr_cur = load_s16(qa + 256u + (i + 1u) * 64u);
        }
        float both = t1 + t0;
        KEEP(both);
        if (i & 1u) s2[i >> 1] = both + pair_v;
        else pair_v = both;
    }
    float block = s2[1] + s2[0];

#ifdef VJ_SL_SEPARATE
    // No wave writes the lookup table after setup. One group barrier still
    // separates exchange stores from the reducing wave's reads.
    float* over = m.exchange;
#else
    lds_barrier();
    float* over = reinterpret_cast<float*>(m.tab);
#endif
    if constexpr (kGroups <= 192u) {
        if (wave != 0u) over[tid] = block;
        lds_barrier();
        if (wave != 0u) return;
        float b[kWaves / 2u];
UNR     for (uint32_t j = 0; j < kWaves / 2u; ++j)
            b[j] = over[lane + (2u*j+1u)*64u] + (j ? over[lane + 2u*j*64u] : block);
        float sum = ((b[0]+b[1])+b[2])+b[3];
        if constexpr (kGroups == 96u) sum = (((b[4]+b[5])+b[6])+b[7]) + sum;
        gp<float>(k.part)[(tile * fan + group % fan)*64u + lane] = sum;
        if (!comes_last(k.sync + tile * kDownSlSyncStride, lane, fan)) return;
        const Buf p = buf(k.part + uint64_t(tile) * fan * 256u, fan * 256u);
        float x[fan];
UNR     for (uint32_t j = 0; j < fan; ++j) x[j] = flt(ld4_new(p, v4 + j*256u, 0u));
        if constexpr (fan == 8u)
            gp<float>(k.out)[tile*64u + lane] = ((x[7]+x[6])+(x[5]+x[4])) + ((x[3]+x[2])+(x[1]+x[0]));
        else gp<float>(k.out)[tile*64u + lane] = (x[3]+x[2])+(x[1]+x[0]);
    } else if constexpr (kGroups == 768u) {
        if (wave == 1u) over[lane] = block;
        lds_barrier();
        if (wave != 0u) return;
        block = over[lane] + block;
        gp<float>(k.part)[(tile * 32u + place * 2u + blk) * 64u + lane] = block;
        if (!comes_last(k.sync + tile * kDownSlSyncStride, lane, 32u)) return;
        const Buf p = buf(k.part + uint64_t(tile) * 32u * 256u, 32u * 256u);
        float b[32];
UNR     for (uint32_t i = 0; i < 32u; ++i) b[i] = flt(ld4_new(p, v4 + (i % 16u) * 256u, i & 16u ? 4096u : 0u));
        float x[8];
UNR     for (uint32_t i = 0; i < 8u; ++i) x[i] = ((b[4u * i] + b[4u * i + 1u]) + b[4u * i + 2u]) + b[4u * i + 3u];
        gp<float>(k.out)[tile * 64u + lane] = ((x[7] + x[6]) + (x[5] + x[4])) + ((x[3] + x[2]) + (x[1] + x[0]));
    } else {
        if (wave != 0u) over[(wave - 1u) * 64u + lane] = block;
        lds_barrier();
        if (wave != 0u) return;
        const float b0 = over[lane] + block;
        const float b1 = over[128u + lane] + over[64u + lane];
        const uint32_t ep = uni(place >> 1);
        if ((place & 1u) == 0u) {
            gp<float>(k.part)[(tile * 24u + ep * 3u + 0u) * 64u + lane] = b0 + b1;
        } else {
            gp<float>(k.part)[(tile * 24u + ep * 3u + 1u) * 64u + lane] = b0;
            gp<float>(k.part)[(tile * 24u + ep * 3u + 2u) * 64u + lane] = b1;
        }
        if (!comes_last(k.sync + tile * kDownSlSyncStride, lane, 16u)) return;
        const Buf p = buf(k.part + uint64_t(tile) * 24u * 256u, 24u * 256u);
        float b[24];
UNR     for (uint32_t i = 0; i < 24u; ++i) b[i] = flt(ld4_new(p, v4 + (i % 16u) * 256u, i >= 16u ? 4096u : 0u));
        float x[8];
UNR     for (uint32_t i = 0; i < 8u; ++i) x[i] = (b[3u * i] + b[3u * i + 1u]) + b[3u * i + 2u];
        gp<float>(k.out)[tile * 64u + lane] = ((x[7] + x[6]) + (x[5] + x[4])) + ((x[3] + x[2]) + (x[1] + x[0]));
    }
}
}  // namespace

#ifndef HY41_EMU
extern "C" __global__ __launch_bounds__(kLanes, 1) __attribute__((amdgpu_num_vgpr(VJ_HY_VGPR))) void VJ_HY_NAME(const DownSlArgs k) {
    __shared__ Shared m;
    run_down_sl(k, blockIdx.x, threadIdx.x, m);
}
#endif
