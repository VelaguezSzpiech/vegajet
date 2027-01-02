// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash, lane split: expert down for one row in tiles of 64 rows, bit for bit the result of vj_hy41_exp_row1.hip (VJ_HY_DOWN). Arguments, layout and
// the order of additions: vj_hy41_down_x64_abi.hpp. One group = 64 rows x one block of 256 columns of one expert, two waves with 128 columns each.
// No group waits for another one: each leaves its 64 block sums in card memory and counts; the group that counts to 32 reads them all and adds.
// Compile with -ffp-contract=off. VJ_HY_FMT 23 IQ4_XS, 21 IQ3_S, 18 IQ3_XXS.
// VJ_X64_GU=1: expert gate/up in the same form, bit for bit vj_hy41_exp_row1.hip without VJ_HY_DOWN; also 22 IQ2_S and 16 IQ2_XXS.
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "core/ggml_iq_tables.hpp"
#include "ops/kernels/hy41/vj_hy41_down_x64_abi.hpp"
#ifndef VJ_X64_WAVES
#define VJ_X64_WAVES 2                                     // 1: one wave does all 256 columns of its group, no barrier at all
#endif
#ifndef VJ_X64_AHEAD
#define VJ_X64_AHEAD 1                                     // pieces of 32 columns asked for before they are needed
#endif
#ifndef VJ_X64_GU
#define VJ_X64_GU 0                                        // 1: gate and up with SwiGLU
#endif
#ifndef VJ_HY_NAME
#define VJ_HY_NAME vj_hy41_down_x64
#endif
// Fused use (vj_hy41_join.hip): VJ_X64_ROLE a namespace, VJ_X64_READY_AT(place, half) waits until 128 activations are there. No kernel then.
#ifndef VJ_X64_ROLE
#define VJ_X64_ROLE
#define VJ_X64_KERNEL 1
#endif
#ifndef VJ_X64_ARGS
#define VJ_X64_ARGS DownX64Args
#endif
namespace VJ_X64_ROLE {
using namespace vegajet::hy41;
using namespace vegajet::hy41::simd;
#if VJ_X64_GU
using X64Args = GuX64Args;
#define X64_RUN run_gu_x64
#else
using X64Args = DownX64Args;
#define X64_RUN run_down_x64
#endif
constexpr uint32_t kWaves = VJ_X64_WAVES, kLanes = 64u * kWaves, kAhead = VJ_X64_AHEAD, F = VJ_HY_FMT, kTile = down_x64_tile(F), kWords = F == 23u ? 256u : F == 21u ? 1024u : F == 22u ? 676u : F == 16u ? 1024u : 512u;
constexpr uint32_t f16_of(int v) {               // small integers, exact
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
    if constexpr (F == 23u) for (uint32_t i = 0; i < 256u; ++i) r.w[i] = f16_of(t::kvalues_iq4nl[i & 15u]) | f16_of(t::kvalues_iq4nl[i >> 4]) << 16;
    else if constexpr (F == 22u) for (uint32_t i = 0; i < 1024u; ++i) {       // half a grid entry is one of 81 words of three values: two numbers of a byte, then the words
        uint64_t g = t::iq2s_grid[i];
        for (uint32_t j = 0; j < 2u; ++j) {
            uint32_t id = 0u, power = 1u, w[2] = {0u, 0u};
            for (uint32_t c = 0; c < 4u; ++c, power *= 3u, g >>= 8) {
                const uint32_t v = uint32_t(g & 255u);
                id += (v == 8u ? 0u : v == 25u ? 1u : 2u) * power, w[c / 2u] |= f16_of(int(v)) << (16u * (c & 1u));
            }
            r.w[i / 2u] |= id << (16u * (i & 1u) + 8u * j), r.w[512u + 2u * id] = w[0], r.w[513u + 2u * id] = w[1];
        }
    }
    else if constexpr (F == 16u) for (uint32_t i = 0; i < 256u; ++i) {
        uint64_t g = t::iq2xxs_grid[i];
        for (uint32_t j = 0; j < 4u; ++j, g >>= 16) r.w[4u * i + j] = f16_of(int(g & 255u)) | f16_of(int((g >> 8) & 255u)) << 16;
    }
    else for (uint32_t i = 0; i < kWords / 2u; ++i) {
        const uint32_t g = F == 21u ? t::iq3s_grid[i] : t::iq3xxs_grid[i];
        r.w[2u * i] = f16_of(int(g & 255u)) | f16_of(int((g >> 8) & 255u)) << 16;
        r.w[2u * i + 1u] = f16_of(int((g >> 16) & 255u)) | f16_of(int(g >> 24)) << 16;
    }
    return r;
}
alignas(16) __constant__ constexpr Tab kTab = make_tab();
struct alignas(16) Shared { uint32_t tab[kWords]; };

#ifdef HY41_EMU
template <class T> using C = const T*;
inline uint32_t uni(uint32_t v) { return uint32_t(::emu::wave_exchange(v)[0]); }
inline uint32_t rl(uint32_t v, uint32_t i) { return uint32_t(::emu::wave_exchange(v)[i]); }
inline float mirror8(float v) { return flt(uint32_t(::emu::wave_exchange(bits(v))[(::emu::g_cur & 63u) ^ 7u])); }
struct Buf { const uint8_t* p; };
inline Buf buf(uint64_t b, uint32_t) { return {reinterpret_cast<const uint8_t*>(b)}; }
inline uint32_t ld4(Buf r, uint32_t v, uint32_t s) { uint32_t x; memcpy(&x, r.p + v + s, 4); return x; }
inline uint32_t ld4_new(Buf r, uint32_t v, uint32_t s) { return ld4(r, v, s); }
inline uint32_t ld2(Buf r, uint32_t v, uint32_t s) { uint16_t x; memcpy(&x, r.p + v + s, 2); return x; }
inline void stored() {}
inline uint32_t count(uint32_t* p) { return (*p)++; }
inline uint32_t bfi(uint32_t m, uint32_t a, uint32_t b) { return (m & a) | (~m & b); }
template <int I> inline float rest(float x, float boost, uint32_t h) { return x * boost - half(h >> (16 * I)); }
inline void dot2s(uint32_t w, uint32_t xh, uint32_t xr, float& h, float& r) { dot2(w, xh, xr, h, r); }
#else
template <class T> using C = const T __attribute__((address_space(4)))*;
__device__ __forceinline__ uint32_t uni(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }
__device__ __forceinline__ uint32_t rl(uint32_t v, uint32_t i) { return __builtin_amdgcn_readlane(v, i); }
__device__ __forceinline__ float mirror8(float v) { return flt(__builtin_amdgcn_mov_dpp(bits(v), 0x141, 0xf, 0xf, true)); }      // row_half_mirror
using Buf = __amdgpu_buffer_rsrc_t;
__device__ __forceinline__ Buf buf(uint64_t b, uint32_t n) { return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(b), 0, n, 0x27facu); }
__device__ __forceinline__ uint32_t ld4(Buf r, uint32_t v, uint32_t s) { asm("" : "+s"(s)); return __builtin_amdgcn_raw_buffer_load_b32(r, v, s, 0); }
__device__ __forceinline__ uint32_t ld4_new(Buf r, uint32_t v, uint32_t s) { return __builtin_amdgcn_raw_buffer_load_b32(r, v, s, 1); }
__device__ __forceinline__ uint32_t ld2(Buf r, uint32_t v, uint32_t s) { asm("" : "+s"(s)); return uint16_t(__builtin_amdgcn_raw_buffer_load_b16(r, v, s, 0)); }
__device__ __forceinline__ void stored() { asm volatile("s_waitcnt vmcnt(0)" ::: "memory"); }
__device__ __forceinline__ uint32_t count(G<uint32_t> p) { return __hip_atomic_fetch_add((uint32_t*)p, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT); }
__device__ __forceinline__ uint32_t bfi(uint32_t m, uint32_t a, uint32_t b) { uint32_t o; asm("v_bfi_b32 %0, %1, %2, %3" : "=v"(o) : "s"(m), "v"(a), "v"(b)); return o; }
// x * boost - half I of h, with the instruction that the old kernel has there (boost is 1 or 2^16, so the product is exact)
template <int I> __device__ __forceinline__ float rest(float x, float boost, uint32_t h) {
    float o;
    if constexpr (I) asm("v_fma_mix_f32 %0, %1, %2, -%3 op_sel:[0,0,1] op_sel_hi:[0,0,1]" : "=v"(o) : "v"(x), "v"(boost), "v"(h));
    else asm("v_fma_mix_f32 %0, %1, %2, -%3 op_sel_hi:[0,0,1]" : "=v"(o) : "v"(x), "v"(boost), "v"(h));
    return o;
}
// dot2 of simd.hiph with the input pair in a scalar register: same operands in the same places
__device__ __forceinline__ void dot2s(uint32_t w, uint32_t xh, uint32_t xr, float& h, float& r) {
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(h) : "v"(w), "s"(xh));
    asm("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(r) : "v"(w), "s"(xr));
}
#endif
#ifdef HY41_EMU
#define KEEP(x) (void)(x)
#else
#define KEEP(x) asm volatile("" : "+v"(x))
#endif
#define UNR _Pragma("unroll")
#define BAR() __builtin_amdgcn_sched_barrier(0)

// The 16 inputs of a term as the old kernel makes them: times the weight of the expert, 2^16 if all are small, two FP16 parts. Lane i of a wave holds pair i.
struct Half { uint32_t h, r; float restore; };
__device__ __forceinline__ Half halves(float x, float y, float wt) {
    x *= wt, y *= wt;
    float peak = fmaxf(__builtin_fabsf(x), __builtin_fabsf(y));
    peak = fmaxf(peak, dpp<0xb1>(peak));
    peak = fmaxf(peak, dpp<0x4e>(peak));
    peak = fmaxf(peak, mirror8(peak));                    // eight lanes, 16 columns
    const float boost = peak < .5f ? 65536.f : 1.f;
    Half o;
    o.h = pkrtz(x * boost, y * boost);
    o.r = pkrtz(rest<0>(x, boost, o.h) * 1024.f, rest<1>(y, boost, o.h) * 1024.f);
    o.restore = peak < .5f ? 1.f / 65536.f : 1.f;
    return o;
}

struct Raw { uint32_t a, b, c, d; };                      // weights of 32 columns, one row
__device__ __forceinline__ Raw fetch(Buf w, uint32_t v4, uint32_t g) {
    Raw r{};
    if constexpr (F == 23u) {
        const uint32_t s = 512u + g * 1024u;
        r.a = ld4(w, v4, s), r.b = ld4(w, v4 + 256u, s), r.c = ld4(w, v4 + 512u, s), r.d = ld4(w, v4 + 768u, s);
    } else if constexpr (F == 16u || F == 22u) {
        const uint32_t s = 128u + g * (F == 16u ? 512u : 640u);
        r.a = ld4(w, v4, s), r.b = ld4(w, v4 + 256u, s);
        if constexpr (F == 22u) r.c = ld2(w, v4 / 2u + 512u, s);
    } else {
        const uint32_t s = (F == 21u ? 896u : 128u) + g * 768u;
        r.a = ld4(w, v4, s), r.b = ld4(w, v4 + 256u, s), r.c = ld4(w, v4 + 512u, s);
    }
    return r;
}
__device__ __forceinline__ uint32_t signs7(uint32_t s) {  // seven signs and their parity, lane pairs 6, 4, 2, 0 to the left: bits 15 and 31
#ifdef HY41_EMU
    const uint32_t e = s | (__builtin_popcount(s) & 1u) << 7;
    return e << 9 | e << 24;
#else
    uint32_t p, h, m;
    asm("v_bcnt_u32_b32 %0, %1, 0" : "=v"(p) : "v"(s));
    asm("v_lshlrev_b32 %0, 24, %1" : "=v"(h) : "v"(s));
    asm("v_lshl_or_b32 %0, %1, 31, %2" : "=v"(h) : "v"(p), "v"(h));
    asm("v_lshl_or_b32 %0, %1, 9, %2" : "=v"(m) : "v"(s), "v"(h));
    return m;
#endif
}
// Term `odd` of the 32 columns: 8 pairs of weights in their order.
__device__ __forceinline__ float term(const Raw& r, uint32_t odd, uint32_t bits9, float scale, const Half& mine, uint32_t c, Lds tab) {
    float h = 0.f, l = 0.f;
    const auto mul = [&](uint32_t w, uint32_t k) { dot2s(w, rl(mine.h, c * 8u + k), rl(mine.r, c * 8u + k), h, l); };
    if constexpr (F == 23u) {
        const uint32_t q[2] = {odd ? r.c : r.a, odd ? r.d : r.b};
        uint32_t two = 2u, t[8];
UNR     for (uint32_t i = 0; i < 2u; ++i) {
            t[4u * i] = lds_at<uint32_t>(tab, byte_shl<0>(q[i], two)), t[4u * i + 1u] = lds_at<uint32_t>(tab, byte_shl<1>(q[i], two));
            t[4u * i + 2u] = lds_at<uint32_t>(tab, byte_shl<2>(q[i], two)), t[4u * i + 3u] = lds_at<uint32_t>(tab, byte_shl<3>(q[i], two));
        }
        BAR();
UNR     for (uint32_t k = 0; k < 8u; ++k) mul(t[k], k);
    } else if constexpr (F == 16u || F == 22u) {              // two entries of eight weights
        const uint32_t q = odd ? r.a >> 16 : r.a;
        uint32_t sg[2], o[4];
        if constexpr (F == 16u) {
            const uint32_t four = 4u;
            sg[0] = signs7((odd ? r.b >> 14 : r.b) & 127u), sg[1] = signs7((odd ? r.b >> 21 : r.b >> 7) & 127u);
            o[0] = byte_shl<0>(q, four), o[2] = byte_shl<1>(q, four), o[1] = o[0] + 8u, o[3] = o[2] + 8u;
        } else {
            const uint32_t n = odd ? r.c >> 4 : r.c, one = 1u, three = 3u;
            sg[0] = odd ? r.b << 8 : r.b, sg[1] = sg[0] << 4;
            const uint32_t i0 = lds_at<uint16_t>(tab, byte_shl<0>(q, one) | ((n << 9) & 0x600u)), i1 = lds_at<uint16_t>(tab, byte_shl<1>(q, one) | ((n << 7) & 0x600u));
            o[0] = 2048u + byte_shl<0>(i0, three), o[1] = 2048u + byte_shl<1>(i0, three), o[2] = 2048u + byte_shl<0>(i1, three), o[3] = 2048u + byte_shl<1>(i1, three);
        }
        uint64_t t[4];
UNR     for (uint32_t i = 0; i < 4u; ++i) t[i] = lds_at<uint64_t>(tab, o[i]);
        BAR();
UNR     for (uint32_t k = 0; k < 8u; ++k) {
            const uint32_t s = F == 22u ? sg[k >> 2] << (k & 3u) : sg[k >> 2] << (6u - 2u * (k & 3u));
            mul(bfi(0x7fff7fffu, uint32_t(t[k >> 1] >> (32u * (k & 1u))), s), k);
        }
    } else {
        const uint32_t q = odd ? r.b : r.a, three = 3u, n = odd ? bits9 >> 4 : bits9;
        uint32_t o[4] = {byte_shl<0>(q, three), byte_shl<1>(q, three), byte_shl<2>(q, three), byte_shl<3>(q, three)}, sg[2];
        if constexpr (F == 21u) {
            o[0] |= (n << 11) & 0x800u, o[1] |= (n << 10) & 0x800u, o[2] |= (n << 9) & 0x800u, o[3] |= (n << 8) & 0x800u;
            sg[0] = odd ? r.c << 8 : r.c, sg[1] = sg[0] << 4;
        } else sg[0] = signs7((odd ? r.c >> 14 : r.c) & 127u), sg[1] = signs7((odd ? r.c >> 21 : r.c >> 7) & 127u);
        uint64_t t[4];
UNR     for (uint32_t i = 0; i < 4u; ++i) t[i] = lds_at<uint64_t>(tab, o[i]);
        BAR();
UNR     for (uint32_t k = 0; k < 8u; ++k) {
            const uint32_t s = F == 21u ? sg[k >> 2] << (k & 3u) : sg[k >> 2] << (6u - 2u * (k & 3u));
            mul(bfi(0x7fff7fffu, uint32_t(t[k >> 1] >> (32u * (k & 1u))), s), k);
        }
    }
    const float v = scale * fmaf(l, 1.f / 1024.f, h);
    return v * flt(rl(bits(mine.restore), c * 8u));
}

// 64 rows of kPieces x 32 columns from piece g0 on. ask(): everything that is needed first; sum(): the terms in pairs, fours, eights (and sixteens).
template <uint32_t kPieces> struct Rows {
    uint32_t dw, hi, hi2, sc;                              // hi: ninth bits of the indices (IQ3_S), high scale bits (IQ4_XS)
    Raw next[kAhead];
    __device__ __forceinline__ void ask(Buf w, uint32_t lane, uint32_t g0) {
        const uint32_t v4 = lane * 4u;
        dw = ld2(w, lane * 2u, 0u), hi = hi2 = sc = 0u;
        if constexpr (F == 23u) hi = ld2(w, lane * 2u, 128u), sc = ld4(w, v4, 256u);
        if constexpr (F == 21u) hi = ld4(w, v4, 384u + (g0 >> 2) * 256u), sc = ld4(w, v4, 128u);
        if constexpr (F == 21u && kPieces == 8u) hi2 = ld4(w, v4, 640u);
UNR     for (uint32_t i = 0; i < kAhead; ++i) next[i] = fetch(w, v4, g0 + i);
    }
    __device__ __forceinline__ float sum(Buf w, uint32_t lane, uint32_t g0, const Half* mine, Lds tab) {
        const float d = half(dw);
        float s2[kPieces / 2u], pair = 0.f;
UNR     for (uint32_t i = 0; i < kPieces; ++i) {
            const uint32_t g = g0 + i;
            const Raw r = next[i % kAhead];
            if (i + kAhead < kPieces) next[i % kAhead] = fetch(w, lane * 4u, g + kAhead);
            BAR();
            const uint32_t n = F == 21u ? ((i < 4u ? hi : hi2) >> (8u * (i & 3u))) & 255u : 0u;
            float s[2];
            if constexpr (F == 23u) s[0] = s[1] = d * static_cast<float>(static_cast<int>(((sc >> (4u * g)) & 15u) | ((hi >> (2u * g)) & 3u) << 4) - 32);
            else if constexpr (F == 21u) s[0] = s[1] = d * static_cast<float>(2u * ((sc >> (4u * g)) & 15u) + 1u);
            else if constexpr (F == 18u) s[0] = s[1] = d * ((static_cast<float>(r.c >> 28) + .5f) * .5f);
            else if constexpr (F == 16u) s[0] = s[1] = d * ((static_cast<float>(r.b >> 28) + .5f) * .25f);
            else s[0] = d * ((static_cast<float>((r.c >> 8) & 15u) + .5f) * .25f), s[1] = d * ((static_cast<float>((r.c >> 12) & 15u) + .5f) * .25f);
            const float t0 = term(r, 0u, n, s[0], mine[i >> 2], 2u * (i & 3u), tab);
            const float t1 = term(r, 1u, n, s[1], mine[i >> 2], 2u * (i & 3u) + 1u, tab);
            float both = t1 + t0;                           // the tree of sum16: neighbours 1, 2, 4, 8 apart
            KEEP(both);                                     // here and not at the end: else two registers per term stay in use until then
            if (i & 1u) s2[i >> 1] = both + pair;
            else pair = both;
        }
        const float eight = s2[1] + s2[0];
        if constexpr (kPieces == 8u) return (s2[3] + s2[2]) + eight;
        else return eight;
    }
};
// Table into group memory: ask, then put. The barrier behind it is the caller's.
constexpr uint32_t kQuads = kWords / 4u, kTurns = (kQuads + kLanes - 1u) / kLanes;
struct TabLoad {
    WideQ v[kTurns];
    __device__ __forceinline__ void ask(uint32_t tid) { const auto t = gp<const WideQ>(reinterpret_cast<uint64_t>(kTab.w)); UNR for (uint32_t i = 0; i < kTurns; ++i) v[i] = t[(tid + kLanes * i) % kQuads]; }
    __device__ __forceinline__ void put(uint32_t tid, Shared& m) const { auto* t = reinterpret_cast<WideQ*>(m.tab); UNR for (uint32_t i = 0; i < kTurns; ++i) t[(tid + kLanes * i) % kQuads] = v[i]; }
};
// Counts this wave's sums as there; true in the one wave that comes last. It sets the counter back to zero for the next launch.
__device__ __forceinline__ bool comes_last(uint64_t counter, uint32_t lane, uint32_t all) {
    stored();
    uint32_t last = 0u;
    if (lane == 0u) {
        const auto n = gp<uint32_t>(counter);
        if (count(n) == all - 1u) { *n = 0u; last = 1u; }
    }
    return uni(last) != 0u;
}

#if VJ_X64_GU
// Group: place (16) x block of 256 columns (6) x tile (8), or half of it with one wave. Even waves gate, odd waves up; the twelfth wave of a tile ends it.
__device__ __forceinline__ void run_gu_x64(const GuX64Args& k, uint32_t group, uint32_t tid, Shared& m) {
    if (k.abi != kGuX64Abi || group >= kGuX64Waves / kWaves) return;
    const uint32_t lane = tid & 63u, id = uni(group * kWaves + (tid >> 6)), up = id & 1u, v4 = lane * 4u;
    const uint32_t place = uni((id >> 1) & 15u), rest = uni(id >> 5), blk = uni(rest % 6u), tile = uni((rest / 6u + place + blk) & 7u);
    const uint32_t e = reinterpret_cast<C<uint32_t>>(k.ids)[place];
    TabLoad t; t.ask(tid);
    float in[4];
    __builtin_memcpy(in, gp<const float>(k.u) + blk * 256u + lane * 2u, 8);
    __builtin_memcpy(in + 2, gp<const float>(k.u) + blk * 256u + 128u + lane * 2u, 8);
    const Buf w = buf(k.w + uint64_t(e) * k.stride + uint64_t(blk * 16u + up * 8u + tile) * kTile, kTile);
    Rows<8u> r; r.ask(w, lane, 0u);
    BAR();
    t.put(tid, m);
    const Half mine[2] = {halves(in[0], in[1], 1.f), halves(in[2], in[3], 1.f)};
    __syncthreads();
    const float block = r.sum(w, lane, 0u, mine, lds_ptr(m.tab));
    const uint64_t sums = k.part + uint64_t(place * 8u + tile) * 3072u;           // 12 x 64
    gp<float>(sums)[(up * 6u + blk) * 64u + lane] = block;
    if (!comes_last(k.sync + (place * 8u + tile) * 4u, lane, 12u)) return;
    const Buf p = buf(sums, 3072u);
    float q[12];
UNR for (uint32_t i = 0; i < 12u; ++i) q[i] = flt(ld4_new(p, v4 + i * 256u, 0u));
    float g = 0.f, v = 0.f;
UNR for (uint32_t b = 0; b < 6u; ++b) g += q[b], v += q[6u + b];
    g = fminf(g, k.clamp);
    v = fminf(fmaxf(v, -k.clamp), k.clamp);
    gp<float>(k.a)[place * 512u + tile * 64u + lane] = g / (1.f + expf1(-g)) * v;
}
#else
__device__ __forceinline__ void run_down_x64(const VJ_X64_ARGS& k, uint32_t group, uint32_t tid, Shared& m) {
#ifdef VJ_X64_KERNEL                                       // else the caller has checked both
    if (k.abi != kDownX64Abi || group >= kDownX64Groups) return;
#endif
    constexpr uint32_t kPieces = 8u / kWaves;
    uint32_t lane = tid & 63u, v4 = lane * 4u;
    const uint32_t wave = uni(tid >> 6);
    // Neighbouring groups take different places of the 16 and different tiles, so that they do not meet in the same part of the card memory.
    const uint32_t place = uni(group & 15u), blk = uni((group >> 4) & 1u);
    uint32_t tile = (group >> 5) + (place & 7u) * 3u + blk * 12u;
    tile -= tile >= 48u ? 48u : tile >= 24u ? 24u : 0u;
    tile = uni(tile);
    // Table, inputs, weights: all asked for before anything is waited for.
    const uint32_t e = reinterpret_cast<C<uint32_t>>(k.ids)[place];
    const float wt = reinterpret_cast<C<float>>(k.wt)[place];
    TabLoad t; t.ask(tid);
    float in[kPieces / 2u];                                // 128 columns a turn of the 64 lanes
#ifndef VJ_X64_READY_AT
    __builtin_memcpy(in, gp<const float>(k.a) + place * 512u + blk * 256u + wave * 128u + lane * 2u, 8);
#endif
    if constexpr (kWaves == 1u) __builtin_memcpy(in + 2, gp<const float>(k.a) + place * 512u + blk * 256u + 128u + lane * 2u, 8);
    const Buf w = buf(k.w + uint64_t(e) * k.stride + uint64_t(blk * kDownX64Tiles + tile) * kTile, kTile);
    const uint32_t g0 = uni(wave * kPieces);
    Rows<kPieces> r; r.ask(w, lane, g0);
    BAR();
    t.put(tid, m);
#ifdef VJ_X64_READY_AT
    static_assert(kWaves == 2u);                           // table and weights are under way; now the inputs, past level 1
    VJ_X64_READY_AT(place, blk * 2u + wave);
    lane = VJ_X64_LANE(), v4 = lane * 4u;             // made again: not kept over the wait
    {
        const uint64_t two = *gp<const volatile uint64_t>(k.a + ((place * 512u + blk * 256u + wave * 128u + lane * 2u) * 4ull));
        in[0] = flt(uint32_t(two)), in[1] = flt(uint32_t(two >> 32));
    }
#endif
    Half mine[kPieces / 4u];
UNR for (uint32_t i = 0; i < kPieces / 4u; ++i) mine[i] = halves(in[2u * i], in[2u * i + 1u], wt);
    __syncthreads();
    float block = r.sum(w, lane, g0, mine, lds_ptr(m.tab));
#ifdef VJ_X64_LANE
    lane = VJ_X64_LANE(), v4 = lane * 4u;
#endif
    if constexpr (kWaves != 1u) {
        __syncthreads();
        float* over = reinterpret_cast<float*>(m.tab);
        if (wave == 1u) over[lane] = block;
        __syncthreads();
        if (wave != 0u) return;
        block = over[lane] + block;
    }
    gp<float>(k.part)[(tile * 32u + place * 2u + blk) * 64u + lane] = block;
    if (!comes_last(k.sync + tile * 4u, lane, 32u)) return;
    const Buf p = buf(k.part + uint64_t(tile) * 32u * 256u, 32u * 256u);
    float b[32];
UNR for (uint32_t i = 0; i < 32u; ++i) b[i] = flt(ld4_new(p, v4 + (i % 16u) * 256u, i & 16u ? 4096u : 0u));
    float x[8];
UNR for (uint32_t i = 0; i < 8u; ++i) x[i] = ((b[4u * i] + b[4u * i + 1u]) + b[4u * i + 2u]) + b[4u * i + 3u];
    gp<float>(k.out)[tile * 64u + lane] = ((x[7] + x[6]) + (x[5] + x[4])) + ((x[3] + x[2]) + (x[1] + x[0]));
#ifdef VJ_X64_ENDED
    VJ_X64_ENDED();
#endif
}
#endif
}  // namespace
#if !defined(HY41_EMU) && defined(VJ_X64_KERNEL)
extern "C" __global__ __launch_bounds__(kLanes, 1) __attribute__((amdgpu_num_vgpr(VJ_HY_VGPR))) void VJ_HY_NAME(const X64Args k) {
    __shared__ Shared m;
    X64_RUN(k, blockIdx.x, threadIdx.x, m);
}
#endif
