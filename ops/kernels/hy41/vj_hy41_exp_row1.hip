// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash routed experts, exact products for one row with stationary activations (gfx906). Layouts: vj_hy41_exp_abi.hpp.
// VJ_HY_FMT 23 IQ4_XS, 21 IQ3_S, 18 IQ3_XXS, 16 IQ2_XXS, 22 IQ2_S. VJ_HY_DOWN 0: gate and up with SwiGLU, 1: down with the weighted sum over the 16 experts.
// Activations are held as two FP16 parts (hi, and 1024 x the rest), so that v_dot2_f32_f16 does two weights per instruction.
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "core/ggml_iq_tables.hpp"
#include "ops/kernels/hy41/vj_hy41_exp_abi.hpp"

#ifndef VJ_HY_FMT
#define VJ_HY_FMT 23
#endif
#ifndef VJ_HY_DOWN
#define VJ_HY_DOWN 0
#endif
#ifndef VJ_HY_AHEAD
#define VJ_HY_AHEAD 2
#endif
#ifndef VJ_HY_VGPR
#define VJ_HY_VGPR 48
#endif
#ifndef VJ_HY_NAME
#define VJ_HY_NAME vj_hy41_gu_row1_iq4xs
#endif

// Fused use: define VJ_HY_EXP_ROLE to a unique namespace, plus VJ_HY_FMT,
// VJ_HY_DOWN and VJ_HY_AHEAD, then include this file. No kernel is emitted.
// One whole workgroup calls role::run(args, logical_group, lane, scratch).
// Exactly role::kThreads lanes, consecutive from zero. The caller owns an
// aligned role::Shared; synchronize before recycling it across roles.
#ifdef VJ_HY_EXP_ROLE
namespace VJ_HY_EXP_ROLE {
#else
namespace {
#endif
using namespace vegajet::hy41;
using namespace vegajet::hy41::simd;
__device__ __forceinline__ void split2(float a, float b, uint32_t& hi, uint32_t& lo) {
    hi = pkrtz(a, b);
    const float a0 = half(hi);
    const float b0 = half(hi >> 16);
    lo = pkrtz((a - a0) * 1024.f, (b - b0) * 1024.f);
}
constexpr uint32_t f16_of(int v) {  // small integers, exact
    if (v == 0) return 0u;
    const uint32_t s = v < 0 ? 0x8000u : 0u;
    uint32_t m = v < 0 ? uint32_t(-v) : uint32_t(v), e = 0u;
    while ((m >> e) > 1u) ++e;
    return s | (e + 15u) << 10 | ((m << (10u - e)) & 0x3ffu);
}
#if VJ_HY_FMT == 23
constexpr uint32_t kTabWords = 256u;
struct Tab { uint32_t w[kTabWords]; };
constexpr Tab make_tab() {
    Tab t{};
    for (uint32_t i = 0; i < 256u; ++i)
        t.w[i] = f16_of(vegajet::ggml_tables::kvalues_iq4nl[i & 15u]) | f16_of(vegajet::ggml_tables::kvalues_iq4nl[i >> 4]) << 16;
    return t;
}
struct Row { uint2 q, h; };
struct Lane {
    uint32_t a, h;      // offsets that advance with the rows
    uint32_t s4, s2, two;
    __device__ __forceinline__ Lane(uint32_t nb, uint32_t blk, uint32_t l, uint32_t base) {
        const ExpOff o = exp_off(23u, nb, blk, l);
        a = base + o.a;
        h = base + o.h;
        s4 = (l >> 1) << 2;
        s2 = 16u + ((l >> 1) << 1);
        two = 2u;
    }
    __device__ __forceinline__ void step(uint32_t st) { a += st; h += st; }
    __device__ __forceinline__ Row fetch(G<const uint8_t> w) const {
        Row r;
        __builtin_memcpy(&r.q, w + a, 8);
        __builtin_memcpy(&r.h, w + h, 8);
        return r;
    }
    __device__ __forceinline__ float eval(const Row& r, const uint32_t* xh, const uint32_t* xr, Lds tab) const {
#ifdef VJ_HY_READONLY
        return flt(r.q.x ^ r.q.y ^ r.h.x ^ r.h.y);  // timing arm: what remains without decoding and products
#endif
        const auto at = [&](uint32_t o) { return lds_at<uint32_t>(tab, o); };
        const uint32_t t0 = at(byte_shl<0>(r.q.x, two)), t1 = at(byte_shl<1>(r.q.x, two));
        const uint32_t t2 = at(byte_shl<2>(r.q.x, two)), t3 = at(byte_shl<3>(r.q.x, two));
        const uint32_t t4 = at(byte_shl<0>(r.q.y, two)), t5 = at(byte_shl<1>(r.q.y, two));
        const uint32_t t6 = at(byte_shl<2>(r.q.y, two)), t7 = at(byte_shl<3>(r.q.y, two));
        const uint32_t ls = ubfe(r.h.y, s4, 4u) | ubfe(r.h.x, s2, 2u) << 4;
        const float d = half(r.h.x);
        const float dl = d * static_cast<float>(static_cast<int>(ls) - 32);
        float hi = 0.f, lo = 0.f;
        dot2(t0, xh[0], xr[0], hi, lo);
        dot2(t1, xh[1], xr[1], hi, lo);
        dot2(t2, xh[2], xr[2], hi, lo);
        dot2(t3, xh[3], xr[3], hi, lo);
        dot2(t4, xh[4], xr[4], hi, lo);
        dot2(t5, xh[5], xr[5], hi, lo);
        dot2(t6, xh[6], xr[6], hi, lo);
        dot2(t7, xh[7], xr[7], hi, lo);
        return dl * fmaf(lo, 1.f / 1024.f, hi);
    }
};
#elif VJ_HY_FMT == 21
constexpr uint32_t kTabWords = 1024u;
struct Tab { uint32_t w[kTabWords]; };
constexpr Tab make_tab() {
    Tab t{};
    for (uint32_t i = 0; i < 512u; ++i) {
        const uint32_t g = vegajet::ggml_tables::iq3s_grid[i];
        t.w[2u * i] = f16_of(int(g & 255u)) | f16_of(int((g >> 8) & 255u)) << 16;
        t.w[2u * i + 1u] = f16_of(int((g >> 16) & 255u)) | f16_of(int(g >> 24)) << 16;
    }
    return t;
}
struct Row { uint32_t A, h; uint16_t B, d; };
struct P { uint32_t x, y; };
struct Lane {
    uint32_t a, b, h, d;
    uint32_t sn, ss, three;
    __device__ __forceinline__ Lane(uint32_t nb, uint32_t blk, uint32_t l, uint32_t base) {
        const ExpOff o = exp_off(21u, nb, blk, l);
        a = base + o.a;
        b = base + o.b;
        h = base + o.h;
        d = base + o.d;
        sn = 4u * (l & 3u);
        ss = 16u + 4u * ((l >> 1) & 1u);
        three = 3u;
    }
    __device__ __forceinline__ void step(uint32_t st) { a += st; b += st; h += st; d += st; }
    __device__ __forceinline__ Row fetch(G<const uint8_t> w) const {
        Row r;
        __builtin_memcpy(&r.A, w + a, 4);
        __builtin_memcpy(&r.B, w + b, 2);
        __builtin_memcpy(&r.h, w + h, 4);
        __builtin_memcpy(&r.d, w + d, 2);
        return r;
    }
    __device__ __forceinline__ float eval(const Row& r, const uint32_t* xh, const uint32_t* xr, Lds tab) const {
#ifdef VJ_HY_READONLY
        return flt(r.A ^ r.h ^ r.B ^ r.d);  // timing arm: what remains without decoding and products
#endif
        const auto at = [&](uint32_t o) { const uint64_t v = lds_at<uint64_t>(tab, o); return P{static_cast<uint32_t>(v), static_cast<uint32_t>(v >> 32)}; };
        const uint32_t n = r.h >> sn, B = r.B;
        const P t0 = at(byte_shl<0>(r.A, three) | ((n << 11) & 0x800u)), t1 = at(byte_shl<2>(r.A, three) | ((n << 10) & 0x800u));
        const P t2 = at(byte_shl<0>(B, three) | ((n << 9) & 0x800u)), t3 = at(byte_shl<1>(B, three) | ((n << 8) & 0x800u));
        const float d = half(r.d);
        const float dl = d * static_cast<float>(2u * ubfe(r.h, ss, 4u) + 1u);
        constexpr uint32_t m = 0x7fff7fffu;  // magnitude bits from the table, signs from A
        const auto sg = [&](uint32_t t, uint32_t k) { return (t & m) | ((r.A << k) & ~m); };
        float hi = 0.f, lo = 0.f;
        dot2(sg(t0.x, 0), xh[0], xr[0], hi, lo);
        dot2(sg(t0.y, 1), xh[1], xr[1], hi, lo);
        dot2(sg(t1.x, 2), xh[2], xr[2], hi, lo);
        dot2(sg(t1.y, 3), xh[3], xr[3], hi, lo);
        dot2(sg(t2.x, 4), xh[4], xr[4], hi, lo);
        dot2(sg(t2.y, 5), xh[5], xr[5], hi, lo);
        dot2(sg(t3.x, 6), xh[6], xr[6], hi, lo);
        dot2(sg(t3.y, 7), xh[7], xr[7], hi, lo);
        return dl * fmaf(lo, 1.f / 1024.f, hi);
    }
};
#elif VJ_HY_FMT == 18 || VJ_HY_FMT == 16 || VJ_HY_FMT == 22
constexpr bool iq3 = VJ_HY_FMT == 18, xxs = VJ_HY_FMT != 22;
constexpr uint32_t grids = xxs ? 256 : 1024, pairs = iq3 ? 2 : 4;
#ifdef VJ_HY_IQ2_DICT
static_assert(VJ_HY_FMT == 22);
constexpr uint32_t kTabWords = 512 + 82*2;  // 1024 pairs of byte IDs, 81 aligned entries + padding
#else
constexpr uint32_t kTabWords = grids * pairs + (xxs ? 128 : 0);
#endif
struct Tab { uint32_t w[kTabWords]; };
constexpr Tab make_tab() {
    namespace t = vegajet::ggml_tables;
    Tab tab{};
#ifdef VJ_HY_IQ2_DICT
    // Each half-grid is a base-3 word. No change to weights, signs or scales.
    for (unsigned i = 0; i < grids; ++i) {
        uint64_t g = t::iq2s_grid[i];
        for (unsigned j = 0; j < 2; ++j) {
            unsigned id = 0, power = 1;
            uint32_t tuple[2]{};
            for (unsigned k = 0; k < 4; ++k, power *= 3, g >>= 8) {
                const unsigned v = g & 255;
                if (v != 8 && v != 25 && v != 43) __builtin_trap();
                id += (v == 8 ? 0 : v == 25 ? 1 : 2) * power;
                tuple[k/2] |= f16_of(v) << (16*(k%2));
            }
            tab.w[i/2] |= id << (16*(i%2) + 8*j);
            tab.w[512+2*id] = tuple[0];
            tab.w[513+2*id] = tuple[1];
        }
    }
#else
    for (unsigned i = 0; i < grids; ++i) {
        uint64_t g = iq3 ? t::iq3xxs_grid[i] : xxs ? t::iq2xxs_grid[i] : t::iq2s_grid[i];
        for (unsigned j = 0; j < pairs; ++j, g >>= 16)
            tab.w[i*pairs+j] = f16_of(g & 255) | f16_of((g >> 8) & 255) << 16;
    }
    if constexpr (xxs) for (unsigned i = 0; i < 128; ++i)
        for (unsigned j = 0; j < 8; ++j)
            tab.w[grids*pairs+i] |= ((uint32_t(t::ksigns_iq2xs[i]) >> j) & 1u) << (15 + 16*(j%2) - j/2);
#endif
    return tab;
}
struct Row { uint32_t a, b, d; };
struct Lane {
    uint32_t a, b, d, shift;
    __device__ __forceinline__ Lane(uint32_t nb, uint32_t blk, uint32_t l, uint32_t base) {
        const auto o = exp_off(VJ_HY_FMT, nb, blk, l);
        a = base + o.a; b = base + o.b; d = base + o.d;
        shift = 16 * (l & 1);
        if constexpr (iq3) b &= ~3u;
        if constexpr (VJ_HY_FMT == 16) a &= ~7u;
    }
    __device__ __forceinline__ void step(uint32_t st) { a += st; b += st; d += st; }
    __device__ __forceinline__ Row fetch(G<const uint8_t> w) const {
        Row r{};
        __builtin_memcpy(&r.d, w + d, 2);
        if constexpr (VJ_HY_FMT == 16) {
            __builtin_memcpy(&r.a, w + a, 4);
            __builtin_memcpy(&r.b, w + a + 4, 4);
        } else {
            __builtin_memcpy(&r.a, w + a, 4);
            __builtin_memcpy(&r.b, w + b, iq3 ? 4 : 1);
        }
        return r;
    }
    __device__ __forceinline__ float eval(const Row& r, const uint32_t* xh, const uint32_t* xr, Lds tab) const {
#ifdef VJ_HY_READONLY
        return flt(r.a ^ r.b ^ r.d);
#endif
        uint32_t signs, scale, q = r.a;
        if constexpr (xxs) {
            if constexpr (!iq3) q = shift ? r.b : r.a;
            const uint32_t code = iq3 ? r.b >> shift : q >> 16;
            scale = iq3 ? ((r.b >> 14) & 3) | ((r.b >> 30) << 2) : (r.a >> 30) | ((r.b >> 30) << 2);
            const auto sg = [&](uint32_t k) { return lds_at<uint32_t>(tab, 4*(grids*pairs + (k & 127))); };
            signs = sg(code) | (sg(code >> 7) >> 4);
        } else {
            signs = ((r.a >> 8) & 0xff00u) | (r.a & 0xff000000u);
            scale = r.b >> 4;
        }
        float hi = 0, lo = 0;
#pragma unroll
        for (unsigned i = 0; i < 8/pairs; ++i) {
            uint32_t idx = (q >> (8*i)) & 255;
            if constexpr (!xxs) idx |= ((r.b >> (2*i)) & 3) << 8;
#ifdef VJ_HY_IQ2_DICT
            const uint32_t ids = lds_at<uint16_t>(tab, 2*idx);
#endif
#pragma unroll
            for (unsigned j = 0; j < pairs; j += 2) {
#ifdef VJ_HY_IQ2_DICT
                const auto t = lds_at<uint64_t>(tab, 2048 + 8*((ids >> (4*j)) & 255));
#else
                const auto t = lds_at<uint64_t>(tab, 4*(pairs*idx+j));
#endif
#pragma unroll
                for (unsigned z = 0; z < 2; ++z) {
                    const unsigned k = i*pairs + j + z;
                    const uint32_t v = uint32_t(t >> (32*z)) | ((signs << k) & 0x80008000u);
                    dot2(v, xh[k], xr[k], hi, lo);
                }
            }
        }
        return half(r.d) * ((scale + .5f) * (iq3 ? .5f : .25f)) * fmaf(lo, 1.f/1024.f, hi);
    }
};
#endif
alignas(16) __constant__ constexpr Tab kTab = make_tab();

#if VJ_HY_DOWN
#ifdef VJ_HY_EXP_256
// Two passes of 8 experts. Keep all 32 block sums for the original reduction order.
constexpr uint32_t kThreads = 256, kMaxUnits = VJ_HY_FMT == 21 ? 31 : kDownPart;
#else
constexpr uint32_t kThreads = kExpSlots * kDownBlocks * 16u, kMaxUnits = kDownPart;
#endif
constexpr uint32_t kPart = (kMaxUnits + 1u) * 32u, kUb = kDownBlocks * exp_block_bytes(VJ_HY_FMT);
using Args = DownArgs;
#else
#ifdef VJ_HY_EXP_256
constexpr uint32_t kThreads = 256;
#else
constexpr uint32_t kThreads = kGuBlocks * 16u;
#endif
constexpr uint32_t kMaxUnits = kGuPart, kPart = (kGuPart + 1u) * kGuBlocks, kUb = kGuBlocks * exp_block_bytes(VJ_HY_FMT);
using Args = GuArgs;
#endif

struct alignas(16) Shared {
    uint32_t tab[kTabWords];
    float part[kPart];
};
#ifdef VJ_HY_EXP_256
static_assert(sizeof(Shared) <= 8192, "use VJ_HY_IQ2_DICT for IQ2_S in a fused launch");
#endif
__device__ __forceinline__ void pass(const Args& k, uint32_t group, uint32_t tid, uint32_t phase, Shared& m) {
#ifdef VJ_HY_PLANES
    if (k.abi != kExpPlaneAbi) return;
#else
    if (k.abi != kExpAbi) return;
#endif
#if defined(VJ_HY_EXP_ROLE) && !defined(HY41_EMU)
    // In a strided caller, retaining tid-derived offsets across tiles or
    // phases spills four registers. Recompute from the original lane ID.
    asm volatile("" : "+v"(tid));
#endif
    const uint32_t l = tid & 15u;
    // Table, ids, activations and the first weights are requested together: every separate round trip costs about a microsecond.
    constexpr uint32_t kQuads = kTabWords / 4u;
    const auto tw = gp<const uint32_t>(reinterpret_cast<uint64_t>(kTab.w));
    const auto init_table = [&] {
        if (phase != 0) return;
        for (unsigned i = tid; i < kQuads; i += kThreads) {
            uint4 tv;
            __builtin_memcpy(&tv, tw + 4*i, 16);
            __builtin_memcpy(m.tab + 4*i, &tv, 16);
        }
    };
#ifndef VJ_HY_PLANES
    init_table();
#endif
    const auto w = gp<const uint8_t>(k.w);
#if VJ_HY_DOWN
    const uint32_t worker = tid + phase * 256;
    const uint32_t slot = worker >> 5, blk = (worker >> 4) & 1u, per = 32u, col = worker >> 4;
    const Q8Span u = q8_units(group, k.q, k.rem, kQ8Store);
    const uint32_t base = gp<const uint32_t>(k.ids)[slot] * k.stride + u.first * kUb;
    Lane o(kDownBlocks, blk, l, base);
    float x[16];
    __builtin_memcpy(x, gp<const float>(k.a) + worker * 16u, 64);
    const float wt = gp<const float>(k.wt)[slot];
#else
    // A fourth wave participates in table setup and barriers only. Clamp
    // its speculative reads to valid lanes; it never publishes partials.
    const uint32_t slot = group / k.gps, blk = tid < 192 ? tid >> 4 : 0u, per = kGuBlocks, col = blk;
    const Q8Span u = q8_units(group - slot * k.gps, k.q, k.rem, kQ8Store);
    const uint32_t base = gp<const uint32_t>(k.ids)[slot] * k.stride + u.first * kUb;
    Lane o(kGuBlocks, blk, l, base);
    float x[16];
    __builtin_memcpy(x, gp<const float>(k.u) + ((blk < 6u ? blk : blk - 6u) << 8) + l * 16u, 64);
#endif
    if (u.n == 0u || u.n > kMaxUnits) return;
#ifdef VJ_HY_PLANES
    constexpr auto plane = exp_plane(VJ_HY_FMT, VJ_HY_DOWN ? kDownBlocks : kGuBlocks);
    // Lane initially points at unit-major row u.first. Shift each plane once.
    o.a -= u.first * plane.tail;
    const uint32_t shift = (plane.units - 1 - u.first) * plane.primary;
#if VJ_HY_FMT == 23 || VJ_HY_FMT == 21
    o.h += shift;
#endif
#if VJ_HY_FMT != 23
    o.d += shift;
#if VJ_HY_FMT != 16
    o.b += shift;
#endif
#endif
#endif
    constexpr uint32_t D = VJ_HY_AHEAD + 1u;
    uint32_t left = u.n - 1u, todo = u.n, slotp = col;
    const auto step = [&] {
#ifdef VJ_HY_PLANES
        o.step(left ? plane.tail : 0u);
        o.a += left ? plane.primary - plane.tail : 0u;
#else
        o.step(left ? kUb : 0u);
#endif
        left -= left ? 1u : 0u;
    };
    Row r[D];
#pragma unroll
    for (uint32_t p = 0u; p + 1u < D; ++p) {
        r[p] = o.fetch(w);
        step();
    }
    __builtin_amdgcn_sched_barrier(0);
#ifdef VJ_HY_PLANES
    init_table();
#endif
    // A subnormal high part leaves absolute error up to 2^-34 after the
    // second RTZ conversion. Normalize tiny lanes by an exact power of two.
    float peak = 0;
#pragma unroll
    for (unsigned i = 0; i < 16; ++i) {
#if VJ_HY_DOWN
        x[i] *= wt;
#endif
        peak = fmaxf(peak, __builtin_fabsf(x[i]));
    }
    const float boost = peak < .5f ? 65536.f : 1.f;
    const float restore = peak < .5f ? 1.f/65536.f : 1.f;
    uint32_t xh[8], xr[8];
#pragma unroll
    for (uint32_t i = 0; i < 8u; ++i) {
        split2(x[2u * i] * boost, x[2u * i + 1u] * boost, xh[i], xr[i]);
        __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();  // the table is complete
    const Lds tab = lds_ptr(m.tab);
#if defined(VJ_HY_EXP_256) && !VJ_HY_DOWN
    if (tid < 192) {
#endif
    float prev = 0.f;
    const auto put = [&](float v) {
        if (l == 15u) m.part[slotp] = v;
        slotp += per;
    };
#pragma nounroll
    for (;;) {
        bool done = false;
#pragma unroll
        for (uint32_t p = 0u; p < D; ++p) {
            r[(p + D - 1u) % D] = o.fetch(w);
            step();
            __builtin_amdgcn_sched_barrier(0);
            const float v = o.eval(r[p], xh, xr, tab) * restore;
            put(sum16(prev));
            prev = v;
            if (--todo == 0u) {
                done = true;
                break;
            }
        }
        if (done) break;
    }
    put(sum16(prev));
#if defined(VJ_HY_EXP_256) && !VJ_HY_DOWN
    }
#endif
    __syncthreads();
#if VJ_HY_DOWN
#ifdef VJ_HY_EXP_256
    if (phase == 0) return;
#endif
    if (tid < u.n * 8u) {
        const float* q = m.part + per + tid * 4u;
        const float s = sum8(((q[0] + q[1]) + q[2]) + q[3]);
        if ((tid & 7u) == 7u) gp<float>(k.out)[u.first + (tid >> 3)] = s;
    }
#else
    if (tid < u.n) {
        const float* q = m.part + per + tid * per;
        float g = 0.f, v = 0.f;
#pragma unroll
        for (uint32_t b = 0; b < 6u; ++b) {
            g += q[b];
            v += q[6u + b];
        }
        g = fminf(g, k.clamp);
        v = fminf(fmaxf(v, -k.clamp), k.clamp);
        gp<float>(k.a)[slot * kGuUnits + u.first + tid] = g / (1.f + expf1(-g)) * v;
    }
#endif
}
__device__ __forceinline__ void run(const Args& k, uint32_t group, uint32_t tid, Shared& m) {
#if defined(VJ_HY_EXP_256) && VJ_HY_DOWN
#pragma nounroll
    for (uint32_t phase = 0; phase < 2; ++phase) pass(k, group, tid, phase, m);
#else
    pass(k, group, tid, 0, m);
#endif
}
}  // namespace

#ifndef VJ_HY_EXP_ROLE
extern "C" __global__ __launch_bounds__(kThreads, 1) __attribute__((amdgpu_num_vgpr(VJ_HY_VGPR)))
void VJ_HY_NAME(Args k) {
    __shared__ Shared scratch;
    run(k, blockIdx.x, threadIdx.x, scratch);
}
#endif
