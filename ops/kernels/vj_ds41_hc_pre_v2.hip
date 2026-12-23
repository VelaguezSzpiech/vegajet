// SPDX-License-Identifier: AGPL-3.0-only
// vj_ds41_hc_pre_v2 -- opt-in (VJ_DS41_HC_PRE_V2=1, default OFF) parallel mHC pre decode path.
//
// Same 152 B VjDs41HcPreV2Args ABI and exact arithmetic as vj_ds41_hc_pre_fast / vj_ds41_hc_pre_fused:
//   * grid = 24 mix-row workgroups + 20 collapse/RMSNorm/quant workgroups (44 WGs total, 256 threads each).
//     The 24 mix WGs each reproduce the legacy row workgroup's 8-warp FMA chains bit-for-bit, so the
//     ordered 8-partial mix sum and the HcNorm x^2 sum are unchanged.
//   * the collapse is split across 20 WGs (256 elements = 64 float4 per WG) instead of one serial WG.
//   * after all 20 collapse WGs have staged the raw collapse row into scratch, a self-resetting arrival
//     barrier elects one WG to run the exact legacy 256-thread (4-way fmaf, block8 tree) y^2 reduction
//     and publish rsqrt2; all 20 WGs then normalise/quantise their own 256-element slice in parallel
//     (8 blocks of 32 per WG, exact 8-lane Q8 / Q8_1 / Sub4 / bf16 / fp32 writers).
//
// Scratch layout reuses the 24576 B host allocation (zero-initialised; every counter self-resets):
//   [    0 ..  768)  float mix dot partials [24 rows][8 warps]
//   [ 1536 .. 1568)  float HcNorm x^2 partials [8 warps]
//   [ 1600 .. 1604)  u32   mix arrival counter
//   [ 2048 ..22528)  float collapse y staging [dim <= 5120]
//   [22528 ..22532)  u32   collapse arrival counter
//   [22532 ..22536)  u32   collapse release flag (0 -> 1)
//   [22536 ..22540)  u32   collapse completion counter
//   [22544 ..22548)  float published rsqrt2
#pragma once
#include <stdint.h>
#include <math.h>
#if defined(VJ_DS41_HC_PRE_V2_CPU_EMU)
#include <vector>
#else
#include <hip/hip_runtime.h>
#ifndef VJ_SOL_DUAL
#define VJ_IQ_POST_INLINE
#include "vj_ds41_iq1m_peer_post.hip"
#undef VJ_IQ_POST_INLINE
#endif
#endif

#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_hc_math.hpp"
#include "vj_ds41_hc_pre_v2.hpp"

#if (defined(VJ_DS41_HC_PRE_FAST_CPU_EMU) || defined(VJ_DS41_HC_PRE_V2_CPU_EMU)) && !defined(VJ_DS41_HC_PRE_CPU_FLOAT4)
#define VJ_DS41_HC_PRE_CPU_FLOAT4
struct float4 { float x, y, z, w; };
#endif

namespace vjhcv2 {

constexpr uint32_t kHc = 4u;
constexpr uint32_t kMix = 24u;
constexpr uint32_t kWarps = 8u;
constexpr uint32_t kThreads = 256u;
constexpr uint32_t kMixBlocks = kMix;             // 24 row workgroups
constexpr uint32_t kColBlocks = 20u;              // 20 collapse/quant workgroups
constexpr uint32_t kBlocks = kMixBlocks + kColBlocks;  // 44
constexpr uint32_t kMaxDim = 5120u;
constexpr uint64_t kDotOff = 0ull;
constexpr uint64_t kDotBytes = uint64_t(kMix) * kWarps * sizeof(float);  // 768
constexpr uint64_t kX2Off = 1536ull;
constexpr uint64_t kX2Bytes = uint64_t(kWarps) * sizeof(float);  // 32
constexpr uint64_t kMixCntOff = 1600ull;
constexpr uint64_t kMixCntBytes = sizeof(uint32_t);
constexpr uint64_t kYBufOff = 2048ull;
constexpr uint64_t kYBufBytes = uint64_t(kMaxDim) * sizeof(float);  // 20480
constexpr uint64_t kColArriveOff = 22528ull;
constexpr uint64_t kColReleaseOff = 22532ull;
constexpr uint64_t kColDoneOff = 22536ull;
constexpr uint64_t kInvOff = 22544ull;
constexpr uint64_t kScratchBytes = 24576ull;

static_assert(kDotBytes == 768ull, "dot partials are 24 x 8 floats");
static_assert(kX2Off == 1536ull && kX2Bytes == 32ull, "x^2 partials start at 1536");
static_assert(kMixCntOff == 1600ull && kMixCntBytes == 4ull, "mix arrival word");
static_assert(kYBufOff == 2048ull && kYBufBytes == 20480ull, "collapse staging starts at 2048");
static_assert(kColArriveOff >= kYBufOff + kYBufBytes, "collapse control overlaps y staging");
static_assert(kColArriveOff % 16u == 0u && kInvOff + 4ull <= kScratchBytes, "control fits in scratch");
static_assert(kColReleaseOff == kColArriveOff + 4ull && kColDoneOff == kColArriveOff + 8ull &&
              kInvOff == kColArriveOff + 16ull, "collapse control offsets");
static_assert(kScratchBytes <= 24576ull, "scratch exceeds the host 24576 B allocation");

enum : uint32_t {
    kOutF32 = 1u << 0,
    kOutBf16 = 1u << 1,
    kOutQ8 = 1u << 2,
    kOutQ8_1 = 1u << 3,
    kSkipMixes = 1u << 4
};



}  // namespace vjhcv2

#if defined(VJ_DS41_HC_PRE_V2_CPU_EMU)

namespace vjhcv2 {
namespace cpu {

using vjf::f2bf;
using vjf::f2h;
using vjf::q8_code;
using vjf::q8_scale;

inline float hc_dot_tree(float* p) {
    for (uint32_t stride = 16u; stride >= 1u; stride >>= 1u)
        for (uint32_t l = 0; l < stride; ++l) p[l] += p[l + stride];
    return p[0];
}
inline float block8_sum(const float parts[256]) {
    float s_red[8];
    for (uint32_t w = 0; w < 8u; ++w) {
        float p[32];
        for (uint32_t l = 0; l < 32u; ++l) p[l] = parts[w * 32u + l];
        s_red[w] = hc_dot_tree(p);
    }
    float tot = s_red[0] + s_red[1];
    for (uint32_t w = 2u; w < 8u; ++w) tot += s_red[w];
    return tot;
}

inline void run(const VjDs41HcPreV2Args& a, uint32_t groups=kBlocks) {
    const uint32_t dim = a.dim, hcdim = 4u * dim, nf4 = dim;
    const uint32_t dim4 = dim >> 2, nb = dim >> 5;
    if (a.n == 0u || dim == 0u || dim > kMaxDim || (dim & 31u) != 0u) return;
    const float* x = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.x));
    const float* hc_fn = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.hc_fn));
    const float* scale = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.hc_scale));
    const float* base = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.hc_base));
    const float* pre_in = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.pre_in));
    const float* norm_w = reinterpret_cast<const float*>(static_cast<uintptr_t>(a.norm_w));
    float* pre = reinterpret_cast<float*>(static_cast<uintptr_t>(a.pre));
    float* post = reinterpret_cast<float*>(static_cast<uintptr_t>(a.post));
    float* comb = reinterpret_cast<float*>(static_cast<uintptr_t>(a.comb));
    float* y = reinterpret_cast<float*>(static_cast<uintptr_t>(a.y));
    uint16_t* ybf16 = reinterpret_cast<uint16_t*>(static_cast<uintptr_t>(a.ybf16));
    int8_t* yq8 = reinterpret_cast<int8_t*>(static_cast<uintptr_t>(a.yq8));
    float* yq8s = reinterpret_cast<float*>(static_cast<uintptr_t>(a.yq8s));
    uint8_t* yq1 = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(a.yq1));

    const bool island = a.flags & kIsland;
    if (island && (groups!=49 || dim!=5120 || !norm_w || !y || a.flags!=(kIsland|kOutF32))) return;
    // Phase A: 24 row WGs reproduce the legacy per-thread 4-way fmaf chains and per-warp tree.
    if (!(a.flags & kCollapseOnly)) {
    float dots[24], x2s[kWarps];
    for (uint32_t r = 0; r < 24u; ++r) {
        float warp_parts[kWarps];
        for (uint32_t part = 0; part < kWarps; ++part) {
            // Exercise the second half-row arriving first.
            const uint32_t w = island ? part ^ 4u : part;
            float per[32], x2_per[32];
            const float* row = hc_fn + static_cast<size_t>(r) * hcdim;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const uint32_t tid = w * 32u + lane;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                uint32_t idx = tid;
                for (; idx + kThreads < nf4; idx += 2 * kThreads) {
                    const size_t off = size_t(idx) * 4;
                    const auto *xx = x + off, *ww = row + off;
                    const auto *yy = xx + 4*kThreads, *vv = ww + 4*kThreads;
                    a0 = fmaf(yy[0], vv[0], fmaf(xx[0], ww[0], a0));
                    a1 = fmaf(yy[1], vv[1], fmaf(xx[1], ww[1], a1));
                    a2 = fmaf(yy[2], vv[2], fmaf(xx[2], ww[2], a2));
                    a3 = fmaf(yy[3], vv[3], fmaf(xx[3], ww[3], a3));
                    if (!r) {
                        q0 = fmaf(yy[0], yy[0], fmaf(xx[0], xx[0], q0));
                        q1 = fmaf(yy[1], yy[1], fmaf(xx[1], xx[1], q1));
                        q2 = fmaf(yy[2], yy[2], fmaf(xx[2], xx[2], q2));
                        q3 = fmaf(yy[3], yy[3], fmaf(xx[3], xx[3], q3));
                    }
                }
                if (idx < nf4) {
                    const size_t off = static_cast<size_t>(idx) * 4u;
                    const float4 xf = *reinterpret_cast<const float4*>(x + off);
                    const float4 wf = *reinterpret_cast<const float4*>(row + off);
                    a0 = fmaf(xf.x, wf.x, a0); a1 = fmaf(xf.y, wf.y, a1);
                    a2 = fmaf(xf.z, wf.z, a2); a3 = fmaf(xf.w, wf.w, a3);
                    if (r == 0u) {
                        q0 = fmaf(xf.x, xf.x, q0); q1 = fmaf(xf.y, xf.y, q1);
                        q2 = fmaf(xf.z, xf.z, q2); q3 = fmaf(xf.w, xf.w, q3);
                    }
                }
                per[lane] = (a0 + a1) + (a2 + a3);
                x2_per[lane] = (q0 + q1) + (q2 + q3);
            }
            warp_parts[w] = hc_dot_tree(per);
            if (r == 0u) x2s[w] = hc_dot_tree(x2_per);
        }
        float tot = 0.0f;
        for (uint32_t w = 0; w < kWarps; ++w) tot += warp_parts[w];
        dots[r] = tot;
    }
    float x2tot = 0.0f;
    for (uint32_t w = 0; w < kWarps; ++w) x2tot += x2s[w];
    const float rsqrt = 1.0f / sqrtf(x2tot / static_cast<float>(hcdim) + a.norm_eps);
    float mixes[24];
    for (uint32_t r = 0; r < 24u; ++r) mixes[r] = dots[r] * rsqrt;
    vj_ds41::hc_split_sinkhorn(mixes, scale, base, pre, post, comb, a.iters, a.hc_eps);
    }
    if (groups==kMixBlocks) return;

    // Phase B: 20 collapse WGs write yraw, then the exact legacy 256-thread y^2 tree yields rsqrt2.
    std::vector<float> yraw(dim);
    for (uint32_t c = 0; c < kColBlocks; ++c) {
        for (uint32_t t = 0; t < 64u; ++t) {
            const uint32_t idx = island ? ((c%5)*256 + (c/5)*64 + t) : c*64 + t;
            if (idx >= dim4) continue;
            const size_t off = static_cast<size_t>(idx) * 4u;
            const float4 x0 = *reinterpret_cast<const float4*>(x + off);
            const float4 x1 = *reinterpret_cast<const float4*>(x + off + dim);
            const float4 x2 = *reinterpret_cast<const float4*>(x + off + 2u * dim);
            const float4 x3 = *reinterpret_cast<const float4*>(x + off + 3u * dim);
            yraw[off + 0u] = (pre_in[0] * x0.x + pre_in[1] * x1.x) + (pre_in[2] * x2.x + pre_in[3] * x3.x);
            yraw[off + 1u] = (pre_in[0] * x0.y + pre_in[1] * x1.y) + (pre_in[2] * x2.y + pre_in[3] * x3.y);
            yraw[off + 2u] = (pre_in[0] * x0.z + pre_in[1] * x1.z) + (pre_in[2] * x2.z + pre_in[3] * x3.z);
            yraw[off + 3u] = (pre_in[0] * x0.w + pre_in[1] * x1.w) + (pre_in[2] * x2.w + pre_in[3] * x3.w);
        }
    }
    float per_y[256];
    for (uint32_t tid = 0; tid < 256u; ++tid) {
        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
        for (uint32_t idx = tid; idx < dim4; idx += kThreads) {
            const size_t off = static_cast<size_t>(idx) * 4u;
            const float yv0 = yraw[off + 0u], yv1 = yraw[off + 1u];
            const float yv2 = yraw[off + 2u], yv3 = yraw[off + 3u];
            y0 = fmaf(yv0, yv0, y0); y1 = fmaf(yv1, yv1, y1);
            y2 = fmaf(yv2, yv2, y2); y3 = fmaf(yv3, yv3, y3);
        }
        per_y[tid] = (y0 + y1) + (y2 + y3);
    }
    const float rsqrt2 = 1.0f / sqrtf(block8_sum(per_y) / static_cast<float>(dim) + a.norm_eps);

    const bool has_gamma = a.norm_w != 0ull;
    const bool out_f32 = (a.flags & kOutF32) != 0u && a.y != 0ull;
    const bool out_bf16 = (a.flags & kOutBf16) != 0u && a.ybf16 != 0ull;
    const bool out_q8 = (a.flags & kOutQ8) != 0u && a.yq8 != 0ull;
    const bool out_q8s = (a.flags & kOutQ8) != 0u && a.yq8s != 0ull;
    const bool out_q1 = (a.flags & kOutQ8_1) != 0u && a.yq1 != 0ull;
    if (!(out_f32 || out_bf16 || out_q8 || out_q8s || out_q1)) return;
    // Same parallel slice mapping as the device kernel: block b belongs to WG b / 8.
    for (uint32_t b = 0; b < nb; ++b) {
        float raw[32], v[32];
        for (uint32_t s = 0; s < 32u; ++s) {
            const uint32_t c = (b << 5) + s;
            const float oy = yraw[c];
            if (has_gamma) {
                const float g = norm_w[c];
                raw[s] = (oy * rsqrt2) * g;
                v[s] = raw[s];
            } else {
                raw[s] = oy;
                v[s] = oy * rsqrt2;
            }
            if (out_f32) y[c] = v[s];
            if (out_bf16) ybf16[c] = f2bf(v[s]);
        }
        if (!(out_q8 || out_q8s || out_q1)) continue;
        float amax = 0.0f;
        for (uint32_t s = 0; s < 32u; ++s) amax = fmaxf(amax, fabsf(raw[s]));
        const float d0 = q8_scale(amax);
        const float d = has_gamma ? d0 : d0 * rsqrt2;
        int32_t codes[32];
        for (uint32_t s = 0; s < 32u; ++s) codes[s] = static_cast<int32_t>(q8_code(raw[s], amax));
        if (out_q8) for (uint32_t s = 0; s < 32u; ++s) yq8[(b << 5) + s] = static_cast<int8_t>(codes[s]);
        if (out_q8s) yq8s[b] = d;
        if (out_q1) {
            const uint32_t q1_off = (b << 5) + (b << 2);
            for (uint32_t s = 0; s < 32u; ++s) yq1[q1_off + s] = static_cast<uint8_t>(codes[s]);
            int32_t sum = 0;
            for (uint32_t s = 0; s < 32u; ++s) sum += codes[s];
            const uint16_t dh = f2h(d), sh = f2h(d * static_cast<float>(sum));
            yq1[q1_off + 32u] = static_cast<uint8_t>(dh & 0xffu);
            yq1[q1_off + 33u] = static_cast<uint8_t>(dh >> 8);
            yq1[q1_off + 34u] = static_cast<uint8_t>(sh & 0xffu);
            yq1[q1_off + 35u] = static_cast<uint8_t>(sh >> 8);
        }
    }
}

}  // namespace cpu
}  // namespace vjhcv2

#else  // device

namespace vjhcv2 {

using vjf::ld_f32;
using vjf::f2bf;
using vjf::f2h;
using vjf::q8_code;
using vjf::q8_scale;

using U4 = uint32_t __attribute__((ext_vector_type(4)));

template <bool kGlc>
__device__ __forceinline__ float4 ld_f4(VJGC<float> p) {
    if (kGlc) {
        const U4 w = __builtin_nontemporal_load(reinterpret_cast<VJGC<U4>>(reinterpret_cast<uint64_t>(p)));
        return __builtin_bit_cast(float4, w);
    }
    const U4 w = *reinterpret_cast<VJGC<U4>>(p);
    return __builtin_bit_cast(float4, w);
}

template <bool kGlc>
__device__ __forceinline__ void st_f4(VJG<float> p, float4 v) {
    const U4 w = __builtin_bit_cast(U4, v);
    if (kGlc) *reinterpret_cast<VJG<U4>>(reinterpret_cast<uint64_t>(p)) = w;
    else *reinterpret_cast<VJG<U4>>(p) = w;
}

__device__ __forceinline__ float warp32_sum(float x) {
    x += __shfl_xor(x, 16, 32);
    x += __shfl_xor(x, 8, 32);
    x += __shfl_xor(x, 4, 32);
    x += __shfl_xor(x, 2, 32);
    x += __shfl_xor(x, 1, 32);
    return x;
}

__device__ __forceinline__ uint64_t mul_bits6(uint32_t r, uint32_t v) {
    uint64_t vv = v, o = 0ull;
    if (r & 1u) o += vv; vv <<= 1;
    if (r & 2u) o += vv; vv <<= 1;
    if (r & 4u) o += vv; vv <<= 1;
    if (r & 8u) o += vv; vv <<= 1;
    if (r & 16u) o += vv; vv <<= 1;
    if (r & 32u) o += vv;
    return o;
}

}  // namespace vjhcv2

#ifdef VJ_SOL_DUAL
__device__ __forceinline__ void sol_mix(const vjhcv2::VjDs41HcPreV2Args& a) {
#else
extern "C" __global__ __launch_bounds__(vjhcv2::kThreads)
void vj_ds41_hc_pre_v2(const vjhcv2::VjDs41HcPreV2Args a) {
#endif
    using namespace vjhcv2;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint32_t dim = a.dim, hcdim = 4u * dim;
    if (a.n == 0u || dim == 0u || dim > kMaxDim || (dim & 31u) != 0u || hcdim == 0u || a.scratch == 0ull) {
        if (tid == 0u && a.status) __hip_atomic_fetch_or(vjg<uint32_t>(a.status), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        return;
    }
    const uint32_t wg = blockIdx.x;

    __shared__ float s_red[8];
    __shared__ float s_x2red[8];
    __shared__ float s_mix[kMix];
    __shared__ float s_pre[kHc];
    __shared__ float s_post[kHc];
    __shared__ float s_comb[kHc * kHc];
    __shared__ float s_inv[1];
    __shared__ uint32_t s_won;

#ifdef VJ_SOL_DUAL
    // Distribute the eight original half-wave sums across two WGs. The
    // final ordered8, all FMA chains and every Sinkhorn sweep stay intact.
    constexpr unsigned arrivals = kMixBlocks * 2;
    if (wg < arrivals) {
        const uint32_t row = wg >> 1;
        const unsigned logical = (wg & 1)*128 + tid;
        if (tid < 128) {
#else
    // 49-group FP32 decode: two half rows per mix, one local collapse.
    const bool island = (a.flags & kIsland) != 0;
    if ((island && (dim != 5120 || a.flags != (kOutF32 | kIsland) || !a.norm_w || !a.y)) ||
        ((a.flags & kGather) && (dim!=5120 || a.flags!=(kOutF32|kCollapseOnly|kGather) ||
                                 !a.hc_fn || !a.status || !a.post || (a.post & 15u)))) {
        if (!tid && a.status) __hip_atomic_fetch_or(vjg<uint32_t>(a.status), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        return;
    }
    const unsigned arrivals = island ? 2*kMixBlocks : kMixBlocks;
    if (wg < arrivals) {
        if (a.flags & kCollapseOnly) return;
        const uint32_t row = island ? wg >> 1 : wg;
        const unsigned logical = island ? (wg & 1)*128 + tid : tid;
        if (!island || tid < 128) {
#endif
        const uint64_t row_off = mul_bits6(row, hcdim);
        const VJGC<float> xp = vjgc<float>(a.x);
#ifdef VJ_HC_FN_BF16
        const auto wp = vjgc<uint16_t>(a.hc_fn) + row_off;
#else
        const VJGC<float> wp = vjgc<float>(a.hc_fn) + row_off;
#endif
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
#ifdef VJ_SOL_DUAL
        // The scalar binder guarantees 5120 columns. Expose all 20 pairs
        // of independent vector loads; preserve each lane's FMA order.
#ifdef VJ_HC_FN_BF16
        #pragma unroll 4
#else
        #pragma unroll
#endif
        for (uint32_t stripe = 0; stripe < 20; ++stripe) {
            const uint32_t idx = logical + stripe * kThreads;
#elif defined(VJ_HC_FN_BF16)
        for (uint32_t idx = logical; idx < dim; idx += kThreads) {
#else
        // Load both stripes before the row-zero norm branch. A simple
        // unroll leaves the critical row waiting after each first x load.
        uint32_t idx = logical;
        for (; idx + kThreads < dim; idx += 2 * kThreads) {
            const size_t off = size_t(idx) * 4;
            const auto x = ld_f4<true>(xp + off);
            const auto w = ld_f4<false>(wp + off);
            const auto y = ld_f4<true>(xp + off + 4 * kThreads);
            const auto v = ld_f4<false>(wp + off + 4 * kThreads);
            a0 = fmaf(y.x, v.x, fmaf(x.x, w.x, a0));
            a1 = fmaf(y.y, v.y, fmaf(x.y, w.y, a1));
            a2 = fmaf(y.z, v.z, fmaf(x.z, w.z, a2));
            a3 = fmaf(y.w, v.w, fmaf(x.w, w.w, a3));
            if (row == 0u) {
                q0 = fmaf(y.x, y.x, fmaf(x.x, x.x, q0));
                q1 = fmaf(y.y, y.y, fmaf(x.y, x.y, q1));
                q2 = fmaf(y.z, y.z, fmaf(x.z, x.z, q2));
                q3 = fmaf(y.w, y.w, fmaf(x.w, x.w, q3));
            }
        }
        if (idx < dim) {
#endif
            const size_t off = static_cast<size_t>(idx) * 4u;
            const float4 xf = ld_f4<true>(xp + off);
#ifdef VJ_HC_FN_BF16
            const float4 wf = hc_fn4(wp + off);
#else
            const float4 wf = ld_f4<false>(wp + off);
#endif
            a0 = fmaf(xf.x, wf.x, a0); a1 = fmaf(xf.y, wf.y, a1);
            a2 = fmaf(xf.z, wf.z, a2); a3 = fmaf(xf.w, wf.w, a3);
            if (row == 0u) {
                q0 = fmaf(xf.x, xf.x, q0); q1 = fmaf(xf.y, xf.y, q1);
                q2 = fmaf(xf.z, xf.z, q2); q3 = fmaf(xf.w, xf.w, q3);
            }
#ifdef VJ_SOL_DUAL
            // Bound the live input set to two stripes (four x4 reads).
            if (stripe & 1u) asm volatile("" :: "v"(a0), "v"(a1), "v"(a2), "v"(a3) : "memory");
#endif
        }
        const float dot = warp32_sum((a0 + a1) + (a2 + a3));
        float x2v = 0.0f;
        if (row == 0u) x2v = warp32_sum((q0 + q1) + (q2 + q3));
        if (lane == 0u) {
            *vjg<float>(a.scratch + kDotOff + (row * kWarps + (logical >> 5)) * sizeof(float)) = dot;
            if (row == 0u)
                *vjg<float>(a.scratch + kX2Off + (logical >> 5) * sizeof(float)) = x2v;
        }
        }
        __threadfence();
        __syncthreads();
        if (tid == 0u) {
            __threadfence();
            const uint32_t old = __hip_atomic_fetch_add(vjg<uint32_t>(a.scratch + kMixCntOff), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
            s_won = (old == arrivals - 1u) ? 1u : 0u;
        }
        __syncthreads();
        if (!s_won) return;
        __threadfence();
        float raw = 0.0f;
        if (tid <= kMix) {
            const VJGC<float> parts = tid == kMix
                ? vjgc<float>(a.scratch + kX2Off)
                : vjgc<float>(a.scratch + kDotOff) + tid * kWarps;
            raw = ld_f32<true>(parts);
            for (uint32_t i = 1u; i < kWarps; ++i) raw += ld_f32<true>(parts + i);
            if (tid == kMix) s_inv[0] = 1.0f / sqrtf(raw / static_cast<float>(hcdim) + a.norm_eps);
        }
        __syncthreads();
        if (tid < kMix) s_mix[tid] = raw * s_inv[0];
        __syncthreads();
        if (wave == 0u) {
            const auto* scale = vjgc<float>(a.hc_scale);
            const auto* base = vjgc<float>(a.hc_base);
            const uint32_t idx = lane & 15u, rr = idx >> 2, col = idx & 3u;
#ifdef VJ_SOL_DUAL
            // Read the adjacent pre/post coefficients in one lane group.
            if (lane < 8u) {
                const float v = vj_ds41::sigmoidf(s_mix[lane] * scale[lane >> 2] + base[lane]);
                if (lane < 4u) s_pre[lane] = v + a.hc_eps;
                else s_post[lane - 4u] = 2.0f * v;
            }
#else
            if (lane < 8u) {
                if (lane < 4u) s_pre[lane] = vj_ds41::sigmoidf(s_mix[lane] * scale[0] + base[lane]) + a.hc_eps;
                else {
                    const uint32_t j = lane - 4u;
                    s_post[j] = 2.0f * vj_ds41::sigmoidf(s_mix[j + 4u] * scale[1] + base[j + 4u]);
                }
            }
#endif
            float c = s_mix[8u + idx] * scale[2] + base[8u + idx];
            float m = __shfl(c, static_cast<int>(rr * 4u), 32);
            for (uint32_t k = 1u; k < 4u; ++k) {
                const float v = __shfl(c, static_cast<int>(rr * 4u + k), 32);
                m = v > m ? v : m;
            }
            const float e = expf(c - m);
            float ssum = __shfl(e, static_cast<int>(rr * 4u), 32);
            ssum += __shfl(e, static_cast<int>(rr * 4u + 1u), 32);
            ssum += __shfl(e, static_cast<int>(rr * 4u + 2u), 32);
            ssum += __shfl(e, static_cast<int>(rr * 4u + 3u), 32);
            c = e / ssum + a.hc_eps;
            for (uint32_t it = 0u; it < a.iters; ++it) {
                if (it) {
                    float sr = __shfl(c, static_cast<int>(rr * 4u), 32);
                    sr += __shfl(c, static_cast<int>(rr * 4u + 1u), 32);
                    sr += __shfl(c, static_cast<int>(rr * 4u + 2u), 32);
                    sr += __shfl(c, static_cast<int>(rr * 4u + 3u), 32);
                    c = c / (sr + a.hc_eps);
                }
                float sc = __shfl(c, static_cast<int>(col), 32);
                sc += __shfl(c, static_cast<int>(4u + col), 32);
                sc += __shfl(c, static_cast<int>(8u + col), 32);
                sc += __shfl(c, static_cast<int>(12u + col), 32);
                c = c / (sc + a.hc_eps);
            }
            if (lane < 16u) s_comb[idx] = c;
        }
        __syncthreads();
        if (tid < kHc) {
            vjg<float>(a.pre)[tid] = s_pre[tid];
            vjg<float>(a.post)[tid] = s_post[tid];
        }
        if (tid < 16u) vjg<float>(a.comb)[tid] = s_comb[tid];
        __syncthreads();
        if (tid == 0u) {
            __threadfence();
            __hip_atomic_store(vjg<uint32_t>(a.scratch + kMixCntOff), 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        }
        return;
    }

#ifndef VJ_SOL_DUAL
    if (island) {
        // Each lane owns its five float4s until output. Only the eight
        // half-wave sums and final inverse have cross-lane consumers.
        auto local = vjg<float>(a.scratch+kYBufOff);
        const auto xp = vjgc<float>(a.x);
        const auto pin = ld_f4<true>(vjgc<float>(a.pre_in));
        float y0=0, y1=0, y2=0, y3=0;
#pragma unroll 1
        for (unsigned i=tid; i<1280; i+=256) {
            const auto x0=ld_f4<true>(xp+4*i);
            const auto x1=ld_f4<true>(xp+4*i+5120);
            const auto x2=ld_f4<true>(xp+4*i+10240);
            const auto x3=ld_f4<true>(xp+4*i+15360);
            float4 v;
            v.x=(pin.x*x0.x+pin.y*x1.x)+(pin.z*x2.x+pin.w*x3.x);
            v.y=(pin.x*x0.y+pin.y*x1.y)+(pin.z*x2.y+pin.w*x3.y);
            v.z=(pin.x*x0.z+pin.y*x1.z)+(pin.z*x2.z+pin.w*x3.z);
            v.w=(pin.x*x0.w+pin.y*x1.w)+(pin.z*x2.w+pin.w*x3.w);
            st_f4<false>(local+4*i,v);
            y0=fmaf(v.x,v.x,y0); y1=fmaf(v.y,v.y,y1);
            y2=fmaf(v.z,v.z,y2); y3=fmaf(v.w,v.w,y3);
        }
        const float part=warp32_sum((y0+y1)+(y2+y3));
        if (!lane) s_red[wave]=part;
        __syncthreads();
        if (!tid) {
            float sum=s_red[0]+s_red[1];
            for (unsigned i=2;i<8;i++) sum+=s_red[i];
            s_inv[0]=1.0f/sqrtf(sum/5120.f+a.norm_eps);
        }
        __syncthreads();
        const float inv=s_inv[0];
#pragma unroll 1
        for (unsigned i=tid; i<1280; i+=256) {
            const auto g=ld_f4<false>(vjgc<float>(a.norm_w)+4*i);
            auto v=ld_f4<true>(local+4*i);
            v.x=(v.x*inv)*g.x; v.y=(v.y*inv)*g.y;
            v.z=(v.z*inv)*g.z; v.w=(v.w*inv)*g.w;
            st_f4<false>(vjg<float>(a.y)+4*i,v);
        }
        return;
    }
    // ---- collapse / RMSNorm / quant slice (20 WGs cover dim <= 5120 in 256-element slices) ---------------
    const uint32_t c = wg - kMixBlocks;
    const uint32_t dim4 = dim >> 2, nb = dim >> 5;
    const VJGC<float> xp = vjgc<float>(a.x);
    const float4 pin = ld_f4<true>(vjgc<float>(a.pre_in));
    VJG<float> sy = vjg<float>(a.scratch + kYBufOff);
    if (a.flags & kGather) {
        // Rank 2 owns mix. This grid has no other reader of the stream.
        const unsigned d=c*256+tid;
        vjiqpost::Args post{a.hc_fn,a.x,a.post,a.hc_scale?a.status:0};
        sy[d]=vjiqpost::gather(post,d,pin.x,pin.y,pin.z,pin.w);
        if (!d && !a.hc_scale) *vjg<uint32_t>(a.status)=0;
        __threadfence();
    } else if (tid < 64u) {
        const uint32_t idx = c * 64u + tid;
        if (idx < dim4) {
            const size_t off = static_cast<size_t>(idx) * 4u;
            const float4 x0 = ld_f4<true>(xp + off);
            const float4 x1 = ld_f4<true>(xp + off + dim);
            const float4 x2 = ld_f4<true>(xp + off + 2u * dim);
            const float4 x3 = ld_f4<true>(xp + off + 3u * dim);
            float4 yv;
            yv.x = (pin.x * x0.x + pin.y * x1.x) + (pin.z * x2.x + pin.w * x3.x);
            yv.y = (pin.x * x0.y + pin.y * x1.y) + (pin.z * x2.y + pin.w * x3.y);
            yv.z = (pin.x * x0.z + pin.y * x1.z) + (pin.z * x2.z + pin.w * x3.z);
            yv.w = (pin.x * x0.w + pin.y * x1.w) + (pin.z * x2.w + pin.w * x3.w);
            st_f4<false>(sy + off, yv);
        }
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
        const uint32_t old = __hip_atomic_fetch_add(vjg<uint32_t>(a.scratch + kColArriveOff), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        s_won = (old == kColBlocks - 1u) ? 1u : 0u;
    }
    __syncthreads();
    if (s_won) {
        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
        // At dim=5120 each lane has five independent vector reads. Issue
        // them together on the collapse critical path, preserving FMA order.
#pragma unroll 5
        for (uint32_t idx = tid; idx < dim4; idx += kThreads) {
            const size_t off = static_cast<size_t>(idx) * 4u;
            const float4 yv = ld_f4<true>(sy + off);
            y0 = fmaf(yv.x, yv.x, y0); y1 = fmaf(yv.y, yv.y, y1);
            y2 = fmaf(yv.z, yv.z, y2); y3 = fmaf(yv.w, yv.w, y3);
        }
        const float ssy = warp32_sum((y0 + y1) + (y2 + y3));
        if (lane == 0u) s_red[wave] = ssy;
        __syncthreads();
        if (tid == 0u) {
            float tot = s_red[0] + s_red[1];
            tot += s_red[2]; tot += s_red[3]; tot += s_red[4];
            tot += s_red[5]; tot += s_red[6]; tot += s_red[7];
            s_inv[0] = 1.0f / sqrtf(tot / static_cast<float>(dim) + a.norm_eps);
            *vjg<float>(a.scratch + kInvOff) = s_inv[0];
            __threadfence();
            __hip_atomic_store(vjg<uint32_t>(a.scratch + kColReleaseOff), 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __threadfence();
        }
        __syncthreads();
    } else {
        if (tid == 0u) {
            uint32_t spins = 0u;
            for (;;) {
                if (__hip_atomic_load(vjg<uint32_t>(a.scratch + kColReleaseOff), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_AGENT) != 0u) break;
                if (++spins >= (1u << 22)) {
                    if (a.status) __hip_atomic_fetch_or(vjg<uint32_t>(a.status), 2u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
                    break;
                }
                if (spins >= 64u) __builtin_amdgcn_s_sleep(1);
            }
            s_inv[0] = ld_f32<true>(vjgc<float>(a.scratch + kInvOff));
        }
        __syncthreads();
    }
    const float rsqrt2 = s_inv[0];
    const bool has_gamma = (a.norm_w != 0ull);
    const bool out_f32 = (a.flags & kOutF32) != 0u && a.y != 0ull;
    const bool out_bf16 = (a.flags & kOutBf16) != 0u && a.ybf16 != 0ull;
    const bool out_q8 = (a.flags & kOutQ8) != 0u && a.yq8 != 0ull;
    const bool out_q8s = (a.flags & kOutQ8) != 0u && a.yq8s != 0ull;
    const bool out_q1 = (a.flags & kOutQ8_1) != 0u && a.yq1 != 0ull;
    const bool want_q = out_q8 || out_q8s || out_q1;
    if (tid < 64u && (out_f32 || out_bf16 || want_q)) {
        VJG<int8_t> yq = vjg<int8_t>(a.yq8);
        VJG<uint16_t> yb = vjg<uint16_t>(a.ybf16);
        VJG<float> yf = vjg<float>(a.y);
        VJG<float> ys = vjg<float>(a.yq8s);
        VJG<uint8_t> yq1p = vjg<uint8_t>(a.yq1);
        const uint32_t grp = tid >> 3;
        const uint32_t j = tid & 7u;
        const uint32_t b = c * 8u + grp;
        if (b < nb) {
            const uint32_t ce = (b << 5) + (j << 2);
            const float4 raw = ld_f4<true>(sy + ce);
            float4 vv;
            float4 qv;
            if (has_gamma) {
                const float4 gv = ld_f4<false>(vjgc<float>(a.norm_w) + ce);
                vv.x = (raw.x * rsqrt2) * gv.x;
                vv.y = (raw.y * rsqrt2) * gv.y;
                vv.z = (raw.z * rsqrt2) * gv.z;
                vv.w = (raw.w * rsqrt2) * gv.w;
                qv = vv;
            } else {
                vv.x = raw.x * rsqrt2;
                vv.y = raw.y * rsqrt2;
                vv.z = raw.z * rsqrt2;
                vv.w = raw.w * rsqrt2;
                qv = raw;
            }
            if (out_f32) st_f4<false>(yf + ce, vv);
            if (out_bf16) {
                const uint64_t h0 = f2bf(vv.x);
                const uint64_t h1 = f2bf(vv.y);
                const uint64_t h2 = f2bf(vv.z);
                const uint64_t h3 = f2bf(vv.w);
                *(vjg<uint64_t>(a.ybf16) + (ce >> 2)) = h0 | (h1 << 16) | (h2 << 32) | (h3 << 48);
            }
            if (want_q) {
                float mx = fmaxf(fmaxf(fabsf(qv.x), fabsf(qv.y)), fmaxf(fabsf(qv.z), fabsf(qv.w)));
                mx = fmaxf(mx, __shfl_xor(mx, 1, 32));
                mx = fmaxf(mx, __shfl_xor(mx, 2, 32));
                mx = fmaxf(mx, __shfl_xor(mx, 4, 32));
                const float d0 = q8_scale(mx);
                const float d = has_gamma ? d0 : d0 * rsqrt2;
                const int32_t c0 = static_cast<int32_t>(q8_code(qv.x, mx));
                const int32_t c1 = static_cast<int32_t>(q8_code(qv.y, mx));
                const int32_t c2 = static_cast<int32_t>(q8_code(qv.z, mx));
                const int32_t c3 = static_cast<int32_t>(q8_code(qv.w, mx));
                const uint32_t pack = (static_cast<uint32_t>(static_cast<uint8_t>(c0))) |
                                      (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8) |
                                      (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16) |
                                      (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24);
                if (out_q8) *(vjg<uint32_t>(a.yq8) + (ce >> 2)) = pack;
                if (out_q8s && j == 0u) ys[b] = d;
                if (out_q1) {
                    const uint64_t blk_off = uint64_t(b) * 36ull;
                    *vjg<uint32_t>(reinterpret_cast<uint64_t>(yq1p + blk_off + (j << 2))) = pack;
                    int32_t sum = c0 + c1 + c2 + c3;
                    sum += __shfl_xor(sum, 1, 32);
                    sum += __shfl_xor(sum, 2, 32);
                    sum += __shfl_xor(sum, 4, 32);
                    if (j == 0u) {
                        const uint16_t dh = f2h(d), sh = f2h(d * static_cast<float>(sum));
                        *vjg<uint32_t>(reinterpret_cast<uint64_t>(yq1p + blk_off + 32ull)) =
                            static_cast<uint32_t>(dh) | (static_cast<uint32_t>(sh) << 16);
                    }
                }
            }
        }
    }
    __syncthreads();
    if (tid == 0u) {
        __threadfence();
        const uint32_t done = __hip_atomic_fetch_add(vjg<uint32_t>(a.scratch + kColDoneOff), 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (done == kColBlocks - 1u) {
            __hip_atomic_store(vjg<uint32_t>(a.scratch + kColArriveOff), 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(vjg<uint32_t>(a.scratch + kColReleaseOff), 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(vjg<uint32_t>(a.scratch + kColDoneOff), 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            __threadfence();
        }
    }
#endif
}

#endif  // VJ_DS41_HC_PRE_V2_CPU_EMU
