// SPDX-License-Identifier: AGPL-3.0-only
// vj_ds41_hc_pre_fast -- opt-in (VJ_DS41_HC_PRE_FAST=1) decode fast path for vj_ds41_hc_pre_fused.
//
// The legacy kernel launches 24 mix-row WGs + 1 collapse WG (25 WGs = 100 waves) on 25 CUs and stages the
// 5120-wide collapse row in 20 KiB LDS.  This fast variant keeps the same 144 B ABI inputs (plus a small
// scratch buffer) and same exact arithmetic for the collapse/RMSNorm/quantisation path, while:
//   * splits each of the 24 mix rows into 8 legacy half-wave WGs (192 mix WGs);
//     row 0's chunks also stream the single HcNorm sum of squares (no 24x redundant x^2 pass);
//   * runs the collapse/RMSNorm/quant WG concurrently (blockIdx.x == 0) with small LDS (the collapse row is
//     staged in scratch, < 12 KiB LDS, 0 spills, <= 40 VGPR);
//   * keeps the collapse y = (p0*x0+p1*x1)+(p2*x2+p3*x3), its 256-thread y^2 reduction order, the RMSNorm
//     multiplication order and the per-32 Q8/Q8_1/bf16/fp32 writers byte-identical to the legacy decode path;
//   * vectorises global reads/writes (float4 / u32 / u16 / u64) and uses no inline asm or __umul24.
//
// ABI: VjDs41HcPreFastArgs (152 B, by value): the 15 legacy pointers + scratch pointer + 4 u32 + 2 f32.
// Scratch layout (kHcPreFastScratchBytes = 24576 B, zero-initialised; one self-resetting counter):
//   [   0 ..  768)  float dot partials [24 rows][8 half-waves]
//   [1536 .. 1568)  float HcNorm x^2 partials [8] (written by row 0)
//   [1600 .. 1604)  u32   mix arrival counter (atomic wrap)
//   [2048 ..22528)  float collapse y staging [dim <= 5120]
// Every region is byte-disjoint (see static_asserts below); the padding keeps each region aligned.
#pragma once
#include <stdint.h>
#include <math.h>
#if defined(VJ_DS41_HC_PRE_FAST_CPU_EMU)
#include <vector>
#else
#include <hip/hip_runtime.h>
#endif

#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_hc_math.hpp"

#if (defined(VJ_DS41_HC_PRE_FAST_CPU_EMU) || defined(VJ_DS41_HC_PRE_V2_CPU_EMU)) && !defined(VJ_DS41_HC_PRE_CPU_FLOAT4)
#define VJ_DS41_HC_PRE_CPU_FLOAT4
struct float4 { float x, y, z, w; };
#endif

namespace vjhcf {

constexpr uint32_t kHc = 4u;
constexpr uint32_t kMix = 24u;
constexpr uint32_t kChunks = 8u;
constexpr uint32_t kThreads = 256u;
constexpr uint32_t kMixBlocks = kMix * kChunks;  // 192
constexpr uint32_t kBlocks = kMixBlocks + 1u;    // block 0 = collapse/RMSNorm/quant
constexpr uint32_t kMaxDim = 5120u;
constexpr uint64_t kDotOff = 0ull;
constexpr uint64_t kDotBytes = uint64_t(kMix) * uint64_t(kChunks) * sizeof(float);
constexpr uint64_t kX2Off = 1536ull;
constexpr uint64_t kX2Bytes = uint64_t(kChunks) * sizeof(float);
constexpr uint64_t kRowCntOff = 1600ull;
constexpr uint64_t kRowCntBytes = sizeof(uint32_t);
constexpr uint64_t kYBufOff = 2048ull;
constexpr uint64_t kYBufBytes = uint64_t(kMaxDim) * sizeof(float);
constexpr uint64_t kScratchBytes = 24576ull;

// Non-overlap and bound proofs for the scratch ABI shared with the host allocator (24576 B).
static_assert(kDotBytes == 768ull, "dot partials are 24 x 8 floats");
static_assert(kX2Off == 1536ull && kX2Bytes == 32ull, "x^2 partials start at 1536");
static_assert(kRowCntOff == 1600ull && kRowCntBytes == 4ull, "one arrival word");
static_assert(kYBufOff == 2048ull && kYBufBytes == 20480ull, "collapse staging starts at 2048");
static_assert(kDotOff + kDotBytes <= kX2Off, "dots overlap x^2");
static_assert(kX2Off + kX2Bytes <= kRowCntOff, "x^2 overlaps row counters");
static_assert(kRowCntOff + kRowCntBytes <= kYBufOff, "row counters overlap collapse staging");
static_assert(kDotOff + kDotBytes <= kRowCntOff && kDotOff + kDotBytes <= kYBufOff, "dots overlap later region");
static_assert(kX2Off + kX2Bytes <= kYBufOff, "x^2 overlaps collapse staging");
static_assert(kYBufOff + kYBufBytes == 22528ull && kYBufOff + kYBufBytes <= kScratchBytes, "collapse staging exceeds scratch");
static_assert(kScratchBytes <= 24576ull, "scratch exceeds the host 24576 B allocation");

enum : uint32_t {
    kOutF32 = 1u << 0,
    kOutBf16 = 1u << 1,
    kOutQ8 = 1u << 2,
    kOutQ8_1 = 1u << 3,
    kSkipMixes = 1u << 4
};

struct VjDs41HcPreFastArgs {
    uint64_t x;
    uint64_t hc_fn;
    uint64_t hc_scale;
    uint64_t hc_base;
    uint64_t pre_in;
    uint64_t norm_w;
    uint64_t pre;
    uint64_t post;
    uint64_t comb;
    uint64_t y;
    uint64_t ybf16;
    uint64_t yq8;
    uint64_t yq8s;
    uint64_t yq1;
    uint64_t status;
    uint64_t scratch;
    uint32_t n;
    uint32_t dim;
    uint32_t iters;
    uint32_t flags;
    float hc_eps;
    float norm_eps;
};
static_assert(sizeof(VjDs41HcPreFastArgs) == 16u * 8u + 6u * 4u, "hc_pre_fast kernarg image = 152 B");

}  // namespace vjhcf

#if defined(VJ_DS41_HC_PRE_FAST_CPU_EMU)

namespace vjhcf {
namespace cpu {

using vjf::f2bf;
using vjf::f2h;
using vjf::q8_code;
using vjf::q8_scale;
using vjf::as_u32;
using vjf::as_f32;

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

inline void run(const VjDs41HcPreFastArgs& a) {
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

    // Phase A: each chunk reproduces one legacy half-wave.
    float dots[24], x2s[kChunks];
    for (uint32_t r = 0; r < 24u; ++r) {
        float dot_parts[kChunks];
        for (uint32_t s = 0; s < kChunks; ++s) {
            const uint32_t start = s * 32u, end = nf4;
            float per[32], x2_per[32];
            for (uint32_t tid = 0; tid < 32u; ++tid) {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
                const float* row = hc_fn + static_cast<size_t>(r) * hcdim;
                for (uint32_t idx = start + tid; idx < end; idx += 256u) {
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
                per[tid] = (a0 + a1) + (a2 + a3);
                x2_per[tid] = (q0 + q1) + (q2 + q3);
            }
            dot_parts[s] = hc_dot_tree(per);
            if (r == 0u) x2s[s] = hc_dot_tree(x2_per);
        }
        float tot = 0.0f;
        for (uint32_t s = 0; s < kChunks; ++s) tot += dot_parts[s];
        dots[r] = tot;
    }
    float x2tot = 0.0f;
    for (uint32_t s = 0; s < kChunks; ++s) x2tot += x2s[s];
    const float rsqrt = 1.0f / sqrtf(x2tot / static_cast<float>(hcdim) + a.norm_eps);
    float mixes[24];
    for (uint32_t r = 0; r < 24u; ++r) mixes[r] = dots[r] * rsqrt;
    vj_ds41::hc_split_sinkhorn(mixes, scale, base, pre, post, comb, a.iters, a.hc_eps);

    // Phase B: exact legacy decode-path collapse, RMSNorm and output image.
    std::vector<float> yraw(dim);
    float per_y[256];
    for (uint32_t tid = 0; tid < 256u; ++tid) {
        float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
        for (uint32_t idx = tid; idx < dim4; idx += 256u) {
            const size_t off = static_cast<size_t>(idx) * 4u;
            const float4 x0 = *reinterpret_cast<const float4*>(x + off);
            const float4 x1 = *reinterpret_cast<const float4*>(x + off + dim);
            const float4 x2 = *reinterpret_cast<const float4*>(x + off + 2u * dim);
            const float4 x3 = *reinterpret_cast<const float4*>(x + off + 3u * dim);
            float4 yv;
            yv.x = (pre_in[0] * x0.x + pre_in[1] * x1.x) + (pre_in[2] * x2.x + pre_in[3] * x3.x);
            yv.y = (pre_in[0] * x0.y + pre_in[1] * x1.y) + (pre_in[2] * x2.y + pre_in[3] * x3.y);
            yv.z = (pre_in[0] * x0.z + pre_in[1] * x1.z) + (pre_in[2] * x2.z + pre_in[3] * x3.z);
            yv.w = (pre_in[0] * x0.w + pre_in[1] * x1.w) + (pre_in[2] * x2.w + pre_in[3] * x3.w);
            yraw[off + 0u] = yv.x; yraw[off + 1u] = yv.y;
            yraw[off + 2u] = yv.z; yraw[off + 3u] = yv.w;
            y0 = fmaf(yv.x, yv.x, y0); y1 = fmaf(yv.y, yv.y, y1);
            y2 = fmaf(yv.z, yv.z, y2); y3 = fmaf(yv.w, yv.w, y3);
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
    for (uint32_t b = 0; b < nb; ++b) {
        float raw[32], v[32], qv[32];
        for (uint32_t s = 0; s < 32u; ++s) {
            const uint32_t c = (b << 5) + s;
            const float oy = yraw[c];
            if (has_gamma) {
                const float g = norm_w[c];
                v[s] = (oy * rsqrt2) * g;
                qv[s] = v[s];
            } else {
                v[s] = oy * rsqrt2;
                qv[s] = oy;
            }
            raw[s] = qv[s];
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
            const uint32_t q1_off = (b << 5) + (b << 2);  // b * 36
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
}  // namespace vjhcf

#else  // device

namespace vjhcf {

using vjf::ld4_f32;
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

__device__ __forceinline__ float warp32_max(float x) {
    x = fmaxf(x, __shfl_xor(x, 16, 32));
    x = fmaxf(x, __shfl_xor(x, 8, 32));
    x = fmaxf(x, __shfl_xor(x, 4, 32));
    x = fmaxf(x, __shfl_xor(x, 2, 32));
    return fmaxf(x, __shfl_xor(x, 1, 32));
}

// row < 32 (24 rows) and chunk < 16: shift-add form keeps v_mul_lo_u32 out of the mix address path.
__device__ __forceinline__ uint64_t mul_bits5(uint32_t r, uint32_t v) {
    uint64_t vv = v, o = 0ull;
    if (r & 1u) o += vv; vv <<= 1;
    if (r & 2u) o += vv; vv <<= 1;
    if (r & 4u) o += vv; vv <<= 1;
    if (r & 8u) o += vv; vv <<= 1;
    if (r & 16u) o += vv;
    return o;
}

}  // namespace vjhcf

extern "C" __global__ __launch_bounds__(vjhcf::kThreads)
void vj_ds41_hc_pre_fast(const vjhcf::VjDs41HcPreFastArgs a) {
    using namespace vjhcf;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, wave = tid >> 5;
    const uint32_t dim = a.dim, hcdim = 4u * dim;
    if (a.n == 0u || dim == 0u || dim > kMaxDim || (dim & 31u) != 0u || hcdim == 0u) {
        if (tid == 0u && a.status) atomicOr(vjg<uint32_t>(a.status), 1u);
        return;
    }
    const uint32_t wg = blockIdx.x;

    __shared__ float s_red[8];
    __shared__ float s_mix[kMix];
    __shared__ float s_pre[kHc];
    __shared__ float s_post[kHc];
    __shared__ float s_comb[kHc * kHc];
    __shared__ float s_inv[1];
    __shared__ uint32_t s_won;

    if (wg != 0u) {
        // A chunk owns exactly one legacy half-wave, including its stride-256 FMA chains.
        const uint32_t wgi = wg - 1u;
        const uint32_t row = wgi / kChunks, chunk = wgi % kChunks;
        const uint32_t start = chunk * 32u;
        const uint32_t end = tid < 32u ? dim : 0u;
        const uint64_t row_off = mul_bits5(row, hcdim);
        const VJGC<float> xp = vjgc<float>(a.x);
        const VJGC<float> wp = vjgc<float>(a.hc_fn) + row_off;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
        for (uint32_t idx = start + tid; idx < end; idx += kThreads) {
            const size_t off = static_cast<size_t>(idx) * 4u;
            const float4 xf = ld_f4<true>(xp + off);
            const float4 wf = ld_f4<false>(wp + off);
            a0 = fmaf(xf.x, wf.x, a0); a1 = fmaf(xf.y, wf.y, a1);
            a2 = fmaf(xf.z, wf.z, a2); a3 = fmaf(xf.w, wf.w, a3);
            if (row == 0u) {
                q0 = fmaf(xf.x, xf.x, q0); q1 = fmaf(xf.y, xf.y, q1);
                q2 = fmaf(xf.z, xf.z, q2); q3 = fmaf(xf.w, xf.w, q3);
            }
        }
        const float dot = warp32_sum((a0 + a1) + (a2 + a3));
        float x2v = 0.0f;
        if (row == 0u) x2v = warp32_sum((q0 + q1) + (q2 + q3));
        if (tid == 0u) {
            vjg<float>(a.scratch + kDotOff)[wgi] = dot;
            if (!row) vjg<float>(a.scratch + kX2Off)[chunk] = x2v;
            // Release both stores before arrival. Wrap in the RMW itself; never clear
            // IoBlock.status (it can carry a prior error). Dispatches must be ordered.
            __threadfence();
            const uint32_t old = atomicInc(vjg<uint32_t>(a.scratch + kRowCntOff), kMixBlocks - 1u);
            s_won = old == kMixBlocks - 1u;
        }
        __syncthreads();
        if (!s_won) return;
        // Acquire on the winning CU, then gather through glc slc, not the scalar cache.
        __threadfence();
        float raw = 0.0f;
        if (tid <= kMix) {
            VJGC<float> parts = tid == kMix ? vjgc<float>(a.scratch + kX2Off)
                                           : vjgc<float>(a.scratch + kDotOff) + tid * kChunks;
            raw = ld_f32<true>(parts);
            for (uint32_t i = 1; i < kChunks; ++i) raw += ld_f32<true>(parts + i);
            if (tid == kMix) s_inv[0] = 1.0f / sqrtf(raw / static_cast<float>(hcdim) + a.norm_eps);
        }
        __syncthreads();
        if (tid < kMix) s_mix[tid] = raw * s_inv[0];
        __syncthreads();
        if (wave == 0u) {
            const float* scale = vjgc<float>(a.hc_scale);
            const float* base = vjgc<float>(a.hc_base);
            const uint32_t idx = lane & 15u, rr = idx >> 2, col = idx & 3u;
            if (lane < 8u) {
                if (lane < 4u) s_pre[lane] = vj_ds41::sigmoidf(s_mix[lane] * scale[0] + base[lane]) + a.hc_eps;
                else {
                    const uint32_t j = lane - 4u;
                    s_post[j] = 2.0f * vj_ds41::sigmoidf(s_mix[j + 4u] * scale[1] + base[j + 4u]);
                }
            }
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
        return;
    }

    // ---- Phase B: decode collapse + RMSNorm + activation image (blockIdx.x == 0, 256 threads) -------------
    const uint32_t dim4 = dim >> 2, nb = dim >> 5;
    VJGC<float> xp = vjgc<float>(a.x);
    const float4 pin = ld_f4<true>(vjgc<float>(a.pre_in));
    VJG<float> sy = vjg<float>(a.scratch + kYBufOff);
    float y0 = 0.0f, y1 = 0.0f, y2 = 0.0f, y3 = 0.0f;
    for (uint32_t idx = tid; idx < dim4; idx += kThreads) {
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
        y0 = fmaf(yv.x, yv.x, y0); y1 = fmaf(yv.y, yv.y, y1);
        y2 = fmaf(yv.z, yv.z, y2); y3 = fmaf(yv.w, yv.w, y3);
    }
    const float ssy = warp32_sum((y0 + y1) + (y2 + y3));
    if (lane == 0u) s_red[wave] = ssy;
    __threadfence_block();
    __syncthreads();
    if (tid == 0u) {
        float tot = s_red[0] + s_red[1];
        tot += s_red[2]; tot += s_red[3]; tot += s_red[4];
        tot += s_red[5]; tot += s_red[6]; tot += s_red[7];
        s_inv[0] = 1.0f / sqrtf(tot / static_cast<float>(dim) + a.norm_eps);
    }
    __syncthreads();
    const float rsqrt2 = s_inv[0];
    const bool has_gamma = (a.norm_w != 0ull);
    const bool out_f32 = (a.flags & kOutF32) != 0u && a.y != 0ull;
    const bool out_bf16 = (a.flags & kOutBf16) != 0u && a.ybf16 != 0ull;
    const bool out_q8 = (a.flags & kOutQ8) != 0u && a.yq8 != 0ull;
    const bool out_q8s = (a.flags & kOutQ8) != 0u && a.yq8s != 0ull;
    const bool out_q1 = (a.flags & kOutQ8_1) != 0u && a.yq1 != 0ull;
    const bool want_q = out_q8 || out_q8s || out_q1;
    if (!(out_f32 || out_bf16 || want_q)) return;
    VJG<int8_t> yq = vjg<int8_t>(a.yq8);
    VJG<uint16_t> yb = vjg<uint16_t>(a.ybf16);
    VJG<float> yf = vjg<float>(a.y);
    VJG<float> ys = vjg<float>(a.yq8s);
    VJG<uint8_t> yq1p = vjg<uint8_t>(a.yq1);
    const uint32_t grp = tid >> 3;
    const uint32_t j = tid & 7u;
    // 36 * grp via the shift-add helper so the backend never selects v_mul_u32_u24 for this byte offset.
    uint64_t blk_off = mul_bits5(grp, 36u);
    for (uint32_t b = grp; b < nb; b += 32u, blk_off += 1152ull) {
        const uint32_t c = (b << 5) + (j << 2);
        const float4 raw = ld_f4<true>(sy + c);
        float4 vv;
        float4 qv;
        if (has_gamma) {
            const float4 gv = ld_f4<false>(vjgc<float>(a.norm_w) + c);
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
        if (out_f32) st_f4<false>(yf + c, vv);
        if (out_bf16) {
            const uint64_t h0 = f2bf(vv.x);
            const uint64_t h1 = f2bf(vv.y);
            const uint64_t h2 = f2bf(vv.z);
            const uint64_t h3 = f2bf(vv.w);
            *(vjg<uint64_t>(a.ybf16) + (c >> 2)) = h0 | (h1 << 16) | (h2 << 32) | (h3 << 48);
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
            if (out_q8) {
                const uint32_t pack = (static_cast<uint32_t>(static_cast<uint8_t>(c0))) |
                                      (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8) |
                                      (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16) |
                                      (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24);
                *(vjg<uint32_t>(a.yq8) + (c >> 2)) = pack;
            }
            if (out_q8s && j == 0u) ys[b] = d;
            if (out_q1) {
                const uint32_t pack = (static_cast<uint32_t>(static_cast<uint8_t>(c0))) |
                                      (static_cast<uint32_t>(static_cast<uint8_t>(c1)) << 8) |
                                      (static_cast<uint32_t>(static_cast<uint8_t>(c2)) << 16) |
                                      (static_cast<uint32_t>(static_cast<uint8_t>(c3)) << 24);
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

#endif  // VJ_DS41_HC_PRE_FAST_CPU_EMU
