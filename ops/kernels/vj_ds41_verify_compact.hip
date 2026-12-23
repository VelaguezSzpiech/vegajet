// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_VERIFY_AR_OPT=1 selects vj_ds41_verify_combine_v5_opt from this object
// (same 128 B ArArgs / 40 tiles / 80 ARs; quad-mapped 7-plane combine + AR epilogue).
#define VJ_VERIFY_COMBINE_V5
#include "vj_ds41_verify_ar_post_v5.hip"
#include "vj_ds41_verify_compact.hpp"

// vj_ds41_hc_pre arithmetic, but shared per-layer tap coefficients and
// one slice of [token][tap][dim] rather than a contiguous [token][dim].
extern "C" __global__ __launch_bounds__(256, 6)
void vj_ds41_verify_main_tap(vjcompact::Tap a) {
    const uint32_t m = blockIdx.y, d = blockIdx.x * 256u + threadIdx.x;
    if (gridDim.x != (a.dim + 255u) / 256u || m >= a.rows || d >= a.dim) return;
    const auto p = vjgc<float>(a.pre);
    const auto x = vjgc<float>(a.x) + m * 4u * a.dim + d;
    vjg<float>(a.y)[m * a.y_stride + d] =
        p[0] * x[0] + p[1] * x[a.dim] + p[2] * x[2u * a.dim] + p[3] * x[3u * a.dim];
    __builtin_amdgcn_s_waitcnt(0);
}

// ---- M=7..12 compact-seed kernels (same arithmetic as vj_dspark_straight) ----
#include <hip/hip_fp16.h>
#include <math.h>
namespace vjseed12 {
template<class T> using GP = T __attribute__((address_space(1)))*;
using U4 = uint32_t __attribute__((ext_vector_type(4)));
template<class T> __device__ __forceinline__ GP<T> ptr(uint64_t a) {
    return reinterpret_cast<GP<T>>(a);
}
__device__ __forceinline__ float half16(uint16_t h) { return __half2float(__ushort_as_half(h)); }
__device__ __forceinline__ int dot4(uint32_t w, uint32_t x, int s = 0) { return __builtin_amdgcn_sdot4(w, x, s, false); }
__device__ __forceinline__ int w4a8_word(uint32_t w, uint32_t lo, uint32_t hi, int acc) {
    const uint32_t u = w ^ 0x88888888u;
    acc = dot4(u & 0x0f0f0f0fu, __builtin_amdgcn_perm(hi, lo, 0x06040200), acc);
    acc = dot4((u >> 4) & 0x0f0f0f0fu, __builtin_amdgcn_perm(hi, lo, 0x07050301), acc);
    return dot4(0xf8f8f8f8u, hi, dot4(0xf8f8f8f8u, lo, acc));
}
template<unsigned Width>
__device__ __forceinline__ float sum(float v) {
#pragma unroll
    for (unsigned s = Width / 2; s; s >>= 1) v += __shfl_xor(v, s, Width);
    return v;
}
__device__ __forceinline__ float maxabs32(float v) {
    v = fabsf(v);
#pragma unroll
    for (unsigned s = 16; s; s >>= 1) v = fmaxf(v, __shfl_xor(v, s, 32));
    return v;
}
} // namespace vjseed12

extern "C" __global__ __launch_bounds__(256, 4) __attribute__((amdgpu_num_vgpr(40)))
void vj_ds41_verify_seed_norm12(vjcompact::SeedNorm12Args a) {
    using namespace vjseed12;
    const uint32_t tid = threadIdx.x, lane = tid & 63u, m = blockIdx.x;
    if (m >= a.m || a.mode || !a.cols || (a.cols & 31u) || gridDim.y != 1u || gridDim.x != a.m) return;
    const auto x = ptr<const float>(a.x + uint64_t(m) * a.x_stride);
    const auto y = ptr<float>(a.y + uint64_t(m) * a.y_stride);
    const auto w = ptr<const float>(a.norm);
    float ss = 0.f;
    for (uint32_t i = lane; i < a.cols; i += 64u) ss = fmaf(x[i], x[i], ss);
    const float inv = rsqrtf(sum<64>(ss) / a.cols + a.eps);
    for (uint32_t b = tid / 32u; b < a.cols / 32u; b += 8u) {
        const uint32_t sub = tid & 31u, i = b * 32u + sub;
        const float v = x[i] * inv * (a.norm ? w[i] : 1.f);
        y[i] = v;
    }
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(256, 4) __attribute__((amdgpu_num_vgpr(40)))
void vj_ds41_verify_seed_quant12(vjcompact::SeedQuant12Args a) {
    using namespace vjseed12;
    const uint32_t tid = threadIdx.x, wg = blockIdx.x, groups = a.groups_per_row;
    if (!groups || a.sub4 || !a.cols || (a.cols & 31u) || gridDim.y != 1u || gridDim.x != a.m * groups) return;
    const uint32_t m = wg / groups, b = (wg % groups) * 8u + tid / 32u;
    if (m >= a.m || b >= a.cols / 32u) return;
    const uint32_t lane = tid & 31u;
    const float v = ptr<const float>(a.x + uint64_t(m) * a.x_stride)[b * 32u + lane];
    const float mx = maxabs32(v);
    const float inv = mx > 0.f ? 127.f / mx : 0.f;
    const float sc = mx / 127.f;
    const float scaled = isfinite(inv) ? v * inv : (v / mx) * 127.f;
    int c = __float2int_rn(scaled);
    c = c > 127 ? 127 : (c < -127 ? -127 : c);
    ptr<int8_t>(a.q + uint64_t(m) * a.q_stride)[32u * b + lane] = static_cast<int8_t>(c);
    if (!lane) ptr<float>(a.scale + uint64_t(m) * a.scale_stride)[b] = sc;
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(256, 4) __attribute__((amdgpu_num_vgpr(40)))
void vj_ds41_verify_seed_q8wave12(vjcompact::SeedDense12Args a) {
    using namespace vjseed12;
    if (!a.cols || (a.cols & 31u) || !a.rows || !a.m || a.m > 12u || gridDim.y != 1u) return;
    const uint32_t tid = threadIdx.x, lane = tid & 63u;
    const uint32_t group = __builtin_amdgcn_readfirstlane(tid >> 6u);
    const uint32_t r = blockIdx.x * 4u + group;
    // A wave still owns one output row. Tail waves must help fill LDS.
    __shared__ uint32_t sx[12][192];
    __shared__ float ss[12][24];
    float acc[12] = {};
    const uint32_t rr = r < a.rows ? r : 0u;
    const auto weights = ptr<const uint32_t>(a.w) + uint64_t(rr) * (a.cols / 4u);
    const auto scales = ptr<const uint16_t>(a.ws) + uint64_t(rr) * (a.cols / 32u);
#pragma nounroll
    for (uint32_t base = 0; base < a.cols; base += 768u) {
        const uint32_t n = a.cols - base < 768u ? a.cols - base : 768u;
        // Three consecutive K iterations per wave. Replicate row zero in
        // unused token slots to keep the dot loop straight-line for M=12.
#pragma nounroll
        for (uint32_t t = group; t < 12; t += 4) {
            const uint32_t m = t < a.m ? t : 0u;
            const auto x = ptr<const uint32_t>(a.x + uint64_t(m) * a.x_stride);
            // Clamp only unused tail indices so three loads can issue together
            // instead of serializing each behind a divergent bounds check.
#pragma unroll
            for (unsigned j = lane; j < 192; j += 64)
                sx[t][j] = x[base / 4 + (j < n / 4 ? j : 0u)];
            if (lane < n / 32)
                ss[t][lane] = ptr<const float>(a.xs + uint64_t(m) * a.xs_stride)[base / 32 + lane];
        }
        __syncthreads();
        if (r < a.rows) {
#pragma nounroll
            for (unsigned j = lane; j < n / 4; j += 64) {
                const float d = half16(scales[base / 32 + j / 8]);
                const uint32_t w = __builtin_nontemporal_load(weights + base / 4 + j);
#pragma unroll
                for (unsigned m = 0; m < 12; ++m) {
                    acc[m] = fmaf(float(dot4(w, sx[m][j])), d * ss[m][j / 8], acc[m]);
                }
            }
        }
        __syncthreads();
    }
    if (r < a.rows) {
#pragma nounroll
        for (uint32_t m = 0; m < a.m; ++m) {
            const float v = sum<64>(acc[m]);
            if (!lane) ptr<float>(a.y + uint64_t(m) * a.y_stride)[r] = v;
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(256, 4) __attribute__((amdgpu_num_vgpr(40)))
void vj_ds41_verify_seed_w4a8_12(vjcompact::SeedDense12Args a) {
    using namespace vjseed12;
    if (!a.cols || (a.cols & 31u) || !a.rows || !a.m || a.m > 12u || gridDim.y != 1u) return;
    const uint32_t tid = threadIdx.x, lane = tid & 31u, group = tid >> 5u;
    const uint32_t r = blockIdx.x * 8u + group;
    const bool active = r < a.rows;
    const uint32_t rr = active ? r : 0u;
    const uint32_t nb = a.cols / 32u;
    const auto weights = ptr<const uint8_t>(a.w) + uint64_t(rr) * (a.cols / 2u);
    const auto scales = ptr<const uint16_t>(a.ws) + uint64_t(rr) * nb;
    __shared__ vjseed12::U4 sx[4][64];
    __shared__ float sxs[4][32];
    for (uint32_t mg = 0; mg < a.m; mg += 4u) {
        const uint32_t gn = a.m - mg < 4u ? a.m - mg : 4u;
        float acc[4] = {};
#pragma unroll 1
        for (uint32_t base = 0; base < a.cols; base += 1024u) {
            const uint32_t chunk_cols = a.cols - base < 1024u ? a.cols - base : 1024u;
            const uint32_t code_u4 = chunk_cols / 16u, sc_n = chunk_cols / 32u;
            for (uint32_t lm = 0; lm < gn; ++lm) {
                const uint64_t xb = a.x + uint64_t(mg + lm) * a.x_stride + base;
                for (uint32_t i = tid; i < code_u4; i += 256u)
                    sx[lm][i] = vjseed12::ptr<const vjseed12::U4>(xb)[i];
                const uint32_t sc_off = base / 32u;
                for (uint32_t i = tid; i < sc_n; i += 256u)
                    sxs[lm][i] = ptr<const float>(a.xs + uint64_t(mg + lm) * a.xs_stride)[sc_off + i];
            }
            __syncthreads();
            const uint32_t c = base + lane * 32u;
            if (c < a.cols) {
                const float d = half16(scales[c / 32u]);
                const vjseed12::U4 w = __builtin_nontemporal_load(
                    reinterpret_cast<vjseed12::GP<const vjseed12::U4>>(weights + c / 2u));
#pragma unroll
                for (uint32_t lm = 0; lm < 4u; ++lm) if (lm < gn) {
                    const vjseed12::U4 x = sx[lm][2u * lane], xh = sx[lm][2u * lane + 1u];
                    const float s = sxs[lm][lane];
                    int p = w4a8_word(w[0], x[0], x[1], 0);
                    p = w4a8_word(w[1], x[2], x[3], p);
                    p = w4a8_word(w[2], xh[0], xh[1], p);
                    p = w4a8_word(w[3], xh[2], xh[3], p);
                    acc[lm] = fmaf(float(p), d * s, acc[lm]);
                }
            }
            __syncthreads();
        }
#pragma unroll
        for (uint32_t lm = 0; lm < 4u; ++lm) if (lm < gn) {
            const float v = sum<32>(acc[lm]);
            if (active && !lane) ptr<float>(a.y + uint64_t(mg + lm) * a.y_stride)[rr] = v;
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
}
