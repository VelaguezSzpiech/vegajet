// SPDX-License-Identifier: AGPL-3.0-only
// vj_gemv_q8_fused: VJ_Q8_DP4A multi-segment GEMV with fused q8 activation quantization.
// ABI and semantics: ops/gemv_q8_fused.hpp. One dispatch replaces (quantize + N GEMVs that share an input).
#include <hip/hip_runtime.h>
#include <cstdint>

#include "ops/gemv_q8_fused.hpp"

using vegajet::ops::GemvQ8FusedKA;

namespace {

__device__ __forceinline__ int32_t sdot4(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(a), static_cast<int32_t>(b), c, false);
}

template <class T>
__device__ __forceinline__ T pick(uint32_t s, T a0, T a1, T a2, T a3) {  // select without dynamic kernarg indexing
    return s == 0u ? a0 : (s == 1u ? a1 : (s == 2u ? a2 : a3));
}

template <uint32_t M>
__device__ __forceinline__ void rows_dot(const int8_t* __restrict__ wq, const uint16_t* __restrict__ wd,
                                         const int8_t* sq, const float* sd, uint32_t K, uint32_t G, uint32_t lr,
                                         float* __restrict__ y, uint32_t y_stride, uint32_t row, uint32_t accumulate,
                                         float scale) {
    const uint4* w4 = reinterpret_cast<const uint4*>(wq);
    const uint32_t n16 = K >> 4, nb = K >> 5;
    float acc[M];
#pragma unroll
    for (uint32_t t = 0; t < M; ++t) acc[t] = 0.0f;
    for (uint32_t i = lr; i < n16; i += G) {
        const uint4 w = w4[i];
        _Float16 wh;
        const uint16_t wbits = wd[i >> 1];
        __builtin_memcpy(&wh, &wbits, 2);
        const float ws = static_cast<float>(wh);
#pragma unroll
        for (uint32_t t = 0; t < M; ++t) {
            const uint4 x = reinterpret_cast<const uint4*>(sq + t * K)[i];
            const int32_t dp = sdot4(w.w, x.w, sdot4(w.z, x.z, sdot4(w.y, x.y, sdot4(w.x, x.x, 0))));
            acc[t] = fmaf(ws * sd[t * nb + (i >> 1)], static_cast<float>(dp), acc[t]);
        }
    }
#pragma unroll
    for (uint32_t t = 0; t < M; ++t) {
        float a = acc[t];
        for (uint32_t o = G >> 1; o > 0; o >>= 1) a += __shfl_xor(a, int(o), 64);
        if (lr == 0) {
            float* yp = y + uint64_t(t) * y_stride + row;
            *yp = accumulate ? *yp + a * scale : a * scale;
        }
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(256) void vj_gemv_q8_fused(GemvQ8FusedKA k) {
    extern __shared__ __attribute__((aligned(16))) uint8_t lds[];
    const uint32_t K = k.cols, nb = K >> 5, tid = threadIdx.x, slot = blockIdx.y;
    const bool expert = k.ids != 0;
    const uint32_t M = expert ? 1u : k.m;
    const uint32_t xrow = expert ? (k.x_group ? slot / k.x_group : slot) : 0u;
    int8_t* sq = reinterpret_cast<int8_t*>(lds);
    float* sd = reinterpret_cast<float*>(lds + M * K);

    // 1) quantize the M input rows into LDS (identical arithmetic to vj_q4x_quant_q8)
    for (uint32_t t = 0; t < M; ++t) {
        const float* x = reinterpret_cast<const float*>(k.x) + uint64_t(xrow + t) * k.x_stride;
        for (uint32_t base = 0; base < K; base += 256u) {
            const uint32_t i = base + tid;
            const float v = i < K ? x[i] : 0.0f;
            float amax = fabsf(v);
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor(amax, o, 32));
            const float dd = amax / 127.0f, id = dd != 0.0f ? 1.0f / dd : 0.0f;
            if (i < K) {
                sq[t * K + i] = static_cast<int8_t>(roundf(v * id));
                if ((i & 31u) == 0u) sd[t * nb + (i >> 5)] = static_cast<float>(static_cast<_Float16>(dd));
            }
        }
    }
    __syncthreads();

    // 2) segment of this workgroup (wave-uniform)
    const uint32_t bx = blockIdx.x;
    uint32_t s = 0;
    while (s + 1u < k.nseg && bx >= pick(s, k.wg_end[0], k.wg_end[1], k.wg_end[2], k.wg_end[3])) ++s;
    const uint32_t wg0 = s == 0u ? 0u : pick(s - 1u, k.wg_end[0], k.wg_end[1], k.wg_end[2], k.wg_end[3]);
    const uint32_t rows = pick(s, k.rows[0], k.rows[1], k.rows[2], k.rows[3]);
    const uint32_t ys = pick(s, k.y_stride[0], k.y_stride[1], k.y_stride[2], k.y_stride[3]);
    const uint64_t wqb = pick(s, k.wq[0], k.wq[1], k.wq[2], k.wq[3]);
    const uint64_t wdb = pick(s, k.wd[0], k.wd[1], k.wd[2], k.wd[3]);
    float* y = reinterpret_cast<float*>(pick(s, k.y[0], k.y[1], k.y[2], k.y[3])) + uint64_t(slot) * (expert ? ys : 0u);
    const uint64_t base_row = expert ? uint64_t(reinterpret_cast<const int32_t*>(k.ids)[slot]) * rows : 0u;

    const uint32_t n16 = K >> 4;
    const uint32_t G = n16 >= 64u ? 64u : (n16 >= 32u ? 32u : 16u);
    const uint32_t rpw = 64u / G, lane = tid & 63u, lr = lane & (G - 1u);
    const uint32_t rpg = 4u * rpw;
    for (uint32_t it = 0; it < k.rg; ++it) {
        const uint32_t row = ((bx - wg0) * k.rg + it) * rpg + (tid >> 6) * rpw + lane / G;
        if (row >= rows) break;  // rows grow with it: a sub-group (shared row) leaves together
        const uint64_t grow = base_row + row;
        const int8_t* wq = reinterpret_cast<const int8_t*>(wqb) + grow * K;
        const uint16_t* wd = reinterpret_cast<const uint16_t*>(wdb) + grow * nb;
        switch (M) {
            case 1: rows_dot<1>(wq, wd, sq, sd, K, G, lr, y, ys, row, k.accumulate, k.scale); break;
            case 2: rows_dot<2>(wq, wd, sq, sd, K, G, lr, y, ys, row, k.accumulate, k.scale); break;
            case 3: rows_dot<3>(wq, wd, sq, sd, K, G, lr, y, ys, row, k.accumulate, k.scale); break;
            default: rows_dot<4>(wq, wd, sq, sd, K, G, lr, y, ys, row, k.accumulate, k.scale); break;
        }
    }
}
