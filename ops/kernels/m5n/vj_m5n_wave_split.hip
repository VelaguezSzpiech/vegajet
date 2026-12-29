// SPDX-License-Identifier: AGPL-3.0-only
// Only single-product, gate-free sets. The unused GDP addresses carry temporary
// buffers (proj for partial sums, or proj/rec for normalized Q8 inputs/scales).
// The wave-M kernel uses one group per output with five rows per wave.
#ifdef PURE_M
#define AUX 3
#define XC 0
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"
using namespace vegajet::m5n;
using namespace vegajet::m5n::fastm;
extern "C" __global__ __launch_bounds__(384, 6) void pure5(const GemvSetFastKA) {
    const auto *a = (const __attribute__((address_space(4))) GemvSetFastKA *)__builtin_amdgcn_kernarg_segment_ptr();
    unsigned i = 0, base = 0;
    while (i + 1 < a->nseg && blockIdx.x >= a->seg[i].wg_end)
        base = a->seg[i++].wg_end;
    const auto &g = *(const FastSeg *)&a->seg[i];
    unsigned tid = threadIdx.x, l = tid % 64, wave = VJ_UNIFORM(tid / 64), K = g.cols, qs = g.xd ? K : K + K / 8,
             ds = g.xd ? K / 8 : qs;
    auto wq = make_srd(g.wq, g.rows * K), wd = make_srd(g.wd, g.rows * K / 16);
    auto xq = make_srd(g.xq, qs * a->m), xd = make_srd(g.xd ? (const void *)g.xd : g.xq + K, ds * a->m);
    __shared__ uint4 W[256];
    __shared__ float D[256];
    unsigned n = blockIdx.x - base;
    for (unsigned t = tid; t < K / 16; t += blockDim.x) {
        W[t] = buf<uint4, AUX>(wq, t * 16, n * K);
        D[t] = vegajet::m5n::fastm::half(buf<uint16_t, AUX>(wd, t & ~1u, n * (K / 16)));
    }
    __syncthreads();
    float acc[5] = {};
#pragma unroll 1
    for (unsigned k = 0; k < K; k += 1024) {
        unsigned u = k / 16 + l;
        if (u < K / 16) {
            uint4 w = W[u];
            float d = D[u];
#pragma unroll
            for (unsigned t = 0; t < 5; t++) {
                unsigned m = wave * 5 + t;
                auto x = buf<uint4, XC>(xq, l * 16, m * qs + k);
                auto scale = buf<float, XC>(xd, (l / 2) * 4, m * ds + k / 8);
                acc[t] = fmaf(d * scale, dot16(w, x), acc[t]);
                VJ_SCHED_BARRIER();
            }
        }
    }
    float z[8] = {};
#pragma unroll
    for (unsigned t = 0; t < 5; t++)
        z[t] = acc[t];
    vjred::sum<8>(z, 64, l);
    if (l < 5)
        g.y[wave * 5 * g.y_stride + __umul24(l, g.y_stride) + n] = z[0];
    __builtin_amdgcn_s_waitcnt(0);
}

#else
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"
using namespace vegajet::m5n;
using namespace vegajet::m5n::fastm;
#define ARGS auto a = (const __attribute__((address_space(4))) GemvSetFastKA *)__builtin_amdgcn_kernarg_segment_ptr()
#define ENTRY(name) extern "C" __global__ __launch_bounds__(512, 3) void name(const GemvSetFastKA)
#define GROUP()                                                                                                                        \
    ARGS;                                                                                                                              \
    unsigned b = blockIdx.x, i = 0, base = 0;                                                                                          \
    while (i + 1 < a->nseg && b >= a->seg[i].wg_end)                                                                                   \
        base = a->seg[i++].wg_end;                                                                                                     \
    const auto &g = *(const FastSeg *)&a->seg[i];                                                                                      \
    unsigned n = (b - base) * 64 + threadIdx.x % 64;                                                                                   \
    auto tmp = VJ_GLOBAL_PTR(float, a->gdp.proj)
ENTRY(wave64) {
    GROUP();
    unsigned tid = threadIdx.x, l = tid % 64, wave = VJ_UNIFORM(tid / 64), K = g.cols, qs = g.xd ? K : K + K / 8,
             ds = g.xd ? K / 8 : qs;
    unsigned G = K == 512 ? 32 : 64, step = G / SPLIT;
    auto wq = make_srd(g.wq, g.rows * K), wd = make_srd(g.wd, g.rows * K / 16);
    auto xq = make_srd(g.xq, qs * a->m), xd = make_srd(g.xd ? (const void *)g.xd : g.xq + K, ds * a->m);
// Stage four adjacent dot16 vectors per output for coalesced reads.
#if COALESCED
    __shared__ uint4 W[1024];
    __shared__ float D[1024];
    extern __shared__ float tree[];

    for (unsigned j = 0; j < step; j++) {
        unsigned p = j + blockIdx.y * step;
        if (!(j & 3)) {
            __syncthreads();
            for (unsigned x = tid; x < (K + 1023) / 1024 * 256; x += blockDim.x) {
                unsigned row = (n & ~63) + (x % 256) / 4, kk = 16 * (p + (x % 4)) + (x / 256) * 1024;
                unsigned u = (x & ~255) + 64 * (x % 4) + (x % 256) / 4;
                if (kk < K) {
                    W[u] = buf<uint4, AUX>(wq, __umul24(row, K) + kk);
                    D[u] = vegajet::m5n::fastm::half(buf<uint16_t, AUX>(wd, __umul24(row, K / 16) + (kk / 32) * 2));
                }
            }
            __syncthreads();
        }
        float sum[4] = {};
        for (unsigned k = 16 * p; k < K; k += 1024) {
            unsigned u = (k / 1024) * 256 + (j % 4) * 64 + l;
            uint4 w = W[u];
            float d = D[u];
#pragma unroll
            for (unsigned t = 0; t < 4; t++) {
                unsigned m = wave * 4 + t;
                auto x = buf<uint4>(xq, 0, m * qs + k);
                auto scale = buf<float>(xd, 0, m * ds + (k / 32) * 4);
                sum[t] = fmaf(d * scale, dot16(w, x), sum[t]);
                VJ_SCHED_BARRIER();
            }
        }
#else
    __shared__ uint4 W[64];
    __shared__ float D[64];
    extern __shared__ float tree[];

    for (unsigned j = 0; j < step; j++) {
        unsigned p = j + blockIdx.y * step;
        float sum[4] = {};
        for (unsigned k = 16 * p; k < K; k += 1024) {
            if (!wave) {
                W[l] = buf<uint4, AUX>(wq, __umul24(n, K), k);
                D[l] = vegajet::m5n::fastm::half(buf<uint16_t, AUX>(wd, __umul24(n, K / 16), (k / 32) * 2));
            }
            __syncthreads();
            uint4 w = W[l];
            float d = D[l];
#pragma unroll
            for (unsigned t = 0; t < 4; t++) {
                unsigned m = wave * 4 + t;
                auto x = buf<uint4>(xq, 0, m * qs + k);
                auto scale = buf<float>(xd, 0, m * ds + (k / 32) * 4);
                sum[t] = fmaf(d * scale, dot16(w, x), sum[t]);
                VJ_SCHED_BARRIER();
            }
            __syncthreads();
        }
#endif
        // A bit carry merges a completed pair of subtrees. Each lane owns its
        // stack in dynamic LDS. Preserve the reference XOR 1,2,4,8,16,32 tree.
        unsigned h = 0;
        for (unsigned v = j; v & 1; v >>= 1, h++) {
#pragma unroll
            for (unsigned t = 0; t < 4; t++)
                sum[t] += tree[(h * 4 + t) * blockDim.x + tid];
        }
        if (j + 1 < step) {
#pragma unroll
            for (unsigned t = 0; t < 4; t++)
                tree[(h * 4 + t) * blockDim.x + tid] = sum[t];
        } else {
#pragma unroll
            for (unsigned t = 0; t < 4; t++) {
                unsigned m = wave * 4 + t;
                if (m < a->m)
                    tmp[((base * SPLIT + blockIdx.y * (g.wg_end - base)) * a->m + m * (g.wg_end - base)) * 64 + n] = sum[t];
            }
        }
    }
}
// Finish the high bits of the same tree before the activation and Q8 epilogue.
ENTRY(merge64) {
    GROUP();
    unsigned m = blockIdx.y, sz = g.wg_end - base;
    auto v = tmp + ((base * SPLIT * a->m + m * sz) * 64 + n);
    unsigned s = sz * 64 * a->m;
    float x = v[0] + v[s];
    if constexpr (SPLIT == 4)
        x += v[2 * s] + v[3 * s];
    if (g.flags & 1)
        x = crelu2_of(x);
    if (n < g.rows)
        g.y[m * g.y_stride + n] = x;
    if (g.flags & 2)
        store_q8_lane(x, n < g.rows ? g.y_xq + m * g.y_q_cols + n : nullptr,
                      (n < g.rows && !(n % 32)) ? g.y_xd + (m * g.y_q_cols + n) / 32 : nullptr);
}

// Head normalization as in seg512_wg, once per batch row.
ENTRY(norm64) {
    ARGS;
    const auto &seg = *(const FastSeg *)&a->seg[0];
    unsigned tid = threadIdx.x;
    auto dst = VJ_GLOBAL_PTR(uint4, a->gdp.proj);
    auto scale = VJ_GLOBAL_PTR(float, a->gdp.rec);
    const float *x = reinterpret_cast<const float *>(seg.xq);
    float4 nw = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (tid < 128u)
        nw = *reinterpret_cast<const float4 *>(seg.o_norm + tid * 4u);
    if (const unsigned t = blockIdx.x; t < a->m) {
        float4 f = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (tid < 128u)
            f = *reinterpret_cast<const float4 *>(x + t * 512u + tid * 4u);
        // Explicit: the compiler fused the plain sum differently here than in gemv_q8_body (see fma_shapes.py).
        float ss = f.x * f.x;
        ss = fmaf(f.y, f.y, ss);
        ss = fmaf(f.z, f.z, ss);
        ss = fmaf(f.w, f.w, ss);
        ss += vjred::lane_xor<8u>(ss);
        ss += vjred::lane_xor<4u>(ss);
        ss += vjred::lane_xor<2u>(ss);
        ss += vjred::lane_xor<1u>(ss);
        const float inv = rsqrtf(ss * (1.0f / 64.0f) + 1e-5f);
        f.x = f.x * inv * nw.x;
        f.y = f.y * inv * nw.y;
        f.z = f.z * inv * nw.z;
        f.w = f.w * inv * nw.w;
        float amax = fmaxf(fmaxf(fabsf(f.x), fabsf(f.y)), fmaxf(fabsf(f.z), fabsf(f.w)));
        amax = fmaxf(amax, vjred::lane_xor<4u>(amax));
        amax = fmaxf(amax, vjred::lane_xor<2u>(amax));
        amax = fmaxf(amax, vjred::lane_xor<1u>(amax));
        const float dd = amax / 127.0f, id = dd != 0.0f ? 1.0f / dd : 0.0f;
        if (tid < 128u) {
            reinterpret_cast<uint32_t *>(dst + t * 32u)[tid] =
                q8(f.x, id) | (q8(f.y, id) << 8) | (q8(f.z, id) << 16) | (q8(f.w, id) << 24);
            if ((tid & 7u) == 0u)
                scale[t * 16u + (tid >> 3)] = static_cast<float>(static_cast<_Float16>(dd));
        }
    }
}

#endif
