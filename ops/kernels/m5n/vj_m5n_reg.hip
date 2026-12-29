// SPDX-License-Identifier: AGPL-3.0-only
// One wave per output. Each lane loads a 16-byte weight once per K tile.
// Wider batches use cached activations to stay within the register budget.
#include "ops/kernels/m5n/vj_m5n_gemv_m_body.hiph"
using namespace vegajet::m5n;
using namespace vegajet::m5n::fastm;
extern "C" __global__ __launch_bounds__(512, 2) __attribute__((amdgpu_num_vgpr(48))) void direct(const GemvSetFastKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetFastKA*)__builtin_amdgcn_kernarg_segment_ptr();
    unsigned i = 0, base = 0;
    while (i + 1 < a->nseg && blockIdx.x >= a->seg[i].wg_end)
        base = a->seg[i++].wg_end;
    const auto& g = *(const FastSeg*)&a->seg[i];
    constexpr unsigned M = WIDTH;
    unsigned tid = threadIdx.x, l = tid % 64, wave = VJ_UNIFORM(tid / 64), K = g.cols, qs = g.xd ? K : K + K / 8,
             ds = g.xd ? K / 8 : qs;
    auto wq = make_srd(g.wq, g.rows * K), wd = make_srd(g.wd, g.rows * K / 16);
    auto xq = make_srd(g.xq, qs * M), xd = make_srd(g.xd ? (const void*)g.xd : g.xq + K, ds * M);
#if !L1
    __shared__ uint4 X[M * 64];
    __shared__ float D[M * 64];
#endif
    unsigned n = (blockIdx.x - base) * 8 + wave;
    float acc[M] = {};
#pragma unroll 1
    for (unsigned k = 0; k < K; k += 1024) {
#if !L1
#pragma unroll 1
        for (unsigned j = wave; j < M; j += 8) {
            X[j * 64 + l] = buf<uint4>(xq, l * 16, j * qs + k);
            D[j * 64 + l] = buf<float>(xd, (l / 2) * 4, j * ds + k / 8);
        }
        __syncthreads();
#endif
        if (k + l * 16 < K) {
            auto w = buf<uint4, 3>(wq, l * 16, n * K + k);
            float d = vegajet::m5n::fastm::half(buf<uint16_t, 3>(wd, l & ~1u, n * (K / 16) + k / 16));
#pragma unroll
            for (unsigned t = 0; t < M; ++t) {
#if L1
                acc[t] = fmaf(d * buf<float>(xd, (l / 2) * 4, t * ds + k / 8),
                              dot16(w, buf<uint4>(xq, l * 16, t * qs + k)), acc[t]);
#else
                acc[t] = fmaf(d * D[t * 64 + l], dot16(w, X[t * 64 + l]), acc[t]);
#endif
                if (t % ILP == ILP - 1) VJ_SCHED_BARRIER();
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (unsigned b = 0; b < M; b += 4) {
        float z[4];
#pragma unroll
        for (unsigned j = 0; j < 4; j++)
            z[j] = b + j < M ? acc[b + j] : 0;
        vjred::sum<4>(z, 64, l);
        if (l < 4 && b + l < M) {
            g.y[__umul24(b + l, g.y_stride) + n] = z[0];
        }
        VJ_SCHED_BARRIER();
    }
}
// One complete 32-element quantization group per half wave.
extern "C" __global__ __launch_bounds__(256) void ep(const GemvSetFastKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetFastKA*)__builtin_amdgcn_kernarg_segment_ptr();
    const auto& g = *(const FastSeg*)&a->seg[0];
    unsigned n = blockIdx.x * 256 + threadIdx.x;
    if (n >= g.rows) return;
    unsigned t = blockIdx.y, u = t * g.y_q_cols + n;
    auto y = g.y + t * g.y_stride + n;
    float v = crelu2_of(*y);
    *y = v;
    store_q8_lane(v, g.y_xq + u, n % 32 ? nullptr : g.y_xd + u / 32);
}
