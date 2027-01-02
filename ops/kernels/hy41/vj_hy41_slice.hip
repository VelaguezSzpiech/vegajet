// SPDX-License-Identifier: AGPL-3.0-only
// Four positions per wave; retain the latent until the tile's softmax is ready.
#include "ops/kernels/hy41/vj_hy41_attn_common.hiph"
#include "core/hy41_slice.hpp"
using namespace vegajet::hy41;
using namespace vegajet::hy41::attn;
extern "C" __global__ __launch_bounds__(1024,1) void vj_hy41_slice(SliceKA b) {
    __shared__ float score[64], sums[16][512], norm;
    const unsigned id = __builtin_amdgcn_workgroup_id_x(), t = __builtin_amdgcn_workitem_id_x();
    const unsigned h = id / b.tiles, tile = id % b.tiles, lane = t & 63, w = t >> 6;
    const unsigned start = 64 * tile + 4 * w;
    const auto a = b.a;
    const auto c = gp<const _Float16>(a.cache);
    const auto q = gp<const float>(a.qh) + h * kKvRow;
    using Quad = _Float16 __attribute__((ext_vector_type(4), aligned(2)));
    Quad rows[9];
    if (a.sparse) {
        const unsigned p = start >= b.n ? 0 : a.sel ? gp<const unsigned>(a.sel)[start / 4] : start / 4;
        UN for (unsigned d=0; d<9; ++d) rows[d] = *reinterpret_cast<G<const Quad>>(c + (p * kKvRow + d*64 + lane)*4);
    } else {
        UN for (unsigned r=0; r<4; ++r) {
            const unsigned p = start+r < b.n ? (b.first + start+r) % kWindowRing : b.first % kWindowRing;
            UN for (unsigned d=0; d<9; ++d) rows[d][r] = c[p*kKvRow + d*64 + lane];
        }
    }
    float dot[4] = {};
    UN for (unsigned d=0; d<9; ++d) {
        const float x = q[d*64 + lane];
        UN for (unsigned r=0; r<4; ++r) dot[r] = __builtin_fmaf(x, float(rows[d][r]), dot[r]);
    }
    UN for (unsigned r=0; r<4; ++r) {
        const float x = wave_sum(dot[r]) * .0625f;
        if (!lane) score[w*4+r] = start+r < b.n ? x : -__builtin_inff();
    }
    __syncthreads();
    if (w == 0) {
        const float sink = tile ? -__builtin_inff() : gp<const float>(a.sinks)[h];
        const float x = score[lane], m = fmaxf(sink,wave_max(x));
        const float e = __builtin_expf(x-m), z = wave_sum(e) + __builtin_expf(sink-m);
        score[lane] = e;
        if (!lane) {
            norm = 1.f/z;
            if (b.tiles > 1) {
                auto p = gp<float>(b.tmp) + id*kSliceStride;
                p[512] = m; p[513] = z;
            }
        }
    }
    __syncthreads();
    UN for (unsigned d=0; d<8; ++d) {
        float x = 0;
        UN for (unsigned r=0; r<4; ++r) x = __builtin_fmaf(score[w*4+r], start+r < b.n ? float(rows[d][r]) : 0.f, x);
        sums[w][64*d+lane] = x;
    }
    __syncthreads();
    if (t < 512) {
        float u[16];
        UN for (int i=0; i<16; ++i) u[i] = sums[i][t];
        UN for (int stride=8; stride; stride/=2) UN for (int i=0; i<stride; ++i) u[i] += u[i+stride];
        if (b.tiles == 1) gp<float>(a.lat)[h*512+t] = u[0]*norm;
        else gp<float>(b.tmp)[id*kSliceStride+t] = u[0];
    }
}
extern "C" __global__ __launch_bounds__(512,1) void vj_hy41_slice_fold(SliceKA b) {
    __shared__ float weight[32];
    const unsigned h = __builtin_amdgcn_workgroup_id_x(), t = __builtin_amdgcn_workitem_id_x();
    const auto p = gp<const float>(b.tmp) + h*b.tiles*kSliceStride;
    if (t < 64) {
        const float m = t < b.tiles ? p[t*kSliceStride+512] : -__builtin_inff();
        const float z = t < b.tiles ? p[t*kSliceStride+513] : 0.f;
        const float e = __builtin_expf(m-wave_max(m));
        const float f = e / wave_sum(z*e);
        if (t < b.tiles) weight[t] = f;
    }
    __syncthreads();
    float s[4] = {};
    #pragma unroll 4
    for (unsigned i=0; i<b.tiles; ++i) s[i&3] = __builtin_fmaf(weight[i],p[i*kSliceStride+t],s[i&3]);
    gp<float>(b.a.lat)[h*512+t] = (s[0]+s[1])+(s[2]+s[3]);
}
