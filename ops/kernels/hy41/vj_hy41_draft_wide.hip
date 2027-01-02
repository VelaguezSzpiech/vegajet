// SPDX-License-Identifier: AGPL-3.0-only
// Launch mm_plan(a) * (64/R) groups of 256. Same 64x8 tiles as the loader.
#include "ops/kernels/hy41/vj_hy41_draft_common.hiph"
#include "core/hy41_draft.hpp"
using namespace vegajet::hy41;
using namespace vegajet::hy41::draft;

template<unsigned R>
__device__ __forceinline__ void wide(const DenseSetKA& a) {
    constexpr unsigned M = 7, slices = kTileRows/R;
    __shared__ float part[M][256];
    const unsigned t = threadIdx.x, g = blockIdx.x / slices;
    unsigned i = 0, start = 0;
    while (i < a.n_segs && g >= a.seg[i].wg_end) start = a.seg[i++].wg_end;
    if (i >= a.n_segs || a.M != M) return;
    const auto& s = a.seg[i];
    const unsigned row = (g-start)*64 + blockIdx.x%slices*R + t%R;
    auto w = gp<const uint32_t>(s.w) + mm_w_elem(row,a.cols,0)/2;
    float acc[M] = {};
    for (unsigned c=t/R; c<a.cols/8; c+=256/R) {
        auto p = w + c*256;
        float v[8];
        UNROLL for (unsigned k=0;k<4;k++) {
            uint32_t u = p[k];
            v[2*k] = __uint_as_float(u<<16);
            v[2*k+1] = __uint_as_float(u&0xffff0000u);
        }
        UNROLL for (unsigned m=0;m<M;m++) {
            auto x = gp<const float>(a.x) + m*a.x_stride + c*8;
            UNROLL for (unsigned k=0;k<8;k++) acc[m]=fmaf(v[k],x[k],acc[m]);
        }
    }
    UNROLL for (unsigned m=0;m<M;m++) part[m][t]=acc[m];
    for (unsigned stride=128;stride>=R;stride/=2) {
        __syncthreads();
        if (t<stride) {
            UNROLL for (unsigned m=0;m<M;m++) part[m][t]+=part[m][t+stride];
        }
    }
    if (t<R) {
        UNROLL for (unsigned m=0;m<M;m++) gp<float>(s.y)[m*s.y_stride+row]=part[m][t];
    }
}
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_r8(DenseSetKA a) { wide<8>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_r16(DenseSetKA a) { wide<16>(a); }
