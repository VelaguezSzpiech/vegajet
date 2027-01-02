// SPDX-License-Identifier: AGPL-3.0-only
// Shared target output matrix in ordinary BF16 row order, not draft tiles.
// DenseKA: M=7, cols=x_stride=3072, y_stride=rows. Grid rows/(16*R) x 256.
#include "ops/kernels/hy41/vj_hy41_draft_common.hiph"
#include "core/hy41_draft.hpp"
using namespace vegajet::hy41;

// Equivalent to xor reductions at lane zero. Only lanes 0,4,8,12 after
// the quad permutations can reach the writer; no out-of-row value is used.
template<unsigned D>
__device__ __forceinline__ float draft_move(float v) {
#ifdef HY41_EMU
    if constexpr (D<4) return __shfl_xor(v,D);
    // Row-shift-left: model the source lane, including zero boundary fill.
    uint32_t bits;
    memcpy(&bits,&v,4);
    auto exchanged=emu::wave_exchange(bits);
    unsigned lane=threadIdx.x%64;
    return lane%16+D<16 ? __uint_as_float(uint32_t(exchanged[lane+D])) : 0.f;
#else
    constexpr int op=D==1?0xb1:D==2?0x4e:0x100+D;
    return __builtin_bit_cast(float,__builtin_amdgcn_mov_dpp(__builtin_bit_cast(int,v),op,15,15,true));
#endif
}

template<unsigned R, unsigned C, bool DPP=false>
__device__ __forceinline__ void draft_shared(const DenseKA& a, unsigned group) {
    constexpr unsigned M=7;
    static_assert(kDim%(16*C)==0);
    const unsigned lane=threadIdx.x%16, first=(group*16+threadIdx.x/16)*R;
    if (a.cols!=kDim || a.M!=M || a.fmt!=kBF16 || a.flags || a.x_stride!=kDim || a.y_stride!=a.rows ||
        a.rows%(16*R) || group>=a.rows/(16*R)) return;
    auto w=gp<const uint32_t>(a.w)+first*(kDim/2);
    auto x=gp<const float>(a.x);
    float acc[R][M]={};
#pragma nounroll
    for (unsigned c=lane*C;c<kDim;c+=16*C) {
        uint32_t packed[R][C/2];
        UNROLL for (unsigned r=0;r<R;r++) {
            UNROLL for (unsigned k=0;k<C/2;k++) packed[r][k]=w[r*(kDim/2)+c/2+k];
        }
        UNROLL for (unsigned m=0;m<M;m++) {
            UNROLL for (unsigned k=0;k<C/2;k++) {
                float lo=x[m*kDim+c+2*k], hi=x[m*kDim+c+2*k+1];
                UNROLL for (unsigned r=0;r<R;r++) {
                    unsigned u=packed[r][k];
                    acc[r][m]=fmaf(__uint_as_float(u<<16),lo,acc[r][m]);
                    acc[r][m]=fmaf(__uint_as_float(u&0xffff0000u),hi,acc[r][m]);
                }
            }
        }
    }
    UNROLL for (unsigned r=0;r<R;r++) {
        UNROLL for (unsigned m=0;m<M;m++) {
            float v=acc[r][m];
            if constexpr (DPP) {
                v+=draft_move<1>(v); v+=draft_move<2>(v);
                v+=draft_move<4>(v); v+=draft_move<8>(v);
            } else {
                UNROLL for (unsigned d=1;d<16;d*=2) v+=__shfl_xor(v,d);
            }
            if (lane==0) gp<float>(a.y)[m*a.rows+first+r]=v;
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_shared2(DenseKA a) { draft_shared<2,8>(a,blockIdx.x); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_shared4(DenseKA a) { draft_shared<4,4>(a,blockIdx.x); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_dpp2(DenseKA a) { draft_shared<2,8,true>(a,blockIdx.x); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_dpp4(DenseKA a) { draft_shared<4,4,true>(a,blockIdx.x); }

// LDS-staged x twin of shared2: one workgroup processes 32 rows (16 subwarps x R=2) and 128-column
// chunks. x[7][128] is staged once per chunk in LDS (float4 [m][k4][lane]); the 16 subwarps read
// their 8 columns from LDS instead of each re-loading x from global, and weights stay row-major
// 16-byte loads. Per-lane FMA order and the 16-lane shuffle reduction order are the same as shared2,
// so the result is bit-identical.
template <unsigned M>
__device__ __forceinline__ void shlds2_rows(const DenseKA& a) {
    typedef float F4 __attribute__((vector_size(16)));
    constexpr unsigned CH = 128;
    __shared__ F4 xs[M][2][16];
    const unsigned group = blockIdx.x, lane = threadIdx.x % 16u, sub = threadIdx.x / 16u;
    const unsigned first = (group * 16u + sub) * 2u;
    if (a.cols != kDim || a.M != M || a.fmt != kBF16 || a.flags || a.x_stride != kDim || a.y_stride != a.rows ||
        a.rows % 32u || group >= a.rows / 32u) return;
    const G<const uint32_t> w = gp<const uint32_t>(a.w);
    const G<const F4> x4 = gp<const F4>(a.x);
    float acc[2][M] = {};
#pragma nounroll
    for (unsigned c0 = 0; c0 < kDim; c0 += CH) {
        const unsigned idx = threadIdx.x;
        if (idx < M * (CH / 4u)) {           // 7 * 32 = 224 float4 loads of x, coalesced
            const unsigned m = idx / (CH / 4u), q = idx % (CH / 4u);
            xs[m][q & 1u][q >> 1] = x4[uint64_t(m) * (kDim / 4u) + c0 / 4u + q];
        }
        __syncthreads();
        uint32_t p0[4], p1[4];
        const uint64_t w0 = uint64_t(first) * (kDim / 2u) + uint64_t(c0 / 2u) + lane * 4u;
        const uint64_t w1 = w0 + kDim / 2u;
        UNROLL for (unsigned k = 0; k < 4u; ++k) p0[k] = w[w0 + k], p1[k] = w[w1 + k];
        UNROLL for (unsigned m = 0; m < M; ++m) {
            const F4 xa = xs[m][0][lane], xb = xs[m][1][lane];
            const float xv[8] = {xa[0], xa[1], xa[2], xa[3], xb[0], xb[1], xb[2], xb[3]};
            UNROLL for (unsigned k = 0; k < 4u; ++k) {
                const float a0 = __uint_as_float(p0[k] << 16), a1 = __uint_as_float(p0[k] & 0xffff0000u);
                const float b0 = __uint_as_float(p1[k] << 16), b1 = __uint_as_float(p1[k] & 0xffff0000u);
                acc[0][m] = fmaf(a0, xv[2u * k], acc[0][m]);
                acc[0][m] = fmaf(a1, xv[2u * k + 1u], acc[0][m]);
                acc[1][m] = fmaf(b0, xv[2u * k], acc[1][m]);
                acc[1][m] = fmaf(b1, xv[2u * k + 1u], acc[1][m]);
            }
        }
        __syncthreads();
    }
    UNROLL for (unsigned r = 0; r < 2u; ++r)
        UNROLL for (unsigned m = 0; m < M; ++m) {
            float v = acc[r][m];
            UNROLL for (unsigned d = 1; d < 16; d *= 2) v += __shfl_xor(v, d);
            if (lane == 0) gp<float>(a.y)[m * a.rows + first + r] = v;
        }
}
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_shlds2(DenseKA a) { shlds2_rows<7u>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_shlds2_r2(DenseKA a) { shlds2_rows<2u>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_shlds2_r3(DenseKA a) { shlds2_rows<3u>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_shlds2_r4(DenseKA a) { shlds2_rows<4u>(a); }
