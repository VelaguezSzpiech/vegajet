// SPDX-License-Identifier: AGPL-3.0-only
// DFly2.1: y[m][r] = sum_c W[r][c] x[m][c], W in BF16, x and y FP32, M <= 8 rows, several matrices with one x.
// Launch: {mm_plan() groups} x 256. Addressing: core/hy41_draft.hpp (the CPU test walks the same functions).
#include "ops/kernels/hy41/vj_hy41_draft_common.hiph"
#include "core/hy41_draft.hpp"

using namespace vegajet::hy41;
using namespace vegajet::hy41::draft;

// One workgroup = one 64-row block; the 4 waves split the column chunks, each with 4 chunks (64 bytes per lane) in flight.
// The four partial sums of a row meet in LDS and are added pairwise.
__device__ __forceinline__ void unpack8(const uint32_t* q, float* v) {
UNROLL
    for (uint32_t i = 0; i < 4; ++i) v[2 * i] = __uint_as_float(q[i] << 16), v[2 * i + 1] = __uint_as_float(q[i] & 0xFFFF0000u);
}

template <uint32_t M>
__device__ __forceinline__ void mm_body(const DenseSetKA& a) {
    __shared__ float part[4][M][kTileRows];
    const uint32_t g = blockIdx.x, lane = threadIdx.x % kTileRows, wave = threadIdx.x / kTileRows;
    uint32_t i = 0, start = 0;
    while (i < a.n_segs && g >= a.seg[i].wg_end) start = a.seg[i++].wg_end;
    if (i >= a.n_segs || a.M != M) return;
    const DenseSeg& s = a.seg[i];
    const uint32_t block = g - start, quarter = a.cols / (4u * kTileCols), first = wave * quarter;
    G<const uint32_t> w = gp<const uint32_t>(s.w) + mm_tile_elem(block, a.cols, 0, lane) / 2u;   // 8 BF16 = 4 dwords
    C<const float> x = reinterpret_cast<C<const float>>(a.x);
    float acc[M];
UNROLL
    for (uint32_t m = 0; m < M; ++m) acc[m] = 0.0f;
    uint32_t c = 0;
    for (; c + 4u <= quarter; c += 4u) {
        uint32_t q[4][4];
UNROLL
        for (uint32_t j = 0; j < 4; ++j) {
            G<const uint32_t> at = w + uint64_t(first + c + j) * (kTileRows * 4u);
            q[j][0] = at[0], q[j][1] = at[1], q[j][2] = at[2], q[j][3] = at[3];
        }
UNROLL
        for (uint32_t j = 0; j < 4; ++j) {
            float v[8];
            unpack8(q[j], v);
UNROLL
            for (uint32_t m = 0; m < M; ++m) {
                C<const float> xm = x + uint64_t(m) * a.x_stride + (first + c + j) * kTileCols;
UNROLL
                for (uint32_t k = 0; k < kTileCols; ++k) acc[m] = fmaf(v[k], xm[k], acc[m]);
            }
        }
    }
    for (; c < quarter; ++c) {
        G<const uint32_t> at = w + uint64_t(first + c) * (kTileRows * 4u);
        const uint32_t q[4] = {at[0], at[1], at[2], at[3]};
        float v[8];
        unpack8(q, v);
UNROLL
        for (uint32_t m = 0; m < M; ++m) {
            C<const float> xm = x + uint64_t(m) * a.x_stride + (first + c) * kTileCols;
UNROLL
            for (uint32_t k = 0; k < kTileCols; ++k) acc[m] = fmaf(v[k], xm[k], acc[m]);
        }
    }
UNROLL
    for (uint32_t m = 0; m < M; ++m) part[wave][m][lane] = acc[m];
    __syncthreads();
    if (wave != 0u) return;
UNROLL
    for (uint32_t m = 0; m < M; ++m)
        gp<float>(s.y)[uint64_t(m) * s.y_stride + block * kTileRows + lane] =
            (part[0][m][lane] + part[1][m][lane]) + (part[2][m][lane] + part[3][m][lane]);
}

extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_mm1(DenseSetKA a) { mm_body<1>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_mm7(DenseSetKA a) { mm_body<7>(a); }

// Eight waves (512 threads) per 64-row tile: each wave takes one eighth of the columns and the eight
// partial sums meet in LDS. Same address map as mm7; cols must be a multiple of 64 (64/8 column chunks).
template <uint32_t M>
__device__ __forceinline__ void mm7w_body(const DenseSetKA& a) {
    __shared__ float part[8][M][kTileRows];
    const uint32_t g = blockIdx.x, lane = threadIdx.x % kTileRows, wave = threadIdx.x / kTileRows;
    if (a.cols % (8u * kTileCols) != 0u) return;
    uint32_t i = 0, start = 0;
    while (i < a.n_segs && g >= a.seg[i].wg_end) start = a.seg[i++].wg_end;
    if (i >= a.n_segs || a.M != M) return;
    const DenseSeg& s = a.seg[i];
    const uint32_t block = g - start, nth = a.cols / (8u * kTileCols), first = wave * nth;
    G<const uint32_t> w = gp<const uint32_t>(s.w) + mm_tile_elem(block, a.cols, 0, lane) / 2u;
    C<const float> x = reinterpret_cast<C<const float>>(a.x);
    float acc[M];
UNROLL
    for (uint32_t m = 0; m < M; ++m) acc[m] = 0.0f;
    uint32_t c = 0;
    for (; c + 4u <= nth; c += 4u) {
        uint32_t q[4][4];
UNROLL
        for (uint32_t j = 0; j < 4; ++j) {
            G<const uint32_t> at = w + uint64_t(first + c + j) * (kTileRows * 4u);
            q[j][0] = at[0], q[j][1] = at[1], q[j][2] = at[2], q[j][3] = at[3];
        }
UNROLL
        for (uint32_t j = 0; j < 4; ++j) {
            float v[8];
            unpack8(q[j], v);
UNROLL
            for (uint32_t m = 0; m < M; ++m) {
                C<const float> xm = x + uint64_t(m) * a.x_stride + (first + c + j) * kTileCols;
UNROLL
                for (uint32_t k = 0; k < kTileCols; ++k) acc[m] = fmaf(v[k], xm[k], acc[m]);
            }
        }
    }
    for (; c < nth; ++c) {
        G<const uint32_t> at = w + uint64_t(first + c) * (kTileRows * 4u);
        const uint32_t q[4] = {at[0], at[1], at[2], at[3]};
        float v[8];
        unpack8(q, v);
UNROLL
        for (uint32_t m = 0; m < M; ++m) {
            C<const float> xm = x + uint64_t(m) * a.x_stride + (first + c) * kTileCols;
UNROLL
            for (uint32_t k = 0; k < kTileCols; ++k) acc[m] = fmaf(v[k], xm[k], acc[m]);
        }
    }
UNROLL
    for (uint32_t m = 0; m < M; ++m) part[wave][m][lane] = acc[m];
    __syncthreads();
    if (wave != 0u) return;
UNROLL
    for (uint32_t m = 0; m < M; ++m) {
        const float v = ((part[0][m][lane] + part[1][m][lane]) + (part[2][m][lane] + part[3][m][lane])) +
                        ((part[4][m][lane] + part[5][m][lane]) + (part[6][m][lane] + part[7][m][lane]));
        gp<float>(s.y)[uint64_t(m) * s.y_stride + block * kTileRows + lane] = v;
    }
}
extern "C" __global__ void __launch_bounds__(512) vj_hy41_draft_mm7w(DenseSetKA a) { mm7w_body<7>(a); }
