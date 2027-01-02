// SPDX-License-Identifier: AGPL-3.0-only
// Experimental DFly2.1 M=7 BF16 product with the activation chunk staged in LDS per wave.
// Same addressing, weight order and FMA order as vj_hy41_draft_mm7 (bit-identical sums):
// four waves of 64 lanes split the columns into quarters; each wave walks 64-column chunks,
// stores x[0..6][chunk] in its own LDS slice (7*64 floats) and computes 7x8 BF16 dots per 16 B row step.
#include "ops/kernels/hy41/vj_hy41_draft_common.hiph"
#include "core/hy41_draft.hpp"

using namespace vegajet::hy41;
using namespace vegajet::hy41::draft;
typedef float ML4 __attribute__((vector_size(16)));

__device__ __forceinline__ void unpack8l(const uint32_t* q, float* v) {
UNROLL
    for (uint32_t i = 0; i < 4; ++i) v[2 * i] = __uint_as_float(q[i] << 16), v[2 * i + 1] = __uint_as_float(q[i] & 0xFFFF0000u);
}

template <uint32_t M>
__device__ __forceinline__ void mm7l_body(const DenseSetKA& a) {
    __shared__ float xs[4][M][64] __attribute__((aligned(16)));
    const uint32_t g = blockIdx.x, tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6;
    uint32_t i = 0, start = 0;
    while (i < a.n_segs && g >= a.seg[i].wg_end) start = a.seg[i++].wg_end;
    if (i >= a.n_segs || a.M != M || (a.cols % 256u)) return;
    const DenseSeg& s = a.seg[i];
    const uint32_t block = g - start, quarter = a.cols / 4u, chunks = quarter / 64u, col0 = wave * quarter;
    G<const uint32_t> w = gp<const uint32_t>(s.w) + mm_tile_elem(block, a.cols, 0, lane) / 2u;
    G<const float> x = gp<const float>(a.x);
    float acc[M];
UNROLL
    for (uint32_t m = 0; m < M; ++m) acc[m] = 0.0f;
    for (uint32_t ck = 0; ck < chunks; ++ck) {
        const uint32_t cc0 = (col0 + ck * 64u) / 8u;
UNROLL
        for (uint32_t m = 0; m < M; ++m)
            xs[wave][m][lane] = x[uint64_t(m) * a.x_stride + col0 + ck * 64u + lane];
        __syncthreads();
        G<const uint32_t> wb = w + uint64_t(cc0) * 256u;
UNROLL
        for (uint32_t k = 0; k < 8u; ++k) {
            G<const uint32_t> wp = wb + k * 256u;
            const uint32_t q[4] = {wp[0], wp[1], wp[2], wp[3]};
            float wv[8];
            unpack8l(q, wv);
UNROLL
            for (uint32_t m = 0; m < M; ++m) {
                const ML4 x0 = *reinterpret_cast<const ML4*>(&xs[wave][m][k * 8u]);
                const ML4 x1 = *reinterpret_cast<const ML4*>(&xs[wave][m][k * 8u + 4u]);
                acc[m] = fmaf(wv[0], x0[0], acc[m]);
                acc[m] = fmaf(wv[1], x0[1], acc[m]);
                acc[m] = fmaf(wv[2], x0[2], acc[m]);
                acc[m] = fmaf(wv[3], x0[3], acc[m]);
                acc[m] = fmaf(wv[4], x1[0], acc[m]);
                acc[m] = fmaf(wv[5], x1[1], acc[m]);
                acc[m] = fmaf(wv[6], x1[2], acc[m]);
                acc[m] = fmaf(wv[7], x1[3], acc[m]);
            }
        }
        __syncthreads();
    }
UNROLL
    for (uint32_t m = 0; m < M; ++m) xs[wave][m][lane] = acc[m];
    __syncthreads();
    if (wave == 0u) {
UNROLL
        for (uint32_t m = 0; m < M; ++m) {
            const float v = (xs[0][m][lane] + xs[1][m][lane]) + (xs[2][m][lane] + xs[3][m][lane]);
            gp<float>(s.y)[uint64_t(m) * s.y_stride + block * kTileRows + lane] = v;
        }
    }
}
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_mm7l(DenseSetKA a) { mm7l_body<7>(a); }

// M=1 twin: same quarter-wave split and LDS-x chunks, bit-identical to vj_hy41_draft_mm1.
template <uint32_t M>
__device__ __forceinline__ void mm1l_body(const DenseSetKA& a) {
    __shared__ float xs[4][M][64] __attribute__((aligned(16)));
    const uint32_t g = blockIdx.x, tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6;
    uint32_t i = 0, start = 0;
    while (i < a.n_segs && g >= a.seg[i].wg_end) start = a.seg[i++].wg_end;
    if (i >= a.n_segs || a.M != M || (a.cols % 256u)) return;
    const DenseSeg& s = a.seg[i];
    const uint32_t block = g - start, quarter = a.cols / 4u, chunks = quarter / 64u, col0 = wave * quarter;
    G<const uint32_t> w = gp<const uint32_t>(s.w) + mm_tile_elem(block, a.cols, 0, lane) / 2u;
    G<const float> x = gp<const float>(a.x);
    float acc = 0.0f;
    for (uint32_t ck = 0; ck < chunks; ++ck) {
        const uint32_t cc0 = (col0 + ck * 64u) / 8u;
        xs[wave][0][lane] = x[col0 + ck * 64u + lane];
        __syncthreads();
        G<const uint32_t> wb = w + uint64_t(cc0) * 256u;
UNROLL
        for (uint32_t k = 0; k < 8u; ++k) {
            G<const uint32_t> wp = wb + k * 256u;
            const uint32_t q[4] = {wp[0], wp[1], wp[2], wp[3]};
            float wv[8];
            unpack8l(q, wv);
            const ML4 x0 = *reinterpret_cast<const ML4*>(&xs[wave][0][k * 8u]);
            const ML4 x1 = *reinterpret_cast<const ML4*>(&xs[wave][0][k * 8u + 4u]);
            acc = fmaf(wv[0], x0[0], acc);
            acc = fmaf(wv[1], x0[1], acc);
            acc = fmaf(wv[2], x0[2], acc);
            acc = fmaf(wv[3], x0[3], acc);
            acc = fmaf(wv[4], x1[0], acc);
            acc = fmaf(wv[5], x1[1], acc);
            acc = fmaf(wv[6], x1[2], acc);
            acc = fmaf(wv[7], x1[3], acc);
        }
        __syncthreads();
    }
    xs[wave][0][lane] = acc;
    __syncthreads();
    if (wave == 0u) {
        const float v = (xs[0][0][lane] + xs[1][0][lane]) + (xs[2][0][lane] + xs[3][0][lane]);
        gp<float>(s.y)[block * kTileRows + lane] = v;
    }
}
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_mm1l(DenseSetKA a) { mm1l_body<1>(a); }

// Eight-wave twins (512 threads): each wave takes one eighth of the columns, so the same 64-row block
// has twice the waves in flight on the grid-limited products (e.g. 96 groups = 1.5 WGs/CU). FMA order
// per lane is unchanged; the eight partials are reduced pairwise in fixed order.
__device__ __forceinline__ float reduce8(const float* v) {
    return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
}
template <uint32_t M>
__device__ __forceinline__ void mm7l8_body(const DenseSetKA& a) {
    __shared__ float xs[8][M][64] __attribute__((aligned(16)));
    const uint32_t g = blockIdx.x, tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6;
    uint32_t i = 0, start = 0;
    while (i < a.n_segs && g >= a.seg[i].wg_end) start = a.seg[i++].wg_end;
    if (i >= a.n_segs || a.M != M || (a.cols % 512u)) return;
    const DenseSeg& s = a.seg[i];
    const uint32_t block = g - start, eighth = a.cols / 8u, chunks = eighth / 64u, col0 = wave * eighth;
    G<const uint32_t> w = gp<const uint32_t>(s.w) + mm_tile_elem(block, a.cols, 0, lane) / 2u;
    G<const float> x = gp<const float>(a.x);
    float acc[M];
UNROLL
    for (uint32_t m = 0; m < M; ++m) acc[m] = 0.0f;
    for (uint32_t ck = 0; ck < chunks; ++ck) {
        const uint32_t cc0 = (col0 + ck * 64u) / 8u;
UNROLL
        for (uint32_t m = 0; m < M; ++m)
            xs[wave][m][lane] = x[uint64_t(m) * a.x_stride + col0 + ck * 64u + lane];
        __syncthreads();
        G<const uint32_t> wb = w + uint64_t(cc0) * 256u;
#pragma clang loop unroll_count(4)
        for (uint32_t k = 0; k < 8u; ++k) {
            G<const uint32_t> wp = wb + k * 256u;
UNROLL
            for (uint32_t half = 0; half < 2u; ++half) {
                const uint32_t u0 = wp[2u * half], u1 = wp[2u * half + 1u];
                const float w0 = __uint_as_float(u0 << 16), w1 = __uint_as_float(u0 & 0xFFFF0000u);
                const float w2 = __uint_as_float(u1 << 16), w3 = __uint_as_float(u1 & 0xFFFF0000u);
UNROLL
                for (uint32_t m = 0; m < M; ++m) {
                    const ML4 xh = *reinterpret_cast<const ML4*>(&xs[wave][m][k * 8u + half * 4u]);
                    acc[m] = fmaf(w0, xh[0], acc[m]); acc[m] = fmaf(w1, xh[1], acc[m]);
                    acc[m] = fmaf(w2, xh[2], acc[m]); acc[m] = fmaf(w3, xh[3], acc[m]);
                }
            }
        }
        __syncthreads();
    }
UNROLL
    for (uint32_t m = 0; m < M; ++m) xs[wave][m][lane] = acc[m];
    __syncthreads();
    if (wave == 0u) {
#pragma nounroll
        for (uint32_t m = 0; m < M; ++m) {
            const float lo = (xs[0][m][lane] + xs[1][m][lane]) + (xs[2][m][lane] + xs[3][m][lane]);
            const float hi = (xs[4][m][lane] + xs[5][m][lane]) + (xs[6][m][lane] + xs[7][m][lane]);
            gp<float>(s.y)[uint64_t(m) * s.y_stride + block * kTileRows + lane] = lo + hi;
        }
    }
}
extern "C" __global__ void __launch_bounds__(512) vj_hy41_draft_mm7l8(DenseSetKA a) { mm7l8_body<7>(a); }
template <uint32_t M>
__device__ __forceinline__ void mm7l8p_body(const DenseSetKA& a) {
    __shared__ float xs[8][M][64] __attribute__((aligned(16)));
    const uint32_t g = blockIdx.x, tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6;
    uint32_t i = 0, start = 0;
    while (i < a.n_segs && g >= a.seg[i].wg_end) start = a.seg[i++].wg_end;
    if (i >= a.n_segs || a.M != M || (a.cols % 512u)) return;
    const DenseSeg& s = a.seg[i];
    const uint32_t block = g - start, eighth = a.cols / 8u, chunks = eighth / 64u, col0 = wave * eighth;
    G<const uint32_t> w = gp<const uint32_t>(s.w) + mm_tile_elem(block, a.cols, 0, lane) / 2u;
    G<const float> x = gp<const float>(a.x);
    float acc[M];
UNROLL
    for (uint32_t m = 0; m < M; ++m) acc[m] = 0.0f;
    for (uint32_t ck = 0; ck < chunks; ++ck) {
        const uint32_t cc0 = (col0 + ck * 64u) / 8u;
UNROLL
        for (uint32_t m = 0; m < M; ++m)
            xs[wave][m][lane] = x[uint64_t(m) * a.x_stride + col0 + ck * 64u + lane];
        __syncthreads();
        G<const uint32_t> wb = w + uint64_t(cc0) * 256u;
        // Two-stage software pipeline: one 16 B weight load for chunk k+1 is in flight while k is
        // consumed (unroll_count(4) let the compiler wait after every single load).
        uint32_t cur[4];
        { const G<const uint32_t> wp = wb; cur[0] = wp[0]; cur[1] = wp[1]; cur[2] = wp[2]; cur[3] = wp[3]; }
#pragma nounroll
        for (uint32_t k = 0; k < 7u; ++k) {
            const G<const uint32_t> wn = wb + (k + 1u) * 256u;
            const uint32_t nxt[4] = {wn[0], wn[1], wn[2], wn[3]};
            const uint32_t u0a = cur[0], u1a = cur[1], u0b = cur[2], u1b = cur[3];
            const float w0 = __uint_as_float(u0a << 16), w1 = __uint_as_float(u0a & 0xFFFF0000u);
            const float w2 = __uint_as_float(u1a << 16), w3 = __uint_as_float(u1a & 0xFFFF0000u);
            const float w4 = __uint_as_float(u0b << 16), w5 = __uint_as_float(u0b & 0xFFFF0000u);
            const float w6 = __uint_as_float(u1b << 16), w7 = __uint_as_float(u1b & 0xFFFF0000u);
UNROLL
            for (uint32_t m = 0; m < M; ++m) {
                const ML4 xa = *reinterpret_cast<const ML4*>(&xs[wave][m][k * 8u]);
                const ML4 xb = *reinterpret_cast<const ML4*>(&xs[wave][m][k * 8u + 4u]);
                acc[m] = fmaf(w0, xa[0], acc[m]); acc[m] = fmaf(w1, xa[1], acc[m]);
                acc[m] = fmaf(w2, xa[2], acc[m]); acc[m] = fmaf(w3, xa[3], acc[m]);
                acc[m] = fmaf(w4, xb[0], acc[m]); acc[m] = fmaf(w5, xb[1], acc[m]);
                acc[m] = fmaf(w6, xb[2], acc[m]); acc[m] = fmaf(w7, xb[3], acc[m]);
            }
            cur[0] = nxt[0]; cur[1] = nxt[1]; cur[2] = nxt[2]; cur[3] = nxt[3];
        }
        {
            const uint32_t u0a = cur[0], u1a = cur[1], u0b = cur[2], u1b = cur[3];
            const float w0 = __uint_as_float(u0a << 16), w1 = __uint_as_float(u0a & 0xFFFF0000u);
            const float w2 = __uint_as_float(u1a << 16), w3 = __uint_as_float(u1a & 0xFFFF0000u);
            const float w4 = __uint_as_float(u0b << 16), w5 = __uint_as_float(u0b & 0xFFFF0000u);
            const float w6 = __uint_as_float(u1b << 16), w7 = __uint_as_float(u1b & 0xFFFF0000u);
UNROLL
            for (uint32_t m = 0; m < M; ++m) {
                const ML4 xa = *reinterpret_cast<const ML4*>(&xs[wave][m][7u * 8u]);
                const ML4 xb = *reinterpret_cast<const ML4*>(&xs[wave][m][7u * 8u + 4u]);
                acc[m] = fmaf(w0, xa[0], acc[m]); acc[m] = fmaf(w1, xa[1], acc[m]);
                acc[m] = fmaf(w2, xa[2], acc[m]); acc[m] = fmaf(w3, xa[3], acc[m]);
                acc[m] = fmaf(w4, xb[0], acc[m]); acc[m] = fmaf(w5, xb[1], acc[m]);
                acc[m] = fmaf(w6, xb[2], acc[m]); acc[m] = fmaf(w7, xb[3], acc[m]);
            }
        }
        __syncthreads();
    }
UNROLL
    for (uint32_t m = 0; m < M; ++m) xs[wave][m][lane] = acc[m];
    __syncthreads();
    if (wave == 0u) {
#pragma nounroll
        for (uint32_t m = 0; m < M; ++m) {
            const float lo = (xs[0][m][lane] + xs[1][m][lane]) + (xs[2][m][lane] + xs[3][m][lane]);
            const float hi = (xs[4][m][lane] + xs[5][m][lane]) + (xs[6][m][lane] + xs[7][m][lane]);
            gp<float>(s.y)[uint64_t(m) * s.y_stride + block * kTileRows + lane] = lo + hi;
        }
    }
}
extern "C" __global__ void __launch_bounds__(512) vj_hy41_draft_mm7l8p(DenseSetKA a) { mm7l8p_body<7>(a); }
template <uint32_t M>
__device__ __forceinline__ void mm1l8_body(const DenseSetKA& a) {
    __shared__ float xs[8][M][64] __attribute__((aligned(16)));
    const uint32_t g = blockIdx.x, tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6;
    uint32_t i = 0, start = 0;
    while (i < a.n_segs && g >= a.seg[i].wg_end) start = a.seg[i++].wg_end;
    if (i >= a.n_segs || a.M != M || (a.cols % 512u)) return;
    const DenseSeg& s = a.seg[i];
    const uint32_t block = g - start, eighth = a.cols / 8u, chunks = eighth / 64u, col0 = wave * eighth;
    G<const uint32_t> w = gp<const uint32_t>(s.w) + mm_tile_elem(block, a.cols, 0, lane) / 2u;
    G<const float> x = gp<const float>(a.x);
    float acc = 0.0f;
    for (uint32_t ck = 0; ck < chunks; ++ck) {
        const uint32_t cc0 = (col0 + ck * 64u) / 8u;
        xs[wave][0][lane] = x[col0 + ck * 64u + lane];
        __syncthreads();
        G<const uint32_t> wb = w + uint64_t(cc0) * 256u;
UNROLL
        for (uint32_t k = 0; k < 8u; ++k) {
            G<const uint32_t> wp = wb + k * 256u;
            const uint32_t q[4] = {wp[0], wp[1], wp[2], wp[3]};
            float wv[8];
            unpack8l(q, wv);
            const ML4 x0 = *reinterpret_cast<const ML4*>(&xs[wave][0][k * 8u]);
            const ML4 x1 = *reinterpret_cast<const ML4*>(&xs[wave][0][k * 8u + 4u]);
            acc = fmaf(wv[0], x0[0], acc); acc = fmaf(wv[1], x0[1], acc);
            acc = fmaf(wv[2], x0[2], acc); acc = fmaf(wv[3], x0[3], acc);
            acc = fmaf(wv[4], x1[0], acc); acc = fmaf(wv[5], x1[1], acc);
            acc = fmaf(wv[6], x1[2], acc); acc = fmaf(wv[7], x1[3], acc);
        }
        __syncthreads();
    }
    xs[wave][0][lane] = acc;
    __syncthreads();
    if (wave == 0u) {
        const float lo = (xs[0][0][lane] + xs[1][0][lane]) + (xs[2][0][lane] + xs[3][0][lane]);
        const float hi = (xs[4][0][lane] + xs[5][0][lane]) + (xs[6][0][lane] + xs[7][0][lane]);
        gp<float>(s.y)[block * kTileRows + lane] = lo + hi;
    }
}
extern "C" __global__ void __launch_bounds__(512) vj_hy41_draft_mm1l8(DenseSetKA a) { mm1l8_body<1>(a); }

// 16-row subtile products: one workgroup covers 16 of the 64 rows of a tile and all columns.
// 256 threads = 4 waves x 4 groups of 16 row-lanes; the 16 groups split column chunks (each
// 16 lanes reads 16 contiguous rows x 16 B = 256 B). The four-grid increase (rows/16 instead
// of rows/64) fills the card with waves; the 16 per-row partials reduce in fixed order in LDS.
template <uint32_t M>
__device__ __forceinline__ void mm_r16_body(const DenseSetKA& a) {
    typedef uint32_t U4 __attribute__((vector_size(16)));
    __shared__ float red[16][16][M] __attribute__((aligned(16)));
    __shared__ float xs[16][72] __attribute__((aligned(16)));
    if (a.M != M) return;
    uint32_t i = 0, prev = 0;
    const uint32_t g16 = blockIdx.x;
    while (i < a.n_segs && g16 >= a.seg[i].wg_end * 4u) prev = a.seg[i++].wg_end;
    if (i >= a.n_segs) return;
    const DenseSeg& s = a.seg[i];
    const uint32_t rel = g16 - prev * 4u, block = rel >> 2u, sub = rel & 3u;
    const uint32_t tid = threadIdx.x, wave = tid >> 6, inwave = tid & 63u, grp = inwave >> 4u, row = inwave & 15u;
    const uint32_t part = wave * 4u + grp, lane = sub * 16u + row;
    const uint32_t nchunks = a.cols / 8u;
    const G<const uint32_t> wb = gp<const uint32_t>(s.w) + uint64_t(block) * nchunks * 256u + uint64_t(lane) * 4u;
    float acc[M];
UNROLL
    for (uint32_t m = 0; m < M; ++m) acc[m] = 0.0f;
    // The 16 lanes of a part load the 56 x values of their column chunk once into xs[part]
    // (other 15 row lanes then read them from LDS, not card memory).
    for (uint32_t cc = part; cc < nchunks; cc += 16u) {
        for (uint32_t v = row; v < M * 8u; v += 16u) {
            const uint32_t m = v >> 3u, c = v & 7u;
            xs[part][m * 8u + c] = gp<const float>(a.x)[uint64_t(m) * a.x_stride + uint64_t(cc) * 8u + c];
        }
        __syncthreads();
        const G<const uint32_t> wp = wb + uint64_t(cc) * 256u;
        const uint32_t q[4] = {wp[0], wp[1], wp[2], wp[3]};
        float wv[8];
        unpack8l(q, wv);
UNROLL
        for (uint32_t m = 0; m < M; ++m) {
            const ML4 xa = *reinterpret_cast<const ML4*>(&xs[part][m * 8u]);
            const ML4 xb = *reinterpret_cast<const ML4*>(&xs[part][m * 8u + 4u]);
            acc[m] = fmaf(wv[0], xa[0], acc[m]); acc[m] = fmaf(wv[1], xa[1], acc[m]);
            acc[m] = fmaf(wv[2], xa[2], acc[m]); acc[m] = fmaf(wv[3], xa[3], acc[m]);
            acc[m] = fmaf(wv[4], xb[0], acc[m]); acc[m] = fmaf(wv[5], xb[1], acc[m]);
            acc[m] = fmaf(wv[6], xb[2], acc[m]); acc[m] = fmaf(wv[7], xb[3], acc[m]);
        }
        __syncthreads();
    }
UNROLL
    for (uint32_t m = 0; m < M; ++m) red[part][row][m] = acc[m];
    __syncthreads();
    if (tid < 16u * M) {
        const uint32_t rr = tid % 16u, mm = tid / 16u;
        float ssum = 0.0f;
UNROLL
        for (uint32_t p = 0; p < 16u; ++p) ssum += red[p][rr][mm];
        gp<float>(s.y)[uint64_t(mm) * s.y_stride + block * kTileRows + sub * 16u + rr] = ssum;
    }
}
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_mm7r16(DenseSetKA a) { mm_r16_body<7>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_mm1r16(DenseSetKA a) { mm_r16_body<1>(a); }

// Two rows per lane, sixteen column partitions per 64-row block (512 threads = 8 waves x 2
// groups of 32 row-pair lanes). Each lane computes row r and row r+32, so one LDS read of x
// feeds two weight rows (halves local reads and barriers); columns split 16 ways (cols % 1024).
// Per-lane sums and the fixed p=0..15 reduction differ in order from mm7l8/mm1l8 (CPU relL2 <=1e-6).
template <uint32_t M>
__device__ __forceinline__ void mm_r2_body(const DenseSetKA& a) {
    typedef uint32_t U4 __attribute__((vector_size(16)));
    __shared__ float sm[16 * 64 * M] __attribute__((aligned(16)));
    const uint32_t tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6;
    const uint32_t rowp = lane & 31u, p = wave * 2u + (lane >> 5u);
    if (a.M != M || a.cols % 1024u) return;
    uint32_t i = 0, prev = 0;
    const uint32_t g = blockIdx.x;
    while (i < a.n_segs && g >= a.seg[i].wg_end) prev = a.seg[i++].wg_end;
    if (i >= a.n_segs) return;
    const DenseSeg& s = a.seg[i];
    const uint32_t block = g - prev, nchunks = a.cols / 8u, cpart = a.cols / 16u, chunks = cpart / 64u;
    const uint32_t colbase = p * cpart;
    const G<const uint32_t> wbase = gp<const uint32_t>(s.w) + uint64_t(block) * nchunks * 256u;
    const G<const float> x = gp<const float>(a.x);
    float acc0[M], acc1[M];
UNROLL
    for (uint32_t m = 0; m < M; ++m) acc0[m] = acc1[m] = 0.0f;
    for (uint32_t ck = 0; ck < chunks; ++ck) {
        const uint32_t col0 = colbase + ck * 64u;
        const uint32_t xsbase = p * (64u * M);
        for (uint32_t v = rowp; v < 64u * M; v += 32u) {
            const uint32_t m = v >> 6u, c = v & 63u;
            sm[xsbase + m * 64u + c] = x[uint64_t(m) * a.x_stride + col0 + c];
        }
        __syncthreads();
        const uint32_t cc0 = col0 / 8u;
        const G<const uint32_t> w0 = wbase + uint64_t(rowp) * 4u;
        const G<const uint32_t> w1 = wbase + uint64_t(rowp + 32u) * 4u;
#pragma nounroll
        for (uint32_t k = 0; k < 8u; ++k) {
            const uint64_t cc = cc0 + k;
            const G<const uint32_t> wp0 = w0 + cc * 256u, wp1 = w1 + cc * 256u;
            const uint32_t qa[4] = {wp0[0], wp0[1], wp0[2], wp0[3]};
            const uint32_t qb[4] = {wp1[0], wp1[1], wp1[2], wp1[3]};
            float va[8], vb[8];
            unpack8l(qa, va); unpack8l(qb, vb);
UNROLL
            for (uint32_t m = 0; m < M; ++m) {
                const ML4 x0 = *reinterpret_cast<const ML4*>(&sm[xsbase + m * 64u + k * 8u]);
                const ML4 x1 = *reinterpret_cast<const ML4*>(&sm[xsbase + m * 64u + k * 8u + 4u]);
                acc0[m] = fmaf(va[0], x0[0], acc0[m]); acc0[m] = fmaf(va[1], x0[1], acc0[m]);
                acc0[m] = fmaf(va[2], x0[2], acc0[m]); acc0[m] = fmaf(va[3], x0[3], acc0[m]);
                acc0[m] = fmaf(va[4], x1[0], acc0[m]); acc0[m] = fmaf(va[5], x1[1], acc0[m]);
                acc0[m] = fmaf(va[6], x1[2], acc0[m]); acc0[m] = fmaf(va[7], x1[3], acc0[m]);
                acc1[m] = fmaf(vb[0], x0[0], acc1[m]); acc1[m] = fmaf(vb[1], x0[1], acc1[m]);
                acc1[m] = fmaf(vb[2], x0[2], acc1[m]); acc1[m] = fmaf(vb[3], x0[3], acc1[m]);
                acc1[m] = fmaf(vb[4], x1[0], acc1[m]); acc1[m] = fmaf(vb[5], x1[1], acc1[m]);
                acc1[m] = fmaf(vb[6], x1[2], acc1[m]); acc1[m] = fmaf(vb[7], x1[3], acc1[m]);
            }
        }
        __syncthreads();
    }
    // reuse sm as red[p][row64][m]
    const uint32_t redbase = p * (64u * M);
UNROLL
    for (uint32_t m = 0; m < M; ++m) {
        sm[redbase + rowp * M + m] = acc0[m];
        sm[redbase + (rowp + 32u) * M + m] = acc1[m];
    }
    __syncthreads();
    if (tid < 64u * M) {
        const uint32_t r = tid / M, m = tid % M;
        float sum = 0.0f;
UNROLL
        for (uint32_t pp = 0; pp < 16u; ++pp) sum += sm[pp * (64u * M) + r * M + m];
        gp<float>(s.y)[uint64_t(m) * s.y_stride + block * kTileRows + r] = sum;
    }
}
extern "C" __global__ void __launch_bounds__(512) vj_hy41_draft_mm7l8r2(DenseSetKA a) { mm_r2_body<7>(a); }
extern "C" __global__ void __launch_bounds__(512) vj_hy41_draft_mm1l8r2(DenseSetKA a) { mm_r2_body<1>(a); }

// Column-split products: one WG per (64-row block, 1/4 of the columns), 4 workgroups per block
// (grid = groups*4), 256 threads = 4 waves x 64 row lanes; waves and parts take 64-column chunks
// c = j*16 + part*4 + wave, and each WG writes one FP32 partial per (row,M) into s.d:
//   partial[part][m][row] at s.d + ((part*M + m)*s.rows + block*64 + row)*4.
// Reduction across the four parts is deterministic in a separate small consumer (row order).
template <uint32_t M>
__device__ __forceinline__ void mm_s4_body(const DenseSetKA& a) {
    __shared__ float sm[4 * 64 * M] __attribute__((aligned(16)));
    __shared__ uint32_t is_last;
    const uint32_t tid = threadIdx.x, lane = tid & 63u, wave = tid >> 6;
    const uint32_t g = blockIdx.x, part = g & 3u, base_g = g >> 2u;
    if (a.M != M || a.cols % 256u) return;
    uint32_t i = 0, prev = 0;
    while (i < a.n_segs && base_g >= a.seg[i].wg_end) prev = a.seg[i++].wg_end;
    if (i >= a.n_segs) return;
    const DenseSeg& s = a.seg[i];
    const uint32_t block = base_g - prev, C = a.cols / 64u, iters = (C + 15u) / 16u;
    const uint32_t ntiles = a.cols / 8u;
    const G<const uint32_t> wb0 = gp<const uint32_t>(s.w) + (uint64_t(block) * ntiles + uint64_t(lane) * 0u) * 256u + uint64_t(lane) * 4u;
    const G<const float> x = gp<const float>(a.x);
    float acc[M];
UNROLL
    for (uint32_t m = 0; m < M; ++m) acc[m] = 0.0f;
    for (uint32_t j = 0; j < iters; ++j) {
        const uint32_t c = j * 16u + part * 4u + wave;
        if (c < C) {
UNROLL
            for (uint32_t m = 0; m < M; ++m)
                sm[wave * (64u * M) + m * 64u + lane] = x[uint64_t(m) * a.x_stride + c * 64u + lane];
        }
        __syncthreads();
        if (c < C) {
            const uint32_t cc0 = c * 8u;
            G<const uint32_t> wb = wb0 + uint64_t(cc0) * 256u;
#pragma clang loop unroll_count(4)
            for (uint32_t k = 0; k < 8u; ++k) {
                G<const uint32_t> wp = wb + k * 256u;
                const uint32_t q[4] = {wp[0], wp[1], wp[2], wp[3]};
                float wv[8];
                unpack8l(q, wv);
UNROLL
                for (uint32_t m = 0; m < M; ++m) {
                    const ML4 x0 = *reinterpret_cast<const ML4*>(&sm[wave * (64u * M) + m * 64u + k * 8u]);
                    const ML4 x1 = *reinterpret_cast<const ML4*>(&sm[wave * (64u * M) + m * 64u + k * 8u + 4u]);
                    acc[m] = fmaf(wv[0], x0[0], acc[m]); acc[m] = fmaf(wv[1], x0[1], acc[m]);
                    acc[m] = fmaf(wv[2], x0[2], acc[m]); acc[m] = fmaf(wv[3], x0[3], acc[m]);
                    acc[m] = fmaf(wv[4], x1[0], acc[m]); acc[m] = fmaf(wv[5], x1[1], acc[m]);
                    acc[m] = fmaf(wv[6], x1[2], acc[m]); acc[m] = fmaf(wv[7], x1[3], acc[m]);
                }
            }
        }
        __syncthreads();
    }
    // reuse sm as red[wave][row64][M] (same count 4*64*M)
UNROLL
    for (uint32_t m = 0; m < M; ++m) sm[wave * (64u * M) + lane * M + m] = acc[m];
    __syncthreads();
    for (uint32_t idx = tid; idx < 64u * M; idx += 256u) {
        const uint32_t r = idx / M, m = idx % M;
        float v = 0.0f;
UNROLL
        for (uint32_t w = 0; w < 4u; ++w) v += sm[w * (64u * M) + r * M + m];
        gp<float>(s.d)[(uint64_t(part) * M + m) * s.rows + block * kTileRows + r] = v;
    }
    // Last of the four part workgroups reduces this block in fixed p0..p3 order and writes y.
    __threadfence();
    __syncthreads();
    const uint64_t ctr = uint64_t(s.rows_per_group) | (uint64_t(s.act) << 32);
    G<uint32_t> cntp = gp<uint32_t>(ctr) + block;
    if (tid == 0u) {
        const uint32_t old = atomicAdd(&cntp[0], 1u);
        is_last = old == 3u;
    }
    __syncthreads();
    if (!is_last) return;
    __threadfence();
    const G<const float> pf = gp<const float>(s.d);
    for (uint32_t idx = tid; idx < 64u * M; idx += 256u) {
        const uint32_t r = idx / M, m = idx % M, row = block * kTileRows + r;
        float v = pf[(uint64_t(0) * M + m) * s.rows + row];
        v += pf[(uint64_t(1) * M + m) * s.rows + row];
        v += pf[(uint64_t(2) * M + m) * s.rows + row];
        v += pf[(uint64_t(3) * M + m) * s.rows + row];
        gp<float>(s.y)[uint64_t(m) * s.y_stride + row] = v;
    }
    __syncthreads();
    if (tid == 0u) cntp[0] = 0u;
}
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_mm7lS4(DenseSetKA a) { mm_s4_body<7>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_mm1lS4(DenseSetKA a) { mm_s4_body<1>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_mm2lS4(DenseSetKA a) { mm_s4_body<2>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_mm3lS4(DenseSetKA a) { mm_s4_body<3>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_mm4lS4(DenseSetKA a) { mm_s4_body<4>(a); }
// The same products for 2 to 4 rows without the split of the columns over groups (arms r2 to r4 without s4); mm3l8p and mm3l as in lane draft2.
extern "C" __global__ void __launch_bounds__(512) vj_hy41_draft_mm2l8p(DenseSetKA a) { mm7l8p_body<2>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_mm2l(DenseSetKA a) { mm7l_body<2>(a); }
extern "C" __global__ void __launch_bounds__(512) vj_hy41_draft_mm3l8p(DenseSetKA a) { mm7l8p_body<3>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_mm3l(DenseSetKA a) { mm7l_body<3>(a); }
extern "C" __global__ void __launch_bounds__(512) vj_hy41_draft_mm4l8p(DenseSetKA a) { mm7l8p_body<4>(a); }
extern "C" __global__ void __launch_bounds__(256) vj_hy41_draft_mm4l(DenseSetKA a) { mm7l_body<4>(a); }
