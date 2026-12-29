// SPDX-License-Identifier: AGPL-3.0-only
// Streaming quantized GEMV & batched GEMV/GEMM kernels for gfx906 (Q8_G32 & Q4_G32).
// - M=1 templates: register-lean (<= 40 VGPR -> 6 waves/SIMD), 1 output row per wave64 (per UPDATE 1).
// - Batched M=2..8 (and tiled M up to 32 via blockIdx.y): weights streamed ONCE across up to 8 rows in LDS!
// - Multi-segment merged launch (vj_q4_gemv_set_*) packs sibling projections into ONE dispatch.
#include <type_traits>
#include "ops/kernels/q4/q4_dev.hiph"

using namespace vegajet::q4;

namespace {

// ---------------------------------------------------------------------------
// M = 1 Q8_G32: 1 output row per wave64, 4 waves (4 rows) per WG.
// Fast path for cols <= 2048: pre-stages ALL xq/xd into 2.3 KB LDS ONCE before row loop
// (0 barriers inside loop!) and issues both 1024-col halves' wide uint4 loads back-to-back
// before the first wait ("wide loads before the first wait").
// ---------------------------------------------------------------------------
__device__ __forceinline__ void gemv_m1_q8_body(
    const void* wq_p, const void* wd_p, const int8_t* xq_p, const float* xd_p,
    float* __restrict__ y_p, uint32_t rows, uint32_t cols, uint32_t flags,
    uint32_t wg, uint32_t rg) {
    __shared__ uint4 s_xq[128];
    __shared__ float s_xd[64];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t nb = cols >> 5;
    const Srd swq = make_srd(wq_p, rows * cols);
    const Srd swd = make_srd(wd_p, rows * (nb << 1));
    const Srd sxq = make_srd(xq_p, cols);
    const Srd sxd = make_srd(xd_p, nb << 2);

    const uint32_t row0 = wg * (rg << 2) + wave;

    if (cols <= 2048u) {
        const uint32_t n16 = cols >> 4;
        if (tid < n16) s_xq[tid] = buf_ld<uint4>(sxq, tid << 4, 0u);
        if (tid < nb) s_xd[tid] = buf_ld<float>(sxd, tid << 2, 0u);
        __syncthreads();

        const bool has0 = lane < n16;
        const bool has1 = (lane + 64u) < n16;
        const uint4 x0 = has0 ? s_xq[lane] : uint4{0u, 0u, 0u, 0u};
        const float xd0 = has0 ? s_xd[lane >> 1] : 0.0f;
        const uint4 x1 = has1 ? s_xq[lane + 64u] : uint4{0u, 0u, 0u, 0u};
        const float xd1 = has1 ? s_xd[(lane + 64u) >> 1] : 0.0f;

#pragma unroll 1
        for (uint32_t it = 0u; it < rg; ++it) {
            const uint32_t r = row0 + (it << 2);
            if (r >= rows) continue;
            float acc = 0.0f;
            if (cols == 2048u) {
                const uint32_t r_off = r * 2048u;
                const uint32_t d_off = r * 128u;
                const uint4 w0 = buf_ld<uint4, 3>(swq, lane << 4, r_off);
                const uint16_t d0 = buf_ld<uint16_t, 3>(swd, lane & ~1u, d_off);
                const uint4 w1 = buf_ld<uint4, 3>(swq, (lane + 64u) << 4, r_off);
                const uint16_t d1 = buf_ld<uint16_t, 3>(swd, (lane + 64u) & ~1u, d_off);
                Q4_SCHED_BARRIER();
                acc = fmaf(f16_bits_to_f32(d0) * xd0, static_cast<float>(dot16_q8_i32(w0, x0)), acc);
                acc = fmaf(f16_bits_to_f32(d1) * xd1, static_cast<float>(dot16_q8_i32(w1, x1)), acc);
            } else {
                const uint32_t r_off = r * cols;
                const uint32_t d_off = r * (nb << 1);
                const uint4 w0 = has0 ? buf_ld<uint4, 3>(swq, lane << 4, r_off) : uint4{0u, 0u, 0u, 0u};
                const uint16_t d0 = has0 ? buf_ld<uint16_t, 3>(swd, lane & ~1u, d_off) : 0u;
                const uint4 w1 = has1 ? buf_ld<uint4, 3>(swq, (lane + 64u) << 4, r_off) : uint4{0u, 0u, 0u, 0u};
                const uint16_t d1 = has1 ? buf_ld<uint16_t, 3>(swd, (lane + 64u) & ~1u, d_off) : 0u;
                Q4_SCHED_BARRIER();
                if (has0) acc = fmaf(f16_bits_to_f32(d0) * xd0, static_cast<float>(dot16_q8_i32(w0, x0)), acc);
                if (has1) acc = fmaf(f16_bits_to_f32(d1) * xd1, static_cast<float>(dot16_q8_i32(w1, x1)), acc);
            }
            acc = vjred::sum64_dpp(acc);
            if (lane == 0u) {
                const float out = apply_epilogue(acc, flags);
                if (flags & kGemvAdd) y_p[r] += out;
                else y_p[r] = out;
            }
        }
        return;
    }

#pragma unroll 1
    for (uint32_t it = 0u; it < rg; ++it) {
        const uint32_t r = row0 + (it << 2);
        const bool in = r < rows;
        float acc = 0.0f;
#pragma unroll 1
        for (uint32_t k0 = 0u; k0 < cols; k0 += 2048u) {
            const uint32_t len = (cols - k0) < 2048u ? (cols - k0) : 2048u;
            const uint32_t n16 = len >> 4;
            const uint32_t n32 = len >> 5;
            if (tid < n16) s_xq[tid] = buf_ld<uint4>(sxq, tid << 4, k0);
            if (tid < n32) s_xd[tid] = buf_ld<float>(sxd, tid << 2, (k0 >> 5) << 2);
            __syncthreads();

            if (in) {
                const uint32_t r_off = r * cols + k0;
                const uint32_t d_off = r * (nb << 1) + ((k0 >> 5) << 1);
                const bool has0 = lane < n16;
                const bool has1 = (lane + 64u) < n16;
                const uint4 w0 = has0 ? buf_ld<uint4, 3>(swq, lane << 4, r_off) : uint4{0u, 0u, 0u, 0u};
                const uint16_t d0 = has0 ? buf_ld<uint16_t, 3>(swd, lane & ~1u, d_off) : 0u;
                const uint4 w1 = has1 ? buf_ld<uint4, 3>(swq, (lane + 64u) << 4, r_off) : uint4{0u, 0u, 0u, 0u};
                const uint16_t d1 = has1 ? buf_ld<uint16_t, 3>(swd, (lane + 64u) & ~1u, d_off) : 0u;
                const uint4 x0 = has0 ? s_xq[lane] : uint4{0u, 0u, 0u, 0u};
                const float xd0 = has0 ? s_xd[lane >> 1] : 0.0f;
                const uint4 x1 = has1 ? s_xq[lane + 64u] : uint4{0u, 0u, 0u, 0u};
                const float xd1 = has1 ? s_xd[(lane + 64u) >> 1] : 0.0f;
                Q4_SCHED_BARRIER();
                if (has0) acc = fmaf(f16_bits_to_f32(d0) * xd0, static_cast<float>(dot16_q8_i32(w0, x0)), acc);
                if (has1) acc = fmaf(f16_bits_to_f32(d1) * xd1, static_cast<float>(dot16_q8_i32(w1, x1)), acc);
            }
            __syncthreads();
        }
        acc = vjred::sum64_dpp(acc);
        if (in && lane == 0u) {
            const float out = apply_epilogue(acc, flags);
            if (flags & kGemvAdd) y_p[r] += out;
            else y_p[r] = out;
        }
    }
}

// ---------------------------------------------------------------------------
// M = 1 Q4_G32: 1 output row per wave64, 4 waves (4 rows) per WG.
// Each lane loads 32 packed int4 weights (1 uint4 = 16 B) + 1 fp16 scale -> 2048 cols/tile!
// For K=2048: ONE SINGLE ITERATION per row! LDS = 2.5 KB (xq[128] + xd[64] + xs[64]).
// ---------------------------------------------------------------------------
__device__ __forceinline__ void gemv_m1_q4_body(
    const void* wq_p, const void* wd_p, const int8_t* xq_p, const float* xd_p, const int32_t* xs_p,
    float* __restrict__ y_p, uint32_t rows, uint32_t cols, uint32_t flags,
    uint32_t wg, uint32_t rg) {
    __shared__ uint4 s_xq[128];
    __shared__ float s_xd[64];
    __shared__ int32_t s_xs[64];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t nb = cols >> 5;
    const uint32_t w_row_bytes = cols >> 1;
    const Srd swq = make_srd(wq_p, rows * w_row_bytes);
    const Srd swd = make_srd(wd_p, rows * (nb << 1));
    const Srd sxq = make_srd(xq_p, cols);
    const Srd sxd = make_srd(xd_p, nb << 2);
    const Srd sxs = make_srd(xs_p, nb << 2);

    const uint32_t row0 = wg * (rg << 2) + wave;

#pragma unroll 1
    for (uint32_t it = 0u; it < rg; ++it) {
        const uint32_t r = row0 + (it << 2);
        const bool in = r < rows;
        float acc = 0.0f;
#pragma unroll 1
        for (uint32_t k0 = 0u; k0 < cols; k0 += 2048u) {
            const uint32_t len = (cols - k0) < 2048u ? (cols - k0) : 2048u;
            const uint32_t n16 = len >> 4;
            const uint32_t n32 = len >> 5;
            if (tid < n16) s_xq[tid] = buf_ld<uint4>(sxq, tid << 4, k0);
            if (tid < n32) {
                s_xd[tid] = buf_ld<float>(sxd, tid << 2, (k0 >> 5) << 2);
                s_xs[tid] = buf_ld<int32_t>(sxs, tid << 2, (k0 >> 5) << 2);
            }
            __syncthreads();

            if (in && lane < n32) {
                const uint4 wp = buf_ld<uint4, 3>(swq, lane << 4, r * w_row_bytes + (k0 >> 1));
                const uint16_t d = buf_ld<uint16_t, 3>(swd, lane << 1, r * (nb << 1) + ((k0 >> 5) << 1));
                const uint4 x0 = s_xq[lane << 1];
                const uint4 x1 = s_xq[(lane << 1) | 1u];
                const float xd = s_xd[lane];
                const int32_t xs = s_xs[lane];
                Q4_SCHED_BARRIER();
                acc = fmaf(f16_bits_to_f32(d) * xd, static_cast<float>(dot32_q4_i32(wp, x0, x1, xs)), acc);
            }
            __syncthreads();
        }
        acc = vjred::sum64_dpp(acc);
        if (in && lane == 0u) {
            const float out = apply_epilogue(acc, flags);
            if (flags & kGemvAdd) y_p[r] += out;
            else y_p[r] = out;
        }
    }
}

// ---------------------------------------------------------------------------
// Fast M <= 4 Q8_G32 (zero LDS, zero barriers, direct L1D-cached activation loads):
// Streams BOTH 1024-col halves' weight+scale loads back-to-back before the first wait,
// reusing each loaded weight across up to 4 input rows. Matches gemv_m1_q8_body bit-for-bit!
// ---------------------------------------------------------------------------
__device__ __forceinline__ void gemv_m4_q8_body(
    const void* wq_p, const void* wd_p,
    const int8_t* xq_p, const float* xd_p,
    float* __restrict__ y_p,
    uint32_t rows, uint32_t cols, uint32_t M, uint32_t x_stride, uint32_t y_stride,
    uint32_t flags, uint32_t wg, uint32_t rg, uint32_t m_base) {
    const uint32_t m_rem = m_base < M ? (M - m_base) : 0u;
    const uint32_t m_cur = Q4_UNIFORM(m_rem < 4u ? m_rem : 4u);
    if (m_cur == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t nb = cols >> 5;
    const uint32_t xd_stride = (x_stride >> 5) << 2;
    const Srd swq = make_srd(wq_p, rows * cols);
    const Srd swd = make_srd(wd_p, rows * (nb << 1));
    const Srd sxq = make_srd(xq_p + uint64_t(m_base) * x_stride, m_cur * x_stride);
    const Srd sxd = make_srd(xd_p + uint64_t(m_base) * (x_stride >> 5), m_cur * xd_stride);

    const uint32_t row0 = Q4_UNIFORM(wg * (rg << 2) + wave);
    const uint32_t voff_w = lane << 4;
    const uint32_t voff_d = lane & ~1u;
    const uint32_t voff_xd = (lane >> 1) << 2;

#pragma unroll 1
    for (uint32_t it = 0u; it < rg; ++it) {
        const uint32_t r = Q4_UNIFORM(row0 + (it << 2));
        if (r >= rows) continue;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll 1
        for (uint32_t k0 = 0u; k0 < cols; k0 += 2048u) {
            const uint32_t len = (cols - k0) < 2048u ? (cols - k0) : 2048u;
            const uint32_t n16 = len >> 4;
            const bool has0 = lane < n16;
            const bool has1 = (lane + 64u) < n16;
            const uint32_t r_off = Q4_UNIFORM(r * cols + k0);
            const uint32_t d_off = Q4_UNIFORM(r * (nb << 1) + ((k0 >> 5) << 1));
            const uint32_t xd_k = Q4_UNIFORM((k0 >> 5) << 2);

            // Issue both 1024-col halves' weight+scale loads back-to-back before the first wait!
            const uint4 w0 = has0 ? buf_ld<uint4, 3>(swq, voff_w, r_off) : uint4{0u, 0u, 0u, 0u};
            const uint16_t d0 = has0 ? buf_ld<uint16_t, 3>(swd, voff_d, d_off) : 0u;
            const uint4 w1 = has1 ? buf_ld<uint4, 3>(swq, voff_w, r_off + 1024u) : uint4{0u, 0u, 0u, 0u};
            const uint16_t d1 = has1 ? buf_ld<uint16_t, 3>(swd, voff_d, d_off + 64u) : 0u;

            // Dot half 0 across all active rows while w1/d1 complete; then w0/d0 die before half 1!
            if (has0) {
#pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    if (t < m_cur) {
                        const uint4 x0 = buf_ld<uint4>(sxq, voff_w, Q4_UNIFORM(t * x_stride + k0));
                        const float xd0 = buf_ld<float>(sxd, voff_xd, Q4_UNIFORM(t * xd_stride + xd_k));
                        Q4_SCHED_BARRIER();
                        acc[t] = fmaf(f16_bits_to_f32(d0) * xd0, static_cast<float>(dot16_q8_i32(w0, x0)), acc[t]);
                    }
                }
            }
            if (has1) {
#pragma unroll
                for (uint32_t t = 0u; t < 4u; ++t) {
                    if (t < m_cur) {
                        const uint4 x1 = buf_ld<uint4>(sxq, voff_w, Q4_UNIFORM(t * x_stride + k0 + 1024u));
                        const float xd1 = buf_ld<float>(sxd, voff_xd, Q4_UNIFORM(t * xd_stride + xd_k + 128u));
                        Q4_SCHED_BARRIER();
                        acc[t] = fmaf(f16_bits_to_f32(d1) * xd1, static_cast<float>(dot16_q8_i32(w1, x1)), acc[t]);
                    }
                }
            }
        }
        vjred::sum<4u>(acc, 64u, lane);
        if (lane < m_cur) {
            const float out = apply_epilogue(acc[0], flags);
            float* dst = y_p + uint64_t(m_base + lane) * y_stride + r;
            if (flags & kGemvAdd) *dst += out;
            else *dst = out;
        }
    }
}

// ---------------------------------------------------------------------------
// Batched Q8_G32 (TM = 4 or 8 rows per tile, grid.y = ceil(M / TM)):
// Weights loaded ONCE per output row, reused across all TM activation rows in LDS!
// LDS for TM=4: 4 * (64*16 + 32*4) = 4.6 KB. LDS for TM=8: 9.2 KB (<= 16 KB!).
// ---------------------------------------------------------------------------
template <uint32_t TM>
__device__ __forceinline__ void gemv_batched_q8_body(
    const void* wq_p, const void* wd_p,
    const int8_t* xq_p, const float* xd_p,
    float* __restrict__ y_p,
    uint32_t rows, uint32_t cols, uint32_t M, uint32_t x_stride, uint32_t y_stride,
    uint32_t flags, uint32_t wg, uint32_t rg, uint32_t m_base) {
    __shared__ uint4 s_xq[TM * 64u];
    __shared__ float s_xd[TM * 32u];

    const uint32_t m_rem = m_base < M ? (M - m_base) : 0u;
    const uint32_t m_cur = m_rem < TM ? m_rem : TM;
    if (m_cur == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t nb = cols >> 5;
    const uint32_t nb_stride = x_stride >> 5;
    const Srd swq = make_srd(wq_p, rows * cols);
    const Srd swd = make_srd(wd_p, rows * (nb << 1));
    const Srd sxq = make_srd(xq_p + uint64_t(m_base) * x_stride, m_cur * x_stride);
    const Srd sxd = make_srd(xd_p + uint64_t(m_base) * nb_stride, m_cur * (nb_stride << 2));

    const uint32_t row0 = wg * (rg << 2) + wave;

#pragma unroll 1
    for (uint32_t it = 0u; it < rg; ++it) {
        const uint32_t r = row0 + (it << 2);
        const bool in = r < rows;
        float acc[TM];
#pragma unroll
        for (uint32_t t = 0u; t < TM; ++t) acc[t] = 0.0f;

#pragma unroll 1
        for (uint32_t k0 = 0u; k0 < cols; k0 += 1024u) {
            const uint32_t len = (cols - k0) < 1024u ? (cols - k0) : 1024u;
            const uint32_t n16 = len >> 4;
            const uint32_t n32 = len >> 5;
            for (uint32_t i = tid; i < (m_cur << 6); i += 256u) {
                const uint32_t c = i & 63u;
                if (c < n16) s_xq[i] = buf_ld<uint4>(sxq, (i >> 6) * x_stride + (c << 4), k0);
            }
            for (uint32_t i = tid; i < (m_cur << 5); i += 256u) {
                const uint32_t c = i & 31u;
                if (c < n32) s_xd[i] = buf_ld<float>(sxd, (i >> 5) * (nb_stride << 2) + (c << 2), (k0 >> 5) << 2);
            }
            __syncthreads();

            if (in && lane < n16) {
                const uint4 w = buf_ld<uint4, 3>(swq, lane << 4, r * cols + k0);
                const uint16_t d = buf_ld<uint16_t, 3>(swd, lane & ~1u, r * (nb << 1) + ((k0 >> 5) << 1));
                Q4_SCHED_BARRIER();
                const float ws = f16_bits_to_f32(d);
#pragma unroll 1
                for (uint32_t t = 0u; t < TM; ++t) {
                    const uint32_t tc = t < m_cur ? t : 0u;
                    const uint4 x = s_xq[tc * 64u + lane];
                    const float xd = s_xd[tc * 32u + (lane >> 1)];
                    acc[t] = fmaf(ws * xd, static_cast<float>(dot16_q8_i32(w, x)), acc[t]);
                    Q4_SCHED_BARRIER();
                }
            }
            __syncthreads();
        }
        if (in) {
            vjred::sum<TM>(acc, 64u, lane);
            if (lane < m_cur) {
                const float out = apply_epilogue(acc[0], flags);
                float* dst = y_p + uint64_t(m_base + lane) * y_stride + r;
                if (flags & kGemvAdd) *dst += out;
                else *dst = out;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Batched Q4_G32 (TM = 4 rows per tile -> LDS = 4*(128*16 + 64*8) = 10.24 KB <= 16 KB!):
// Each lane loads 32 packed int4 weights (1 uint4 = 16 B), reuses across 4 rows!
// For M=8..32, grid.y = ceil(M / 4) (or TM=4 keeps VGPRs <= 40 for 6 waves/SIMD!).
// ---------------------------------------------------------------------------
template <uint32_t TM>
__device__ __forceinline__ void gemv_batched_q4_body(
    const void* wq_p, const void* wd_p,
    const int8_t* xq_p, const float* xd_p, const int32_t* xs_p,
    float* __restrict__ y_p,
    uint32_t rows, uint32_t cols, uint32_t M, uint32_t x_stride, uint32_t y_stride,
    uint32_t flags, uint32_t wg, uint32_t rg, uint32_t m_base) {
    __shared__ uint4 s_xq[TM * 128u];
    __shared__ float s_xd[TM * 64u];
    __shared__ int32_t s_xs[TM * 64u];

    const uint32_t m_rem = m_base < M ? (M - m_base) : 0u;
    const uint32_t m_cur = m_rem < TM ? m_rem : TM;
    if (m_cur == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t nb = cols >> 5;
    const uint32_t nb_stride = x_stride >> 5;
    const uint32_t w_row_bytes = cols >> 1;
    const Srd swq = make_srd(wq_p, rows * w_row_bytes);
    const Srd swd = make_srd(wd_p, rows * (nb << 1));
    const Srd sxq = make_srd(xq_p + uint64_t(m_base) * x_stride, m_cur * x_stride);
    const Srd sxd = make_srd(xd_p + uint64_t(m_base) * nb_stride, m_cur * (nb_stride << 2));
    const Srd sxs = make_srd(xs_p + uint64_t(m_base) * nb_stride, m_cur * (nb_stride << 2));

    const uint32_t row0 = wg * (rg << 2) + wave;

#pragma unroll 1
    for (uint32_t it = 0u; it < rg; ++it) {
        const uint32_t r = row0 + (it << 2);
        const bool in = r < rows;
        float acc[TM];
#pragma unroll
        for (uint32_t t = 0u; t < TM; ++t) acc[t] = 0.0f;

#pragma unroll 1
        for (uint32_t k0 = 0u; k0 < cols; k0 += 2048u) {
            const uint32_t len = (cols - k0) < 2048u ? (cols - k0) : 2048u;
            const uint32_t n16 = len >> 4;
            const uint32_t n32 = len >> 5;
            for (uint32_t i = tid; i < (m_cur << 7); i += 256u) {
                const uint32_t c = i & 127u;
                if (c < n16) s_xq[i] = buf_ld<uint4>(sxq, (i >> 7) * x_stride + (c << 4), k0);
            }
            for (uint32_t i = tid; i < (m_cur << 6); i += 256u) {
                const uint32_t c = i & 63u;
                if (c < n32) {
                    s_xd[i] = buf_ld<float>(sxd, (i >> 6) * (nb_stride << 2) + (c << 2), (k0 >> 5) << 2);
                    s_xs[i] = buf_ld<int32_t>(sxs, (i >> 6) * (nb_stride << 2) + (c << 2), (k0 >> 5) << 2);
                }
            }
            __syncthreads();

            if (in && lane < n32) {
                const uint4 wp = buf_ld<uint4, 3>(swq, lane << 4, r * w_row_bytes + (k0 >> 1));
                const uint16_t d = buf_ld<uint16_t, 3>(swd, lane << 1, r * (nb << 1) + ((k0 >> 5) << 1));
                Q4_SCHED_BARRIER();
                const float ws = f16_bits_to_f32(d);
#pragma unroll 1
                for (uint32_t t = 0u; t < TM; ++t) {
                    const uint32_t tc = t < m_cur ? t : 0u;
                    const float xd = s_xd[tc * 64u + lane];
                    int32_t dot = -(xs_sum32(s_xs[tc * 64u + lane]) << 3);
                    {
                        const uint4 x0 = s_xq[tc * 128u + (lane << 1)];
                        dot = sdot4(wp.x & 0x0F0F0F0Fu, x0.x, dot);
                        dot = sdot4((wp.x >> 4) & 0x0F0F0F0Fu, x0.y, dot);
                        dot = sdot4(wp.y & 0x0F0F0F0Fu, x0.z, dot);
                        dot = sdot4((wp.y >> 4) & 0x0F0F0F0Fu, x0.w, dot);
                    }
                    Q4_SCHED_BARRIER();
                    {
                        const uint4 x1 = s_xq[tc * 128u + ((lane << 1) | 1u)];
                        dot = sdot4(wp.z & 0x0F0F0F0Fu, x1.x, dot);
                        dot = sdot4((wp.z >> 4) & 0x0F0F0F0Fu, x1.y, dot);
                        dot = sdot4(wp.w & 0x0F0F0F0Fu, x1.z, dot);
                        dot = sdot4((wp.w >> 4) & 0x0F0F0F0Fu, x1.w, dot);
                    }
                    acc[t] = fmaf(ws * xd, static_cast<float>(dot), acc[t]);
                    Q4_SCHED_BARRIER();
                }
            }
            __syncthreads();
        }
        if (in) {
            vjred::sum<TM>(acc, 64u, lane);
            if (lane < m_cur) {
                const float out = apply_epilogue(acc[0], flags);
                float* dst = y_p + uint64_t(m_base + lane) * y_stride + r;
                if (flags & kGemvAdd) *dst += out;
                else *dst = out;
            }
        }
    }
}

}  // namespace

template<bool Redirect = false, bool Eight = false>
__device__ __forceinline__ void q8_direct(const void*, const void*, const int8_t*, const float*,
                                           float*, uint32_t, uint32_t, uint32_t, uint32_t);

// Single-projection entry points (M=1 Q8, M=1 Q4, batched TM=4 Q8, batched TM=8 Q8, batched TM=4 Q4)
extern "C" __global__ __launch_bounds__(256) void vj_q4_gemv_m1_q8(const GemvKA a) {
    if (a.rg == 1u && a.cols >= 1024u && a.cols <= 2048u) {
        q8_direct(VJ_GLOBAL_PTR(const void, a.wq), VJ_GLOBAL_PTR(const void, a.wd),
                  VJ_GLOBAL_PTR(const int8_t, a.xq), VJ_GLOBAL_PTR(const float, a.xd),
                  VJ_GLOBAL_PTR(float, a.y), a.rows, a.cols, a.flags, blockIdx.x);
        return;
    }
    gemv_m1_q8_body(VJ_GLOBAL_PTR(const void, a.wq), VJ_GLOBAL_PTR(const void, a.wd),
                    VJ_GLOBAL_PTR(const int8_t, a.xq), VJ_GLOBAL_PTR(const float, a.xd),
                    VJ_GLOBAL_PTR(float, a.y), a.rows, a.cols, a.flags, blockIdx.x, a.rg);
}

// High-occupancy 4-wave-per-row Q8 GEMV for short-row wide-K matrices (e.g. hc_down_inject [260, 8192]):
// Grid: (rows, 1, 1) -> 260 WGs = 17.3 waves/CU (4x higher occupancy than 65-WG path!), zero atomics!
extern "C" __global__ __launch_bounds__(256) void vj_q4_gemv_m1_q8_4w(const GemvKA a) {
    __shared__ float s_w[4];
    const uint32_t r = blockIdx.x;
    if (r >= a.rows) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t nb = a.cols >> 5;
    const Srd swq = make_srd(VJ_GLOBAL_PTR(const void, a.wq), a.rows * a.cols);
    const Srd swd = make_srd(VJ_GLOBAL_PTR(const void, a.wd), a.rows * (nb << 1));
    const Srd sxq = make_srd(VJ_GLOBAL_PTR(const int8_t, a.xq), a.cols);
    const Srd sxd = make_srd(VJ_GLOBAL_PTR(const float, a.xd), nb << 2);

    const uint32_t row_off = r * a.cols;
    const uint32_t d_row_off = r * (nb << 1);
    float acc = 0.0f;
    // Each step: 256 threads cover 4096 cols (wave owns 1024 cols; unroll 2x -> 2x uint4 in flight!)
#pragma unroll 1
    for (uint32_t k0 = 0u; k0 < a.cols; k0 += 8192u) {
        const uint32_t c0 = k0 + (wave << 11) + (lane << 4);
        const uint32_t c1 = c0 + 1024u;
        const bool in0 = c0 < a.cols;
        const bool in1 = c1 < a.cols;
        const uint4 w0 = in0 ? buf_ld<uint4, 3>(swq, c0, row_off) : uint4{0u, 0u, 0u, 0u};
        const uint4 x0 = in0 ? buf_ld<uint4>(sxq, c0, 0u) : uint4{0u, 0u, 0u, 0u};
        const uint16_t d0 = in0 ? buf_ld<uint16_t, 3>(swd, (c0 >> 5) << 1, d_row_off) : 0u;
        const float xd0 = in0 ? buf_ld<float>(sxd, (c0 >> 5) << 2, 0u) : 0.0f;
        const uint4 w1 = in1 ? buf_ld<uint4, 3>(swq, c1, row_off) : uint4{0u, 0u, 0u, 0u};
        const uint4 x1 = in1 ? buf_ld<uint4>(sxq, c1, 0u) : uint4{0u, 0u, 0u, 0u};
        const uint16_t d1 = in1 ? buf_ld<uint16_t, 3>(swd, (c1 >> 5) << 1, d_row_off) : 0u;
        const float xd1 = in1 ? buf_ld<float>(sxd, (c1 >> 5) << 2, 0u) : 0.0f;
        Q4_SCHED_BARRIER();
        if (in0) acc = fmaf(f16_bits_to_f32(d0) * xd0, static_cast<float>(dot16_q8_i32(w0, x0)), acc);
        if (in1) acc = fmaf(f16_bits_to_f32(d1) * xd1, static_cast<float>(dot16_q8_i32(w1, x1)), acc);
    }
    acc = vjred::sum64_dpp(acc);
    if (lane == 0u) s_w[wave] = acc;
    __syncthreads();
    if (tid == 0u) {
        const float out = apply_epilogue(s_w[0] + s_w[1] + s_w[2] + s_w[3], a.flags);
        float* dst = VJ_GLOBAL_PTR(float, a.y) + r;
        if (a.flags & kGemvAdd) *dst += out;
        else *dst = out;
    }
}

// Raw K8192: two outputs share one activation tile. Keep the four wave
// partials and both FMAs in exactly the order of gemv_m1_q8_4w.
template<bool Stripe>
__device__ __forceinline__ void hc_down_one(const GemvKA& a) {
    __shared__ uint4 x[512];
    __shared__ float d[256], partial[8];
    const uint32_t t = threadIdx.x, wave = Q4_UNIFORM(t >> 6), lane = t & 63u;
    const uint32_t row = blockIdx.x * 2u + (wave >> 2);
    const uint32_t r = row < a.rows ? row : 0u;
    const uint32_t c = (wave & 3u) * 128u + lane;
    const Srd sq = make_srd(VJ_GLOBAL_PTR(const void, a.wq), a.rows * 8192u);
    const Srd sd = make_srd(VJ_GLOBAL_PTR(const void, a.wd), a.rows * 512u);
    const Srd sx = make_srd(VJ_GLOBAL_PTR(const void, a.xq), 8192u);
    const Srd ss = make_srd(VJ_GLOBAL_PTR(const void, a.xd), 1024u);
    // Paired waves own opposite stripes of the same K range. Keep the
    // local stripe in registers; only the partner's stripe needs an LDS read.
    const bool upper = wave >= 4u;
    const uint32_t own = Stripe ? c + (upper ? 64u : 0u) : t;
    const uint4 q = buf_ld<uint4>(sx, own*16u);
    const float scale = t < 256u ? buf_ld<float>(ss, t*4u) : 0.f;
    Q4_SCHED_BARRIER();
    const uint4 w0 = buf_ld<uint4, 3>(sq, c*16u, r*8192u);
    const uint4 w1 = buf_ld<uint4, 3>(sq, c*16u+1024u, r*8192u);
    const uint16_t s0 = buf_ld<uint16_t, 3>(sd, c & ~1u, r*512u);
    const uint16_t s1 = buf_ld<uint16_t, 3>(sd, (c & ~1u)+64u, r*512u);
    Q4_SCHED_BARRIER();
    x[own] = q;
    if (t < 256u) d[t] = scale;
    __syncthreads();
    const uint4 other = Stripe ? x[own ^ 64u] : uint4{};
    const uint4 x0 = Stripe ? (upper ? other : q) : x[c];
    const uint4 x1 = Stripe ? (upper ? q : other) : x[c+64u];
    float v = fmaf(f16_bits_to_f32(s0)*d[c>>1], float(dot16_q8_i32(w0, x0)), 0.f);
    v = fmaf(f16_bits_to_f32(s1)*d[(c>>1)+32u], float(dot16_q8_i32(w1, x1)), v);
    v = vjred::sum64_dpp(v);
    if (!lane) partial[wave] = v;
    __syncthreads();
    const uint32_t out = blockIdx.x*2u + t, j = t*4u;
    if (t < 2u && out < a.rows) {
        const float y = apply_epilogue(partial[j]+partial[j+1]+partial[j+2]+partial[j+3], a.flags);
        float* dst = VJ_GLOBAL_PTR(float, a.y) + out;
        if (a.flags & kGemvAdd) *dst += y;
        else *dst = y;
    }
}

extern "C" __global__ __launch_bounds__(512) void vj_q4_hc_down_tile1(const GemvKA a) { hc_down_one<false>(a); }
extern "C" __global__ __launch_bounds__(512) void vj_q4_hc_down_stripe(const GemvKA a) { hc_down_one<true>(a); }

// The same product for up to 4 input rows per group, weights read once. Grid: (rows, ceil(M / 4)).
// Adds up in the order of vj_q4_gemv_m1_q8_4w, so one row and several rows give the same bits.
// One output per group. The tile for one or two rows is a kernel of its own: sharing one kernel made this form 18 % slower, probably through the larger group and LDS.
extern "C" __global__ __launch_bounds__(256) void vj_q4_gemv_m4_q8_4w(const GemvKA a) {
    __shared__ float s_w[4][4];  // [input row][wave]
    const uint32_t r = blockIdx.x;
    const uint32_t m_base = blockIdx.y * 4u;
    if (r >= a.rows || m_base >= a.M) return;
    const uint32_t m_cur = (a.M - m_base) < 4u ? (a.M - m_base) : 4u;
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t nb = a.cols >> 5;
    const uint32_t xd_stride = (a.x_stride >> 5) << 2;
    const Srd swq = make_srd(VJ_GLOBAL_PTR(const void, a.wq), a.rows * a.cols);
    const Srd swd = make_srd(VJ_GLOBAL_PTR(const void, a.wd), a.rows * (nb << 1));
    const Srd sxq = make_srd(VJ_GLOBAL_PTR(const int8_t, a.xq), a.M * a.x_stride);
    const Srd sxd = make_srd(VJ_GLOBAL_PTR(const float, a.xd), a.M * xd_stride);

    const uint32_t row_off = r * a.cols;
    const uint32_t d_row_off = r * (nb << 1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
    for (uint32_t k0 = 0u; k0 < a.cols; k0 += 8192u) {
        const uint32_t c0 = k0 + (wave << 11) + (lane << 4);
        const uint32_t c1 = c0 + 1024u;
        const bool in0 = c0 < a.cols;
        const bool in1 = c1 < a.cols;
        const uint4 w0 = in0 ? buf_ld<uint4, 3>(swq, c0, row_off) : uint4{0u, 0u, 0u, 0u};
        const uint4 w1 = in1 ? buf_ld<uint4, 3>(swq, c1, row_off) : uint4{0u, 0u, 0u, 0u};
        const uint16_t d0 = in0 ? buf_ld<uint16_t, 3>(swd, (c0 >> 5) << 1, d_row_off) : 0u;
        const uint16_t d1 = in1 ? buf_ld<uint16_t, 3>(swd, (c1 >> 5) << 1, d_row_off) : 0u;
#pragma unroll 1
        for (uint32_t t = 0u; t < 4u; ++t) {
            const uint32_t m = m_base + (t < m_cur ? t : 0u);
            const uint4 x0 = in0 ? buf_ld<uint4>(sxq, c0, m * a.x_stride) : uint4{0u, 0u, 0u, 0u};
            const uint4 x1 = in1 ? buf_ld<uint4>(sxq, c1, m * a.x_stride) : uint4{0u, 0u, 0u, 0u};
            const float xd0 = in0 ? buf_ld<float>(sxd, (c0 >> 5) << 2, m * xd_stride) : 0.0f;
            const float xd1 = in1 ? buf_ld<float>(sxd, (c1 >> 5) << 2, m * xd_stride) : 0.0f;
            Q4_SCHED_BARRIER();
            if (in0) acc[t] = fmaf(f16_bits_to_f32(d0) * xd0, static_cast<float>(dot16_q8_i32(w0, x0)), acc[t]);
            if (in1) acc[t] = fmaf(f16_bits_to_f32(d1) * xd1, static_cast<float>(dot16_q8_i32(w1, x1)), acc[t]);
        }
    }
#pragma unroll
    for (uint32_t t = 0u; t < 4u; ++t) {
        const float v = vjred::sum64_dpp(acc[t]);
        if (lane == 0u) s_w[t][wave] = v;
    }
    __syncthreads();
    if (tid < m_cur) {
        const float out = apply_epilogue(s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3], a.flags);
        float* dst = VJ_GLOBAL_PTR(float, a.y) + uint64_t(m_base + tid) * a.y_stride + r;
        if (a.flags & kGemvAdd) *dst += out;
        else *dst = out;
    }
}

// Four groups of four waves share activation pairs in LDS. Each thread
// keeps both weight vectors for TM tokens. Preserve the K partition, FMA
// order, wave tree and final four adds of m1_q8_4w.
template<uint32_t TM, uint32_t Stage = 2, bool Ahead = false, bool Full = false>
__device__ __forceinline__ void hc_down_tile(const GemvKA& a) {
    __shared__ uint4 q[Stage][512];
    __shared__ float d[Stage][256], partial[TM][16];
    const uint32_t t = threadIdx.x, wave = Q4_UNIFORM(t >> 6), lane = t & 63u;
    const uint32_t row = blockIdx.x * 4u + (wave >> 2), first = blockIdx.y * TM;
    const uint32_t c = (wave & 3u) * 128u + lane;
    const Srd sq = make_srd(VJ_GLOBAL_PTR(const void, a.wq), a.rows * 8192u);
    const Srd sd = make_srd(VJ_GLOBAL_PTR(const void, a.wd), a.rows * 512u);
    const Srd sx = make_srd(VJ_GLOBAL_PTR(const void, a.xq), a.M * a.x_stride);
    const Srd ss = make_srd(VJ_GLOBAL_PTR(const void, a.xd), a.M * (a.x_stride >> 3));
    const uint32_t r = row < a.rows ? row : 0u;
    const uint4 w0 = buf_ld<uint4, 3>(sq, c*16u, r*8192u);
    const uint4 w1 = buf_ld<uint4, 3>(sq, c*16u+1024u, r*8192u);
    const uint16_t s0 = buf_ld<uint16_t, 3>(sd, c & ~1u, r*512u);
    const uint16_t s1 = buf_ld<uint16_t, 3>(sd, (c & ~1u)+64u, r*512u);
    const uint32_t half = wave >> 3, col = t & 511u;
    // Issue two pairs together but keep only one pair live in LDS.
    uint4 tile[2]; float scales[2];
    // At most one extra pair for a check: request it before the first
    // staging barrier, but don't double the LDS footprint.
    uint4 next{};
    float next_d = 0.f;
    auto fetch_pair = [&](uint32_t m) {
        const uint32_t token = m + (m+half < a.M ? half : 0u);
        next = buf_ld<uint4>(sx, col*16u, token*a.x_stride);
        if (col < 256u) next_d = buf_ld<float>(ss, col*4u, token*(a.x_stride >> 3));
    };
    if constexpr (Ahead) {
        static_assert(Stage == 2 && TM == 8);
        fetch_pair(first);
    } else if (Stage == 2u && TM == 4u && first + 2u + half < a.M) {
        const uint32_t m = first + 2u + half;
        next = buf_ld<uint4>(sx, col*16u, m*a.x_stride);
        if (col < 256u) next_d = buf_ld<float>(ss, col*4u, m*(a.x_stride >> 3));
    }
    Q4_SCHED_BARRIER();
#pragma unroll (Full ? 4 : 1)
    for (uint32_t i = 0; i < TM && (Full || first+i < a.M); i += Stage) {
        const uint32_t m = first + i;
        if constexpr (Full) {
            static_assert(TM == 8 && Stage == 2 && !Ahead);
            if (!(i & 2u)) {
#pragma unroll
                for (uint32_t p = 0; p < 2; ++p) {
                    tile[p] = buf_ld<uint4>(sx, col*16u, (i+2*p+half)*a.x_stride);
                    if (col < 256u) scales[p] = buf_ld<float>(ss, col*4u, (i+2*p+half)*(a.x_stride >> 3));
                }
                Q4_SCHED_BARRIER();
            }
        }
#pragma unroll
        for (uint32_t p = 0; p < Stage; p += 2) {
            const uint32_t u = p + half;
            const uint32_t token = m + (m+u < a.M ? u : 0u);
            const bool prefetched = Ahead || (Stage == 2u && TM == 4u && i == 2u);
            const uint4 x = Full ? tile[(i/2)&1] : prefetched ? next : buf_ld<uint4>(sx, col*16u, token*a.x_stride);
            if (col < 256u) d[u][col] = Full ? scales[(i/2)&1] : prefetched ? next_d : buf_ld<float>(ss, col*4u, token*(a.x_stride >> 3));
            q[u][col] = x;
        }
        __syncthreads();
        // Request the next pair while this pair is read from LDS and
        // reduced. Keep just two rows in LDS, unlike the quad variant.
        if constexpr (Ahead) {
            if (i+2 < TM && m+2 < a.M) fetch_pair(m+2);
            Q4_SCHED_BARRIER();
        }
        float pair[Stage];
#pragma unroll
        for (uint32_t u = 0; u < Stage; ++u) {
            float v = fmaf(f16_bits_to_f32(s0)*d[u][c>>1], float(dot16_q8_i32(w0, q[u][c])), 0.f);
            pair[u] = fmaf(f16_bits_to_f32(s1)*d[u][(c>>1)+32u], float(dot16_q8_i32(w1, q[u][c+64u])), v);
        }
        vjred::sum<Stage>(pair, 64u, lane);
        if (lane < Stage) partial[i+lane][wave] = pair[0];
        __syncthreads();
    }
    const uint32_t u = t >> 2, j = (t & 3u) * 4u, out = blockIdx.x*4u + (t & 3u);
    if (u < TM && first+u < a.M && out < a.rows) {
        const float v = apply_epilogue(partial[u][j]+partial[u][j+1]+partial[u][j+2]+partial[u][j+3], a.flags);
        float* dst = VJ_GLOBAL_PTR(float, a.y) + (first+u)*a.y_stride + out;
        if (a.flags & kGemvAdd) *dst += v;
        else *dst = v;
    }
}

// Three activation rows fit below the 32 KiB LDS occupancy boundary.
// A second stage of two or three rows reuses the same weight registers.
template<uint32_t M>
__device__ __forceinline__ void down_triples(const GemvKA& a) {
    static_assert(M == 3 || M == 5 || M == 6);
    __shared__ uint4 q[3][512];
    __shared__ float d[3][256], partial[M][16];
    const uint32_t t = threadIdx.x, wave = Q4_UNIFORM(t>>6), lane = t&63u;
    const uint32_t row = blockIdx.x*4+(wave>>2), c = (wave&3)*128+lane;
    const Srd sq = make_srd(VJ_GLOBAL_PTR(const void,a.wq), a.rows*8192);
    const Srd sd = make_srd(VJ_GLOBAL_PTR(const void,a.wd), a.rows*512);
    const Srd sx = make_srd(VJ_GLOBAL_PTR(const void,a.xq), M*8192);
    const Srd ss = make_srd(VJ_GLOBAL_PTR(const void,a.xd), M*1024);
    const uint32_t r = row < a.rows ? row : 0;
    const uint4 w0 = buf_ld<uint4,3>(sq,c*16,r*8192);
    const uint4 w1 = buf_ld<uint4,3>(sq,c*16+1024,r*8192);
    const uint16_t s0 = buf_ld<uint16_t,3>(sd,c&~1u,r*512);
    const uint16_t s1 = buf_ld<uint16_t,3>(sd,(c&~1u)+64,r*512);
    auto stage = [&](auto base, auto count) {
        constexpr unsigned B = decltype(base)::value, N = decltype(count)::value;
        const uint32_t half = t>>9, col = t&511;
        const uint4 x = buf_ld<uint4>(sx,t*16,B*8192);
        uint4 z{};
        if constexpr (N == 3) if (t < 512) z = buf_ld<uint4>(sx,t*16,(B+2)*8192);
        if (t < N*256) d[t>>8][t&255] = buf_ld<float>(ss,t*4,B*1024);
        q[half][col] = x;
        if constexpr (N == 3) if (t < 512) q[2][col] = z;
        __syncthreads();
        float dot[4]{};
#pragma unroll
        for (uint32_t u = 0; u < N; ++u) {
            float v = fmaf(f16_bits_to_f32(s0)*d[u][c>>1],float(dot16_q8_i32(w0,q[u][c])),0.f);
            dot[u] = fmaf(f16_bits_to_f32(s1)*d[u][(c>>1)+32],float(dot16_q8_i32(w1,q[u][c+64])),v);
        }
        vjred::sum<N == 3 ? 4 : 2>(dot,64,lane);
        if (lane < N) partial[B+lane][wave] = dot[0];
        __syncthreads();
    };
    stage(std::integral_constant<unsigned,0>{},std::integral_constant<unsigned,3>{});
    if constexpr (M > 3) stage(std::integral_constant<unsigned,3>{},std::integral_constant<unsigned,M-3>{});
    const uint32_t u = t>>2, j = (t&3)*4, out = blockIdx.x*4+(t&3);
    if (u < M && out < a.rows) {
        const float v = apply_epilogue(partial[u][j]+partial[u][j+1]+partial[u][j+2]+partial[u][j+3],a.flags);
        float* dst = VJ_GLOBAL_PTR(float,a.y)+u*a.y_stride+out;
        if (a.flags & kGemvAdd) *dst += v;
        else *dst = v;
    }
}
extern "C" __global__ __launch_bounds__(1024) void vj_q4_down_three(const GemvKA a) { down_triples<3>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_down_five(const GemvKA a) { down_triples<5>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_down_six(const GemvKA a) { down_triples<6>(a); }

extern "C" __global__ __launch_bounds__(1024) void vj_q4_down_full8(const GemvKA a) {
    hc_down_tile<8, 2, false, true>(a);
}
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_down_ahead8(const GemvKA a) {
    hc_down_tile<8, 2, true>(a);
}

// Stage four rows per round, halving the number of group barriers.
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_down_quad8(const GemvKA a) {
    hc_down_tile<8, 4>(a);
}
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_down_tile8(const GemvKA a) {
    hc_down_tile<8>(a);
}
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_down_quad4(const GemvKA a) {
    hc_down_tile<4, 4>(a);
}
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_down_tile4(const GemvKA a) {
    hc_down_tile<4>(a);
}

extern "C" __global__ __launch_bounds__(256) void vj_q4_gemv_m1_q4(const GemvKA a) {
    gemv_m1_q4_body(VJ_GLOBAL_PTR(const void, a.wq), VJ_GLOBAL_PTR(const void, a.wd),
                    VJ_GLOBAL_PTR(const int8_t, a.xq), VJ_GLOBAL_PTR(const float, a.xd),
                    VJ_GLOBAL_PTR(const int32_t, a.xs),
                    VJ_GLOBAL_PTR(float, a.y), a.rows, a.cols, a.flags, blockIdx.x, a.rg);
}

extern "C" __global__ __launch_bounds__(256) void vj_q4_gemv_m8_q8(const GemvKA a) {
    gemv_batched_q8_body<8u>(VJ_GLOBAL_PTR(const void, a.wq), VJ_GLOBAL_PTR(const void, a.wd),
                             VJ_GLOBAL_PTR(const int8_t, a.xq), VJ_GLOBAL_PTR(const float, a.xd),
                             VJ_GLOBAL_PTR(float, a.y), a.rows, a.cols, a.M, a.x_stride, a.y_stride,
                             a.flags, blockIdx.x, a.rg, blockIdx.y * 8u);
}

// Prefill: each wave owns an output, each group shares a 16 x 1024
// activation tile across 16 outputs. One uint4 per thread, not four
// serial load/wait/store rounds. Keep the 16 accumulators statically
// indexed and the same lane and K order as gemv_batched_q8_body.
template<bool Set = false>
__device__ __forceinline__ void gemv_tile16(
    const void* wq, const void* wd, const int8_t* xq, const float* xd, float* y,
    uint32_t rows, uint32_t cols, uint32_t M, uint32_t xs, uint32_t ys,
    uint32_t flags, uint32_t wg) {
    __shared__ uint4 q[16][64];
    __shared__ float d[16][32];
    const uint32_t tid = threadIdx.x, lane = tid & 63u, wave = Q4_UNIFORM(tid >> 6);
    const uint32_t r = wg * 16u + wave, first = blockIdx.y * 16u;
    const uint32_t nb = cols >> 5, ds = xs >> 5;
    const Srd sq = make_srd(wq, rows * cols), sd = make_srd(wd, rows * nb * 2u);
    const Srd sx = make_srd(xq, M * xs), sc = make_srd(xd, M * ds * 4u);
    float acc[16]{};
    // QKV projections have exactly two stripes. Request the second weight
    // before waiting for the first tile, but keep only one tile in LDS.
    uint4 w_hi{};
    uint16_t scale_hi = 0;
    const bool paired = Set && cols == 2048u;
    if (paired && r < rows) {
        w_hi = buf_ld<uint4, 3>(sq, lane * 16u, r * 2048u + 1024u);
        scale_hi = buf_ld<uint16_t, 3>(sd, lane & ~1u, r * 128u + 64u);
    }
    auto stripe = [&](uint32_t k, bool high) {
        const uint32_t c = k + lane * 16u;
        const bool valid = c < cols && r < rows;
        const uint4 w = high ? w_hi : valid ? buf_ld<uint4, 3>(sq, lane * 16u, r * cols + k) : uint4{};
        const uint16_t scale = high ? scale_hi : valid ? buf_ld<uint16_t, 3>(sd, lane & ~1u, r * nb * 2u + (k >> 4)) : 0;
        const uint32_t m = first + wave;
        if (m < M && c < cols) q[wave][lane] = buf_ld<uint4>(sx, lane * 16u, m * xs + k);
        else q[wave][lane] = uint4{};
        // Two half-waves cover two scale rows; avoid reading the tail.
        if (tid < 512u) {
            const uint32_t a = tid >> 5, b = tid & 31u;
            d[a][b] = first+a < M && (k >> 5)+b < nb ? buf_ld<float>(sc, (a*ds+b)*4u, first*ds*4u + (k>>3)) : 0.f;
        }
        __syncthreads();
        if (valid) {
            const float ws = f16_bits_to_f32(scale);
#pragma unroll
            for (uint32_t t = 0; t < 16u; ++t) {
                acc[t] = fmaf(ws * d[t][lane >> 1], float(dot16_q8_i32(w, q[t][lane])), acc[t]);
                if (t & 1u) Q4_SCHED_BARRIER();
            }
        }
    };
    if (paired) {
        stripe(0u, false);
        __syncthreads();
        stripe(1024u, true);
    } else {
#pragma unroll 1
        for (uint32_t k = 0; k < cols; k += 1024u) {
            stripe(k, false);
            __syncthreads();
        }
    }
    if (r >= rows) return;
    vjred::sum<16u>(acc, 64u, lane);
    if (lane < 16u && first + lane < M) {
        float* dst = y + (first + lane)*ys + r;
        const float out = apply_epilogue(acc[0], flags);
        if (flags & kGemvAdd) *dst += out;
        else *dst = out;
    }
}

extern "C" __global__ __launch_bounds__(1024) void vj_q4_gemv_m16_q8(const GemvKA a) {
    gemv_tile16(VJ_GLOBAL_PTR(const void, a.wq), VJ_GLOBAL_PTR(const void, a.wd),
                VJ_GLOBAL_PTR(const int8_t, a.xq), VJ_GLOBAL_PTR(const float, a.xd),
                VJ_GLOBAL_PTR(float, a.y), a.rows, a.cols, a.M, a.x_stride, a.y_stride,
                a.flags, blockIdx.x);
}

extern "C" __global__ __launch_bounds__(256) void vj_q4_gemv_m4_q4(const GemvKA a) {
    gemv_batched_q4_body<4u>(VJ_GLOBAL_PTR(const void, a.wq), VJ_GLOBAL_PTR(const void, a.wd),
                             VJ_GLOBAL_PTR(const int8_t, a.xq), VJ_GLOBAL_PTR(const float, a.xd),
                             VJ_GLOBAL_PTR(const int32_t, a.xs),
                             VJ_GLOBAL_PTR(float, a.y), a.rows, a.cols, a.M, a.x_stride, a.y_stride,
                             a.flags, blockIdx.x, a.rg, blockIdx.y * 4u);
}

// Decode: one output per wave. Issue the two weight and activation
// stripes together, without staging x through a workgroup barrier.
template<bool Redirect, bool Eight>
__device__ __forceinline__ void q8_direct(const void* wq, const void* wd,
        const int8_t* xq, const float* xd, float* y, uint32_t rows,
        uint32_t cols, uint32_t flags, uint32_t wg) {
    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t wave = Q4_UNIFORM(threadIdx.x >> 6);
    const uint32_t r = 4u * wg + (Eight ? wave & 3u : wave);
    if (r >= rows) return;
    const Srd w = make_srd(wq, rows * cols), d = make_srd(wd, rows * (cols >> 4));
    const Srd x = make_srd(xq, cols), s = make_srd(xd, cols >> 3);
    const uint32_t wo = r * cols, ds = wo >> 4, c = lane << 4, b = lane & ~1u;
    const bool tail = c + 1024u < cols;
    const uint4 w0 = buf_ld<uint4, 3>(w, c, wo);
    const uint16_t d0 = buf_ld<uint16_t, 3>(d, b, ds);
    const uint4 x0 = buf_ld<uint4>(x, c, 0u);
    const float s0 = buf_ld<float>(s, b * 2u, 0u);
    // For a partial second stripe, redirect spare lanes to its first
    // block instead of masking each load. Still skip the second FMA.
    const uint32_t c1 = Redirect && !tail ? 0u : c, b1 = Redirect && !tail ? 0u : b;
    const bool load = Redirect ? cols > 1024u : tail;
    const uint4 w1 = load ? buf_ld<uint4, 3>(w, c1, wo + 1024u) : uint4{};
    const uint16_t d1 = load ? buf_ld<uint16_t, 3>(d, b1, ds + 64u) : 0u;
    const uint4 x1 = load ? buf_ld<uint4>(x, c1, 1024u) : uint4{};
    const float s1 = load ? buf_ld<float>(s, b1 * 2u, 128u) : 0.f;
    Q4_SCHED_BARRIER();
    float a = fmaf(f16_bits_to_f32(d0) * s0, float(dot16_q8_i32(w0, x0)), 0.f);
    if (tail) a = fmaf(f16_bits_to_f32(d1) * s1, float(dot16_q8_i32(w1, x1)), a);
    a = vjred::sum64_dpp(a);
    if (!lane) {
        const float out = apply_epilogue(a, flags);
        if (flags & kGemvAdd) y[r] += out;
        else y[r] = out;
    }
}

extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void vj_q4_out1_six(const GemvKA a) {
    q8_direct<true>(VJ_GLOBAL_PTR(const void, a.wq), VJ_GLOBAL_PTR(const void, a.wd),
                    VJ_GLOBAL_PTR(const int8_t, a.xq), VJ_GLOBAL_PTR(const float, a.xd),
                    VJ_GLOBAL_PTR(float, a.y), a.rows, a.cols, a.flags, blockIdx.x);
}
extern "C" __global__ __launch_bounds__(256) void vj_q4_out1_full(const GemvKA a) {
    q8_direct<true>(VJ_GLOBAL_PTR(const void, a.wq), VJ_GLOBAL_PTR(const void, a.wd),
                    VJ_GLOBAL_PTR(const int8_t, a.xq), VJ_GLOBAL_PTR(const float, a.xd),
                    VJ_GLOBAL_PTR(float, a.y), a.rows, a.cols, a.flags, blockIdx.x);
}

// One activation tile shared by four output waves. Load it first so
// LDS writes need not wait for the two cold weight stripes. All waves
// participate through the barrier, including a partial final group.
template<bool Send = false, class Matrix>
__device__ __forceinline__ void tile1_q8(const Matrix& seg, const int8_t* xq, const float* xd,
                                        uint32_t wg, uint32_t cols, ProducerCells cells = {}) {
    __shared__ float values[Send ? 16 : 1];
    __shared__ uint4 q[128];
    __shared__ float d[64];
    const uint32_t t = threadIdx.x, lane = t & 63u, wave = Q4_UNIFORM(t>>6);
    const uint32_t r = Send ? producer_row(wg,wave) : wg*4u + wave;
    const uint32_t row = r < seg.rows ? r : 0u;
    const Srd sq = make_srd(VJ_GLOBAL_PTR(const void, seg.wq), seg.rows * cols);
    const Srd sd = make_srd(VJ_GLOBAL_PTR(const void, seg.wd), seg.rows * (cols >> 4));
    uint4 x{};
    float scale = 0.f;
    if (t*16u < cols) x = buf_ld<uint4>(make_srd(xq, cols), t*16u);
    if (t*32u < cols) scale = xd[t];
    Q4_SCHED_BARRIER();
    const bool high = lane*16u+1024u < cols;
    const uint4 w0 = buf_ld<uint4, 3>(sq, lane*16u, row*cols);
    const uint16_t s0 = buf_ld<uint16_t, 3>(sd, lane & ~1u, row*(cols>>4));
    const uint4 w1 = high ? buf_ld<uint4, 3>(sq, lane*16u, row*cols+1024u) : uint4{};
    const uint16_t s1 = high ? buf_ld<uint16_t, 3>(sd, lane & ~1u, row*(cols>>4)+64u) : 0u;
    Q4_SCHED_BARRIER();
    if (t*16u < cols) q[t] = x;
    if (t*32u < cols) d[t] = scale;
    __syncthreads();
    if (!Send && r >= seg.rows) return;
    float v = fmaf(f16_bits_to_f32(s0)*d[lane>>1], float(dot16_q8_i32(w0, q[lane])), 0.f);
    if (high) v = fmaf(f16_bits_to_f32(s1)*d[(lane>>1)+32u], float(dot16_q8_i32(w1, q[lane+64u])), v);
    v = vjred::sum64_dpp(v);
    if (!lane) {
        const float y = apply_epilogue(v, seg.flags);
        float* dst = VJ_GLOBAL_PTR(float, seg.y) + r;
        if (seg.flags & kGemvAdd) *dst += y;
        else *dst = y;
        if constexpr (Send) values[wave] = y;
    }
    if constexpr (Send) {
        __syncthreads();
        send_cells(cells, values);
    }
}

extern "C" __global__ __launch_bounds__(1024) void vj_q4_send_out(const SendOutKA ka) {
    const auto& a = ka.gemv;
    tile1_q8<true>(a, VJ_GLOBAL_PTR(const int8_t,a.xq), VJ_GLOBAL_PTR(const float,a.xd), blockIdx.x, a.cols, ka.cells);
}

extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void vj_q4_out1_tile(const GemvKA a) {
    tile1_q8(a, VJ_GLOBAL_PTR(const int8_t, a.xq), VJ_GLOBAL_PTR(const float, a.xd), blockIdx.x, a.cols);
}

#ifdef Q4_EMU
inline void vj_q4_set1_tile(const GemvSetKA& args) {
    const auto* a = &args;
#else
extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void vj_q4_set1_tile(const GemvSetKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetKA*)__builtin_amdgcn_kernarg_segment_ptr();
#endif
    const uint32_t bx = blockIdx.x;
    uint32_t s = 0u, first = 0u;
    while (s + 1u < a->n_segs && bx >= a->seg[s].wg_end) first = a->seg[s++].wg_end;
    const GemvSeg seg = a->seg[s];
    tile1_q8(seg, VJ_GLOBAL_PTR(const int8_t, a->xq), VJ_GLOBAL_PTR(const float, a->xd), bx-first, 2048u);
}

// Merged sibling-projection entry points (read kernarg via constant AS4 pointer to avoid scratch copy!)
// Two independent four-wave groups per dispatch group. A boundary can
// fall between the halves, so choose the descriptor per wave. No LDS.
#ifdef Q4_EMU
inline void vj_q4_set1_eight(const GemvSetKA& args) {
    const auto* a = &args;
#else
extern "C" __global__ __launch_bounds__(512) void vj_q4_set1_eight(const GemvSetKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetKA*)__builtin_amdgcn_kernarg_segment_ptr();
#endif
    const uint32_t bx = blockIdx.x * 2u + Q4_UNIFORM(threadIdx.x >> 8);
    uint32_t s = 0u, first = 0u;
    while (s + 1u < a->n_segs && bx >= a->seg[s].wg_end) first = a->seg[s++].wg_end;
    const GemvSeg seg = a->seg[s];
    if (bx >= seg.wg_end) return;
    q8_direct<false, true>(VJ_GLOBAL_PTR(const void, seg.wq), VJ_GLOBAL_PTR(const void, seg.wd),
              VJ_GLOBAL_PTR(const int8_t, a->xq), VJ_GLOBAL_PTR(const float, a->xd),
              VJ_GLOBAL_PTR(float, seg.y), seg.rows, 2048u, seg.flags, bx - first);
}

#ifdef Q4_EMU
inline void vj_q4_gemv_set_m1_q8(const GemvSetKA& args) {
    const auto* a = &args;
#else
extern "C" __global__ __launch_bounds__(256) void vj_q4_gemv_set_m1_q8(const GemvSetKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetKA*)__builtin_amdgcn_kernarg_segment_ptr();
#endif
    const uint32_t bx = blockIdx.x;
    uint32_t s = 0u, first = 0u;
    while (s + 1u < a->n_segs && bx >= a->seg[s].wg_end) first = a->seg[s++].wg_end;
    const GemvSeg seg = a->seg[s];
    if (a->cols == 2048u && seg.rg == 1u) {
        q8_direct(VJ_GLOBAL_PTR(const void, seg.wq), VJ_GLOBAL_PTR(const void, seg.wd),
                  VJ_GLOBAL_PTR(const int8_t, a->xq), VJ_GLOBAL_PTR(const float, a->xd),
                  VJ_GLOBAL_PTR(float, seg.y), seg.rows, 2048u, seg.flags, bx - first);
        return;
    }
    gemv_m1_q8_body(VJ_GLOBAL_PTR(const void, seg.wq), VJ_GLOBAL_PTR(const void, seg.wd),
                    VJ_GLOBAL_PTR(const int8_t, a->xq), VJ_GLOBAL_PTR(const float, a->xd),
                    VJ_GLOBAL_PTR(float, seg.y), seg.rows, a->cols, seg.flags, bx - first, seg.rg);
}

#ifndef Q4_EMU
extern "C" __global__ __launch_bounds__(256) void vj_q4_gemv_set_m1_q4(const GemvSetKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetKA*)__builtin_amdgcn_kernarg_segment_ptr();
    const uint32_t bx = blockIdx.x;
    uint32_t s = 0u, first = 0u;
    while (s + 1u < a->n_segs && bx >= a->seg[s].wg_end) first = a->seg[s++].wg_end;
    const GemvSeg seg = a->seg[s];
    gemv_m1_q4_body(VJ_GLOBAL_PTR(const void, seg.wq), VJ_GLOBAL_PTR(const void, seg.wd),
                    VJ_GLOBAL_PTR(const int8_t, a->xq), VJ_GLOBAL_PTR(const float, a->xd),
                    VJ_GLOBAL_PTR(const int32_t, a->xs),
                    VJ_GLOBAL_PTR(float, seg.y), seg.rows, a->cols, seg.flags, bx - first, seg.rg);
}

#endif
// Each wave stages a token and computes one output. Stage both halves
// together to share the activation across four outputs. The first 1024
// columns always exist; TP output shards may have a short second stripe.
template<class Matrix>
__device__ __forceinline__ void tile4_q8(const Matrix& seg, const int8_t* xq, const float* xd,
                                        uint32_t xs, uint32_t M, uint32_t wg, uint32_t cols) {
    __shared__ uint4 q[4][128];
    __shared__ float d[4][64];
    const uint32_t lane = threadIdx.x & 63u, wave = Q4_UNIFORM(threadIdx.x >> 6);
    const uint32_t first = blockIdx.y * 4u, m = first + wave;
    const uint32_t r = wg * 4u + wave;
    const bool high = lane * 16u + 1024u < cols;
    const Srd sq = make_srd(VJ_GLOBAL_PTR(const void, seg.wq), seg.rows * cols);
    const Srd sd = make_srd(VJ_GLOBAL_PTR(const void, seg.wd), seg.rows * (cols >> 4));
    uint4 w0{}, w1{};
    uint16_t d0 = 0, d1 = 0;
    if (r < seg.rows) {
        w0 = buf_ld<uint4, 3>(sq, lane * 16u, r * cols);
        d0 = buf_ld<uint16_t, 3>(sd, lane & ~1u, r * (cols >> 4));
        if (high) {
            w1 = buf_ld<uint4, 3>(sq, lane * 16u, r * cols + 1024u);
            d1 = buf_ld<uint16_t, 3>(sd, lane & ~1u, r * (cols >> 4) + 64u);
        }
    }
    if (m < M) {
        const uint4* x = reinterpret_cast<const uint4*>(xq + m * xs);
        q[wave][lane] = x[lane];
        if (high) q[wave][lane + 64u] = x[lane + 64u];
        if (lane < (cols >> 5)) d[wave][lane] = xd[m * (xs >> 5) + lane];
    }
    __syncthreads();
    if (r >= seg.rows) return;
    float acc[4]{};
#pragma unroll
    for (uint32_t t = 0; t < 4u; ++t) {
        if (first + t < M) {
            acc[t] = fmaf(f16_bits_to_f32(d0) * d[t][lane >> 1], float(dot16_q8_i32(w0, q[t][lane])), 0.f);
            if (high) acc[t] = fmaf(f16_bits_to_f32(d1) * d[t][32u + (lane >> 1)], float(dot16_q8_i32(w1, q[t][64u + lane])), acc[t]);
            Q4_SCHED_BARRIER();
        }
    }
    vjred::sum<4>(acc, 64u, lane);
    if (lane < 4u && first + lane < M) {
        float* dst = VJ_GLOBAL_PTR(float, seg.y) + (first + lane) * seg.y_stride + r;
        const float out = apply_epilogue(acc[0], seg.flags);
        if (seg.flags & kGemvAdd) *dst += out;
        else *dst = out;
    }
}

extern "C" __global__ __launch_bounds__(256) void vj_q4_gemv_m4_q8(const GemvKA a) {
    if (a.rg == 1u && a.cols >= 1024u && a.cols <= 2048u) {
        tile4_q8(a, VJ_GLOBAL_PTR(const int8_t, a.xq), VJ_GLOBAL_PTR(const float, a.xd),
                 a.x_stride, a.M, blockIdx.x, a.cols);
        return;
    }
    gemv_m4_q8_body(VJ_GLOBAL_PTR(const void, a.wq), VJ_GLOBAL_PTR(const void, a.wd),
                    VJ_GLOBAL_PTR(const int8_t, a.xq), VJ_GLOBAL_PTR(const float, a.xd),
                    VJ_GLOBAL_PTR(float, a.y), a.rows, a.cols, a.M, a.x_stride, a.y_stride,
                    a.flags, blockIdx.x, a.rg, blockIdx.y * 4u);
}

#ifdef Q4_EMU
inline void vj_q4_gemv_set_m4_q8(const GemvSetKA& args) {
    const auto* a = &args;
#else
extern "C" __global__ __launch_bounds__(256) void vj_q4_gemv_set_m4_q8(const GemvSetKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetKA*)__builtin_amdgcn_kernarg_segment_ptr();
#endif
    const uint32_t bx = blockIdx.x;
    uint32_t s = 0u, first = 0u;
    while (s + 1u < a->n_segs && bx >= a->seg[s].wg_end) first = a->seg[s++].wg_end;
    const GemvSeg seg = a->seg[s];
    if (a->cols == 2048u && seg.rg == 1u) {
        tile4_q8(seg, VJ_GLOBAL_PTR(const int8_t, a->xq), VJ_GLOBAL_PTR(const float, a->xd),
                 a->x_stride, a->M, bx - first, 2048u);
        return;
    }
    gemv_m4_q8_body(VJ_GLOBAL_PTR(const void, seg.wq), VJ_GLOBAL_PTR(const void, seg.wd),
                    VJ_GLOBAL_PTR(const int8_t, a->xq), VJ_GLOBAL_PTR(const float, a->xd),
                    VJ_GLOBAL_PTR(float, seg.y), seg.rows, a->cols, a->M, a->x_stride, seg.y_stride,
                    seg.flags, bx - first, seg.rg, blockIdx.y * 4u);
}

// TM/2 waves per group. Each wave computes one output at a time and
// requests the next stripe (including across output rows) before the dot.
// Two tokens per wave keep a full tile in LDS without a second buffer.
template<uint32_t TM>
__device__ __forceinline__ void set_pipeline(const GemvSeg& seg, uint32_t wg, uint32_t passes,
                                             const int8_t* xq, const float* xd, uint32_t xs,
                                             uint32_t cols, uint32_t M) {
    __shared__ uint4 q[TM][64];
    __shared__ float d[TM][32];
    constexpr uint32_t waves = TM / 2u;
    const uint32_t tid = threadIdx.x, lane = tid & 63u, wave = Q4_UNIFORM(tid >> 6);
    const uint32_t first = blockIdx.y * TM, base = wg * passes * waves + wave;
    const Srd sq = make_srd(VJ_GLOBAL_PTR(const void, seg.wq), seg.rows * cols);
    const Srd sd = make_srd(VJ_GLOBAL_PTR(const void, seg.wd), seg.rows * (cols >> 4));
    const Srd sx = make_srd(xq, M * xs), sc = make_srd(xd, M * (xs >> 3));
    uint4 pending{};
    uint16_t scale = 0;
    auto fetch = [&](uint32_t r, uint32_t k) {
        if (r < seg.rows && k + lane * 16u < cols) {
            pending = buf_ld<uint4, 3>(sq, lane * 16u, r * cols + k);
            scale = buf_ld<uint16_t, 3>(sd, lane & ~1u, (r * cols + k) >> 4);
        }
    };
    fetch(base, 0u);
#pragma unroll 1
    for (uint32_t p = 0; p < passes; ++p) {
        const uint32_t r = base + p * waves;
        float acc[TM]{};
#pragma unroll 1
        for (uint32_t k = 0; k < cols; k += 1024u) {
            const uint4 w = pending;
            const float ws = f16_bits_to_f32(scale);
            const bool more = k + 1024u < cols;
            if (more || p + 1u < passes) fetch(more ? r : r + waves, more ? k + 1024u : 0u);
            const uint32_t c = k + lane * 16u;
#pragma unroll
            for (uint32_t u = wave; u < TM; u += waves) {
                const uint32_t m = first + u;
                q[u][lane] = m < M && c < cols ? buf_ld<uint4>(sx, lane * 16u, m * xs + k) : uint4{};
            }
            const uint32_t t = tid >> 5, b = tid & 31u;
            d[t][b] = first + t < M && k + b * 32u < cols
                      ? buf_ld<float>(sc, t * (xs >> 3) + b * 4u, (first * xs + k) >> 3) : 0.f;
            __syncthreads();
            if (r < seg.rows && c < cols) {
#pragma unroll
                for (uint32_t u = 0; u < TM; ++u) {
                    acc[u] = fmaf(ws * d[u][lane >> 1], float(dot16_q8_i32(w, q[u][lane])), acc[u]);
                    if (u & 1u) Q4_SCHED_BARRIER();
                }
            }
            if (more || p + 1u < passes) __syncthreads();
        }
        vjred::sum<TM>(acc, 64u, lane);
        if (r < seg.rows && lane < TM && first + lane < M) {
            float* dst = VJ_GLOBAL_PTR(float, seg.y) + (first + lane) * seg.y_stride + r;
            const float out = apply_epilogue(acc[0], seg.flags);
            if (seg.flags & kGemvAdd) *dst += out;
            else *dst = out;
        }
    }
}

#ifdef Q4_EMU
inline void vj_q4_gemv_set_m8_q8(const GemvSetKA& args) {
    const auto* a = &args;
#else
extern "C" __global__ __launch_bounds__(256) void vj_q4_gemv_set_m8_q8(const GemvSetKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetKA*)__builtin_amdgcn_kernarg_segment_ptr();
#endif
    const uint32_t bx = blockIdx.x;
    uint32_t s = 0u, first = 0u;
    while (s + 1u < a->n_segs && bx >= a->seg[s].wg_end) first = a->seg[s++].wg_end;
    const GemvSeg seg = a->seg[s];
    set_pipeline<8>(seg, bx - first, seg.rg, VJ_GLOBAL_PTR(const int8_t, a->xq),
                    VJ_GLOBAL_PTR(const float, a->xd), a->x_stride, a->cols, a->M);
}

// Two stripes together, one barrier. The output projection has a
// partial high stripe; the set projection has two complete stripes.
template<bool Full, uint32_t TM = 16>
__device__ __forceinline__ void pair16_body(const GemvSeg& seg, uint32_t wg, uint64_t xq, uint64_t xd,
                                           uint32_t M, uint32_t xs, uint32_t cols);

extern "C" __global__ __launch_bounds__(512) void vj_q4_out8_pair(const GemvKA a) {
    const GemvSeg seg{a.wq, a.wd, a.y, a.rows, a.y_stride, a.fmt, a.flags, 0, a.rg};
    pair16_body<false,8>(seg, blockIdx.x, a.xq, a.xd, a.M, a.x_stride, a.cols);
}

extern "C" __global__ __launch_bounds__(1024) void vj_q4_out16_pair(const GemvKA a) {
    const GemvSeg seg{a.wq, a.wd, a.y, a.rows, a.y_stride, a.fmt, a.flags, 0, a.rg};
    pair16_body<false>(seg, blockIdx.x, a.xq, a.xd, a.M, a.x_stride, a.cols);
}

#ifdef Q4_EMU
inline void vj_q4_set16_pair(const GemvSetKA& args) {
    const auto* a = &args;
#else
extern "C" __global__ __launch_bounds__(1024) void vj_q4_set16_pair(const GemvSetKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetKA*)__builtin_amdgcn_kernarg_segment_ptr();
#endif
    const uint32_t bx = blockIdx.x;
    uint32_t s = 0u, start = 0u;
    while (s + 1u < a->n_segs && bx >= a->seg[s].wg_end) start = a->seg[s++].wg_end;
    const GemvSeg seg = a->seg[s];
    pair16_body<true>(seg, bx-start, a->xq, a->xd, a->M, a->x_stride, 2048u);
}

// A 16-output wave team retains the weights but shares only eight
// activations at once: 18 KiB LDS instead of 36, and no empty octet
// of arithmetic when the last tile has eight or fewer tokens.
template<bool Full>
__device__ __forceinline__ void pair_octets(const GemvSeg& seg, uint32_t wg, uint64_t xq, uint64_t xd,
                                           uint32_t M, uint32_t xs, uint32_t cols) {
    __shared__ uint4 q[8][128];
    __shared__ float d[8][64];
    const uint32_t tid = threadIdx.x, wave = Q4_UNIFORM(tid>>6), lane = tid&63u;
    const uint32_t r = wg*16u+wave, first = blockIdx.y*16u, stride = cols>>4;
    const bool high = Full || 1024u+lane*16u < cols;
    const auto sw = make_srd(VJ_GLOBAL_PTR(const void,seg.wq),seg.rows*cols);
    const auto sd = make_srd(VJ_GLOBAL_PTR(const void,seg.wd),seg.rows*stride);
    const auto sx = make_srd(VJ_GLOBAL_PTR(const void,xq),M*xs);
    const auto sc = make_srd(VJ_GLOBAL_PTR(const void,xd),M*(xs>>3));
    const uint32_t row = r < seg.rows ? r : 0u;
    const uint4 w0 = buf_ld<uint4,3>(sw,lane*16u,row*cols);
    const uint4 w1 = high ? buf_ld<uint4,3>(sw,lane*16u,row*cols+1024u) : uint4{};
    const uint16_t lo = buf_ld<uint16_t,3>(sd,lane&~1u,row*stride);
    const uint16_t hi = high ? buf_ld<uint16_t,3>(sd,lane&~1u,row*stride+64u) : 0;
    Q4_SCHED_BARRIER();
#pragma unroll 1
    for (uint32_t t = first; t < first+16u && t < M; t += 8u) {
        const uint32_t u = wave>>1, c = tid&127u;
        const uint32_t m = t+u < M ? t+u : t;
        const uint4 x = Full || c*16u < cols ? buf_ld<uint4>(sx,c*16u,m*xs) : uint4{};
        const float scale = c < 64u && (Full || c*32u < cols) ? buf_ld<float>(sc,c*4u,m*(xs>>3)) : 0.f;
        if (t != first) __syncthreads();
        q[u][c] = x;
        if (c < 64u) d[u][c] = scale;
        __syncthreads();
        float dot[8];
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            dot[j] = fmaf(f16_bits_to_f32(lo)*d[j][lane>>1],float(dot16_q8_i32(w0,q[j][lane])),0.f);
            if (j&1) Q4_SCHED_BARRIER();
        }
        if (high) {
#pragma unroll
            for (uint32_t j = 0; j < 8; ++j) {
                dot[j] = fmaf(f16_bits_to_f32(hi)*d[j][32+(lane>>1)],float(dot16_q8_i32(w1,q[j][64+lane])),dot[j]);
                if (j&1) Q4_SCHED_BARRIER();
            }
        }
        vjred::sum<8>(dot,64u,lane);
        if (lane < 8 && t+lane < M && r < seg.rows) {
            float* dst = VJ_GLOBAL_PTR(float,seg.y)+(t+lane)*seg.y_stride+r;
            const float v = apply_epilogue(dot[0],seg.flags);
            if (seg.flags & kGemvAdd) *dst += v;
            else *dst = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(1024) void vj_q4_out_tail(const GemvKA a) {
    const GemvSeg seg{a.wq,a.wd,a.y,a.rows,a.y_stride,a.fmt,a.flags,0,a.rg};
    pair_octets<false>(seg, blockIdx.x, a.xq, a.xd, a.M, a.x_stride, a.cols);
}

#ifdef Q4_EMU
inline void vj_q4_set_tail(const GemvSetKA& args) {
    const auto* a = &args;
#else
extern "C" __global__ __launch_bounds__(1024) void vj_q4_set_tail(const GemvSetKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetKA*)__builtin_amdgcn_kernarg_segment_ptr();
#endif
    const uint32_t bx = blockIdx.x;
    uint32_t s = 0u, start = 0u;
    while (s + 1u < a->n_segs && bx >= a->seg[s].wg_end) start = a->seg[s++].wg_end;
    const GemvSeg seg = a->seg[s];
    pair_octets<true>(seg, bx-start, a->xq, a->xd, a->M, a->x_stride, 2048u);
}

// Many chats: W waves per group, two output rows per wave, weights loaded once for all M tokens.
// Every activation read from LDS serves two rows; at <= 40 registers and 18 KiB three groups of eight waves fit on a unit.
// Tokens arrive eight at a time and are summed four at a time: the tree of vjred::sum does not depend on N.
// Plain y = Wx only (flags 0).
#ifdef Q4_EMU
template<uint32_t O> inline float row_swap(float v, uint32_t) { return vjred::lane_xor<O>(v); }
#else
template<uint32_t O>
__device__ __forceinline__ float row_swap(float v, uint32_t lane) {
    // bound_ctrl set: with full masks no lane is out of range, and the move folds into the addition
    auto dpp = []<int C>(float x, std::integral_constant<int, C>) {
        return __builtin_bit_cast(float, __builtin_amdgcn_mov_dpp(__builtin_bit_cast(int, x), C, 0xF, 0xF, true));
    };
    if constexpr (O == 1u) return dpp(v, std::integral_constant<int, 0xB1>{});
    else if constexpr (O == 2u) return dpp(v, std::integral_constant<int, 0x4E>{});
    else if constexpr (O == 4u) return dpp(dpp(v, std::integral_constant<int, 0x1B>{}), std::integral_constant<int, vjred::kHalfMirror>{});
    else if constexpr (O == 8u) return dpp(dpp(v, std::integral_constant<int, vjred::kMirror>{}), std::integral_constant<int, vjred::kHalfMirror>{});
    else if constexpr (O == 16u) return __builtin_bit_cast(float, __builtin_amdgcn_ds_swizzle(__builtin_bit_cast(int, v), 0x401F));
    else return __builtin_bit_cast(float, __builtin_amdgcn_ds_bpermute(int((lane ^ 32u) << 2), __builtin_bit_cast(int, v)));
}
#endif
// Same tree and same bits as vjred::sum<8>(a, 64, lane).
__device__ __forceinline__ float row_sum8(float* a, uint32_t lane) {
    const bool o1 = lane & 1u, o2 = lane & 2u, o4 = lane & 4u;
#pragma unroll
    for (uint32_t j = 0; j < 4u; ++j) {
        const float keep = o1 ? a[2u*j+1u] : a[2u*j];
        a[j] = keep + row_swap<1u>(o1 ? a[2u*j] : a[2u*j+1u], lane);
    }
#pragma unroll
    for (uint32_t j = 0; j < 2u; ++j) {
        const float keep = o2 ? a[2u*j+1u] : a[2u*j];
        a[j] = keep + row_swap<2u>(o2 ? a[2u*j] : a[2u*j+1u], lane);
    }
    float v = (o4 ? a[1] : a[0]) + row_swap<4u>(o4 ? a[0] : a[1], lane);
    v += row_swap<8u>(v, lane);
    v += row_swap<16u>(v, lane);
    return v + row_swap<32u>(v, lane);
}

// f16 half `Hi` of bits, times s. A product rounds the same as fma(a, b, -0), and that instruction reads the half in place.
template<uint32_t Hi>
__device__ __forceinline__ float half_times(uint32_t bits, float s) {
#ifdef Q4_EMU
    return f16_bits_to_f32(uint16_t(bits >> (16u*Hi))) * s;
#else
    float v;
    if constexpr (Hi) asm("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "=v"(v) : "v"(bits), "v"(s));
    else asm("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel_hi:[1,0,0]" : "=v"(v) : "v"(bits), "v"(s));
    return v;
#endif
}
// Addresses that depend on the lane are worked out again where they are used instead of holding registers through the loop.
#ifdef Q4_EMU
#define Q4_FORGET(v) ((void)0)
#else
#define Q4_FORGET(v) asm("" : "+v"(v))
#endif

template<bool Full, uint32_t W>
__device__ __forceinline__ void row_pairs(const GemvSeg& seg, uint32_t wg, uint64_t xq, uint64_t xd,
                                         uint32_t M, uint32_t xs, uint32_t cols) {
    static_assert(W >= 8u && W <= 16u);
    __shared__ uint4 q[8][128];
    __shared__ float d[8][64];
    const uint32_t tid = threadIdx.x, wave = Q4_UNIFORM(tid>>6);
    uint32_t lane = tid&63u;
    const uint32_t r = wg*(2u*W)+wave*2u, stride = cols>>4;
    const bool high = Full || 1024u+lane*16u < cols;
    const auto sw = make_srd(VJ_GLOBAL_PTR(const void,seg.wq),seg.rows*cols);
    const auto sd = make_srd(VJ_GLOBAL_PTR(const void,seg.wd),seg.rows*stride);
    const auto sx = make_srd(VJ_GLOBAL_PTR(const void,xq),M*xs);
    const auto sc = make_srd(VJ_GLOBAL_PTR(const void,xd),M*(xs>>3));
    const uint32_t ra = r < seg.rows ? r : 0u, rb = r+1u < seg.rows ? r+1u : 0u;
    const uint4 a0 = buf_ld<uint4,3>(sw,lane*16u,ra*cols);
    const uint4 a1 = high ? buf_ld<uint4,3>(sw,lane*16u,ra*cols+1024u) : uint4{};
    const uint4 b0 = buf_ld<uint4,3>(sw,lane*16u,rb*cols);
    const uint4 b1 = high ? buf_ld<uint4,3>(sw,lane*16u,rb*cols+1024u) : uint4{};
    uint32_t sa = buf_ld<uint16_t,3>(sd,lane&~1u,ra*stride), sb = buf_ld<uint16_t,3>(sd,lane&~1u,rb*stride);
    const uint32_t ha = high ? buf_ld<uint16_t,3>(sd,lane&~1u,ra*stride+64u) : 0u;
    const uint32_t hb = high ? buf_ld<uint16_t,3>(sd,lane&~1u,rb*stride+64u) : 0u;
    Q4_SCHED_BARRIER();
    sa |= ha << 16; sb |= hb << 16;  // two scales per register
    Q4_SCHED_BARRIER();
#pragma unroll 1
    for (uint32_t t = 0; t < M; t += 8u) {
        Q4_FORGET(lane);
        if (t) __syncthreads();
        if (wave < 8u) {
            const uint32_t m = t+wave < M ? t+wave : t;
            const uint4 x0 = buf_ld<uint4>(sx,lane*16u,m*xs);
            const uint4 x1 = high ? buf_ld<uint4>(sx,lane*16u,m*xs+1024u) : uint4{};
            const float scale = Full || lane*32u < cols ? buf_ld<float>(sc,lane*4u,m*(xs>>3)) : 0.f;
            Q4_SCHED_BARRIER();
            q[wave][lane] = x0; q[wave][lane+64u] = x1; d[wave][lane] = scale;
        }
        __syncthreads();
#pragma unroll 1
        for (uint32_t h = 0; h < 8u && t+h < M; h += 4u) {
            Q4_FORGET(lane);
            float acc[8];
#pragma unroll
            for (uint32_t j = 0; j < 4u; ++j) {
                const uint4 x = q[h+j][lane];
                const float s = d[h+j][lane>>1];
                acc[j] = fmaf(half_times<0>(sa,s),float(dot16_q8_i32(a0,x)),0.f);
                acc[j+4u] = fmaf(half_times<0>(sb,s),float(dot16_q8_i32(b0,x)),0.f);
                Q4_SCHED_BARRIER();
            }
            if (high) {
#pragma unroll
                for (uint32_t j = 0; j < 4u; ++j) {
                    const uint4 x = q[h+j][64u+lane];
                    const float s = d[h+j][32u+(lane>>1)];
                    acc[j] = fmaf(half_times<1>(sa,s),float(dot16_q8_i32(a1,x)),acc[j]);
                    acc[j+4u] = fmaf(half_times<1>(sb,s),float(dot16_q8_i32(b1,x)),acc[j+4u]);
                    Q4_SCHED_BARRIER();
                }
            }
            Q4_FORGET(lane);
            const float v = row_sum8(acc,lane);
            const uint32_t tok = t+h+(lane&3u), row = r+(lane>>2);
            if (lane < 8u && tok < M && row < seg.rows)
                VJ_GLOBAL_PTR(float,seg.y)[tok*seg.y_stride+row] = v;
        }
    }
}

extern "C" __global__ __launch_bounds__(576) void vj_q4_out_rows(const GemvKA a) {
    const GemvSeg seg{a.wq,a.wd,a.y,a.rows,a.y_stride,a.fmt,a.flags,0,a.rg};
    row_pairs<false,9>(seg, blockIdx.x, a.xq, a.xd, a.M, a.x_stride, a.cols);
}

#ifdef Q4_EMU
inline void vj_q4_set_rows(const GemvSetKA& args) {
    const auto* a = &args;
#else
extern "C" __global__ __launch_bounds__(512) void vj_q4_set_rows(const GemvSetKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetKA*)__builtin_amdgcn_kernarg_segment_ptr();
#endif
    const uint32_t bx = blockIdx.x;
    uint32_t s = 0u, start = 0u;
    while (s + 1u < a->n_segs && bx >= a->seg[s].wg_end) start = a->seg[s++].wg_end;
    const GemvSeg seg = a->seg[s];
    row_pairs<true,8>(seg, bx-start, a->xq, a->xd, a->M, a->x_stride, 2048u);
}

// Use one eight-wave group per eight output rows, including short segments.
#ifdef Q4_EMU
inline void vj_q4_set8_pair(const GemvSetKA& args) {
    const auto* a = &args;
#else
extern "C" __global__ __launch_bounds__(512) void vj_q4_set8_pair(const GemvSetKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetKA*)__builtin_amdgcn_kernarg_segment_ptr();
#endif
    const uint32_t bx = blockIdx.x;
    uint32_t s = 0u, start = 0u;
    while (s + 1u < a->n_segs && bx >= a->seg[s].wg_end) start = a->seg[s++].wg_end;
    const GemvSeg seg = a->seg[s];
    pair16_body<true,8>(seg, bx-start, a->xq, a->xd, a->M, a->x_stride, 2048u);
}

// Keep the weights across one or two groups of eight tokens; sum<8> has the same tree as sum<16>.
template<bool Full, uint32_t TM>
__device__ __forceinline__ void pair16_body(const GemvSeg& seg, uint32_t wg, uint64_t xq, uint64_t xd,
                                           uint32_t M, uint32_t xs, uint32_t cols) {
    const uint32_t lane = threadIdx.x & 63u, wave = Q4_UNIFORM(threadIdx.x >> 6);
    const uint32_t r = wg*TM + wave, first = blockIdx.y*TM;
    const uint32_t m = first + wave, stride = cols >> 4;
    const bool high = Full || 1024u + lane*16u < cols;
    __shared__ uint4 q[TM][128];
    __shared__ float d[TM][64];
    const auto sx = make_srd(VJ_GLOBAL_PTR(const void, xq), M * xs);
    const auto sc = make_srd(VJ_GLOBAL_PTR(const void, xd), M * (xs >> 3));
    const auto sw = make_srd(VJ_GLOBAL_PTR(const void, seg.wq), seg.rows * cols);
    const auto sd = make_srd(VJ_GLOBAL_PTR(const void, seg.wd), seg.rows * stride);
    const uint4 x0 = m < M ? buf_ld<uint4>(sx, lane*16u, m*xs) : uint4{};
    const uint4 x1 = m < M && high ? buf_ld<uint4>(sx, lane*16u, m*xs+1024u) : uint4{};
    const float scale = m < M && (Full || lane*32u < cols) ? buf_ld<float>(sc, lane*4u, m*(xs>>3)) : 0.f;
    Q4_SCHED_BARRIER();
    const uint4 w0 = r < seg.rows ? buf_ld<uint4,3>(sw, lane*16u, r*cols) : uint4{};
    const uint4 w1 = r < seg.rows && high ? buf_ld<uint4,3>(sw, lane*16u, r*cols+1024u) : uint4{};
    const uint16_t lo = r < seg.rows ? buf_ld<uint16_t,3>(sd, lane&~1u, r*stride) : 0;
    const uint16_t hi = r < seg.rows && high ? buf_ld<uint16_t,3>(sd, lane&~1u, r*stride+64u) : 0;
    Q4_SCHED_BARRIER();
    q[wave][lane] = x0; q[wave][lane+64] = x1; d[wave][lane] = scale;
    __syncthreads();
    if (r >= seg.rows) return;
#pragma unroll 1
    for (uint32_t t = 0; t < TM; t += 8) {
        float acc[8];
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) {
            acc[j] = fmaf(f16_bits_to_f32(lo)*d[t+j][lane>>1], float(dot16_q8_i32(w0, q[t+j][lane])), 0.f);
            if (j&1) Q4_SCHED_BARRIER();
        }
        if (high) {
#pragma unroll
            for (uint32_t j = 0; j < 8; ++j) {
                acc[j] = fmaf(f16_bits_to_f32(hi)*d[t+j][32+(lane>>1)], float(dot16_q8_i32(w1, q[t+j][64+lane])), acc[j]);
                if (j&1) Q4_SCHED_BARRIER();
            }
        }
        vjred::sum<8>(acc, 64u, lane);
        if (lane < 8 && first+t+lane < M) {
            float* dst = VJ_GLOBAL_PTR(float, seg.y) + (first+t+lane)*seg.y_stride + r;
            const float out = apply_epilogue(acc[0], seg.flags);
            if (seg.flags & kGemvAdd) *dst += out;
            else *dst = out;
        }
    }
}

#ifdef Q4_EMU
inline void vj_q4_gemv_set_m16_q8(const GemvSetKA& args) {
    const auto* a = &args;
#else
extern "C" __global__ __launch_bounds__(1024) void vj_q4_gemv_set_m16_q8(const GemvSetKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetKA*)__builtin_amdgcn_kernarg_segment_ptr();
#endif
    const uint32_t bx = blockIdx.x;
    uint32_t s = 0u, first = 0u;
    while (s + 1u < a->n_segs && bx >= a->seg[s].wg_end) first = a->seg[s++].wg_end;
    const GemvSeg seg = a->seg[s];
    gemv_tile16<true>(VJ_GLOBAL_PTR(const void, seg.wq), VJ_GLOBAL_PTR(const void, seg.wd),
                VJ_GLOBAL_PTR(const int8_t, a->xq), VJ_GLOBAL_PTR(const float, a->xd),
                VJ_GLOBAL_PTR(float, seg.y), seg.rows, a->cols, a->M, a->x_stride, seg.y_stride,
                seg.flags, bx - first);
}

#ifndef Q4_EMU
extern "C" __global__ __launch_bounds__(256) void vj_q4_gemv_set_m4_q4(const GemvSetKA) {
    const auto* a = (const __attribute__((address_space(4))) GemvSetKA*)__builtin_amdgcn_kernarg_segment_ptr();
    const uint32_t bx = blockIdx.x;
    uint32_t s = 0u, first = 0u;
    while (s + 1u < a->n_segs && bx >= a->seg[s].wg_end) first = a->seg[s++].wg_end;
    const GemvSeg seg = a->seg[s];
    gemv_batched_q4_body<4u>(VJ_GLOBAL_PTR(const void, seg.wq), VJ_GLOBAL_PTR(const void, seg.wd),
                             VJ_GLOBAL_PTR(const int8_t, a->xq), VJ_GLOBAL_PTR(const float, a->xd),
                             VJ_GLOBAL_PTR(const int32_t, a->xs),
                             VJ_GLOBAL_PTR(float, seg.y), seg.rows, a->cols, a->M, a->x_stride, seg.y_stride,
                             seg.flags, bx - first, seg.rg, blockIdx.y * 4u);
}
#endif
