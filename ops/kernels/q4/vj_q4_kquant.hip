// SPDX-License-Identifier: AGPL-3.0-only
// Lossless native K-quant (Q4_K, Q5_K, Q6_K) & BF16 kernels for unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL.
// All K-quants use aligned dwordx4 loads + bit-interleaved high bits + v_dot4_i32_i8 (zero v_mul_lo_u32!).
#include "ops/kernels/q4/q4_dev.hiph"

using namespace vegajet::q4;

namespace {

// Unpack half2(d, neg_m) or half2(d0, d1) stored in uint32_t.
__device__ __forceinline__ float lo_f16(uint32_t dm) { return f16_bits_to_f32(uint16_t(dm & 0xFFFFu)); }
__device__ __forceinline__ float hi_f16(uint32_t dm) { return f16_bits_to_f32(uint16_t(dm >> 16)); }

// Compute 32-elem K-quant contribution:
//   Q4K: d * xd * dot32_u4 + neg_m * xd * xs_sum32
//   Q5K: d * xd * dot32_u5 + neg_m * xd * xs_sum32
//   Q6K: d0 * xd * dot16_q6(lo) + d1 * xd * dot16_q6(hi)
template <uint32_t Fmt>
__device__ __forceinline__ float dot32_kquant(
    const uint4& wp, uint32_t wh0, uint32_t wh1, uint32_t dm,
    const uint4& x0, const uint4& x1, float xd, int32_t packed_xs) {
    if constexpr (Fmt == kWFmtQ4K) {
        const int32_t dot = dot32_u4_i32(wp, x0, x1);
        const float d = lo_f16(dm) * xd;
        const float nm = hi_f16(dm) * xd;
        return fmaf(d, static_cast<float>(dot), nm * static_cast<float>(xs_sum32(packed_xs)));
    } else if constexpr (Fmt == kWFmtQ5K) {
        const int32_t dot = dot32_u5_i32(wp, wh0, x0, x1);
        const float d = lo_f16(dm) * xd;
        const float nm = hi_f16(dm) * xd;
        return fmaf(d, static_cast<float>(dot), nm * static_cast<float>(xs_sum32(packed_xs)));
    } else {
        // kWFmtQ6K: two 16-elem sub-blocks with separate scales d0, d1
        const int32_t d_lo = dot16_q6_i32(wp.x, wp.y, wh0, x0, xs_lo16(packed_xs));
        const int32_t d_hi = dot16_q6_i32(wp.z, wp.w, wh1, x1, xs_hi16(packed_xs));
        return fmaf(lo_f16(dm) * xd, static_cast<float>(d_lo),
                    (hi_f16(dm) * xd) * static_cast<float>(d_hi));
    }
}

}  // namespace

// 1. Exact BF16 GEMV/batched GEMV for tiny BF16 dense matrices (ple_key/value, indexer q/k_proj).
// Grid: (ceil(rows / (4*rg)), M), block: 256 threads (1 row per wave64).
extern "C" __global__ __launch_bounds__(256) void vj_q4_gemv_bf16(const GemvKKA a) {
    __shared__ float4 s_x[512]; // 2048 floats = 8 KB (cols <= 2048 for all BF16 tensors)
    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t m = blockIdx.y;
    if (m >= a.M) return;

    const float4* x4 = reinterpret_cast<const float4*>(VJ_GLOBAL_PTR(const float, a.xq) + uint64_t(m) * a.x_stride);
    const uint32_t n4 = a.cols >> 2;
    for (uint32_t i = tid; i < n4; i += 256u) s_x[i] = x4[i];
    __syncthreads();

    const Srd sw = make_srd(VJ_GLOBAL_PTR(const void, a.wq), a.rows * a.cols * 2u);
    const uint32_t row0 = blockIdx.x * (a.rg << 2) + wave;
    const uint32_t n_iters = a.cols >> 9; // cols / 512 (each iter: 64 lanes x 8 bf16 = 512 elems)

#pragma unroll 1
    for (uint32_t it = 0u; it < a.rg; ++it) {
        const uint32_t r = row0 + (it << 2);
        if (r >= a.rows) continue;
        float acc = 0.0f;
        auto stripe = [&](uint32_t t, uint4 w8) {
            const uint32_t blk = t * 64u + lane;
            const float4 xa = s_x[blk << 1];
            const float4 xb = s_x[(blk << 1) | 1u];
            Q4_SCHED_BARRIER();
            acc = fmaf(bf16_bits_to_f32(uint16_t(w8.x & 0xFFFFu)), xa.x, acc);
            acc = fmaf(bf16_bits_to_f32(uint16_t(w8.x >> 16)),     xa.y, acc);
            acc = fmaf(bf16_bits_to_f32(uint16_t(w8.y & 0xFFFFu)), xa.z, acc);
            acc = fmaf(bf16_bits_to_f32(uint16_t(w8.y >> 16)),     xa.w, acc);
            acc = fmaf(bf16_bits_to_f32(uint16_t(w8.z & 0xFFFFu)), xb.x, acc);
            acc = fmaf(bf16_bits_to_f32(uint16_t(w8.z >> 16)),     xb.y, acc);
            acc = fmaf(bf16_bits_to_f32(uint16_t(w8.w & 0xFFFFu)), xb.z, acc);
            acc = fmaf(bf16_bits_to_f32(uint16_t(w8.w >> 16)),     xb.w, acc);
        };
        // Request the whole K=2048 row before waiting on any stripe.
        if (n_iters == 4u) {
            uint4 w[4];
#pragma unroll
            for (uint32_t t = 0; t < 4u; ++t)
                w[t] = buf_ld<uint4, 3>(sw, lane << 4, r * 4096u + t * 1024u);
            Q4_SCHED_BARRIER();
#pragma unroll
            for (uint32_t t = 0; t < 4u; ++t) stripe(t, w[t]);
        } else {
#pragma unroll 1
            for (uint32_t t = 0; t < n_iters; ++t)
                stripe(t, buf_ld<uint4, 3>(sw, (t * 64u + lane) << 4, r * (a.cols * 2u)));
        }
        acc = vjred::sum64_dpp(acc);
        if (lane == 0u) {
            const float out = apply_epilogue(acc, a.flags);
            float* dst = VJ_GLOBAL_PTR(float, a.y) + uint64_t(m) * a.y_stride + r;
            if (a.flags & kGemvAdd) *dst += out;
            else *dst = out;
        }
    }
}

// 1b. Batched TM=4 BF16 GEMV (streams BF16 weights ONCE across up to 4 rows for multi-chat & prefill!).
// Eight output waves share a tile. One activation vector per thread,
// with the BF16 weight request issued before the staging barrier.
extern "C" __global__ __launch_bounds__(512) void vj_q4_gemv_bf16_m4(const GemvKKA a) {
    __shared__ float4 s_x[4u * 128u]; // 4 rows x 512 floats = 8 KB LDS
    const uint32_t m_base = blockIdx.y * 4u;
    const uint32_t m_rem = m_base < a.M ? (a.M - m_base) : 0u;
    const uint32_t m_cur = m_rem < 4u ? m_rem : 4u;
    if (m_cur == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    const Srd sw = make_srd(VJ_GLOBAL_PTR(const void, a.wq), a.rows * a.cols * 2u);
    const float* x_base = VJ_GLOBAL_PTR(const float, a.xq) + uint64_t(m_base) * a.x_stride;
    const uint32_t row0 = blockIdx.x * (a.rg << 3) + wave;
    const uint32_t n_iters = a.cols >> 9;

#pragma unroll 1
    for (uint32_t it = 0u; it < a.rg; ++it) {
        const uint32_t r = row0 + (it << 3);
        const bool in = r < a.rows;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (uint32_t t = 0u; t < n_iters; ++t) {
            const uint4 w8 = in ? buf_ld<uint4, 3>(sw, lane << 4, r * (a.cols * 2u) + t * 1024u) : uint4{};
            const uint32_t row_t = tid >> 7;
            if (row_t < m_cur)
                s_x[tid] = reinterpret_cast<const float4*>(x_base + uint64_t(row_t) * a.x_stride + t * 512u)[tid & 127u];
            __syncthreads();
            if (in) {
#pragma unroll
                for (uint32_t rm = 0u; rm < 4u; ++rm) {
                    const uint32_t tc = rm < m_cur ? rm : 0u;
                    const float4 xa = s_x[tc * 128u + (lane << 1)];
                    const float4 xb = s_x[tc * 128u + ((lane << 1) | 1u)];
                    acc[rm] = fmaf(bf16_bits_to_f32(uint16_t(w8.x & 0xFFFFu)), xa.x, acc[rm]);
                    acc[rm] = fmaf(bf16_bits_to_f32(uint16_t(w8.x >> 16)),     xa.y, acc[rm]);
                    acc[rm] = fmaf(bf16_bits_to_f32(uint16_t(w8.y & 0xFFFFu)), xa.z, acc[rm]);
                    acc[rm] = fmaf(bf16_bits_to_f32(uint16_t(w8.y >> 16)),     xa.w, acc[rm]);
                    acc[rm] = fmaf(bf16_bits_to_f32(uint16_t(w8.z & 0xFFFFu)), xb.x, acc[rm]);
                    acc[rm] = fmaf(bf16_bits_to_f32(uint16_t(w8.z >> 16)),     xb.y, acc[rm]);
                    acc[rm] = fmaf(bf16_bits_to_f32(uint16_t(w8.w & 0xFFFFu)), xb.z, acc[rm]);
                    acc[rm] = fmaf(bf16_bits_to_f32(uint16_t(w8.w >> 16)),     xb.w, acc[rm]);
                    Q4_SCHED_BARRIER();
                }
            }
            __syncthreads();
        }
        if (in) {
            vjred::sum<4u>(acc, 64u, lane);
            if (lane < m_cur) {
                const float out = apply_epilogue(acc[0], a.flags);
                float* dst = VJ_GLOBAL_PTR(float, a.y) + uint64_t(m_base + lane) * a.y_stride + r;
                if (a.flags & kGemvAdd) *dst += out;
                else *dst = out;
            }
        }
    }
}

// 2. Native Q5_K GEMV (for MTP layer's Q5_K dense matrices: eh_proj, attn_q/k/v/o, hc_down_inject).
// Grid: (ceil(rows / (4*rg)), M), block: 256 threads.
extern "C" __global__ __launch_bounds__(256) void vj_q4_gemv_q5k(const GemvKKA a) {
    __shared__ uint4 s_xq[128];
    __shared__ float s_xd[64];
    __shared__ int32_t s_xs[64];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t m = blockIdx.y;
    if (m >= a.M) return;

    const uint32_t nb = a.cols >> 5;
    const uint32_t nb_stride = a.x_stride >> 5;
    const uint32_t wq_rb = a.cols >> 1;
    const uint32_t wh_rb = a.cols >> 3;
    const uint32_t wd_rb = nb << 2;

    const Srd swq = make_srd(VJ_GLOBAL_PTR(const void, a.wq), a.rows * wq_rb);
    const Srd swh = make_srd(VJ_GLOBAL_PTR(const void, a.wh), a.rows * wh_rb);
    const Srd swd = make_srd(VJ_GLOBAL_PTR(const void, a.wd), a.rows * wd_rb);
    const Srd sxq = make_srd(VJ_GLOBAL_PTR(const int8_t, a.xq) + uint64_t(m) * a.x_stride, a.cols);
    const Srd sxd = make_srd(VJ_GLOBAL_PTR(const float, a.xd) + uint64_t(m) * nb_stride, nb << 2);
    const Srd sxs = make_srd(VJ_GLOBAL_PTR(const int32_t, a.xs) + uint64_t(m) * nb_stride, nb << 2);

    const uint32_t row0 = blockIdx.x * (a.rg << 2) + wave;

#pragma unroll 1
    for (uint32_t it = 0u; it < a.rg; ++it) {
        const uint32_t r = row0 + (it << 2);
        const bool in = r < a.rows;
        float acc = 0.0f;
#pragma unroll 1
        for (uint32_t k0 = 0u; k0 < a.cols; k0 += 2048u) {
            const uint32_t len = (a.cols - k0) < 2048u ? (a.cols - k0) : 2048u;
            const uint32_t n16 = len >> 4;
            const uint32_t n32 = len >> 5;
            if (tid < n16) s_xq[tid] = buf_ld<uint4>(sxq, tid << 4, k0);
            if (tid < n32) {
                s_xd[tid] = buf_ld<float>(sxd, tid << 2, (k0 >> 5) << 2);
                s_xs[tid] = buf_ld<int32_t>(sxs, tid << 2, (k0 >> 5) << 2);
            }
            __syncthreads();
            if (in && lane < n32) {
                const uint4 wp = buf_ld<uint4, 3>(swq, lane << 4, r * wq_rb + (k0 >> 1));
                const uint32_t wh = buf_ld<uint32_t, 3>(swh, lane << 2, r * wh_rb + (k0 >> 3));
                const uint32_t dm = buf_ld<uint32_t, 3>(swd, lane << 2, r * wd_rb + ((k0 >> 5) << 2));
                const uint4 x0 = s_xq[lane << 1];
                const uint4 x1 = s_xq[(lane << 1) | 1u];
                Q4_SCHED_BARRIER();
                acc += dot32_kquant<kWFmtQ5K>(wp, wh, 0u, dm, x0, x1, s_xd[lane], s_xs[lane]);
            }
            __syncthreads();
        }
        acc = vjred::sum64_dpp(acc);
        if (in && lane == 0u) {
            const float out = apply_epilogue(acc, a.flags);
            float* dst = VJ_GLOBAL_PTR(float, a.y) + uint64_t(m) * a.y_stride + r;
            if (a.flags & kGemvAdd) *dst += out;
            else *dst = out;
        }
    }
}

// 2b. Batched TM=4 Q5_K GEMV (streams Q5_K weights ONCE across up to 4 rows for MTP prefill & multi-row refresh!).
// Grid: (ceil(rows / (4*rg)), ceil(M / 4)), block: 256 threads.
extern "C" __global__ __launch_bounds__(256) void vj_q4_gemv_q5k_m4(const GemvKKA a) {
    __shared__ uint4 s_xq[4u * 128u];
    __shared__ float s_xd[4u * 64u];
    __shared__ int32_t s_xs[4u * 64u];

    const uint32_t m_base = blockIdx.y * 4u;
    const uint32_t m_rem = m_base < a.M ? (a.M - m_base) : 0u;
    const uint32_t m_cur = m_rem < 4u ? m_rem : 4u;
    if (m_cur == 0u) return;

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;

    const uint32_t nb = a.cols >> 5;
    const uint32_t nb_stride = a.x_stride >> 5;
    const uint32_t wq_rb = a.cols >> 1;
    const uint32_t wh_rb = a.cols >> 3;
    const uint32_t wd_rb = nb << 2;

    const Srd swq = make_srd(VJ_GLOBAL_PTR(const void, a.wq), a.rows * wq_rb);
    const Srd swh = make_srd(VJ_GLOBAL_PTR(const void, a.wh), a.rows * wh_rb);
    const Srd swd = make_srd(VJ_GLOBAL_PTR(const void, a.wd), a.rows * wd_rb);
    const Srd sxq = make_srd(VJ_GLOBAL_PTR(const int8_t, a.xq) + uint64_t(m_base) * a.x_stride, m_cur * a.x_stride);
    const Srd sxd = make_srd(VJ_GLOBAL_PTR(const float, a.xd) + uint64_t(m_base) * nb_stride, m_cur * (nb_stride << 2));
    const Srd sxs = make_srd(VJ_GLOBAL_PTR(const int32_t, a.xs) + uint64_t(m_base) * nb_stride, m_cur * (nb_stride << 2));

    const uint32_t row0 = blockIdx.x * (a.rg << 2) + wave;

#pragma unroll 1
    for (uint32_t it = 0u; it < a.rg; ++it) {
        const uint32_t r = row0 + (it << 2);
        const bool in = r < a.rows;
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (uint32_t k0 = 0u; k0 < a.cols; k0 += 2048u) {
            const uint32_t len = (a.cols - k0) < 2048u ? (a.cols - k0) : 2048u;
            const uint32_t n16 = len >> 4;
            const uint32_t n32 = len >> 5;
            for (uint32_t i = tid; i < (m_cur << 7); i += 256u) {
                const uint32_t c = i & 127u;
                if (c < n16) s_xq[i] = buf_ld<uint4>(sxq, (i >> 7) * a.x_stride + (c << 4), k0);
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
                const uint4 wp = buf_ld<uint4, 3>(swq, lane << 4, r * wq_rb + (k0 >> 1));
                const uint32_t wh = buf_ld<uint32_t, 3>(swh, lane << 2, r * wh_rb + (k0 >> 3));
                const uint32_t dm = buf_ld<uint32_t, 3>(swd, lane << 2, r * wd_rb + ((k0 >> 5) << 2));
                Q4_SCHED_BARRIER();
#pragma unroll 1
                for (uint32_t t = 0u; t < 4u; ++t) {
                    const uint32_t tc = t < m_cur ? t : 0u;
                    const uint4 x0 = s_xq[tc * 128u + (lane << 1)];
                    const uint4 x1 = s_xq[tc * 128u + ((lane << 1) | 1u)];
                    acc[t] += dot32_kquant<kWFmtQ5K>(wp, wh, 0u, dm, x0, x1, s_xd[tc * 64u + lane], s_xs[tc * 64u + lane]);
                    Q4_SCHED_BARRIER();
                }
            }
            __syncthreads();
        }
        if (in) {
            vjred::sum<4u>(acc, 64u, lane);
            if (lane < m_cur) {
                const float out = apply_epilogue(acc[0], a.flags);
                float* dst = VJ_GLOBAL_PTR(float, a.y) + uint64_t(m_base + lane) * a.y_stride + r;
                if (a.flags & kGemvAdd) *dst += out;
                else *dst = out;
            }
        }
    }
}

// 3. Fused HC down epilogue + HC Up Mix for Q5_K (used by MTP block's 3 HC sites).
// Grid: (64, M), block: 256 threads.
extern "C" __global__ __launch_bounds__(256) void vj_q4_hc_up_mix_q5k(const HcUpMixKKA a) {
    __shared__ uint4 s_loq[16];
    __shared__ float s_lod[8];
    __shared__ int32_t s_los[8];
    __shared__ float s_mix[32];

    const uint32_t tid = threadIdx.x;
    const uint32_t wg = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (wg >= 64u || m >= a.M) return;

    const float* raw = VJ_GLOBAL_PTR(const float, a.raw) + uint64_t(m) * a.raw_stride;
    const uint32_t hwave = tid >> 5;
    const uint32_t hlane = tid & 31u;
    quant32_halfwave(silu_dev(raw[tid] * 0.25f), reinterpret_cast<int8_t*>(s_loq) + tid,
                     hlane == 0u ? &s_lod[hwave] : nullptr, hlane == 0u ? &s_los[hwave] : nullptr);
    if (wg == 0u && a.inject && tid < kHc) {
        VJ_GLOBAL_PTR(float, a.inject)[uint64_t(m) * kHc + tid] = 2.0f * sigmoid_dev(raw[kHcLr + tid] * 0.25f);
    }
    __syncthreads();

    const uint32_t local_j = tid >> 3;
    const uint32_t g = tid & 7u;
    const uint32_t j = wg * 32u + local_j;

    const Srd swq = make_srd(VJ_GLOBAL_PTR(const void, a.wq), kHcDim * 128u);
    const Srd swh = make_srd(VJ_GLOBAL_PTR(const void, a.wh), kHcDim * 32u);
    const Srd swd = make_srd(VJ_GLOBAL_PTR(const void, a.wd), kHcDim * 32u);
    const float* xn = VJ_GLOBAL_PTR(const float, a.xn) + uint64_t(m) * kHcDim;

    const uint4 x0 = s_loq[g << 1];
    const uint4 x1 = s_loq[(g << 1) | 1u];
    const float xd = s_lod[g];
    const int32_t xs = s_los[g];

    float sum_streams = 0.0f;
#pragma unroll 1
    for (uint32_t s = 0u; s < kHc; ++s) {
        const uint32_t r = s * kD + j;
        const uint4 wp = buf_ld<uint4, 3>(swq, g << 4, r * 128u);
        const uint32_t wh = buf_ld<uint32_t, 3>(swh, g << 2, r * 32u);
        const uint32_t dm = buf_ld<uint32_t, 3>(swd, g << 2, r * 32u);
        Q4_SCHED_BARRIER();
        const float gate_part = dot32_kquant<kWFmtQ5K>(wp, wh, 0u, dm, x0, x1, xd, xs);
        const float gate_val = vjred::sum8_dpp(gate_part);
        if (g == 0u) sum_streams = fmaf(xn[r], sigmoid_dev(gate_val), sum_streams);
    }
    if (g == 0u) s_mix[local_j] = sum_streams * 0.25f;
    __syncthreads();

    if (tid < 64u) {
        const bool active = tid < 32u;
        const float v = active ? s_mix[tid] : 0.0f;
        const uint32_t out_j = wg * 32u + (tid & 31u);
        if (active && a.out_f32) VJ_GLOBAL_PTR(float, a.out_f32)[uint64_t(m) * kD + out_j] = v;
        int8_t* oxq = VJ_GLOBAL_PTR(int8_t, a.out_xq) + uint64_t(m) * kD;
        float* oxd = VJ_GLOBAL_PTR(float, a.out_xd) + uint64_t(m) * 64u;
        int32_t* oxs = VJ_GLOBAL_PTR(int32_t, a.out_xs) + uint64_t(m) * 64u;
        quant32_halfwave(v, active ? &oxq[out_j] : nullptr, tid == 0u ? &oxd[wg] : nullptr, tid == 0u ? &oxs[wg] : nullptr);
    }
}

// Two four-wave teams handle two streams each. Put both sets of Q5_K
// planes in flight before quantization; combine in original stream order.
extern "C" __global__ __launch_bounds__(512) void vj_q4_draft_mix(const HcUpMixKKA a) {
    __shared__ uint4 q[16];
    __shared__ float d[8], gate[4][32];
    __shared__ int32_t sums[8];
    const uint32_t t = threadIdx.x, wg = blockIdx.x, m = blockIdx.y;
    const uint32_t s = t >> 8, j = (t & 255) >> 3, g = t & 7;
    const uint32_t out = wg*32 + j;
    const float* raw = VJ_GLOBAL_PTR(const float, a.raw) + m*a.raw_stride;
    const float v = t < 256 ? raw[t] : 0.f;
    const Srd lo = make_srd(VJ_GLOBAL_PTR(const void, a.wq), kHcDim*128);
    const Srd hi = make_srd(VJ_GLOBAL_PTR(const void, a.wh), kHcDim*32);
    const Srd dm = make_srd(VJ_GLOBAL_PTR(const void, a.wd), kHcDim*32);
    uint4 w[2]; uint32_t h[2], meta[2];
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t b = ((s+2*i)*kD+out)*8+g;
        w[i] = buf_ld<uint4,3>(lo,b*16);
        h[i] = buf_ld<uint32_t,3>(hi,b*4);
        meta[i] = buf_ld<uint32_t,3>(dm,b*4);
    }
    Q4_SCHED_BARRIER();
    if (t < 256) quant32_halfwave(silu_dev(v*.25f), reinterpret_cast<int8_t*>(q)+t,
        (t&31) ? nullptr : d+t/32, (t&31) ? nullptr : sums+t/32);
    if (!wg && a.inject && t < kHc)
        VJ_GLOBAL_PTR(float, a.inject)[m*kHc+t] = 2.f*sigmoid_dev(raw[kHcLr+t]*.25f);
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const float part = dot32_kquant<kWFmtQ5K>(w[i],h[i],0,meta[i],q[2*g],q[2*g+1],d[g],sums[g]);
        const float z = vjred::sum8_dpp(part);
        if (!g) gate[s+2*i][j] = sigmoid_dev(z);
    }
    __syncthreads();
    if (t < 64) {
        const uint32_t col = wg*32+(t&31), at = m*kD+col;
        const float* x = VJ_GLOBAL_PTR(const float, a.xn) + m*kHcDim + col;
        float mixed = 0.f;
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) mixed = fmaf(x[i*kD],gate[i][t&31],mixed);
        mixed *= .25f;
        if (t < 32 && a.out_f32) VJ_GLOBAL_PTR(float, a.out_f32)[at] = mixed;
        quant32_halfwave(mixed, t < 32 ? VJ_GLOBAL_PTR(int8_t,a.out_xq)+at : nullptr,
            t ? nullptr : VJ_GLOBAL_PTR(float,a.out_xd)+at/32,
            t ? nullptr : VJ_GLOBAL_PTR(int32_t,a.out_xs)+at/32);
    }
}

// 4. Native K-Quant MoE + Shared GateUp + SiLU(gate)*up + Q8/xs Quantize!
// Grid: (ff / 32, 9 * M), block: 256 threads.
template <uint32_t ExpFmt, uint32_t ShFmt>
__device__ __forceinline__ void moe_up_k_impl(const MoeUpKKA& a) {
    __shared__ uint4 s_xq[128];
    __shared__ float s_xd[64];
    __shared__ int32_t s_xs[64];
    __shared__ float s_h[32];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t grp = blockIdx.x;
    const uint32_t by = blockIdx.y;
    const uint32_t m = by / 9u;
    const uint32_t slot = by - m * 9u;
    if (m >= a.M || grp * 32u >= a.ff) return;

    const int8_t* xq = VJ_GLOBAL_PTR(const int8_t, a.xq) + uint64_t(m) * kD;
    const float* xd = VJ_GLOBAL_PTR(const float, a.xd) + uint64_t(m) * 64u;
    const int32_t* xs = VJ_GLOBAL_PTR(const int32_t, a.xs) + uint64_t(m) * 64u;
    if (tid < 128u) s_xq[tid] = reinterpret_cast<const uint4*>(xq)[tid];
    if (tid < 64u) { s_xd[tid] = xd[tid]; s_xs[tid] = xs[tid]; }
    __syncthreads();

    const bool is_shared = (slot == 8u);
    const uint32_t mat_rows = 2u * a.ff;
    const uint4 x0 = s_xq[lane << 1];
    const uint4 x1 = s_xq[(lane << 1) | 1u];
    const float xd_l = s_xd[lane];
    const int32_t xs_l = s_xs[lane];

    if (!is_shared) {
        const uint32_t e = VJ_GLOBAL_PTR(const uint32_t, a.top_idx)[uint64_t(m) * kTopK + slot];
        const uint64_t q_bytes = uint64_t(mat_rows) * 1024u;
        const uint64_t h_bytes = uint64_t(mat_rows) * 256u;
        const uint64_t d_bytes = uint64_t(mat_rows) * 256u;
        const Srd swq = make_srd(VJ_GLOBAL_PTR(const uint8_t, a.exp_wq) + uint64_t(e) * q_bytes, uint32_t(q_bytes));
        const Srd swd = make_srd(VJ_GLOBAL_PTR(const uint8_t, a.exp_wd) + uint64_t(e) * d_bytes, uint32_t(d_bytes));
        const Srd swh = ExpFmt == kWFmtQ5K
                            ? make_srd(VJ_GLOBAL_PTR(const uint8_t, a.exp_wh) + uint64_t(e) * h_bytes, uint32_t(h_bytes))
                            : swd;
#pragma unroll 1
        for (uint32_t it = 0u; it < 8u; ++it) {
            const uint32_t loc = (it << 2) + wave;
            const uint32_t r_g = grp * 32u + loc;
            const uint32_t r_u = a.ff + r_g;
            const uint4 wg = buf_ld<uint4, 3>(swq, lane << 4, r_g * 1024u);
            const uint32_t dmg = buf_ld<uint32_t, 3>(swd, lane << 2, r_g * 256u);
            const uint32_t whg = ExpFmt == kWFmtQ5K ? buf_ld<uint32_t, 3>(swh, lane << 2, r_g * 256u) : 0u;
            Q4_SCHED_BARRIER();
            float g_acc = dot32_kquant<ExpFmt>(wg, whg, 0u, dmg, x0, x1, xd_l, xs_l);
            Q4_SCHED_BARRIER();
            const uint4 wu = buf_ld<uint4, 3>(swq, lane << 4, r_u * 1024u);
            const uint32_t dmu = buf_ld<uint32_t, 3>(swd, lane << 2, r_u * 256u);
            const uint32_t whu = ExpFmt == kWFmtQ5K ? buf_ld<uint32_t, 3>(swh, lane << 2, r_u * 256u) : 0u;
            Q4_SCHED_BARRIER();
            float u_acc = dot32_kquant<ExpFmt>(wu, whu, 0u, dmu, x0, x1, xd_l, xs_l);
            g_acc = vjred::sum64_dpp(g_acc);
            u_acc = vjred::sum64_dpp(u_acc);
            if (lane == 0u) s_h[loc] = silu_dev(g_acc) * u_acc;
        }
    } else {
        if constexpr (ShFmt == kWFmtQ8) {
            const Srd swq = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wq), mat_rows * 2048u);
            const Srd swd = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wd), mat_rows * 128u);
#pragma unroll 1
            for (uint32_t it = 0u; it < 8u; ++it) {
                const uint32_t loc = (it << 2) + wave;
                const uint32_t r_g = grp * 32u + loc;
                const uint32_t r_u = a.ff + r_g;
                const uint4 wg0 = buf_ld<uint4, 3>(swq, lane << 5, r_g * 2048u);
                const uint4 wg1 = buf_ld<uint4, 3>(swq, (lane << 5) + 16u, r_g * 2048u);
                const uint16_t dg = buf_ld<uint16_t, 3>(swd, lane << 1, r_g * 128u);
                Q4_SCHED_BARRIER();
                float g_acc = (f16_bits_to_f32(dg) * xd_l) * static_cast<float>(dot16_q8_i32(wg0, x0) + dot16_q8_i32(wg1, x1));
                Q4_SCHED_BARRIER();
                const uint4 wu0 = buf_ld<uint4, 3>(swq, lane << 5, r_u * 2048u);
                const uint4 wu1 = buf_ld<uint4, 3>(swq, (lane << 5) + 16u, r_u * 2048u);
                const uint16_t du = buf_ld<uint16_t, 3>(swd, lane << 1, r_u * 128u);
                Q4_SCHED_BARRIER();
                float u_acc = (f16_bits_to_f32(du) * xd_l) * static_cast<float>(dot16_q8_i32(wu0, x0) + dot16_q8_i32(wu1, x1));
                g_acc = vjred::sum64_dpp(g_acc);
                u_acc = vjred::sum64_dpp(u_acc);
                if (lane == 0u) s_h[loc] = silu_dev(g_acc) * u_acc;
            }
        } else {
            // kWFmtQ5K shared expert (MTP block)
            const Srd swq = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wq), mat_rows * 1024u);
            const Srd swh = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wh), mat_rows * 256u);
            const Srd swd = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wd), mat_rows * 256u);
#pragma unroll 1
            for (uint32_t it = 0u; it < 8u; ++it) {
                const uint32_t loc = (it << 2) + wave;
                const uint32_t r_g = grp * 32u + loc;
                const uint32_t r_u = a.ff + r_g;
                const uint4 wg = buf_ld<uint4, 3>(swq, lane << 4, r_g * 1024u);
                const uint32_t whg = buf_ld<uint32_t, 3>(swh, lane << 2, r_g * 256u);
                const uint32_t dmg = buf_ld<uint32_t, 3>(swd, lane << 2, r_g * 256u);
                Q4_SCHED_BARRIER();
                float g_acc = dot32_kquant<kWFmtQ5K>(wg, whg, 0u, dmg, x0, x1, xd_l, xs_l);
                Q4_SCHED_BARRIER();
                const uint4 wu = buf_ld<uint4, 3>(swq, lane << 4, r_u * 1024u);
                const uint32_t whu = buf_ld<uint32_t, 3>(swh, lane << 2, r_u * 256u);
                const uint32_t dmu = buf_ld<uint32_t, 3>(swd, lane << 2, r_u * 256u);
                Q4_SCHED_BARRIER();
                float u_acc = dot32_kquant<kWFmtQ5K>(wu, whu, 0u, dmu, x0, x1, xd_l, xs_l);
                g_acc = vjred::sum64_dpp(g_acc);
                u_acc = vjred::sum64_dpp(u_acc);
                if (lane == 0u) s_h[loc] = silu_dev(g_acc) * u_acc;
            }
        }
    }
    __syncthreads();

    if (tid < 64u) {
        const bool active = tid < 32u;
        const uint64_t slot_off = (uint64_t(m) * 9u + slot) * a.ff;
        const uint64_t grp_off = (slot_off >> 5) + grp;
        quant32_halfwave(active ? s_h[tid] : 0.0f,
                         active ? (VJ_GLOBAL_PTR(int8_t, a.h_xq) + slot_off + grp * 32u + tid) : nullptr,
                         tid == 0u ? (VJ_GLOBAL_PTR(float, a.h_xd) + grp_off) : nullptr,
                         tid == 0u ? (VJ_GLOBAL_PTR(int32_t, a.h_xs) + grp_off) : nullptr);
    }
}

// 4b. HIGH-OCCUPANCY M=1 Native K-Quant MoE + Shared GateUp (4x more WGs on TP=3: 216 WGs vs 54!).
// Grid: (ff / 8, 9), block: 256 threads. Issues gate + up loads back-to-back before first wait,
// writes tiny L2-hot float h_f32[9, ff] into a.h_xq (quantized in LDS inside moe_down_f32_*!).
template <uint32_t ExpFmt, uint32_t ShFmt, bool Wide = false, bool SharedFirst = false, bool Pack = false>
__device__ __forceinline__ void moe_up_hiocc_impl(const MoeUpKKA& a) {
    __shared__ uint4 s_xq[128];
    __shared__ float s_xd[64];
    __shared__ int32_t s_xs[64];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t blk8 = blockIdx.x;
    // The shared expert has wider Q8 planes but no routing dependency.
    // Put it at the front of the grid, preserving the logical slot order.
    const uint32_t slot = SharedFirst ? (blockIdx.y ? blockIdx.y - 1u : 8u) : blockIdx.y;
    if (blk8 * (Pack ? 32u : 8u) >= a.ff || slot >= 9u) return;
    // Eight waves consume the same tile in one pass. Fetch the expert
    // index independently of the activation and its staging barrier.
    constexpr uint32_t passes = Wide && !Pack ? 1u : 2u;
    static_assert(!Pack || (Wide && ShFmt == kWFmtQ8));
    __shared__ float hidden[Pack ? 32 : 1];
    const uint32_t id = Wide && slot < 8u ? VJ_GLOBAL_PTR(const uint32_t, a.top_idx)[slot] : 0u;

    const int8_t* xq = VJ_GLOBAL_PTR(const int8_t, a.xq);
    const float* xd = VJ_GLOBAL_PTR(const float, a.xd);
    const int32_t* xs = VJ_GLOBAL_PTR(const int32_t, a.xs);
    if (tid < 128u) s_xq[tid] = reinterpret_cast<const uint4*>(xq)[tid];
    if (tid < 64u) { s_xd[tid] = xd[tid]; s_xs[tid] = xs[tid]; }
    __syncthreads();

    const uint32_t mat_rows = 2u * a.ff;
    const uint4 x0 = s_xq[lane << 1];
    const uint4 x1 = s_xq[(lane << 1) | 1u];
    const float xd_l = s_xd[lane];
    const int32_t xs_l = s_xs[lane];
    float* h_out = Pack ? nullptr : VJ_GLOBAL_PTR(float, a.h_xq) + uint64_t(slot) * a.ff;

    if (slot < 8u) {
        const uint32_t e = Wide ? id : VJ_GLOBAL_PTR(const uint32_t, a.top_idx)[slot];
        const uint64_t q_bytes = uint64_t(mat_rows) * 1024u;
        const uint64_t h_bytes = uint64_t(mat_rows) * 256u;
        const uint64_t d_bytes = uint64_t(mat_rows) * 256u;
        const Srd swq = make_srd(VJ_GLOBAL_PTR(const uint8_t, a.exp_wq) + uint64_t(e) * q_bytes, uint32_t(q_bytes));
        const Srd swd = make_srd(VJ_GLOBAL_PTR(const uint8_t, a.exp_wd) + uint64_t(e) * d_bytes, uint32_t(d_bytes));
        const Srd swh = ExpFmt == kWFmtQ5K
                            ? make_srd(VJ_GLOBAL_PTR(const uint8_t, a.exp_wh) + uint64_t(e) * h_bytes, uint32_t(h_bytes))
                            : swd;
#pragma unroll 1
        for (uint32_t it = 0u; it < passes; ++it) {
            const uint32_t r_g = Pack ? blk8*32u + it*16u + wave : blk8*8u + it*4u + wave;
            const uint32_t r_u = a.ff + r_g;
            // Issue BOTH gate AND up loads back-to-back before first wait!
            const uint4 wg = buf_ld<uint4, 3>(swq, lane << 4, r_g * 1024u);
            const uint32_t dmg = buf_ld<uint32_t, 3>(swd, lane << 2, r_g * 256u);
            const uint32_t whg = ExpFmt == kWFmtQ5K ? buf_ld<uint32_t, 3>(swh, lane << 2, r_g * 256u) : 0u;
            const uint4 wu = buf_ld<uint4, 3>(swq, lane << 4, r_u * 1024u);
            const uint32_t dmu = buf_ld<uint32_t, 3>(swd, lane << 2, r_u * 256u);
            const uint32_t whu = ExpFmt == kWFmtQ5K ? buf_ld<uint32_t, 3>(swh, lane << 2, r_u * 256u) : 0u;
            Q4_SCHED_BARRIER();
            float g_acc = dot32_kquant<ExpFmt>(wg, whg, 0u, dmg, x0, x1, xd_l, xs_l);
            float u_acc = dot32_kquant<ExpFmt>(wu, whu, 0u, dmu, x0, x1, xd_l, xs_l);
            g_acc = vjred::sum64_dpp(g_acc);
            u_acc = vjred::sum64_dpp(u_acc);
            if (!lane) {
                if constexpr (Pack) hidden[it*16u+wave] = silu_dev(g_acc)*u_acc;
                else h_out[r_g] = silu_dev(g_acc)*u_acc;
            }
        }
    } else {
        if constexpr (ShFmt == kWFmtQ8) {
            const Srd swq = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wq), mat_rows * 2048u);
            const Srd swd = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wd), mat_rows * 128u);
#pragma unroll 1
            for (uint32_t it = 0u; it < passes; ++it) {
                const uint32_t r_g = Pack ? blk8*32u + it*16u + wave : blk8*8u + it*4u + wave;
                const uint32_t r_u = a.ff + r_g;
                const uint4 wg0 = buf_ld<uint4, 3>(swq, lane << 5, r_g * 2048u);
                const uint4 wg1 = buf_ld<uint4, 3>(swq, (lane << 5) + 16u, r_g * 2048u);
                const uint16_t dg = buf_ld<uint16_t, 3>(swd, lane << 1, r_g * 128u);
                Q4_SCHED_BARRIER();
                float g_acc = (f16_bits_to_f32(dg) * xd_l) * static_cast<float>(dot16_q8_i32(wg0, x0) + dot16_q8_i32(wg1, x1));
                Q4_SCHED_BARRIER();
                const uint4 wu0 = buf_ld<uint4, 3>(swq, lane << 5, r_u * 2048u);
                const uint4 wu1 = buf_ld<uint4, 3>(swq, (lane << 5) + 16u, r_u * 2048u);
                const uint16_t du = buf_ld<uint16_t, 3>(swd, lane << 1, r_u * 128u);
                Q4_SCHED_BARRIER();
                float u_acc = (f16_bits_to_f32(du) * xd_l) * static_cast<float>(dot16_q8_i32(wu0, x0) + dot16_q8_i32(wu1, x1));
                g_acc = vjred::sum64_dpp(g_acc);
                u_acc = vjred::sum64_dpp(u_acc);
                if (!lane) {
                    if constexpr (Pack) hidden[it*16u+wave] = silu_dev(g_acc)*u_acc;
                    else h_out[r_g] = silu_dev(g_acc)*u_acc;
                }
            }
        } else {
            const Srd swq = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wq), mat_rows * 1024u);
            const Srd swh = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wh), mat_rows * 256u);
            const Srd swd = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wd), mat_rows * 256u);
#pragma unroll 1
            for (uint32_t it = 0u; it < passes; ++it) {
                const uint32_t r_g = blk8 * 8u + (it << 2) + wave;
                const uint32_t r_u = a.ff + r_g;
                const uint4 wg = buf_ld<uint4, 3>(swq, lane << 4, r_g * 1024u);
                const uint32_t whg = buf_ld<uint32_t, 3>(swh, lane << 2, r_g * 256u);
                const uint32_t dmg = buf_ld<uint32_t, 3>(swd, lane << 2, r_g * 256u);
                const uint4 wu = buf_ld<uint4, 3>(swq, lane << 4, r_u * 1024u);
                const uint32_t whu = buf_ld<uint32_t, 3>(swh, lane << 2, r_u * 256u);
                const uint32_t dmu = buf_ld<uint32_t, 3>(swd, lane << 2, r_u * 256u);
                Q4_SCHED_BARRIER();
                float g_acc = dot32_kquant<kWFmtQ5K>(wg, whg, 0u, dmg, x0, x1, xd_l, xs_l);
                float u_acc = dot32_kquant<kWFmtQ5K>(wu, whu, 0u, dmu, x0, x1, xd_l, xs_l);
                g_acc = vjred::sum64_dpp(g_acc);
                u_acc = vjred::sum64_dpp(u_acc);
                if (lane == 0u) h_out[r_g] = silu_dev(g_acc) * u_acc;
            }
        }
    }
    if constexpr (Pack) {
        // Each group owns one complete quantization block: two passes
        // of sixteen waves, one shared maximum and one packed store.
        __syncthreads();
        if (tid < 64) {
            const uint32_t b = slot*(a.ff>>5)+blk8;
            quant32_halfwave(hidden[tid&31u], tid < 32 ? VJ_GLOBAL_PTR(int8_t,a.h_xq)+b*32u+tid : nullptr,
                             tid ? nullptr : VJ_GLOBAL_PTR(float,a.h_xd)+b,
                             tid ? nullptr : VJ_GLOBAL_PTR(int32_t,a.h_xs)+b);
        }
    }
}

// Two rows per wave. Request both routed gate/up pairs before waiting
// on the first. The shared Q8 rows are wider: issue both gates together,
// then both up rows, so only two whole Q8 rows are live at once.
template<uint32_t Fmt>
__device__ __forceinline__ void pack_ahead(const MoeUpKKA& a) {
    __shared__ float hidden[32];
    const uint32_t t = threadIdx.x, wave = Q4_UNIFORM(t>>6), lane = t&63u;
    const uint32_t slot = blockIdx.y, group = blockIdx.x, row = group*32u+wave;
    const uint32_t e = slot < 8 ? VJ_GLOBAL_PTR(const uint32_t,a.top_idx)[slot] : 0u;
    const auto x = make_srd(VJ_GLOBAL_PTR(const void,a.xq),kD);
    const uint4 x0 = buf_ld<uint4>(x,lane*32), x1 = buf_ld<uint4>(x,lane*32+16);
    const float d = buf_ld<float>(make_srd(VJ_GLOBAL_PTR(const void,a.xd),256),lane*4);
    const int32_t sums = buf_ld<int32_t>(make_srd(VJ_GLOBAL_PTR(const void,a.xs),256),lane*4);
    if (slot < 8) {
        const uint32_t n = a.ff*2;
        const auto sq = make_srd(VJ_GLOBAL_PTR(const uint8_t,a.exp_wq)+e*n*1024u,n*1024u);
        const auto sd = make_srd(VJ_GLOBAL_PTR(const uint8_t,a.exp_wd)+e*n*256u,n*256u);
        const auto sh = Fmt == kWFmtQ5K ? make_srd(VJ_GLOBAL_PTR(const uint8_t,a.exp_wh)+e*n*256u,n*256u) : sd;
        uint4 w[4]; uint32_t dm[4], hi[4];
#pragma unroll
        for (uint32_t j = 0; j < 4; ++j) {
            const uint32_t r = row+(j>>1)*16u+(j&1u)*a.ff;
            w[j] = buf_ld<uint4,3>(sq,lane*16u,r*1024u);
            dm[j] = buf_ld<uint32_t,3>(sd,lane*4u,r*256u);
            hi[j] = Fmt == kWFmtQ5K ? buf_ld<uint32_t,3>(sh,lane*4u,r*256u) : 0;
        }
        Q4_SCHED_BARRIER();
#pragma unroll
        for (uint32_t j = 0; j < 4; j += 2) {
            float g;
            if constexpr (Fmt == kWFmtQ5K) {
                // Limit unpack lifetimes while the other three rows are live.
                int32_t acc = 0;
#pragma unroll
                for (uint32_t i = 0; i < 8; ++i) {
                    const uint32_t l = i < 2 ? w[j].x : i < 4 ? w[j].y : i < 6 ? w[j].z : w[j].w;
                    const uint32_t h = (hi[j] >> i) & 0x01010101u;
                    const uint4 x = i < 4 ? x0 : x1;
                    const uint32_t v = (i&3u) == 0 ? x.x : (i&3u) == 1 ? x.y : (i&3u) == 2 ? x.z : x.w;
                    acc = sdot4(((l >> ((i&1)*4)) & 0x0f0f0f0fu) | (h<<4),v,acc);
                    Q4_SCHED_BARRIER();
                }
                g = fmaf(lo_f16(dm[j])*d,float(acc),(hi_f16(dm[j])*d)*float(xs_sum32(sums)));
            } else g = dot32_kquant<Fmt>(w[j],hi[j],0,dm[j],x0,x1,d,sums);
            const float gate = vjred::sum64_dpp(g);
            Q4_SCHED_BARRIER();
            const float u = dot32_kquant<Fmt>(w[j+1],hi[j+1],0,dm[j+1],x0,x1,d,sums);
            const float up = vjred::sum64_dpp(u);
            if (!lane) hidden[wave+j*8] = silu_dev(gate)*up;
            Q4_SCHED_BARRIER();
        }
    } else {
        const auto sq = make_srd(VJ_GLOBAL_PTR(const void,a.sh_wq),a.ff*4096u);
        const auto sd = make_srd(VJ_GLOBAL_PTR(const void,a.sh_wd),a.ff*256u);
        float gate[2];
#pragma unroll
        for (uint32_t p = 0; p < 2; ++p) {
            uint4 lo[2], hi[2]; uint16_t scale[2];
#pragma unroll
            for (uint32_t j = 0; j < 2; ++j) {
                const uint32_t r = row+j*16u+p*a.ff;
                lo[j] = buf_ld<uint4,3>(sq,lane*32u,r*2048u);
                hi[j] = buf_ld<uint4,3>(sq,lane*32u+16u,r*2048u);
                scale[j] = buf_ld<uint16_t,3>(sd,lane*2u,r*128u);
            }
            Q4_SCHED_BARRIER();
#pragma unroll
            for (uint32_t j = 0; j < 2; ++j) {
                const float v = (f16_bits_to_f32(scale[j])*d)*float(dot16_q8_i32(lo[j],x0)+dot16_q8_i32(hi[j],x1));
                const float z = vjred::sum64_dpp(v);
                if (!p) gate[j] = silu_dev(z);
                else if (!lane) hidden[wave+j*16] = gate[j]*z;
            }
            Q4_SCHED_BARRIER();
        }
    }
    __syncthreads();
    if (t < 64) {
        const uint32_t b = slot*(a.ff>>5)+group;
        quant32_halfwave(hidden[t&31u], t < 32 ? VJ_GLOBAL_PTR(int8_t,a.h_xq)+b*32u+t : nullptr,
                         t ? nullptr : VJ_GLOBAL_PTR(float,a.h_xd)+b,
                         t ? nullptr : VJ_GLOBAL_PTR(int32_t,a.h_xs)+b);
    }
}
extern "C" __global__ __launch_bounds__(1024) void vj_q4_pack_ahead_q4k(const MoeUpKKA a) { pack_ahead<kWFmtQ4K>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_pack_ahead_q5k(const MoeUpKKA a) { pack_ahead<kWFmtQ5K>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_pack_up_q4k(const MoeUpKKA a) { moe_up_hiocc_impl<kWFmtQ4K,kWFmtQ8,true,false,true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_pack_up_q5k(const MoeUpKKA a) { moe_up_hiocc_impl<kWFmtQ5K,kWFmtQ8,true,false,true>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_q4k_q8(const MoeUpKKA a) { moe_up_k_impl<kWFmtQ4K, kWFmtQ8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_q5k_q8(const MoeUpKKA a) { moe_up_k_impl<kWFmtQ5K, kWFmtQ8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_q5k_q5k(const MoeUpKKA a) { moe_up_k_impl<kWFmtQ5K, kWFmtQ5K>(a); }
extern "C" __global__ __launch_bounds__(512) void vj_q4_up_first_q4k(const MoeUpKKA a) { moe_up_hiocc_impl<kWFmtQ4K, kWFmtQ8, true, true>(a); }
extern "C" __global__ __launch_bounds__(512) void vj_q4_up_first_q5k(const MoeUpKKA a) { moe_up_hiocc_impl<kWFmtQ5K, kWFmtQ8, true, true>(a); }
extern "C" __global__ __launch_bounds__(512) void vj_q4_up_wide_q4k(const MoeUpKKA a) { moe_up_hiocc_impl<kWFmtQ4K, kWFmtQ8, true>(a); }
extern "C" __global__ __launch_bounds__(512) void vj_q4_up_wide_q5k(const MoeUpKKA a) { moe_up_hiocc_impl<kWFmtQ5K, kWFmtQ8, true>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_hiocc_q4k_q8(const MoeUpKKA a) { moe_up_hiocc_impl<kWFmtQ4K, kWFmtQ8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_hiocc_q5k_q8(const MoeUpKKA a) { moe_up_hiocc_impl<kWFmtQ5K, kWFmtQ8>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_hiocc_q5k_q5k(const MoeUpKKA a) { moe_up_hiocc_impl<kWFmtQ5K, kWFmtQ5K>(a); }

// 5. Native K-Quant MoE + Shared Down GEMV + Weighted Sum into out[M, 2048]!
// Grid: (128, M), block: 256 threads (16 rows/WG, 16 lanes/row).
// When FromF32=true (paired with moe_up_hiocc), reads L2-hot float h_f32[9, ff] from a.h_xq and quantizes in LDS!
template <uint32_t ExpFmt, uint32_t ShFmt, bool FromF32 = false>
__device__ __forceinline__ void moe_down_k_impl(const MoeDownKKA& a) {
    __shared__ uint4 s_hq[9u * 32u];
    __shared__ float s_hd[9u * 16u];
    __shared__ int32_t s_hs[9u * 16u];
    __shared__ uint32_t s_idx[8];
    __shared__ float s_w[9];

    const uint32_t tid = threadIdx.x;
    const uint32_t wg = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (m >= a.M) return;

    const uint32_t nb = a.ff >> 5;
    if constexpr (FromF32) {
        const float* hf_base = VJ_GLOBAL_PTR(const float, a.h_xq);
        int8_t* s_hq_i8 = reinterpret_cast<int8_t*>(s_hq);
        const uint32_t hwave = tid >> 5;
        const uint32_t hlane = tid & 31u;
        const uint32_t total_grps = 9u * nb;
#pragma unroll 1
        for (uint32_t g0 = 0u; g0 < total_grps; g0 += 8u) {
            const uint32_t gidx = g0 + hwave;
            const bool active = gidx < total_grps;
            const uint32_t sl = active ? (gidx / nb) : 0u;
            const uint32_t gb = active ? (gidx - sl * nb) : 0u;
            const float v = active ? hf_base[sl * a.ff + gb * 32u + hlane] : 0.0f;
            quant32_halfwave(v,
                             active ? &s_hq_i8[sl * 512u + gb * 32u + hlane] : nullptr,
                             (active && hlane == 0u) ? &s_hd[sl * 16u + gb] : nullptr,
                             (active && hlane == 0u) ? &s_hs[sl * 16u + gb] : nullptr);
        }
    } else {
        const uint32_t n16 = a.ff >> 4;
        const int8_t* hq_base = VJ_GLOBAL_PTR(const int8_t, a.h_xq) + uint64_t(m) * 9u * a.ff;
        const float* hd_base = VJ_GLOBAL_PTR(const float, a.h_xd) + uint64_t(m) * 9u * nb;
        const int32_t* hs_base = VJ_GLOBAL_PTR(const int32_t, a.h_xs) + uint64_t(m) * 9u * nb;

        for (uint32_t i = tid; i < 9u * n16; i += 256u) {
            const uint32_t sl = i / n16;
            const uint32_t c = i - sl * n16;
            s_hq[sl * 32u + c] = reinterpret_cast<const uint4*>(hq_base + sl * a.ff)[c];
        }
        for (uint32_t i = tid; i < 9u * nb; i += 256u) {
            const uint32_t sl = i / nb;
            const uint32_t g = i - sl * nb;
            s_hd[sl * 16u + g] = hd_base[sl * nb + g];
            s_hs[sl * 16u + g] = hs_base[sl * nb + g];
        }
    }
    if (tid < 8u) {
        s_idx[tid] = VJ_GLOBAL_PTR(const uint32_t, a.top_idx)[uint64_t(m) * kTopK + tid];
        s_w[tid] = VJ_GLOBAL_PTR(const float, a.top_w)[uint64_t(m) * kTopK + tid];
    }
    if (tid == 8u) s_w[8] = VJ_GLOBAL_PTR(const float, a.sh_gate)[m];
    __syncthreads();

    const uint32_t local_r = tid >> 4;
    const uint32_t g = tid & 15u;
    const uint32_t row = (wg << 4) + local_r;
    if (row >= kD) return;

    const uint32_t q_rb = a.ff >> 1;
    const uint32_t h_rb = (ExpFmt == kWFmtQ6K) ? (a.ff >> 2) : (a.ff >> 3);
    const uint32_t d_rb = nb << 2;
    const uint64_t exp_q_bytes = uint64_t(kD) * q_rb;
    const uint64_t exp_h_bytes = uint64_t(kD) * h_rb;
    const uint64_t exp_d_bytes = uint64_t(kD) * d_rb;

    float total = 0.0f;
#pragma unroll 1
    for (uint32_t sl = 0u; sl < 8u; ++sl) {
        const uint32_t e = s_idx[sl];
        const float w_sl = s_w[sl];
        const Srd swq = make_srd(VJ_GLOBAL_PTR(const uint8_t, a.exp_wq) + uint64_t(e) * exp_q_bytes, uint32_t(exp_q_bytes));
        const Srd swh = make_srd(VJ_GLOBAL_PTR(const uint8_t, a.exp_wh) + uint64_t(e) * exp_h_bytes, uint32_t(exp_h_bytes));
        const Srd swd = make_srd(VJ_GLOBAL_PTR(const uint8_t, a.exp_wd) + uint64_t(e) * exp_d_bytes, uint32_t(exp_d_bytes));
        float part = 0.0f;
        if (g < nb) {
            const uint4 wp = buf_ld<uint4, 3>(swq, g << 4, row * q_rb);
            const uint32_t dm = buf_ld<uint32_t, 3>(swd, g << 2, row * d_rb);
            uint32_t wh0 = 0u, wh1 = 0u;
            if constexpr (ExpFmt == kWFmtQ6K) {
                const uint2 h2 = buf_ld<uint2, 3>(swh, g << 3, row * h_rb);
                wh0 = h2.x; wh1 = h2.y;
            } else {
                wh0 = buf_ld<uint32_t, 3>(swh, g << 2, row * h_rb);
            }
            const uint4 x0 = s_hq[sl * 32u + (g << 1)];
            const uint4 x1 = s_hq[sl * 32u + ((g << 1) | 1u)];
            Q4_SCHED_BARRIER();
            part = dot32_kquant<ExpFmt>(wp, wh0, wh1, dm, x0, x1, s_hd[sl * 16u + g], s_hs[sl * 16u + g]);
        }
        total = fmaf(w_sl, sum16_dpp(part), total);
    }

    // Slot 8: shared expert
    {
        const float w_sh = s_w[8];
        float part = 0.0f;
        if constexpr (ShFmt == kWFmtQ8) {
            const Srd swq = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wq), kD * a.ff);
            const Srd swd = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wd), kD * (nb << 1));
            if (g < nb) {
                const uint4 w0 = buf_ld<uint4, 3>(swq, g << 5, row * a.ff);
                const uint4 w1 = buf_ld<uint4, 3>(swq, (g << 5) + 16u, row * a.ff);
                const uint16_t d = buf_ld<uint16_t, 3>(swd, g << 1, row * (nb << 1));
                const uint4 x0 = s_hq[8u * 32u + (g << 1)];
                const uint4 x1 = s_hq[8u * 32u + ((g << 1) | 1u)];
                Q4_SCHED_BARRIER();
                part = (f16_bits_to_f32(d) * s_hd[8u * 16u + g]) *
                       static_cast<float>(dot16_q8_i32(w0, x0) + dot16_q8_i32(w1, x1));
            }
        } else {
            const uint32_t sh_h_rb = a.ff >> 3;
            const Srd swq = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wq), kD * q_rb);
            const Srd swh = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wh), kD * sh_h_rb);
            const Srd swd = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wd), kD * d_rb);
            if (g < nb) {
                const uint4 wp = buf_ld<uint4, 3>(swq, g << 4, row * q_rb);
                const uint32_t wh = buf_ld<uint32_t, 3>(swh, g << 2, row * sh_h_rb);
                const uint32_t dm = buf_ld<uint32_t, 3>(swd, g << 2, row * d_rb);
                const uint4 x0 = s_hq[8u * 32u + (g << 1)];
                const uint4 x1 = s_hq[8u * 32u + ((g << 1) | 1u)];
                Q4_SCHED_BARRIER();
                part = dot32_kquant<kWFmtQ5K>(wp, wh, 0u, dm, x0, x1, s_hd[8u * 16u + g], s_hs[8u * 16u + g]);
            }
        }
        total = fmaf(w_sh, sum16_dpp(part), total);
    }

    if (g == 0u) VJ_GLOBAL_PTR(float, a.out)[uint64_t(m) * kD + row] = total;
}

// TP3, one token, ff=160/192. Each of nine waves loads one slot's
// weights for eight outputs. Quantize only that slot while loads are in
// flight. Keep the final nine FMAs in slot order (not a tree).
template<uint32_t Fmt, uint32_t Tiles = 1, bool FullWave = false, bool SharedQ5 = false, bool Packed = false, bool Send = false>
__device__ __forceinline__ void moe_down_slots(const MoeDownKKA& a, ProducerCells cells = {}) {
    __shared__ float values[Send ? 16 : 1];
    __shared__ uint4 q[9][12];
    __shared__ float d[9][6], dots[9][8*Tiles], weights[9];
    __shared__ int32_t sums[9][6];
    const uint32_t sl = Q4_UNIFORM(threadIdx.x >> 6), lane = threadIdx.x & 63u;
    const uint32_t j = lane >> 3, g = lane & 7u, first = blockIdx.x * (8u*Tiles) + j;
    const uint32_t nb = a.ff >> 5;
    const bool routed = sl < 8u;
    const uint32_t expert = routed ? VJ_GLOBAL_PTR(const uint32_t, a.top_idx)[sl] : 0u;
    const float weight = routed ? VJ_GLOBAL_PTR(const float, a.top_w)[sl] : VJ_GLOBAL_PTR(const float, a.sh_gate)[0];
    // Load all three stripes independently of the expert ID. Quantization
    // can start while the selected expert's planes are still in flight.
    const Srd hs = make_srd(VJ_GLOBAL_PTR(const float, a.h_xq), 9u * a.ff * 4u);
    const uint32_t off = sl * a.ff * 4u;
    const float h0 = Packed ? 0.f : buf_ld<float>(hs, lane * 4u, off);
    const float h1 = Packed ? 0.f : buf_ld<float>(hs, lane * 4u, off + 256u);
    const float h2 = !Packed && 128u + lane < a.ff ? buf_ld<float>(hs, lane * 4u, off + 512u) : 0.f;
    const uint32_t b = sl*nb + (g < nb ? g : 0u);
    const auto* packed = VJ_GLOBAL_PTR(const uint4,a.h_xq);
    const uint4 px0 = Packed ? packed[b*2] : uint4{};
    const uint4 px1 = Packed ? packed[b*2+1] : uint4{};
    const float pd = Packed ? VJ_GLOBAL_PTR(const float,a.h_xd)[b] : 0.f;
    const int32_t ps = Packed ? VJ_GLOBAL_PTR(const int32_t,a.h_xs)[b] : 0;
    // A row varies inside the wave: use voffset, never scalar soffset.
    auto load = [&](uint32_t row, uint4& w0, uint4& w1, uint32_t& dm) {
        // Redirect padding to an already requested block of the same row.
        // Mask only the arithmetic: divergent loads force early VM waits
        // between the two tiles. Never read past the final expert.
        const uint32_t bg = FullWave && g >= nb ? 0u : g;
        const uint32_t bidx = (nb == 6u ? row * 6u : row * 5u) + bg;
        if (!FullWave && g >= nb) return;
        if (routed || SharedQ5) {
            // Draft slot 8 has the same Q5_K planes as a routed expert,
            // with a separate base pointer and expert offset zero.
            constexpr uint32_t high = Fmt == kWFmtQ6K ? 8u : 4u;
            const uint32_t size = kD * nb, base = expert * size;
            const Srd sq = make_srd(VJ_GLOBAL_PTR(const uint8_t, (routed ? a.exp_wq : a.sh_wq)) + base * 16u, size * 16u);
            const Srd sh = make_srd(VJ_GLOBAL_PTR(const uint8_t, (routed ? a.exp_wh : a.sh_wh)) + base * high, size * high);
            const Srd sd = make_srd(VJ_GLOBAL_PTR(const uint8_t, (routed ? a.exp_wd : a.sh_wd)) + base * 4u, size * 4u);
            w0 = buf_ld<uint4, 3>(sq, bidx * 16u);
            dm = buf_ld<uint32_t, 3>(sd, bidx * 4u);
            if constexpr (Fmt == kWFmtQ6K) {
                const uint2 h = buf_ld<uint2, 3>(sh, bidx * 8u);
                w1.x = h.x; w1.y = h.y;
            } else w1.x = buf_ld<uint32_t, 3>(sh, bidx * 4u);
        } else {
            const Srd sq = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wq), kD * a.ff);
            const Srd sd = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wd), kD * nb * 2u);
            w0 = buf_ld<uint4, 3>(sq, bidx * 32u);
            w1 = buf_ld<uint4, 3>(sq, bidx * 32u + 16u);
            dm = buf_ld<uint16_t, 3>(sd, bidx * 2u);
        }
    };
    // Two output tiles share the quantization and slot weights.
    uint4 lo[Tiles]{}, hi[Tiles]{};
    uint32_t meta[Tiles]{};
#pragma unroll
    for (uint32_t i=0; i<Tiles; ++i)
        load(Send ? producer_row(blockIdx.x,j+i*8u) : first+i*8u, lo[i], hi[i], meta[i]);
    Q4_SCHED_BARRIER();
#pragma unroll
    for (uint32_t i = 0; !Packed && i < 192u; i += 64u) {
        const uint32_t c = i + lane, b = c >> 5;
        // Both halfwaves participate, including the padded sixth block.
        quant32_halfwave(i == 0 ? h0 : (i == 64 ? h1 : h2), reinterpret_cast<int8_t*>(q[sl]) + c,
                         (lane & 31u) ? nullptr : &d[sl][b], (lane & 31u) ? nullptr : &sums[sl][b]);
    }
    if (!lane) weights[sl] = weight;
    // Each wave consumes only its own slot. Cross-wave sharing starts
    // after the dot products, at the workgroup barrier below.
#ifdef Q4_EMU
    __syncthreads();
#else
    __builtin_amdgcn_wave_barrier();
#endif
#pragma unroll
    for (uint32_t i=0; i<Tiles; ++i) {
        float part = 0.f;
        if (g < nb) {
            const uint4 x0 = Packed ? px0 : q[sl][2*g], x1 = Packed ? px1 : q[sl][2*g+1];
            const float scale = Packed ? pd : d[sl][g];
            if (routed || SharedQ5) part = dot32_kquant<Fmt>(lo[i], hi[i].x, hi[i].y, meta[i], x0, x1, scale, Packed ? ps : sums[sl][g]);
            else part = (f16_bits_to_f32(meta[i]) * scale) * float(dot16_q8_i32(lo[i],x0) + dot16_q8_i32(hi[i],x1));
        }
        const float dot = vjred::sum8_dpp(part);
        if (!g) dots[sl][j+i*8u] = dot;
    }
    __syncthreads();
    if (threadIdx.x < 8u*Tiles) {
        float result = 0.f;
#pragma unroll
        for (uint32_t s = 0; s < 9u; ++s) result = fmaf(weights[s], dots[s][lane], result);
        const uint32_t row = Send ? producer_row(blockIdx.x,lane) : blockIdx.x*(8u*Tiles)+lane;
        VJ_GLOBAL_PTR(float, a.out)[row] = result;
        if constexpr (Send) values[lane] = result;
    }
    if constexpr (Send) {
        static_assert(Tiles == 2);
        __syncthreads();
        send_cells(cells,values);
    }
}
extern "C" __global__ __launch_bounds__(576) void vj_q4_send_down_q5k(const SendDownKA a) { moe_down_slots<kWFmtQ5K,2,true,false,false,true>(a.down,a.cells); }
extern "C" __global__ __launch_bounds__(576) void vj_q4_send_down_q6k(const SendDownKA a) { moe_down_slots<kWFmtQ6K,2,true,false,false,true>(a.down,a.cells); }
extern "C" __global__ __launch_bounds__(576) void vj_q4_send_pack_q5k(const SendDownKA a) { moe_down_slots<kWFmtQ5K,2,true,false,true,true>(a.down,a.cells); }
extern "C" __global__ __launch_bounds__(576) void vj_q4_send_pack_q6k(const SendDownKA a) { moe_down_slots<kWFmtQ6K,2,true,false,true,true>(a.down,a.cells); }
extern "C" __global__ __launch_bounds__(576) void vj_q4_pack_down_q5k(const MoeDownKKA a) { moe_down_slots<kWFmtQ5K,2,true,false,true>(a); }
extern "C" __global__ __launch_bounds__(576) void vj_q4_pack_down_q6k(const MoeDownKKA a) { moe_down_slots<kWFmtQ6K,2,true,false,true>(a); }
extern "C" __global__ __launch_bounds__(576) void vj_q4_draft_slots(const MoeDownKKA a) { moe_down_slots<kWFmtQ5K,2,true,true>(a); }
extern "C" __global__ __launch_bounds__(576) void vj_q4_slots_full_q5k(const MoeDownKKA a) { moe_down_slots<kWFmtQ5K,2,true>(a); }
extern "C" __global__ __launch_bounds__(576) void vj_q4_slots_full_q6k(const MoeDownKKA a) { moe_down_slots<kWFmtQ6K,2,true>(a); }
extern "C" __global__ __launch_bounds__(576) void vj_q4_slots16_q5k(const MoeDownKKA a) { moe_down_slots<kWFmtQ5K,2>(a); }
extern "C" __global__ __launch_bounds__(576) void vj_q4_slots16_q6k(const MoeDownKKA a) { moe_down_slots<kWFmtQ6K,2>(a); }
extern "C" __global__ __launch_bounds__(576) void vj_q4_slots_q5k_q8(const MoeDownKKA a) { moe_down_slots<kWFmtQ5K>(a); }
extern "C" __global__ __launch_bounds__(576) void vj_q4_slots_q6k_q8(const MoeDownKKA a) { moe_down_slots<kWFmtQ6K>(a); }

extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_down_q5k_q8(const MoeDownKKA a) { moe_down_k_impl<kWFmtQ5K, kWFmtQ8, false>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_down_q6k_q8(const MoeDownKKA a) { moe_down_k_impl<kWFmtQ6K, kWFmtQ8, false>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_down_q5k_q5k(const MoeDownKKA a) { moe_down_k_impl<kWFmtQ5K, kWFmtQ5K, false>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_down_f32_q5k_q8(const MoeDownKKA a) { moe_down_k_impl<kWFmtQ5K, kWFmtQ8, true>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_down_f32_q6k_q8(const MoeDownKKA a) { moe_down_k_impl<kWFmtQ6K, kWFmtQ8, true>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_down_f32_q5k_q5k(const MoeDownKKA a) { moe_down_k_impl<kWFmtQ5K, kWFmtQ5K, true>(a); }

// 6. Native lossless Q6_K LM Head + 64-WG Top-2 Argmax!
// Batched template TM=1 (M=1) and TM=4 (M=2..32: streams 417 MB Q6_K head ONCE per 4 chats!).
// Grid: (64, ceil(M / TM)), block: 1024 for TM=4, otherwise 256.
// Expand four unsigned six-bit codes per word to signed bytes. Set bit 7
// before subtracting 32 so no borrow can cross a byte boundary.
__device__ __forceinline__ uint4 signed_q6(uint32_t a, uint32_t b, uint32_t h) {
    auto center = [](uint32_t l, uint32_t high) {
        const uint32_t u = (l & 0x0f0f0f0fu) | (high & 0x30303030u);
        return ((u | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
    };
    return uint4{center(a,h<<4),center(a>>4,h<<2),center(b,h),center(b>>4,h>>2)};
}

template <uint32_t TM, bool Retain = false, bool Signed = false>
__device__ __forceinline__ void lm_head_q6k_impl(const LmHeadQ6KKA& a) {
    constexpr uint32_t splits = 4u;
    constexpr uint32_t waves = 4u * splits;
    __shared__ uint4 s_xq[TM * 128u];
    __shared__ float s_xd[TM * 64u];
    __shared__ int32_t s_xs[Signed ? 1u : TM * 64u];
    __shared__ float s_v1[TM * waves], s_v2[TM * waves];
    __shared__ uint32_t s_i1[TM * waves];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t wg = blockIdx.x;
    const uint32_t m_base = blockIdx.y * TM;
    const uint32_t m_rem = m_base < a.M ? (a.M - m_base) : 0u;
    const uint32_t m_cur = m_rem < TM ? m_rem : TM;
    if (wg >= 64u || m_cur == 0u) return;

    const int8_t* xq = VJ_GLOBAL_PTR(const int8_t, a.xq) + uint64_t(m_base) * kD;
    const float* xd = VJ_GLOBAL_PTR(const float, a.xd) + uint64_t(m_base) * 64u;
    const int32_t* xs = VJ_GLOBAL_PTR(const int32_t, a.xs) + uint64_t(m_base) * 64u;
    // A check wave consumes two vectors per lane on every vocab row.
    // Separate the halves so each LDS vector read uses consecutive banks.
    for (uint32_t i = tid; i < m_cur * 128u; i += waves*64u) {
        const uint32_t dst = TM > 1u ? (i & ~127u) + ((i & 1u) << 6) + ((i & 127u) >> 1) : i;
        s_xq[dst] = reinterpret_cast<const uint4*>(xq)[i];
    }
    for (uint32_t i = tid; i < m_cur * 64u; i += waves*64u) { s_xd[i] = xd[i]; if constexpr (!Signed) s_xs[i] = xs[i]; }
    __syncthreads();

    const uint32_t chunk = (a.voc_local + 63u) >> 6;
    const uint32_t r_beg = wg * chunk;
    const uint32_t r_end = (r_beg + chunk) < a.voc_local ? (r_beg + chunk) : a.voc_local;

    const Srd swq = make_srd(VJ_GLOBAL_PTR(const void, a.wq), a.voc_local * 1024u);
    const Srd swh = make_srd(VJ_GLOBAL_PTR(const void, a.wh), a.voc_local * 512u);
    const Srd swd = make_srd(VJ_GLOBAL_PTR(const void, a.wd), a.voc_local * 256u);

    float best1 = -3.40282347e+38f, best2 = -3.40282347e+38f;
    uint32_t idx1 = 0u;

    // Split each original wave's strided rows into contiguous slices.
    // Scanning partials in wave order preserves the M=1 tie winner,
    // including across slices with identical logits.
    const uint32_t span = (chunk + waves-1u) / waves * 4u;
    const uint32_t begin = r_beg + wave/splits + (wave%splits)*span;
    const uint32_t end = begin+span < r_end ? begin+span : r_end;
    // Raw decode revisits the same two activation vectors on every row.
    // Read them once outside the loop, preserving the original row order.
    uint4 ax{}, bx{};
    float scale = 0.f;
    int32_t sums = 0;
    if constexpr (Retain) {
        static_assert(TM == 1u);
        ax = s_xq[2*lane]; bx = s_xq[2*lane+1];
        scale = s_xd[lane]; sums = s_xs[lane];
        Q4_SCHED_BARRIER();
    }
#pragma unroll 1
    for (uint32_t r = begin; r < end; r += 4u) {
        const uint4 wp = buf_ld<uint4, 3>(swq, lane << 4, r * 1024u);
        const uint2 wh = buf_ld<uint2, 3>(swh, lane << 3, r * 512u);
        const uint32_t dm = buf_ld<uint32_t, 3>(swd, lane << 2, r * 256u);
        Q4_SCHED_BARRIER();
        float acc[TM];
        uint4 w0{}, w1{};
        if constexpr (Signed) {
            w0 = signed_q6(wp.x,wp.y,wh.x);
            w1 = signed_q6(wp.z,wp.w,wh.y);
        }
#pragma unroll (TM <= 4u || TM == 16u ? TM : 1)
        for (uint32_t t = 0u; t < TM; ++t) {
            // Sixteen: fixed offsets instead of sixteen addresses. Tokens past the last one get any value; lane t alone sees the sum of token t.
            const uint32_t tc = TM == 16u || t < m_cur ? t : 0u;
            const uint32_t base = tc * 128u + (TM > 1u ? lane : lane << 1);
            if constexpr (Signed && TM == 16u) {  // one half of the activations at a time: 48 registers
                const float d = s_xd[tc*64u+lane];
                const float high = (hi_f16(dm)*d)*float(dot16_q8_i32(w1,s_xq[base+64u]));
                Q4_SCHED_BARRIER();
                acc[t] = fmaf(lo_f16(dm)*d, float(dot16_q8_i32(w0,s_xq[base])), high);
                Q4_SCHED_BARRIER();
                continue;
            }
            const uint4 x0 = Retain ? ax : s_xq[base];
            const uint4 x1 = Retain ? bx : s_xq[base + (TM > 1u ? 64u : 1u)];
            if constexpr (Signed) {
                const float d = s_xd[tc*64+lane];
                acc[t] = fmaf(lo_f16(dm)*d, float(dot16_q8_i32(w0,x0)),
                              (hi_f16(dm)*d)*float(dot16_q8_i32(w1,x1)));
            } else acc[t] = dot32_kquant<kWFmtQ6K>(wp, wh.x, wh.y, dm, x0, x1,
                Retain ? scale : s_xd[tc * 64u + lane], Retain ? sums : s_xs[tc * 64u + lane]);
            Q4_SCHED_BARRIER();
        }
        // Pad the reduction in registers, not the inner Q6 dot loop.
        if constexpr (TM == 3 || TM == 5 || TM == 6) {
            constexpr uint32_t N = TM == 3 ? 4 : 8;
            float padded[N]{};
#pragma unroll
            for (uint32_t t = 0; t < TM; ++t) padded[t] = acc[t];
            vjred::sum<N>(padded,64u,lane);
            acc[0] = padded[0];
        } else vjred::sum<TM>(acc, 64u, lane);
        if (lane < m_cur) {
            if (a.out_logits) VJ_GLOBAL_PTR(float, a.out_logits)[uint64_t(m_base + lane) * a.voc_local + r] = acc[0];
            if (acc[0] > best1) { best2 = best1; best1 = acc[0]; idx1 = r + a.voc_offset; }
            else if (acc[0] > best2) { best2 = acc[0]; }
        }
    }

    if (lane < m_cur) { s_v1[lane * waves + wave] = best1; s_v2[lane * waves + wave] = best2; s_i1[lane * waves + wave] = idx1; }
    __syncthreads();

    if (tid < m_cur) {
        const uint32_t m = m_base + tid;
        float b1 = s_v1[tid * waves], b2 = s_v2[tid * waves];
        uint32_t i1 = s_i1[tid * waves];
#pragma unroll 4
        for (uint32_t w = 1u; w < waves; ++w) {
            if (s_v1[tid * waves + w] > b1) { b2 = fmaxf(b1, s_v2[tid * waves + w]); b1 = s_v1[tid * waves + w]; i1 = s_i1[tid * waves + w]; }
            else { b2 = fmaxf(b2, s_v1[tid * waves + w]); }
        }
        VJ_GLOBAL_PTR(float, a.part_val1)[uint64_t(m) * 64u + wg] = b1;
        VJ_GLOBAL_PTR(uint32_t, a.part_idx1)[uint64_t(m) * 64u + wg] = i1;
        VJ_GLOBAL_PTR(float, a.part_val2)[uint64_t(m) * 64u + wg] = b2;
    }
}

extern "C" __global__ __launch_bounds__(1024) void vj_q4_head_two(const LmHeadQ6KKA a) { lm_head_q6k_impl<2,false,true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_head_three(const LmHeadQ6KKA a) { lm_head_q6k_impl<3,false,true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_head_five(const LmHeadQ6KKA a) { lm_head_q6k_impl<5,false,true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_head_six(const LmHeadQ6KKA a) { lm_head_q6k_impl<6,false,true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_head_retain(const LmHeadQ6KKA a) { lm_head_q6k_impl<1u, true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_lm_head_q6k(const LmHeadQ6KKA a) { lm_head_q6k_impl<1u>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_lm_head_m4_q6k(const LmHeadQ6KKA a) { lm_head_q6k_impl<4u>(a); }
// Sixteen tokens per weight read: half the passes over the head for many chats.
extern "C" __global__ __launch_bounds__(1024) void vj_q4_head_sixteen(const LmHeadQ6KKA a) { lm_head_q6k_impl<16u,false,true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_head_signed8(const LmHeadQ6KKA a) { lm_head_q6k_impl<8u,false,true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_lm_head_m8_q6k(const LmHeadQ6KKA a) { lm_head_q6k_impl<8u>(a); }
