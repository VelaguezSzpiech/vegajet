// SPDX-License-Identifier: AGPL-3.0-only
// Qwen4-35B-A3B Hyper-Connection, PLE, MTP prep, LM-Head+Argmax, and BAR0 AR+Combine kernels.
#include "ops/kernels/q4/q4_dev.hiph"
#include "ops/kernels/q4/q4_hc_batch.hpp"
#ifndef Q4_EMU
#include "ops/kernels/m5n/vj_m5n_ar.hiph"
#endif

using namespace vegajet::q4;

// 1. Grouped RMSNorm + Q8/xs activation quantization.
// Grid: (n_groups, M), block: 256 threads (8 half-waves of 32 lanes).
// Supports group_dim a multiple of 256 (2048 for HC/d, 8192 for MTP hnorm).
extern "C" __global__ __launch_bounds__(256) void vj_q4_norm_q8(const NormQ8KA a) {
    __shared__ float s_part[4];
    const uint32_t tid = threadIdx.x;
    const uint32_t g = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (g >= a.n_groups || m >= a.M) return;

    const uint32_t gd = a.group_dim;
    const uint32_t total = gd * a.n_groups;
    const float* x = VJ_GLOBAL_PTR(const float, a.x) + uint64_t(m) * a.x_stride + g * gd;
    const float* w = a.w ? (VJ_GLOBAL_PTR(const float, a.w) + g * gd) : nullptr;
    float* yf = a.y_f32 ? (VJ_GLOBAL_PTR(float, a.y_f32) + uint64_t(m) * total + g * gd) : nullptr;
    int8_t* xq = VJ_GLOBAL_PTR(int8_t, a.xq) + uint64_t(m) * total + g * gd;
    float* xd = VJ_GLOBAL_PTR(float, a.xd) + (uint64_t(m) * total + g * gd) / 32u;
    int32_t* xs = VJ_GLOBAL_PTR(int32_t, a.xs) + (uint64_t(m) * total + g * gd) / 32u;

    float inv = 1.0f;
    if (w) {
        float ss = 0.0f;
        for (uint32_t i = tid; i < gd; i += 256u) {
            const float v = x[i];
            ss = fmaf(v, v, ss);
        }
        ss = vjred::sum64_dpp(ss);
        if ((tid & 63u) == 0u) s_part[tid >> 6] = ss;
        __syncthreads();
        if (tid == 0u) s_part[0] = rsqrtf((s_part[0] + s_part[1] + s_part[2] + s_part[3]) / static_cast<float>(gd) + a.eps);
        __syncthreads();
        inv = s_part[0];
    }

    // Each iteration handles 256 contiguous elements = 8 groups of 32 (one per half-wave).
    const uint32_t hwave = tid >> 5;
    const uint32_t hlane = tid & 31u;
    for (uint32_t base = 0u; base < gd; base += 256u) {
        const uint32_t idx = base + tid;
        float v = x[idx];
        if (w) v = v * inv * w[idx];
        if (yf) yf[idx] = v;
        const uint32_t grp = (base >> 5) + hwave;
        quant32_halfwave(v, &xq[idx], hlane == 0u ? &xd[grp] : nullptr, hlane == 0u ? &xs[grp] : nullptr);
    }
}

// Draft norms: one group per output stripe. Repeat the small, cache-hot
// sum in every group to avoid both a grid join and a serial quantizer.
// Keep the original lane assignment and FMA order even for the 8192 norm.
extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void vj_q4_draft_norm(const NormQ8KA a) {
    __shared__ float part[4];
    const uint32_t tid = threadIdx.x, stripe = blockIdx.x, m = blockIdx.y;
    const uint32_t dim = a.group_dim; // one weighted group, 2048 or 8192
    const uint32_t i = stripe * 256u + tid;
    const float* x = VJ_GLOBAL_PTR(const float, a.x) + m * a.x_stride;
    const float weight = VJ_GLOBAL_PTR(const float, a.w)[i];
    const float value = x[i];
    float ss = 0.f;
    for (uint32_t base = tid; base < dim; base += 2048u) {
        float v[8];
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) v[j] = x[base + 256u*j];
        Q4_SCHED_BARRIER();
#pragma unroll
        for (uint32_t j = 0; j < 8; ++j) ss = fmaf(v[j], v[j], ss);
    }
    ss = vjred::sum64_dpp(ss);
    if (!(tid & 63u)) part[tid >> 6] = ss;
    __syncthreads();
    const float inv = rsqrtf((part[0]+part[1]+part[2]+part[3]) / float(dim) + a.eps);
    const float y = value * inv * weight;
    const uint32_t out = m * dim + i;
    VJ_GLOBAL_PTR(float, a.y_f32)[out] = y;
    quant32_halfwave(y, VJ_GLOBAL_PTR(int8_t, a.xq) + out,
        (tid & 31u) ? nullptr : VJ_GLOBAL_PTR(float, a.xd) + out/32,
        (tid & 31u) ? nullptr : VJ_GLOBAL_PTR(int32_t, a.xs) + out/32);
}

// 2. HC down+inject epilogue: silu(raw[0..255] * 0.25) -> Q8/xs, inject = 2 * sigmoid(raw[256..259] * 0.25).
// Grid: (M), block: 256 threads.
extern "C" __global__ __launch_bounds__(256) void vj_q4_hc_down_epi(const HcDownEpiKA a) {
    const uint32_t tid = threadIdx.x;
    const uint32_t m = blockIdx.x;
    if (m >= a.M) return;

    const float* raw = VJ_GLOBAL_PTR(const float, a.raw) + uint64_t(m) * a.raw_stride;
    int8_t* xq = VJ_GLOBAL_PTR(int8_t, a.lo_xq) + uint64_t(m) * kHcLr;
    float* xd = VJ_GLOBAL_PTR(float, a.lo_xd) + uint64_t(m) * (kHcLr >> 5);
    int32_t* xs = VJ_GLOBAL_PTR(int32_t, a.lo_xs) + uint64_t(m) * (kHcLr >> 5);

    const float v = silu_dev(raw[tid] * 0.25f);
    const uint32_t grp = tid >> 5;
    const uint32_t hlane = tid & 31u;
    quant32_halfwave(v, &xq[tid], hlane == 0u ? &xd[grp] : nullptr, hlane == 0u ? &xs[grp] : nullptr);

    if (a.inject && tid < kHc) {
        float* inj = VJ_GLOBAL_PTR(float, a.inject) + uint64_t(m) * kHc;
        inj[tid] = 2.0f * sigmoid_dev(raw[kHcLr + tid] * 0.25f);
    }
}

// 3. Fused HC down epilogue + HC up GEMV + sigmoid(gate)*xn + stream mean/4 + Q8/xs quantize!
// Streams w_up[8192, 256] ONCE across TM rows (TM=1 for M=1 decode, TM=4 for batched M=2..32)!
// Grid: (64, ceil(M / TM)), block: 256 threads. Eliminates all 81 hc_down_epi launches!
template <bool IsQ4, uint32_t TM>
__device__ __forceinline__ void hc_up_mix_impl(const HcUpMixKA& a) {
    __shared__ uint4 s_loq[TM * 16u]; // TM * 256 B
    __shared__ float s_lod[TM * 8u];
    __shared__ int32_t s_los[TM * 8u];
    __shared__ float s_mix[TM * 32u];

    const uint32_t tid = threadIdx.x;
    const uint32_t wg = blockIdx.x;
    const uint32_t m_base = blockIdx.y * TM;
    const uint32_t m_rem = m_base < a.M ? (a.M - m_base) : 0u;
    const uint32_t m_cur = m_rem < TM ? m_rem : TM;
    if (wg >= 64u || m_cur == 0u) return;

    // Fused hc_down_epi in LDS for all m_cur rows!
    const uint32_t hwave = tid >> 5;
    const uint32_t hlane = tid & 31u;
#pragma unroll 1
    for (uint32_t t = 0u; t < m_cur; ++t) {
        const float* raw = VJ_GLOBAL_PTR(const float, a.raw) + uint64_t(m_base + t) * a.raw_stride;
        const float v = silu_dev(raw[tid] * 0.25f);
        int8_t* lq = reinterpret_cast<int8_t*>(s_loq + t * 16u);
        quant32_halfwave(v, &lq[tid],
                         hlane == 0u ? &s_lod[t * 8u + hwave] : nullptr,
                         hlane == 0u ? &s_los[t * 8u + hwave] : nullptr);
        if (wg == 0u && a.inject && tid < kHc) {
            VJ_GLOBAL_PTR(float, a.inject)[uint64_t(m_base + t) * kHc + tid] = 2.0f * sigmoid_dev(raw[kHcLr + tid] * 0.25f);
        }
    }
    __syncthreads();

    const uint32_t local_j = tid >> 3;
    const uint32_t g = tid & 7u;
    const uint32_t j = wg * 32u + local_j;

    const uint32_t w_row_bytes = IsQ4 ? 128u : 256u;
    const Srd swq = make_srd(VJ_GLOBAL_PTR(const void, a.wq), kHcDim * w_row_bytes);
    const Srd swd = make_srd(VJ_GLOBAL_PTR(const void, a.wd), kHcDim * 16u);
    const float* xn_base = VJ_GLOBAL_PTR(const float, a.xn) + uint64_t(m_base) * kHcDim;

    float sum_streams[TM];
#pragma unroll
    for (uint32_t t = 0u; t < TM; ++t) sum_streams[t] = 0.0f;

    if constexpr (!IsQ4 && TM == 1u) {
        // M=1 Q8 fast path: hoist x0/x1/xd out of stream loop & issue 2 streams' wide loads back-to-back before first wait!
        const uint4 x0 = s_loq[g << 1];
        const uint4 x1 = s_loq[(g << 1) | 1u];
        const float lod = s_lod[g];
#pragma unroll 1
        for (uint32_t s = 0u; s < kHc; s += 2u) {
            const uint32_t r0 = s * kD + j;
            const uint32_t r1 = (s + 1u) * kD + j;
            const uint4 w0a = buf_ld<uint4, 3>(swq, g << 5, r0 * 256u);
            const uint4 w1a = buf_ld<uint4, 3>(swq, (g << 5) + 16u, r0 * 256u);
            const uint16_t da = buf_ld<uint16_t, 3>(swd, g << 1, r0 * 16u);
            const uint4 w0b = buf_ld<uint4, 3>(swq, g << 5, r1 * 256u);
            const uint4 w1b = buf_ld<uint4, 3>(swq, (g << 5) + 16u, r1 * 256u);
            const uint16_t db = buf_ld<uint16_t, 3>(swd, g << 1, r1 * 16u);
            Q4_SCHED_BARRIER();
            const float ga = vjred::sum8_dpp((f16_bits_to_f32(da) * lod) * static_cast<float>(dot16_q8_i32(w0a, x0) + dot16_q8_i32(w1a, x1)));
            const float gb = vjred::sum8_dpp((f16_bits_to_f32(db) * lod) * static_cast<float>(dot16_q8_i32(w0b, x0) + dot16_q8_i32(w1b, x1)));
            if (g == 0u) {
                sum_streams[0] = fmaf(xn_base[r0], sigmoid_dev(ga), sum_streams[0]);
                sum_streams[0] = fmaf(xn_base[r1], sigmoid_dev(gb), sum_streams[0]);
            }
        }
    } else {
#pragma unroll 1
        for (uint32_t s = 0u; s < kHc; ++s) {
            const uint32_t r = s * kD + j;
            if constexpr (IsQ4) {
                const uint4 wp = buf_ld<uint4, 3>(swq, g << 4, r * 128u);
                const uint16_t d = buf_ld<uint16_t, 3>(swd, g << 1, r * 16u);
                Q4_SCHED_BARRIER();
                const float ws = f16_bits_to_f32(d);
#pragma unroll 1
                for (uint32_t t = 0u; t < TM; ++t) {
                    const uint32_t tc = t < m_cur ? t : 0u;
                    const uint4 x0 = s_loq[tc * 16u + (g << 1)];
                    const uint4 x1 = s_loq[tc * 16u + ((g << 1) | 1u)];
                    const float gate_part = (ws * s_lod[tc * 8u + g]) * static_cast<float>(dot32_q4_i32(wp, x0, x1, s_los[tc * 8u + g]));
                    const float gate_val = vjred::sum8_dpp(gate_part);
                    if (g == 0u && t < m_cur) sum_streams[t] = fmaf(xn_base[uint64_t(t) * kHcDim + r], sigmoid_dev(gate_val), sum_streams[t]);
                    Q4_SCHED_BARRIER();
                }
            } else {
                const uint4 w0 = buf_ld<uint4, 3>(swq, g << 5, r * 256u);
                const uint4 w1 = buf_ld<uint4, 3>(swq, (g << 5) + 16u, r * 256u);
                const uint16_t d = buf_ld<uint16_t, 3>(swd, g << 1, r * 16u);
                Q4_SCHED_BARRIER();
                const float ws = f16_bits_to_f32(d);
#pragma unroll 1
                for (uint32_t t = 0u; t < TM; ++t) {
                    const uint32_t tc = t < m_cur ? t : 0u;
                    const uint4 x0 = s_loq[tc * 16u + (g << 1)];
                    const uint4 x1 = s_loq[tc * 16u + ((g << 1) | 1u)];
                    const float gate_part = (ws * s_lod[tc * 8u + g]) * static_cast<float>(dot16_q8_i32(w0, x0) + dot16_q8_i32(w1, x1));
                    const float gate_val = vjred::sum8_dpp(gate_part);
                    if (g == 0u && t < m_cur) sum_streams[t] = fmaf(xn_base[uint64_t(t) * kHcDim + r], sigmoid_dev(gate_val), sum_streams[t]);
                    Q4_SCHED_BARRIER();
                }
            }
        }
    }
    if (g == 0u) {
        for (uint32_t t = 0u; t < m_cur; ++t) s_mix[t * 32u + local_j] = sum_streams[t] * 0.25f;
    }
    __syncthreads();

    if (tid < 64u) {
        const bool active = tid < 32u;
        const uint32_t out_j = wg * 32u + (tid & 31u);
#pragma unroll 1
        for (uint32_t t = 0u; t < m_cur; ++t) {
            const uint32_t m = m_base + t;
            const float v = active ? s_mix[t * 32u + tid] : 0.0f;
            if (active && a.out_f32) VJ_GLOBAL_PTR(float, a.out_f32)[uint64_t(m) * kD + out_j] = v;
            int8_t* oxq = VJ_GLOBAL_PTR(int8_t, a.out_xq) + uint64_t(m) * kD;
            float* oxd = VJ_GLOBAL_PTR(float, a.out_xd) + uint64_t(m) * 64u;
            int32_t* oxs = VJ_GLOBAL_PTR(int32_t, a.out_xs) + uint64_t(m) * 64u;
            quant32_halfwave(v, active ? &oxq[out_j] : nullptr, tid == 0u ? &oxd[wg] : nullptr, tid == 0u ? &oxs[wg] : nullptr);
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void vj_q4_hc_up_mix_q8(const HcUpMixKA a) { hc_up_mix_impl<false, 1u>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_hc_up_mix_q4(const HcUpMixKA a) { hc_up_mix_impl<true, 1u>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_hc_up_mix_m4_q4(const HcUpMixKA a) { hc_up_mix_impl<true, 4u>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_hc_up_mix_m8_q4(const HcUpMixKA a) { hc_up_mix_impl<true, 8u>(a); }

// Reuse a Q8 weight tile for TM rows: four streams in parallel, four waves per stream. The
// 32-column tile is also the output quantization group. Row offsets vary
// within each wave, so include them in voffset (no scalar waterfall).
template<uint32_t TM, bool RawFirst = false, bool Overlap = false, bool Quartet = false, bool PairLoads = false, bool FullEight = false, bool LaneRows = false>
__device__ __forceinline__ void hc_up_streams(const HcUpMixKA& a) {
    __shared__ uint4 q[TM][16];
    __shared__ float d[TM][8], gates[TM][4][LaneRows ? 34 : 32];
    const uint32_t first = FullEight ? 0u : blockIdx.y * TM;
    const uint32_t t = threadIdx.x, s = t >> 8, j = (t >> 3) & 31u, g = t & 7u;
    const uint32_t col = blockIdx.x * 32u + j;
    const uint32_t b = (s * kD + col) * 8u + g;
    // Queue the hot activation before the cold weight tile. Quantization
    // can start on the earlier vmcnt while the weights are still in flight.
    float activation[(TM+3)/4] = {}, injection[(TM+3)/4] = {};
    if constexpr (RawFirst) {
#pragma unroll
        for (uint32_t p = 0; p < (TM+3)/4; ++p) {
            const uint32_t u = s + 4*p;
            if (first + u >= a.M || u >= TM) continue;
            const float* raw = VJ_GLOBAL_PTR(const float, a.raw) + (first+u) * a.raw_stride;
            const uint32_t k = t & 255u;
            activation[p] = raw[k];
            if (!blockIdx.x && a.inject && k < kHc) injection[p] = raw[kHcLr+k];
        }
        Q4_SCHED_BARRIER();
    }
    const Srd sq = make_srd(VJ_GLOBAL_PTR(const void, a.wq), kHcDim * 256u);
    const Srd sd = make_srd(VJ_GLOBAL_PTR(const void, a.wd), kHcDim * 16u);
    const uint4 w0 = buf_ld<uint4, 3>(sq, b * 32u);
    const uint4 w1 = buf_ld<uint4, 3>(sq, b * 32u + 16u);
    const uint16_t scale = buf_ld<uint16_t, 3>(sd, b * 2u);
    Q4_SCHED_BARRIER();
    // 256 threads per input row. Only whole waves skip a tail row.
#pragma unroll
    for (uint32_t p = 0; p < (TM+3)/4; ++p) {
        const uint32_t u = s + 4*p;
        if (u >= TM) continue;
        const uint32_t m = first + u, k = t & 255u;
        // A lane-reduced tile consumes all eight rows, even in a short
        // final tile. Inactive rows use the zero-initialized activation.
        if (!LaneRows && m >= a.M) continue;
        const float* raw = VJ_GLOBAL_PTR(const float, a.raw) + (m < a.M ? m : first) * a.raw_stride;
        quant32_halfwave(silu_dev((RawFirst ? activation[p] : raw[k]) * .25f), reinterpret_cast<int8_t*>(q[u]) + k,
                         (k & 31u) ? nullptr : &d[u][k >> 5], nullptr);
        if (!blockIdx.x && a.inject && k < kHc && m < a.M)
            VJ_GLOBAL_PTR(float, a.inject)[m*kHc+k] = 2.f * sigmoid_dev((RawFirst ? injection[p] : raw[kHcLr+k]) * .25f);
    }
    __syncthreads();
    auto gate_at = [&](uint32_t u) {
        const int32_t dot = dot16_q8_i32(w0, q[u][2*g]) + dot16_q8_i32(w1, q[u][2*g+1]);
        return vjred::sum8_dpp((f16_bits_to_f32(scale) * d[u][g]) * float(dot));
    };
    if constexpr (LaneRows) {
        // Transpose the eight gate reductions: lane g keeps row g. Same
        // xor-1/2/4 tree, one sigmoid and LDS write instead of eight.
        // Row stride 136 floats shifts the bank by eight for each row.
        static_assert(RawFirst && TM >= 2 && TM <= 8);
        constexpr uint32_t N = TM <= 2 ? 2 : TM <= 4 ? 4 : 8;
        float dot[N]{};
#pragma unroll
        for (uint32_t u = 0; u < TM; ++u) {
            const int32_t v = dot16_q8_i32(w0, q[u][2*g]) + dot16_q8_i32(w1, q[u][2*g+1]);
            dot[u] = (f16_bits_to_f32(scale) * d[u][g]) * float(v);
            Q4_SCHED_BARRIER();
        }
        vjred::step<1,N,1>(dot,g);
        vjred::step<2,N,2>(dot,g);
        vjred::step<4,N,4>(dot,g);
        if (g < TM) gates[g][s][j] = sigmoid_dev(dot[0]);
    } else if constexpr (FullEight) {
        // A complete check has no tail. Use literal LDS row offsets and
        // consume gates in pairs to bound the live activation footprint.
        static_assert(TM == 8);
#pragma unroll
        for (uint32_t i = 0; i < TM; i += 2) {
            const float lo = gate_at(i), hi = gate_at(i+1);
            if (!g) {
                gates[i][s][j] = sigmoid_dev(lo);
                gates[i+1][s][j] = sigmoid_dev(hi);
            }
        }
    } else if constexpr (Quartet) {
        // Issue four independent dots before narrowing the execution mask.
        // Tail rows alias the first valid activation, never uninitialized LDS.
#pragma unroll 1
        for (uint32_t base = 0; base < TM; base += 4) {
            float gate[4];
#pragma unroll
            for (uint32_t i = 0; i < 4; ++i)
                gate[i] = gate_at(first + base + i < a.M ? base + i : 0u);
            if (!g) {
#pragma unroll
                for (uint32_t i = 0; i < 4; ++i) gates[base+i][s][j] = sigmoid_dev(gate[i]);
            }
        }
    } else if constexpr (TM == 4u) {
        // Accumulate all four gates before masking off seven of eight
        // lanes. Use the first active row for unused tail lanes.
        float gate[4];
#pragma unroll
        for (uint32_t u = 0; u < 4u; u += 2) {
            if constexpr (PairLoads) {
                // Issue both LDS tiles and scales before the first dot.
                const uint32_t i = first + u < a.M ? u : 0u;
                const uint32_t j1 = first + u + 1 < a.M ? u + 1 : 0u;
                const uint4 a0 = q[i][2*g], a1 = q[i][2*g+1];
                const uint4 b0 = q[j1][2*g], b1 = q[j1][2*g+1];
                const float da = d[i][g], db = d[j1][g];
                Q4_SCHED_BARRIER();
                gate[u] = vjred::sum8_dpp((f16_bits_to_f32(scale)*da) * float(dot16_q8_i32(w0,a0)+dot16_q8_i32(w1,a1)));
                gate[u+1] = vjred::sum8_dpp((f16_bits_to_f32(scale)*db) * float(dot16_q8_i32(w0,b0)+dot16_q8_i32(w1,b1)));
            } else {
                gate[u] = gate_at(first + u < a.M ? u : 0u);
                gate[u+1] = gate_at(first + u + 1 < a.M ? u + 1 : 0u);
            }
        }
        if (!g) {
#pragma unroll
            for (uint32_t u = 0; u < 4u; ++u) gates[u][s][j] = sigmoid_dev(gate[u]);
        }
    } else {
#pragma unroll 2
        for (uint32_t u = 0; u < TM; ++u) {
            if (first + u >= a.M) break;
            const float gate = gate_at(u);
            if (!g) gates[u][s][j] = sigmoid_dev(gate);
        }
    }
    const uint32_t u = t >> 5, lane = t & 31u, m = first + u;
    // Only the two output waves start their residual reads here. Gates
    // have already been computed; no extra values live across the dots.
    float residual[kHc]{};
    if constexpr (Overlap) {
        if (u < TM && m < a.M) {
#pragma unroll
            for (uint32_t r = 0; r < kHc; ++r)
                residual[r] = VJ_GLOBAL_PTR(const float, a.xn)[m*kHcDim + r*kD + blockIdx.x*32u + lane];
        }
        Q4_SCHED_BARRIER();
    }
    __syncthreads();
    if (t < ((TM+1u)/2u)*64u) {
        const bool active = u < TM && m < a.M;
        const uint32_t i = blockIdx.x * 32u + lane;
        float v = 0.f;
        if (active) {
#pragma unroll
            for (uint32_t r = 0; r < kHc; ++r)
                v = fmaf(Overlap ? residual[r] : VJ_GLOBAL_PTR(const float, a.xn)[m*kHcDim + r*kD + i], gates[u][r][lane], v);
            v *= .25f;
            if (a.out_f32) VJ_GLOBAL_PTR(float, a.out_f32)[m*kD+i] = v;
        }
        quant32_halfwave(v, active ? VJ_GLOBAL_PTR(int8_t, a.out_xq) + m*kD+i : nullptr,
                         active && !lane ? VJ_GLOBAL_PTR(float, a.out_xd) + m*64u+blockIdx.x : nullptr,
                         active && !lane ? VJ_GLOBAL_PTR(int32_t, a.out_xs) + m*64u+blockIdx.x : nullptr);
    }
}
// Weight rows are [column][stream][256]. Each half wave owns all four
// gates of one column. Duplicate the 256-value quantizer within a wave:
// only the final 32-column output quantization needs a block barrier.
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_stripe1(const HcUpMixKA a) {
    __shared__ uint4 q[16][16];
    __shared__ float d[16][8], mixed[32];
    const uint32_t t = threadIdx.x, wave = t >> 6, lane = t & 63u;
    const uint32_t g = lane & 7u, j = t >> 5, col = blockIdx.x*32u+j;
    const float* raw = VJ_GLOBAL_PTR(const float, a.raw);
    float activation[4], residual[4];
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        activation[i] = raw[i*64+lane];
        residual[i] = VJ_GLOBAL_PTR(const float,a.xn)[i*kD+col];
    }
    const uint32_t block = blockIdx.x*1024u+t;
    const Srd sq = make_srd(VJ_GLOBAL_PTR(const void,a.wq), kHcDim*256u);
    const Srd sd = make_srd(VJ_GLOBAL_PTR(const void,a.wd), kHcDim*16u);
    const uint4 w0 = buf_ld<uint4,3>(sq, block*32u);
    const uint4 w1 = buf_ld<uint4,3>(sq, block*32u+16u);
    const uint16_t scale = buf_ld<uint16_t,3>(sd, block*2u);
    Q4_SCHED_BARRIER();
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t k = i*64+lane;
        quant32_halfwave(silu_dev(activation[i]*.25f), reinterpret_cast<int8_t*>(q[wave])+k,
                         (lane&31u) ? nullptr : &d[wave][k>>5], nullptr);
    }
    if (!blockIdx.x && a.inject && t < kHc)
        VJ_GLOBAL_PTR(float,a.inject)[t] = 2.f*sigmoid_dev(raw[kHcLr+t]*.25f);
#ifdef Q4_EMU
    __syncthreads();
#else
    __builtin_amdgcn_wave_barrier();
#endif
    const int32_t dot = dot16_q8_i32(w0,q[wave][2*g])+dot16_q8_i32(w1,q[wave][2*g+1]);
    const float gate = sigmoid_dev(vjred::sum8_dpp((f16_bits_to_f32(scale)*d[wave][g])*float(dot)));
    const float gate1 = vjred::lane_xor<8>(gate);
    const float gate2 = vjred::lane_xor<16>(gate);
    const float gate3 = vjred::lane_xor<16>(gate1);
    if (!(lane&31u)) {
        float v = fmaf(residual[0],gate,0.f);
        v = fmaf(residual[1],gate1,v);
        v = fmaf(residual[2],gate2,v);
        mixed[j] = fmaf(residual[3],gate3,v)*.25f;
    }
    __syncthreads();
    if (t < 64) {
        const uint32_t out = blockIdx.x*32u+t;
        const float v = mixed[t&31];
        if (t < 32 && a.out_f32) VJ_GLOBAL_PTR(float,a.out_f32)[out] = v;
        quant32_halfwave(v, t < 32 ? VJ_GLOBAL_PTR(int8_t,a.out_xq)+out : nullptr,
            t ? nullptr : VJ_GLOBAL_PTR(float,a.out_xd)+blockIdx.x,
            t ? nullptr : VJ_GLOBAL_PTR(int32_t,a.out_xs)+blockIdx.x);
    }
}

// Issue the output half-wave's four residual reads before the gate join.
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_gate_first(const HcUpMixKA a) { hc_up_streams<1, true, true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_raw_first(const HcUpMixKA a) { hc_up_streams<1, true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_up_streams(const HcUpMixKA a) { hc_up_streams<1>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_pair4(const HcUpMixKA a) { hc_up_streams<4, true, true, false, true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_gate_first_m4(const HcUpMixKA a) { hc_up_streams<4, true, true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_raw_first_m4(const HcUpMixKA a) { hc_up_streams<4, true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_up_mix_m4_q8(const HcUpMixKA a) { hc_up_streams<4>(a); }
// Single check tile: pad the reduction tree, never the dot products.
#define Q4_HC_CHECK(Rows) \
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_check##Rows(HcUpMixKA a) { \
    a.M = Rows; \
    hc_up_streams<Rows, true, true, false, false, true, true>(a); \
}
Q4_HC_CHECK(2)
Q4_HC_CHECK(3)
Q4_HC_CHECK(4)
Q4_HC_CHECK(5)
Q4_HC_CHECK(6)
#undef Q4_HC_CHECK
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_lanes_batch(HcUpMixKA a) {
    hc_up_streams<8, true, false, false, false, false, true>(a);
}
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_lanes8(HcUpMixKA a) {
    a.M = 8;
    hc_up_streams<8, true, false, false, false, true, true>(a);
}
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_full8(HcUpMixKA a) {
    a.M = 8;
    hc_up_streams<8, true, false, false, false, true>(a);
}
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_quartet8(const HcUpMixKA a) { hc_up_streams<8, true, false, true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_raw_first_m8(const HcUpMixKA a) { hc_up_streams<8, true>(a); }
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_up_mix_m8_q8(const HcUpMixKA a) { hc_up_streams<8>(a); }

// 9 to 32 rows. The down product by quarters of the columns: a group holds 2048 columns of eight rows in LDS (one 16-byte load per
// thread), each wave multiplies them with one output row. The quarters of 32 outputs meet in card memory; the group that comes last
// adds them in the old order and makes silu and Q8 once, instead of all 64 groups of the up product. No group ever waits for another.
// More: rows of a group beyond eight (0, 2 or 4), multiplied in a second pass with the same weights.
template <uint32_t More>
__device__ __forceinline__ void hc_down_quarter(const HcDownQuarterKA& a) {
    __shared__ uint4 q[8 + More][128];
    __shared__ float d[8 + More][64];
    __shared__ uint32_t s_last;
    const uint32_t t = threadIdx.x, wave = Q4_UNIFORM(t >> 6), lane = t & 63u;
    const uint32_t quarter = blockIdx.y & 3u, block = blockIdx.y >> 2, first = blockIdx.x * a.tile;
    const uint32_t row = block * 16u + wave, tile = t >> 7, col = t & 127u;
    const uint32_t r = row < a.rows ? row : 0u;
    const Srd sq = make_srd(VJ_GLOBAL_PTR(const void, a.wq), a.rows * 8192u);
    const Srd sd = make_srd(VJ_GLOBAL_PTR(const void, a.wd), a.rows * 512u);
    const Srd sx = make_srd(VJ_GLOBAL_PTR(const void, a.xq), a.M * 8192u);
    const Srd ss = make_srd(VJ_GLOBAL_PTR(const void, a.xd), a.M * 1024u);
    const uint32_t m = first + tile < a.M ? first + tile : first;
    const uint4 x = buf_ld<uint4>(sx, m * 8192u + quarter * 2048u + col * 16u);
    float scale = 0.f;
    const bool scales = wave < 8u + More, more = (wave >> 1) < More;
    if (scales) scale = buf_ld<float>(ss, (first + wave < a.M ? first + wave : first) * 1024u + quarter * 256u + lane * 4u);
    uint4 x8{};
    if (more) x8 = buf_ld<uint4>(sx, (first + tile + 8u < a.M ? first + tile + 8u : first) * 8192u + quarter * 2048u + col * 16u);
    const uint32_t soff = r * 8192u + quarter * 2048u, doff = r * 512u + quarter * 128u;
    const uint4 w0 = buf_ld<uint4, 3>(sq, lane * 16u, soff);
    const uint4 w1 = buf_ld<uint4, 3>(sq, lane * 16u + 1024u, soff);
    const uint16_t s0 = buf_ld<uint16_t, 3>(sd, lane & ~1u, doff);
    const uint16_t s1 = buf_ld<uint16_t, 3>(sd, (lane & ~1u) + 64u, doff);
    Q4_SCHED_BARRIER();
    q[tile][col] = x;
    if (scales) d[wave][lane] = scale;
    if (more) q[tile + 8u][col] = x8;
    __syncthreads();
    float* part = VJ_GLOBAL_PTR(float, a.part);
    if (row < a.rows) {
        auto product = [&](uint32_t u) {
            const float p = fmaf(f16_bits_to_f32(s0) * d[u][lane >> 1], float(dot16_q8_i32(w0, q[u][lane])), 0.f);
            return fmaf(f16_bits_to_f32(s1) * d[u][(lane >> 1) + 32u], float(dot16_q8_i32(w1, q[u][lane + 64u])), p);
        };
        float v[8];
#pragma unroll
        for (uint32_t u = 0; u < 8u; ++u) {
            v[u] = product(u);
            Q4_SCHED_BARRIER();
        }
        vjred::sum<8>(v, 64u, lane);
        if (lane < 8u && first + lane < a.M) part[((first + lane) * 4u + quarter) * 260u + row] = v[0];
        if constexpr (More > 0u) {
            float z[More];
#pragma unroll
            for (uint32_t u = 0; u < More; ++u) {
                z[u] = product(8u + u);
                Q4_SCHED_BARRIER();
            }
            vjred::sum<More>(z, 64u, lane);
            const uint32_t m8 = first + 8u + lane;
            if (lane + 8u < a.tile && m8 < a.M) part[(m8 * 4u + quarter) * 260u + row] = z[0];
        }
    }
#ifndef Q4_EMU
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#endif
    // Waves without work in the epilogue end here: a barrier waits for the living waves only (Vega ISA, S_BARRIER), and their slots
    // let the next group begin while this one finishes.
    if (t >= (8u + More) * 32u) return;
    __syncthreads();
    const uint32_t set = block >> 1;
    if (!t) {
        uint32_t* cnt = VJ_GLOBAL_PTR(uint32_t, a.done) + blockIdx.x * kHcDownSets + set;
#ifdef Q4_EMU
        const uint32_t done = (*cnt)++ + 1u;
#else
        const uint32_t done = __atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL) + 1u;
#endif
        s_last = done == (set < 8u ? 8u : 4u);
        if (s_last) *cnt = 0u;
    }
    __syncthreads();
    if (!s_last) return;
    const uint32_t u = t >> 5, k = t & 31u, out = set * 32u + k, mr = first + u;
    const bool active = u < a.tile && mr < a.M && out < a.rows;
    float p[4]{};
    if (active) {
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) {
            const float* at = part + (mr * 4u + i) * 260u + out;
#ifdef Q4_EMU
            p[i] = *at;
#else
            p[i] = __builtin_bit_cast(float, __atomic_load_n(reinterpret_cast<const uint32_t*>(at), __ATOMIC_RELAXED));  // written by other groups: past the L1 cache
#endif
        }
    }
    const float raw = p[0] + p[1] + p[2] + p[3];
    if (set < 8u) {
        quant32_halfwave(silu_dev(raw * .25f), active ? VJ_GLOBAL_PTR(int8_t, a.lo_xq) + mr * 256u + out : nullptr,
                         active && !k ? VJ_GLOBAL_PTR(float, a.lo_xd) + mr * 8u + set : nullptr, nullptr);
    } else if (active && a.inject) {
        VJ_GLOBAL_PTR(float, a.inject)[mr * kHc + k] = 2.f * sigmoid_dev(raw * .25f);
    }
}

// The up product for eight rows: a wave owns all four gates of two columns, so the residuals are read next to the weights and the
// sum over the streams stays in the wave. LDS holds only the eight quantized inputs and the 32 x 8 outputs.
// Grid: (64, ceil(M / 8)), block 1024.
template <uint32_t More>
__device__ __forceinline__ void hc_up_rows(const HcUpRowsKA& a) {
    __shared__ uint4 q[8 + More][16];
    __shared__ float d[8 + More][8], mixed[8 + More][34];
    const uint32_t t = threadIdx.x, wave = Q4_UNIFORM(t >> 6), lane = t & 63u;
    const uint32_t g = lane & 7u, s = (lane >> 3) & 3u, j = wave * 2u + (lane >> 5), first = blockIdx.x * a.tile;
    const uint32_t col = blockIdx.y * 32u + j;
    const Srd sq = make_srd(VJ_GLOBAL_PTR(const void, a.wq), kHcDim * 256u);
    const Srd sd = make_srd(VJ_GLOBAL_PTR(const void, a.wd), kHcDim * 16u);
    const Srd sr = make_srd(VJ_GLOBAL_PTR(const void, a.xn), a.M * kHcDim * 4u);
    uint4 x{};
    float scale8 = 0.f;
    const bool wide = t < (8u + More) * 16u, narrow = t < (8u + More) * 8u;
    if (wide) {
        const uint32_t m = first + (t >> 4) < a.M ? first + (t >> 4) : first;
        x = buf_ld<uint4>(make_srd(VJ_GLOBAL_PTR(const void, a.lo_xq), a.M * 256u), m * 256u + (t & 15u) * 16u);
        if (narrow) {
            const uint32_t n = first + (t >> 3) < a.M ? first + (t >> 3) : first;
            scale8 = buf_ld<float>(make_srd(VJ_GLOBAL_PTR(const void, a.lo_xd), a.M * 32u), (n * 8u + g) * 4u);
        }
    }
    const uint32_t b = (s * kD + col) * 8u + g;
    const uint4 w0 = buf_ld<uint4, 3>(sq, b * 32u);
    const uint4 w1 = buf_ld<uint4, 3>(sq, b * 32u + 16u);
    const uint16_t scale = buf_ld<uint16_t, 3>(sd, b * 2u);
    const uint32_t mr = first + g < a.M ? first + g : first;
    const float residual = buf_ld<float>(sr, (mr * kHcDim + s * kD + col) * 4u);
    Q4_SCHED_BARRIER();
    if (wide) {
        q[t >> 4][((t & 1u) << 3) + ((t >> 1) & 7u)] = x;  // first halves of the eight groups side by side: no bank twice
        if (narrow) d[t >> 3][g] = scale8;
    }
    __syncthreads();
    auto product = [&](uint32_t u) {
        const int32_t v = dot16_q8_i32(w0, q[u][g]) + dot16_q8_i32(w1, q[u][g + 8u]);
        return (f16_bits_to_f32(scale) * d[u][g]) * float(v);
    };
    // Lane g + 8 s holds the gate of row g and stream s. Same chain of fused additions as before, one stream after the other.
    auto mix = [&](float res, float sum, uint32_t base, uint32_t n) {
        const float gate = sigmoid_dev(sum);
        const float g1 = vjred::lane_xor<8>(gate), r1 = vjred::lane_xor<8>(res);
        const float g2 = vjred::lane_xor<16>(gate), r2 = vjred::lane_xor<16>(res);
        const float g3 = vjred::lane_xor<8>(g2), r3 = vjred::lane_xor<8>(r2);
        if (!s && g < n) {
            float v = fmaf(res, gate, 0.f);
            v = fmaf(r1, g1, v);
            v = fmaf(r2, g2, v);
            mixed[base + g][j] = fmaf(r3, g3, v) * .25f;
        }
    };
    float dot[8];
#pragma unroll
    for (uint32_t u = 0; u < 8u; ++u) {
        dot[u] = product(u);
        Q4_SCHED_BARRIER();
    }
    float residual8 = 0.f;
    if constexpr (More > 0u) {  // only now: before the products it would cost a register too many for two groups per unit
        const uint32_t m8 = first + 8u + (g & (More - 1u)) < a.M ? first + 8u + (g & (More - 1u)) : first;
        residual8 = buf_ld<float>(sr, (m8 * kHcDim + s * kD + col) * 4u);
    }
    vjred::step<1, 8, 1>(dot, g);
    vjred::step<2, 8, 2>(dot, g);
    vjred::step<4, 8, 4>(dot, g);
    mix(residual, dot[0], 0u, 8u);
    if constexpr (More > 0u) {
        float z[More];
#pragma unroll
        for (uint32_t u = 0; u < More; ++u) {
            z[u] = product(8u + u);
            Q4_SCHED_BARRIER();
        }
        vjred::step<1, More, 1>(z, g);
        vjred::step<2, More, 2>(z, g);
        vjred::step<4, More, 4>(z, g);
        mix(residual8, z[0], 8u, More);
    }
#ifndef Q4_EMU
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup");
#endif
    if (t >= (8u + More) * 32u) return;  // as above: only the writers stay
    __syncthreads();
    {
        const uint32_t u = t >> 5, k = t & 31u, m = first + u, i = blockIdx.y * 32u + k;
        const bool active = u < a.tile && m < a.M;
        const float v = active ? mixed[u][k] : 0.f;
        if (active && a.out_f32) VJ_GLOBAL_PTR(float, a.out_f32)[m * kD + i] = v;
        quant32_halfwave(v, active ? VJ_GLOBAL_PTR(int8_t, a.out_xq) + m * kD + i : nullptr,
                         active && !k ? VJ_GLOBAL_PTR(float, a.out_xd) + m * 64u + blockIdx.y : nullptr,
                         active && !k ? VJ_GLOBAL_PTR(int32_t, a.out_xs) + m * 64u + blockIdx.y : nullptr);
    }
}

// The rows a group takes (a.tile, hc_tile_rows) pick the kernel: 8, up to 10, up to 12.
#define Q4_HC_ROWS(Rows) \
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_down_quarter##Rows(const HcDownQuarterKA a) { hc_down_quarter<Rows - 8>(a); } \
extern "C" __global__ __launch_bounds__(1024) void vj_q4_hc_up_rows##Rows(const HcUpRowsKA a) { hc_up_rows<Rows - 8>(a); }
Q4_HC_ROWS(8)
Q4_HC_ROWS(10)
Q4_HC_ROWS(12)
#undef Q4_HC_ROWS

// 4. Fused HC combine + optional next-site grouped RMSNorm & Q8/xs quantize!
// Grid: (4, M), block: 256 threads (1 WG per (stream s, row m)).
extern "C" __global__ __launch_bounds__(256) void vj_q4_hc_combine(const HcCombineKA a) {
    __shared__ float s_part[4];
    const uint32_t tid = threadIdx.x;
    const uint32_t s = blockIdx.x;
    const uint32_t m = blockIdx.y;
    if (s >= kHc || m >= a.M) return;

    float* res = VJ_GLOBAL_PTR(float, a.res_hc) + uint64_t(m) * kHcDim + s * kD;
    const float* blk = VJ_GLOBAL_PTR(const float, a.block_out) + uint64_t(m) * kD;
    const float w_inj = VJ_GLOBAL_PTR(const float, a.inject)[uint64_t(m) * kHc + s];

    // All reads of a thread are requested together and the sums stay in registers for the norm.
    float v[8], b[8];
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) v[i] = res[i * 256u + tid], b[i] = blk[i * 256u + tid];
    float ss = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        v[i] = fmaf(b[i], w_inj, v[i]);
        ss = fmaf(v[i], v[i], ss);
    }
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) res[i * 256u + tid] = v[i];
    if (!a.next_norm) return;

    ss = vjred::sum64_dpp(ss);
    if ((tid & 63u) == 0u) s_part[tid >> 6] = ss;
    __syncthreads();
    if (tid == 0u) s_part[0] = rsqrtf((s_part[0] + s_part[1] + s_part[2] + s_part[3]) * (1.0f / static_cast<float>(kD)) + a.eps);
    __syncthreads();
    const float inv = s_part[0];

    const float* nw = VJ_GLOBAL_PTR(const float, a.next_norm) + s * kD;
    float* nxn = VJ_GLOBAL_PTR(float, a.next_xn) + uint64_t(m) * kHcDim + s * kD;
    int8_t* nxq = VJ_GLOBAL_PTR(int8_t, a.next_xq) + uint64_t(m) * kHcDim + s * kD;
    float* nxd = VJ_GLOBAL_PTR(float, a.next_xd) + uint64_t(m) * 256u + s * 64u;
    int32_t* nxs = VJ_GLOBAL_PTR(int32_t, a.next_xs) + uint64_t(m) * 256u + s * 64u;

    const uint32_t hwave = tid >> 5;
    const uint32_t hlane = tid & 31u;
    float w[8];
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) w[i] = nw[i * 256u + tid];
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t idx = i * 256u + tid;
        const float y = v[i] * inv * w[i];
        nxn[idx] = y;
        const uint32_t grp = i * 8u + hwave;
        quant32_halfwave(y, &nxq[idx], hlane == 0u ? &nxd[grp] : nullptr, hlane == 0u ? &nxs[grp] : nullptr);
    }
}

// 5. PLE block (layer 1): grouped norms + signed-sqrt sigmoid gate + dilated conv1d (k=4, dil=3, hist=9) + SiLU + res_hc add.
// Grid: (n_seqs), block: 256 threads. Runs sequentially over the tokens of each sequence (usually 1 in decode, <=32 in prefill).
extern "C" __global__ __launch_bounds__(256) void vj_q4_ple_mix(const PleMixKA a) {
    __shared__ float s_part[4];
    __shared__ float s_gate[4];
    const uint32_t tid = threadIdx.x;
    const uint32_t seq_idx = blockIdx.x;
    if (seq_idx >= a.n_seqs) return;

    const uint32_t* seq_ids = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids);
    const uint32_t* starts = VJ_GLOBAL_PTR(const uint32_t, a.seq_starts);
    const uint32_t row_beg = starts[seq_idx];
    const uint32_t row_end = starts[seq_idx + 1u];
    const uint32_t sid = seq_ids[row_beg];

    const float* nk = VJ_GLOBAL_PTR(const float, a.norm_key);
    const float* nq = VJ_GLOBAL_PTR(const float, a.norm_query);
    const float* nc = VJ_GLOBAL_PTR(const float, a.norm_conv);
    const float* cw = VJ_GLOBAL_PTR(const float, a.conv_w);
    float* hist = VJ_GLOBAL_PTR(float, a.conv_hist) + uint64_t(sid) * kPleConvHist * kHcDim;
    float* snap = (a.verify_mode && a.conv_snap)
                      ? (VJ_GLOBAL_PTR(float, a.conv_snap) + uint64_t(sid) * (kPleConvHist + kQ4MaxCheck) * kHcDim)
                      : nullptr;

    // Save initial 9-slot history into snap[0..8] for exact MTP rollback
    if (snap) {
        for (uint32_t k = 0u; k < kPleConvHist; ++k)
            for (uint32_t i = tid; i < kHcDim; i += 256u) snap[k * kHcDim + i] = hist[k * kHcDim + i];
        __syncthreads();
    }

    constexpr float kInvSqrtD = 0.0220970869f; // 1 / sqrt(2048)

#pragma unroll 1
    for (uint32_t m = row_beg; m < row_end; ++m) {
        const uint32_t tok_i = m - row_beg;
        float* res = VJ_GLOBAL_PTR(float, a.res_hc) + uint64_t(m) * kHcDim;
        const float* key = VJ_GLOBAL_PTR(const float, a.key) + uint64_t(m) * kHcDim;
        const float* val = VJ_GLOBAL_PTR(const float, a.val) + uint64_t(m) * kD;

        // Per-stream grouped RMSNorm of key & query + dot product -> signed-sqrt sigmoid gate
#pragma unroll 1
        for (uint32_t s = 0u; s < kHc; ++s) {
            const uint32_t off = s * kD;
            float ssk = 0.0f, ssq = 0.0f;
#pragma unroll 1
            for (uint32_t i = tid; i < kD; i += 256u) {
                const float kv = key[off + i], qv = res[off + i];
                ssk = fmaf(kv, kv, ssk);
                ssq = fmaf(qv, qv, ssq);
            }
            ssk = vjred::sum64_dpp(ssk);
            ssq = vjred::sum64_dpp(ssq);
            if ((tid & 63u) == 0u) s_part[tid >> 6] = ssk;
            __syncthreads();
            if (tid == 0u) s_part[0] = rsqrtf((s_part[0] + s_part[1] + s_part[2] + s_part[3]) * (1.0f / static_cast<float>(kD)) + a.eps);
            __syncthreads();
            const float inv_k = s_part[0];
            __syncthreads();
            if ((tid & 63u) == 0u) s_part[tid >> 6] = ssq;
            __syncthreads();
            if (tid == 0u) s_part[0] = rsqrtf((s_part[0] + s_part[1] + s_part[2] + s_part[3]) * (1.0f / static_cast<float>(kD)) + a.eps);
            __syncthreads();
            const float inv_q = s_part[0];
            __syncthreads();

            float dot = 0.0f;
#pragma unroll 1
            for (uint32_t i = tid; i < kD; i += 256u) {
                const float kn = key[off + i] * inv_k * nk[off + i];
                const float qn = res[off + i] * inv_q * nq[off + i];
                dot = fmaf(kn, qn, dot);
            }
            dot = vjred::sum64_dpp(dot);
            if ((tid & 63u) == 0u) s_part[tid >> 6] = dot;
            __syncthreads();
            if (tid == 0u) {
                const float sc = (s_part[0] + s_part[1] + s_part[2] + s_part[3]) * kInvSqrtD;
                const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
                const float sgn = sc > 0.0f ? 1.0f : (sc < 0.0f ? -1.0f : 0.0f);
                s_gate[s] = sigmoid_dev(sgn * mag);
            }
            __syncthreads();
        }

        // Compute val RMS once (same across streams since gated[s, j] = val[j] * gate[s]!)
        float ssv = 0.0f;
#pragma unroll 1
        for (uint32_t i = tid; i < kD; i += 256u) ssv = fmaf(val[i], val[i], ssv);
        ssv = vjred::sum64_dpp(ssv);
        if ((tid & 63u) == 0u) s_part[tid >> 6] = ssv;
        __syncthreads();
        if (tid == 0u) s_part[0] = (s_part[0] + s_part[1] + s_part[2] + s_part[3]) * (1.0f / static_cast<float>(kD));
        __syncthreads();
        const float val_ms = s_part[0];

        // For each stream: norm_conv(gated), dilated conv1d (t-9, t-6, t-3, t), shift history, update res_hc
#pragma unroll 1
        for (uint32_t s = 0u; s < kHc; ++s) {
            const float g = s_gate[s];
            const float inv_c = rsqrtf(val_ms * g * g + a.eps);
            const uint32_t off = s * kD;
#pragma unroll 1
            for (uint32_t i = tid; i < kD; i += 256u) {
                const uint32_t c = off + i;
                const float gv = val[i] * g;
                const float nv = gv * inv_c * nc[c];
                const float* w4 = cw + uint64_t(c) * 4u;
                const float h0 = hist[0u * kHcDim + c];
                const float h3 = hist[3u * kHcDim + c];
                const float h6 = hist[6u * kHcDim + c];
                const float conv = silu_dev(w4[0] * h0 + w4[1] * h3 + w4[2] * h6 + w4[3] * nv);
                if (snap && tok_i < kQ4MaxCheck) snap[(kPleConvHist + tok_i) * kHcDim + c] = nv;
#pragma unroll 1
                for (uint32_t k = 0u; k < 8u; ++k) hist[k * kHcDim + c] = hist[(k + 1u) * kHcDim + c];
                hist[8u * kHcDim + c] = nv;
                res[c] += gv + conv;
            }
        }
        __syncthreads();
    }
}

// The gate has no history dependence. Keep the original accumulation
// order (8 elements per lane, four wave sums) independently per stream.
extern "C" __global__ __launch_bounds__(256, 5) void vj_q4_ple_gate(const PleSplitKA ka) {
    const auto& a = ka.mix;
    const uint32_t t = threadIdx.x, s = blockIdx.x, m = blockIdx.y;
    const uint32_t off = s * kD, base = m * kHcDim + off;
    __shared__ float ks[4], qs[4], vs[4], dots[4];
    float k2 = 0.f, q2 = 0.f, v2 = 0.f;
#pragma unroll 4
    for (uint32_t i = t; i < kD; i += 256u) {
        const float k = VJ_GLOBAL_PTR(const float, a.key)[base+i];
        const float q = VJ_GLOBAL_PTR(const float, a.res_hc)[base+i];
        const float v = VJ_GLOBAL_PTR(const float, a.val)[m*kD+i];
        k2 = fmaf(k,k,k2); q2 = fmaf(q,q,q2); v2 = fmaf(v,v,v2);
    }
    k2 = vjred::sum64_dpp(k2); q2 = vjred::sum64_dpp(q2); v2 = vjred::sum64_dpp(v2);
    if (!(t & 63u)) { ks[t>>6] = k2; qs[t>>6] = q2; vs[t>>6] = v2; }
    __syncthreads();
    const float ik = rsqrtf((ks[0]+ks[1]+ks[2]+ks[3]) * (1.f/kD) + a.eps);
    const float iq = rsqrtf((qs[0]+qs[1]+qs[2]+qs[3]) * (1.f/kD) + a.eps);
    float dot = 0.f;
#pragma unroll 4
    for (uint32_t i = t; i < kD; i += 256u) {
        const float k = VJ_GLOBAL_PTR(const float, a.key)[base+i] * ik * VJ_GLOBAL_PTR(const float, a.norm_key)[off+i];
        const float q = VJ_GLOBAL_PTR(const float, a.res_hc)[base+i] * iq * VJ_GLOBAL_PTR(const float, a.norm_query)[off+i];
        dot = fmaf(k,q,dot);
    }
    dot = vjred::sum64_dpp(dot);
    if (!(t & 63u)) dots[t>>6] = dot;
    __syncthreads();
    if (!t) {
        const float sc = (dots[0]+dots[1]+dots[2]+dots[3]) * 0.0220970869f;
        const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
        const float g = sigmoid_dev((sc > 0.f ? 1.f : (sc < 0.f ? -1.f : 0.f)) * mag);
        const float ms = (vs[0]+vs[1]+vs[2]+vs[3]) * (1.f/kD);
        float* out = VJ_GLOBAL_PTR(float, ka.gates) + 2u * (m*kHc+s);
        out[0] = g;
        out[1] = rsqrtf(ms * g * g + a.eps);
    }
}

// One owner per channel. Stream history through registers over the
// chunk, writing it back once in chronological order for rollback/cache.
extern "C" __global__ __launch_bounds__(128, 5) void vj_q4_ple_conv(const PleSplitKA ka) {
    const auto& a = ka.mix;
    const uint32_t c = blockIdx.x * 128u + threadIdx.x;
    const uint32_t* starts = VJ_GLOBAL_PTR(const uint32_t, a.seq_starts);
    const uint32_t first = starts[blockIdx.y], end = starts[blockIdx.y+1];
    if (first == end) return;
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[first];
    float* hist = VJ_GLOBAL_PTR(float, a.conv_hist) + sid*kPleConvHist*kHcDim;
    // One descriptor, not nine 64-bit addresses live across the row loop.
    const Srd history = make_srd(hist, kPleConvHist*kHcDim*sizeof(float));
    float* snap = a.verify_mode && a.conv_snap ? VJ_GLOBAL_PTR(float, a.conv_snap) + sid*(kPleConvHist+kQ4MaxCheck)*kHcDim + c : nullptr;
    const float* w = VJ_GLOBAL_PTR(const float, a.conv_w) + 4u*c;
    const float nc = VJ_GLOBAL_PTR(const float, a.norm_conv)[c];
    float h[kPleConvHist];
#pragma unroll
    for (uint32_t k = 0; k < kPleConvHist; ++k) {
        h[k] = buf_ld<float>(history, c*sizeof(float), k*kHcDim*sizeof(float));
        if (snap) snap[k*kHcDim] = h[k];
    }
#pragma unroll 1
    for (uint32_t m = first; m < end; ++m) {
        const float* gate = VJ_GLOBAL_PTR(const float, ka.gates) + 2u*(m*kHc+c/kD);
        const float gv = VJ_GLOBAL_PTR(const float, a.val)[m*kD+c%kD] * gate[0];
        const float nv = gv * gate[1] * nc;
        const float conv = silu_dev(w[0]*h[0] + w[1]*h[3] + w[2]*h[6] + w[3]*nv);
        if (snap && m-first < kQ4MaxCheck) snap[(kPleConvHist+m-first)*kHcDim] = nv;
#pragma unroll
        for (uint32_t k = 1; k < kPleConvHist; ++k) h[k-1] = h[k];
        h[kPleConvHist-1] = nv;
        VJ_GLOBAL_PTR(float, a.res_hc)[m*kHcDim+c] += gv + conv;
    }
#pragma unroll
    for (uint32_t k = 0; k < kPleConvHist; ++k) hist[k*kHcDim+c] = h[k];
}

// 6. MTP stream add: res_hc[m, s, j] = e_proj[m, j] + h_proj[m*4 + s, j].
// Grid: (32, M), block: 256 threads.
extern "C" __global__ __launch_bounds__(256) void vj_q4_mtp_add_streams(const MtpAddStreamsKA a) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    const uint32_t m = blockIdx.y;
    if (idx >= kHcDim || m >= a.M) return;
    const uint32_t j = idx & (kD - 1u);
    const float* ep = VJ_GLOBAL_PTR(const float, a.e_proj) + uint64_t(m) * kD;
    const float* hp = VJ_GLOBAL_PTR(const float, a.h_proj) + uint64_t(m) * kHcDim;
    float* dst = VJ_GLOBAL_PTR(float, a.res_hc) + uint64_t(m) * kHcDim;
    dst[idx] = ep[j] + hp[idx];
}

// 7. Fused LM Head GEMV (Q8 or Q4) + 64-WG Top-2 Argmax!
// Batched template TM=1 (M=1) and TM=4 (M=2..32: streams the 500MB LM head ONCE per 4 chats!).
// Grid: (64, ceil(M / TM)), block: 256 threads (4 waves = 4 rows/iter).
template <bool IsQ4, uint32_t TM>
__device__ __forceinline__ void lm_head_impl(const LmHeadKA& a) {
    __shared__ uint4 s_xq[TM * 128u];
    __shared__ float s_xd[TM * 64u];
    __shared__ int32_t s_xs[TM * 64u];
    __shared__ float s_v1[TM * 4u], s_v2[TM * 4u];
    __shared__ uint32_t s_i1[TM * 4u];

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
    for (uint32_t i = tid; i < m_cur * 128u; i += 256u) s_xq[i] = reinterpret_cast<const uint4*>(xq)[i];
    for (uint32_t i = tid; i < m_cur * 64u; i += 256u) {
        s_xd[i] = xd[i];
        if constexpr (IsQ4) s_xs[i] = xs[i];
    }
    __syncthreads();

    const uint32_t chunk = (a.voc_local + 63u) >> 6;
    const uint32_t r_beg = wg * chunk;
    const uint32_t r_end = (r_beg + chunk) < a.voc_local ? (r_beg + chunk) : a.voc_local;

    const uint32_t w_row_bytes = IsQ4 ? 1024u : 2048u;
    const Srd swq = make_srd(VJ_GLOBAL_PTR(const void, a.wq), a.voc_local * w_row_bytes);
    const Srd swd = make_srd(VJ_GLOBAL_PTR(const void, a.wd), a.voc_local * 128u);

    float best1[TM], best2[TM];
    uint32_t idx1[TM];
#pragma unroll
    for (uint32_t t = 0u; t < TM; ++t) { best1[t] = -3.40282347e+38f; best2[t] = -3.40282347e+38f; idx1[t] = 0u; }

#pragma unroll 1
    for (uint32_t r = r_beg + wave; r < r_end; r += 4u) {
        float acc[TM];
        if constexpr (IsQ4) {
            const uint4 wp = buf_ld<uint4, 3>(swq, lane << 4, r * 1024u);
            const uint16_t d = buf_ld<uint16_t, 3>(swd, lane << 1, r * 128u);
            Q4_SCHED_BARRIER();
            const float ws = f16_bits_to_f32(d);
#pragma unroll 1
            for (uint32_t t = 0u; t < TM; ++t) {
                const uint32_t tc = t < m_cur ? t : 0u;
                const uint4 x0 = s_xq[tc * 128u + (lane << 1)];
                const uint4 x1 = s_xq[tc * 128u + ((lane << 1) | 1u)];
                acc[t] = (ws * s_xd[tc * 64u + lane]) * static_cast<float>(dot32_q4_i32(wp, x0, x1, s_xs[tc * 64u + lane]));
                Q4_SCHED_BARRIER();
            }
        } else {
            const uint4 w0 = buf_ld<uint4, 3>(swq, lane << 5, r * 2048u);
            const uint4 w1 = buf_ld<uint4, 3>(swq, (lane << 5) + 16u, r * 2048u);
            const uint16_t d = buf_ld<uint16_t, 3>(swd, lane << 1, r * 128u);
            Q4_SCHED_BARRIER();
            const float ws = f16_bits_to_f32(d);
#pragma unroll 1
            for (uint32_t t = 0u; t < TM; ++t) {
                const uint32_t tc = t < m_cur ? t : 0u;
                const uint4 x0 = s_xq[tc * 128u + (lane << 1)];
                const uint4 x1 = s_xq[tc * 128u + ((lane << 1) | 1u)];
                acc[t] = (ws * s_xd[tc * 64u + lane]) * static_cast<float>(dot16_q8_i32(w0, x0) + dot16_q8_i32(w1, x1));
                Q4_SCHED_BARRIER();
            }
        }
        vjred::sum<TM>(acc, 64u, lane);
        // After vjred::sum<TM>: lane t holds total for row t! Broadcast or keep per-lane!
        // For TM=1: lane 0 holds acc[0]. For TM=4: lanes 0..3 hold acc for t=0..3!
        if constexpr (TM == 1u) {
            if (lane == 0u) {
                if (a.out_logits) VJ_GLOBAL_PTR(float, a.out_logits)[uint64_t(m_base) * a.voc_local + r] = acc[0];
                if (acc[0] > best1[0]) { best2[0] = best1[0]; best1[0] = acc[0]; idx1[0] = r + a.voc_offset; }
                else if (acc[0] > best2[0]) { best2[0] = acc[0]; }
            }
        } else {
            if (lane < m_cur) {
                if (a.out_logits) VJ_GLOBAL_PTR(float, a.out_logits)[uint64_t(m_base + lane) * a.voc_local + r] = acc[0];
                if (acc[0] > best1[0]) { best2[0] = best1[0]; best1[0] = acc[0]; idx1[0] = r + a.voc_offset; }
                else if (acc[0] > best2[0]) { best2[0] = acc[0]; }
            }
        }
    }

    if (lane < m_cur) {
        s_v1[lane * 4u + wave] = best1[0];
        s_v2[lane * 4u + wave] = best2[0];
        s_i1[lane * 4u + wave] = idx1[0];
    }
    __syncthreads();

    if (tid < m_cur) {
        const uint32_t m = m_base + tid;
        float b1 = s_v1[tid * 4u], b2 = s_v2[tid * 4u];
        uint32_t i1 = s_i1[tid * 4u];
        for (uint32_t w = 1u; w < 4u; ++w) {
            if (s_v1[tid * 4u + w] > b1) {
                b2 = fmaxf(b1, s_v2[tid * 4u + w]);
                b1 = s_v1[tid * 4u + w];
                i1 = s_i1[tid * 4u + w];
            } else {
                b2 = fmaxf(b2, s_v1[tid * 4u + w]);
            }
        }
        VJ_GLOBAL_PTR(float, a.part_val1)[uint64_t(m) * 64u + wg] = b1;
        VJ_GLOBAL_PTR(uint32_t, a.part_idx1)[uint64_t(m) * 64u + wg] = i1;
        VJ_GLOBAL_PTR(float, a.part_val2)[uint64_t(m) * 64u + wg] = b2;
    }
}

extern "C" __global__ __launch_bounds__(256) void vj_q4_lm_head_q8(const LmHeadKA a) { lm_head_impl<false, 1u>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_lm_head_q4(const LmHeadKA a) { lm_head_impl<true, 1u>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_lm_head_m4_q8(const LmHeadKA a) { lm_head_impl<false, 4u>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_lm_head_m4_q4(const LmHeadKA a) { lm_head_impl<true, 4u>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_lm_head_m8_q8(const LmHeadKA a) { lm_head_impl<false, 8u>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_lm_head_m8_q4(const LmHeadKA a) { lm_head_impl<true, 8u>(a); }

// 8. Final 64-part Argmax reduction (1 wave64 per row m).
// Grid: (M), block: 64 threads.
extern "C" __global__ __launch_bounds__(64) void vj_q4_argmax_final(const ArgmaxFinalKA a) {
    __shared__ float s_v1[64], s_v2[64];
    __shared__ uint32_t s_i1[64];
    const uint32_t tid = threadIdx.x;
    const uint32_t m = blockIdx.x;
    if (m >= a.M) return;

    s_v1[tid] = tid < a.n_parts ? VJ_GLOBAL_PTR(const float, a.part_val1)[uint64_t(m) * a.n_parts + tid] : -3.40282347e+38f;
    s_i1[tid] = tid < a.n_parts ? VJ_GLOBAL_PTR(const uint32_t, a.part_idx1)[uint64_t(m) * a.n_parts + tid] : 0u;
    s_v2[tid] = tid < a.n_parts ? VJ_GLOBAL_PTR(const float, a.part_val2)[uint64_t(m) * a.n_parts + tid] : -3.40282347e+38f;
    __syncthreads();

    if (tid == 0u) {
        float b1 = s_v1[0], b2 = s_v2[0];
        uint32_t i1 = s_i1[0];
        for (uint32_t i = 1u; i < a.n_parts; ++i) {
            if (s_v1[i] > b1) {
                b2 = fmaxf(b1, s_v2[i]);
                b1 = s_v1[i];
                i1 = s_i1[i];
            } else {
                b2 = fmaxf(b2, s_v1[i]);
            }
        }
        VJ_GLOBAL_PTR(uint32_t, a.out_id)[m] = i1;
        VJ_GLOBAL_PTR(float, a.out_val1)[m] = b1;
        VJ_GLOBAL_PTR(float, a.out_margin)[m] = a.return_second ? b2 : b1 - b2;
    }
}

// 8b. Exact conv-history rollback kernel (supports both PLE linear shift and Linear 4-slot ring!).
// Grid: (ceil(dim / 256)), block: 256 threads.
extern "C" __global__ __launch_bounds__(256) void vj_q4_rollback_conv(const ConvRollbackKA a) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    if (c >= a.dim) return;
    const float* snap = VJ_GLOBAL_PTR(const float, a.snap) + uint64_t(a.sid) * (a.keep_len + kQ4MaxCheck) * a.dim;
    if (a.ring_pos_next != 0xFFFFFFFFu) {
        float* dst = VJ_GLOBAL_PTR(float, a.dst) + uint64_t(a.sid) * 4u * a.dim;
#pragma unroll 1
        for (uint32_t k = 0u; k < 3u; ++k) {
            const uint32_t slot = (a.ring_pos_next + 1u + k) & 3u;
            dst[slot * a.dim + c] = snap[(a.keep + k) * a.dim + c];
        }
    } else {
        float* dst = VJ_GLOBAL_PTR(float, a.dst) + uint64_t(a.sid) * a.keep_len * a.dim;
#pragma unroll 1
        for (uint32_t k = 0u; k < a.keep_len; ++k) {
            dst[k * a.dim + c] = snap[(a.keep + k) * a.dim + c];
        }
    }
}

// Grid: (dim / 256, M), block: 256 threads.
extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void vj_q4_row_gather(const RowGatherKA a) {
    const uint32_t c = blockIdx.x * 256u + threadIdx.x;
    const uint32_t row = VJ_GLOBAL_PTR(const uint32_t, a.rows)[blockIdx.y];
    VJ_GLOBAL_PTR(float, a.dst)[uint64_t(blockIdx.y) * a.dim + c] = VJ_GLOBAL_PTR(const float, a.res)[uint64_t(row) * a.dim + c];
}

// Short checks: one group per token. Eleven waves each send and poll one
// triple per lane. The four streams share the rounded sum through LDS.
extern "C" __global__ __launch_bounds__(1024) void vj_q4_ar_row(const ArHcCombineKA a) {
    constexpr uint32_t stride = 704; // ceil(2048/3) rounded up to Wave64
    __shared__ float sum[3*stride], partial[4][4], weights[4][1024];
    const uint32_t t = threadIdx.x, s = t >> 8, j = t & 255, m = blockIdx.y;
    const uint32_t me = a.ar.me, p = me == 0 ? 1 : 0, q = me == 2 ? 1 : 2;
    const uint32_t idx = m*1024+t, tag = a.ar.tag & 65535;
    const auto& h = a.hc;
    const uint32_t off = (m*4+s)*kD;
    float* res = VJ_GLOBAL_PTR(float,h.res_hc)+off;
    const float* src = VJ_GLOBAL_PTR(const float,h.block_out)+m*kD;
    const float* gamma = h.next_norm ? VJ_GLOBAL_PTR(const float,h.next_norm)+s*kD : res;
    float v[8], w[8];
    float b[3]{};
#pragma unroll
    for (uint32_t i = 0; i < 3; ++i)
        if (t < stride && t+i*stride < kD) b[i] = src[t+i*stride];
    const float inject = VJ_GLOBAL_PTR(const float,h.inject)[m*4+s];
    const Srd sr = make_srd(res,4*kD), sw = make_srd(gamma,4*kD);
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        v[i] = buf_ld<float>(sr,4*j,i*1024);
        w[i] = buf_ld<float>(sw,4*j,i*1024);
    }
    Q4_SCHED_BARRIER();
    uint64_t cell = 0;
    if (t < stride) {
        cell = (uint64_t(tag)<<48) | (uint64_t(f32_to_f16_bits(b[2]))<<32) |
                              (uint32_t(f32_to_f16_bits(b[1]))<<16) | f32_to_f16_bits(b[0]);
#ifdef Q4_EMU
        a.ar.tx[p][idx] = a.ar.tx[q][idx] = cell;
#else
        __builtin_nontemporal_store(cell,a.ar.tx[p]+idx);
        __builtin_nontemporal_store(cell,a.ar.tx[q]+idx);
#endif
    }
    Q4_SCHED_BARRIER();
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) weights[s][i*256+j] = w[i];
    bool ok = true;
    if (t < stride) {
        uint64_t x, y;
#ifdef Q4_EMU
        x = a.ar.rx[p][idx]; y = a.ar.rx[q][idx];
#else
        const uint64_t start = __builtin_amdgcn_s_memrealtime();
        for (;;) {
            asm volatile("global_load_dwordx2 %0, %2, off glc slc\n\tglobal_load_dwordx2 %1, %3, off glc slc\n\ts_waitcnt vmcnt(0)"
                         : "=&v"(x), "=&v"(y) : "v"(a.ar.rx[p]+idx), "v"(a.ar.rx[q]+idx) : "memory");
            if ((x>>48) == tag && (y>>48) == tag) break;
            const uint64_t waited = __builtin_amdgcn_s_memrealtime()-start;
            if (waited > 50000000ull || (waited > 1250ull && __atomic_load_n(a.ar.status,__ATOMIC_RELAXED))) {
                __atomic_store_n(a.ar.status,1u,__ATOMIC_RELAXED);
                ok = false;
                break;
            }
        }
#endif
#pragma unroll
        for (uint32_t i = 0; i < 3; ++i) {
            const float mine = f16_bits_to_f32(uint16_t(cell>>(16*i)));
            const float a0 = f16_bits_to_f32(uint16_t(x>>(16*i))), a1 = f16_bits_to_f32(uint16_t(y>>(16*i)));
            sum[t+i*stride] = me == 0 ? 0.f+mine+a0+a1 : me == 1 ? 0.f+a0+mine+a1 : 0.f+a0+a1+mine;
        }
    }
#ifdef Q4_EMU
    __syncthreads();
#else
    if (__syncthreads_or(!ok)) return;
#endif
    float ss = 0.f;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        v[i] = fmaf(sum[i*256+j],inject,v[i]);
        ss = fmaf(v[i],v[i],ss);
        res[i*256+j] = v[i];
    }
    if (!h.next_norm) return;
    ss = vjred::sum64_dpp(ss);
    if (!(j&63)) partial[s][j>>6] = ss;
    __syncthreads();
    const float inv = rsqrtf((partial[s][0]+partial[s][1]+partial[s][2]+partial[s][3])*(1.f/kD)+h.eps);
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t k = off+i*256+j;
        const float y = v[i]*inv*(i < 4 ? weights[s][i*256+j] : w[i]);
        VJ_GLOBAL_PTR(float,h.next_xn)[k] = y;
        quant32_halfwave(y,VJ_GLOBAL_PTR(int8_t,h.next_xq)+k,
            (j&31) ? nullptr : VJ_GLOBAL_PTR(float,h.next_xd)+(k>>5),
            (j&31) ? nullptr : VJ_GLOBAL_PTR(int32_t,h.next_xs)+(k>>5));
    }
}

#ifndef Q4_EMU
// 9. BAR0 P2P AllReduce for TP=3: sums a.count = M * 2048 floats across 3 cards in-place.
extern "C" __global__ __launch_bounds__(256) void vj_q4_allreduce(const vegajet::m5n::AllreduceKA a) {
    const uint32_t idx = blockIdx.x * 256u + threadIdx.x;
    const float v = idx < a.count ? a.x[idx] : 0.0f;
    vegajet::m5n::ar_exchange(a, v);
}

#endif

// 10. Exchange over cells (fp16, 8 bytes with a tag, as m5n::ar_cells) + HC combine + the next site's norm and Q8.
// Grid: (4 streams, M), block: 256 threads. Group s sends a quarter of row m's cells and reads all of them: thread t needs the values
// i * 256 + t, i = 0..7, which are the two values of the cells k * 256 + t, k = 0..3. No group waits for another one on its card.
// Ahead: the residual and the next norm's weights are read while the cells travel, not after the wait.
template<bool Ahead, bool Sent = false, bool Compact = false, bool Trace = false>
__device__ __forceinline__ void ar_hc_combine_impl(const ArHcCombineKA& a) {
    __shared__ float s_part[4];
    __shared__ uint32_t tail[Compact ? 128 : 1];
#ifndef Q4_EMU
    const uint32_t entry = Trace ? __builtin_amdgcn_s_memrealtime() : 0;
    uint32_t poll = 0, ready = 0;
#endif
    const uint32_t s = blockIdx.x, m = blockIdx.y, ltid = threadIdx.x;
    if (m >= a.hc.M) return;
    const uint32_t me = a.ar.me, tag = a.ar.tag & 0xFFFFu;
    const uint32_t p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u;
    float v[8], nv[8];
    float* res = VJ_GLOBAL_PTR(float, a.hc.res_hc) + (uint64_t(m) * kHc + s) * kD;
    constexpr unsigned prefetch = Compact ? 6 : 8;
    __shared__ float s_w[Ahead ? prefetch*256 : 1];
    float ahead[8], spare = 0;
    {
        const float* own = VJ_GLOBAL_PTR(const float, a.hc.block_out) + uint64_t(m) * kD;
        if constexpr (!Ahead) {
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) v[i] = own[i * 256u + ltid];
        } else {
            // Buffer reads: one offset register for all 24 instead of an address pair for every four.
            const Srd so = make_srd(own, kD * 4u), sr = make_srd(res, kD * 4u);
            if constexpr (Compact) {
                // Issue the tail with the first reads, not after waiting for v.
                const unsigned k = 6*256 + 192 + (ltid&63) + ((ltid&64)<<2);
                spare = buf_ld<float>(so, k*4u);
            }
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) v[i] = buf_ld<float>(so, ltid * 4u, i * 1024u);
            // Without a next norm any valid address will do: the values are not used then.
            const float* nw = a.hc.next_norm ? VJ_GLOBAL_PTR(const float, a.hc.next_norm) + s * kD : res;
#pragma unroll
            for (uint32_t i = 0u; i < 8u; ++i) nv[i] = buf_ld<float>(sr, ltid * 4u, i * 1024u);
            const Srd sn = make_srd(nw, kD * 4u);
#pragma unroll
            for (uint32_t i = 0u; i < prefetch; ++i) ahead[i] = buf_ld<float>(sn, ltid * 4u, i * 1024u);
            Q4_SCHED_BARRIER();
        }
    }
    auto bits = [](float x) { const _Float16 h = static_cast<_Float16>(x); uint16_t b; __builtin_memcpy(&b, &h, 2); return uint32_t(b); };
    auto value = [](uint32_t b) { const uint16_t u = uint16_t(b); _Float16 h; __builtin_memcpy(&h, &u, 2); return static_cast<float>(h); };
    const uint32_t row = m * 1024u + ltid;
    if constexpr (!Sent) {
        // Cell: tag, then three fp16 values of the same thread. Groups 0..2 send values 3s..3s+2, group 3 sends nothing.
        // One card has eight PCIe lanes: with 32 rows the time is the number of bytes.
        float x = v[0], y = v[1], z = v[2];
        x = s == 1u ? v[3] : s == 2u ? v[6] : x;
        y = s == 1u ? v[4] : s == 2u ? v[7] : y;
        z = s == 1u ? v[5] : s == 2u ? 0.0f : z;
        // Pack the last wave's stripes 6 and 7 into the unused halves of
        // waves 0 and 1 of group 2. Wave 2 still has a spare half.
        if constexpr (Compact) {
            if (s == 2 && ltid < 128) z = spare;
        }
        if (s < 3u && (!Compact || s != 2 || ltid < 192)) {
            const uint64_t cell = uint64_t(tag << 16 | bits(z)) << 32 | (bits(y) << 16 | bits(x));
#ifdef Q4_EMU
            a.ar.tx[p0][row+s*256] = a.ar.tx[p1][row+s*256] = cell;
#else
            __builtin_nontemporal_store(cell, a.ar.tx[p0] + row + s * 256u);
            __builtin_nontemporal_store(cell, a.ar.tx[p1] + row + s * 256u);
#endif
        }
    }
    if constexpr (Ahead) {
        Q4_SCHED_BARRIER();
#pragma unroll
        for (uint32_t i = 0u; i < prefetch; ++i) s_w[i * 256u + ltid] = ahead[i];
    }
    // Keep the six poll results and addresses below 40 VGPR: stage
    // residuals alongside gamma and hold local rounded halves in pairs.
    // Keep LDS small enough for six groups per CU.
    constexpr unsigned save = Compact ? 3 : 2;
    __shared__ float saved[Compact || Trace ? save*256 : 1];
    uint32_t local[4];
    if constexpr (Compact || Trace) {
#pragma unroll
        for (unsigned i=0; i<save; ++i) saved[i*256+ltid] = nv[i];
#pragma unroll
        for (unsigned i=0; i<4; ++i) local[i] = bits(v[2*i]) | (bits(v[2*i+1])<<16);
        Q4_SCHED_BARRIER();
    }
    uint64_t c0, c1, c2, c3, c4, c5;  // plain values: with an array of uint2 as asm outputs the compiler dropped the tag check
    {
        const uint64_t *r0 = a.ar.rx[p0] + row, *r1 = a.ar.rx[p1] + row;
#ifdef Q4_EMU
        const uint32_t third = Compact && ltid >= 192 ? 256 : 512;
        c0=r0[0]; c1=r0[256]; c2=r0[third]; c3=r1[0]; c4=r1[256]; c5=r1[third];
#else
        const uint64_t start = __builtin_amdgcn_s_memrealtime();
        if constexpr (Trace) poll = start;
        bool ok = true;
        for (;;) {
            // Last wave gets both remaining halves through LDS, not PCIe.
            if (Compact && ltid >= 192) {
                asm volatile("global_load_dwordx2 %0, %4, off offset:-2048 glc slc\n\tglobal_load_dwordx2 %1, %4, off glc slc\n\t"
                             "global_load_dwordx2 %2, %5, off offset:-2048 glc slc\n\tglobal_load_dwordx2 %3, %5, off glc slc\n\ts_waitcnt vmcnt(0)"
                             : "=&v"(c0), "=&v"(c1), "=&v"(c3), "=&v"(c4)
                             : "v"(r0+256), "v"(r1+256) : "memory");
                c2 = c1; c5 = c4;
            } else asm volatile("global_load_dwordx2 %0, %6, off offset:-2048 glc slc\n\tglobal_load_dwordx2 %1, %6, off glc slc\n\tglobal_load_dwordx2 %2, %6, off offset:2048 glc slc\n\t"
                         "global_load_dwordx2 %3, %7, off offset:-2048 glc slc\n\tglobal_load_dwordx2 %4, %7, off glc slc\n\tglobal_load_dwordx2 %5, %7, off offset:2048 glc slc\n\ts_waitcnt vmcnt(0)"
                         : "=&v"(c0), "=&v"(c1), "=&v"(c2), "=&v"(c3), "=&v"(c4), "=&v"(c5) : "v"(r0 + 256u), "v"(r1 + 256u) : "memory");
            const auto got = [&](uint64_t x) { return uint32_t(x >> 48) == tag; };
            if (got(c0) && got(c1) && got(c2) && got(c3) && got(c4) && got(c5)) break;
            const uint64_t waited = __builtin_amdgcn_s_memrealtime() - start;  // limits as in m5n::ar_cells
            if (waited > 50000000ull || (waited > 1250ull && __atomic_load_n(a.ar.status, __ATOMIC_RELAXED))) {
                __atomic_store_n(a.ar.status, 1u, __ATOMIC_RELAXED);
                ok = false;
                break;
            }
        }
        if constexpr (Trace) ready = __builtin_amdgcn_s_memrealtime();
#endif
        if constexpr (Compact) {
            if (ltid < 128) tail[ltid] = uint16_t(c2>>32) | (uint32_t(uint16_t(c5>>32))<<16);
        }
#ifdef Q4_EMU
        __syncthreads();
#else
        if (__syncthreads_or(!ok)) return;  // no wave may stay at a later barrier alone
#endif
        if constexpr (Compact) {
            if (ltid >= 192) {
                const uint32_t x = tail[ltid-192], y = tail[ltid-128];
                c2 = (x&65535u) | (y<<16); c5 = (x>>16) | (y&0xffff0000u);
            }
        }
    }
    if constexpr (Compact || Trace) {
#pragma unroll
        for (unsigned i=0; i<save; ++i) nv[i] = saved[i*256+ltid];
    }
    const uint64_t c[2][3] = {{c0, c1, c2}, {c3, c4, c5}};
    // Sum in rank order, every card with the rounded values, so all cards get the same bits.
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t sh = (i % 3u) * 16u;
        const float mine = value(Compact || Trace ? local[i/2] >> (16*(i&1)) : bits(v[i]));
        const float x0 = value(uint32_t(c[0][i / 3u] >> sh)), x1 = value(uint32_t(c[1][i / 3u] >> sh));
        v[i] = me == 0u ? 0.0f + mine + x0 + x1 : me == 1u ? 0.0f + x0 + mine + x1 : 0.0f + x0 + x1 + mine;
    }

    const float w_inj = VJ_GLOBAL_PTR(const float, a.hc.inject)[uint64_t(m) * kHc + s];
    if constexpr (Compact) {
        const float* nw = a.hc.next_norm ? VJ_GLOBAL_PTR(const float, a.hc.next_norm) + s*kD : res;
#pragma unroll
        for (unsigned i=prefetch; i<8; ++i) ahead[i] = nw[i*256+ltid];
        Q4_SCHED_BARRIER();
    }
    if constexpr (!Ahead) {
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) nv[i] = res[i * 256u + ltid];
    }
    float ss = 0.0f;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        nv[i] = fmaf(v[i], w_inj, nv[i]);
        ss = fmaf(nv[i], nv[i], ss);
    }
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) res[i * 256u + ltid] = nv[i];
    if (!a.hc.next_norm) return;

    ss = vjred::sum64_dpp(ss);
    if ((ltid & 63u) == 0u) s_part[ltid >> 6] = ss;
    __syncthreads();
    float w[8];
    {
        const float* nw = VJ_GLOBAL_PTR(const float, a.hc.next_norm) + s * kD;
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) w[i] = !Ahead ? nw[i * 256u + ltid] : i < prefetch ? s_w[i * 256u + ltid] : ahead[i];
    }
    const float inv = rsqrtf((s_part[0] + s_part[1] + s_part[2] + s_part[3]) * (1.0f / static_cast<float>(kD)) + a.hc.eps);

    float* nxn = VJ_GLOBAL_PTR(float, a.hc.next_xn) + (uint64_t(m) * kHc + s) * kD;
    int8_t* nxq = VJ_GLOBAL_PTR(int8_t, a.hc.next_xq) + (uint64_t(m) * kHc + s) * kD;
    float* nxd = VJ_GLOBAL_PTR(float, a.hc.next_xd) + (uint64_t(m) * kHc + s) * 64u;
    int32_t* nxs = VJ_GLOBAL_PTR(int32_t, a.hc.next_xs) + (uint64_t(m) * kHc + s) * 64u;

    const uint32_t hwave = ltid >> 5;
    const uint32_t hlane = ltid & 31u;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t idx = i * 256u + ltid;
        const float y = nv[i] * inv * w[i];
        nxn[idx] = y;
        const uint32_t grp = i * 8u + hwave;
        quant32_halfwave(y, &nxq[idx], hlane == 0u ? &nxd[grp] : nullptr, hlane == 0u ? &nxs[grp] : nullptr);
    }
#ifndef Q4_EMU
    if constexpr (Trace) {
        Q4_SCHED_BARRIER();
        const uint32_t end = __builtin_amdgcn_s_memrealtime();
        if (!(ltid&63)) {
            auto* p = a.ar.status + 16 + (tag % kArTraceTags)*kArTraceStride
                    + (m*16 + s*4 + (ltid>>6))*kArTraceWords;
            p[0]=tag; p[1]=entry; p[2]=poll; p[3]=ready; p[4]=end;
        }
    }
#endif
}
// The same exchange with a third fewer bytes for many rows (one card has only eight PCIe lanes): four fp16 values per cell and no tags.
// Lane t of a row sends values i * 256 + t: cell 0 holds i = 0..3, cell 1 i = 4..7. One 64-bit checksum per wave (128 cells) covers the
// data and the launch number; the receiver polls until data and checksum agree, so the order of arrival does not matter. Old or half
// arrived data passes with a chance of about 2^-64 per look. Layout of a row: 512 cells, then four checksums in one line.
struct ArSum { uint32_t lo, hi; };
__device__ __forceinline__ ArSum ar_mix(uint64_t c0, uint64_t c1, uint32_t k) {
    // k is odd and different in every lane; the four multipliers of a lane differ by odd factors
    const uint64_t h = uint64_t(uint32_t(c0)) * k + uint64_t(uint32_t(c0 >> 32)) * (k ^ 0x5bd1e994u)
                     + uint64_t(uint32_t(c1)) * (k ^ 0xc2b2ae34u) + uint64_t(uint32_t(c1 >> 32)) * (k ^ 0x27d4eb2eu);
    return {uint32_t(h), uint32_t(h >> 32)};
}
__device__ __forceinline__ uint32_t ar_total(uint32_t v) {
    int32_t x = int32_t(v);
    x = int32_t(uint32_t(x) + uint32_t(lane_xor_i32<1u>(x)));
    x = int32_t(uint32_t(x) + uint32_t(lane_xor_i32<2u>(x)));
    x = int32_t(uint32_t(x) + uint32_t(lane_xor_i32<4u>(x)));
    x = int32_t(uint32_t(x) + uint32_t(lane_xor_i32<8u>(x)));
    x = int32_t(uint32_t(x) + uint32_t(lane_xor_i32<16u>(x)));
    return uint32_t(x) + uint32_t(lane_xor_i32<32u>(x));
}
extern "C" __global__ __launch_bounds__(256) void vj_q4_ar_packed(const ArHcCombineKA a) {
    __shared__ float s_part[4], s_w[2048], s_r[2048];
    const uint32_t s = blockIdx.x, m = blockIdx.y, t = threadIdx.x, wave = Q4_UNIFORM(t >> 6), lane = t & 63u;
    if (m >= a.hc.M) return;
    const uint32_t me = a.ar.me, p0 = me == 0u ? 1u : 0u, p1 = me == 2u ? 1u : 2u;
    const uint32_t salt = a.ar.tag * 0x9e3779b1u + 0x7f4a7c15u;  // the launch number, spread over the checksum
    uint32_t mine[4];
    float* res = VJ_GLOBAL_PTR(float, a.hc.res_hc) + (uint64_t(m) * kHc + s) * kD;
    {
        auto bits = [](float x) { const _Float16 h = static_cast<_Float16>(x); uint16_t b; __builtin_memcpy(&b, &h, 2); return uint32_t(b); };
        float v[8], nv[8], ahead[8];
        const Srd so = make_srd(VJ_GLOBAL_PTR(const float, a.hc.block_out) + uint64_t(m) * kD, kD * 4u), sr = make_srd(res, kD * 4u);
        const Srd sn = make_srd(a.hc.next_norm ? VJ_GLOBAL_PTR(const float, a.hc.next_norm) + s * kD : res, kD * 4u);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) v[i] = buf_ld<float>(so, t * 4u, i * 1024u);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) nv[i] = buf_ld<float>(sr, t * 4u, i * 1024u);
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) ahead[i] = buf_ld<float>(sn, t * 4u, i * 1024u);
        Q4_SCHED_BARRIER();
#pragma unroll
        for (uint32_t i = 0u; i < 8u; ++i) { s_w[i * 256u + t] = ahead[i]; s_r[i * 256u + t] = nv[i]; }
        // Every lane keeps only its own rounded values while it waits.
#pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) mine[i] = bits(v[2u * i]) | bits(v[2u * i + 1u]) << 16;
        Q4_SCHED_BARRIER();
    }
    auto value = [](uint32_t b) { const uint16_t u = uint16_t(b); _Float16 h; __builtin_memcpy(&h, &u, 2); return static_cast<float>(h); };
    const uint32_t row = m * 1024u;
    if (s == t >> 7) {  // group 0 sends for waves 0 and 1, group 1 for waves 2 and 3
        const uint64_t c0 = uint64_t(mine[1]) << 32 | mine[0], c1 = uint64_t(mine[3]) << 32 | mine[2];
        const ArSum h = ar_mix(c0, c1, (lane * 0x9e3779b1u + 0x165667b1u) | 1u);
        const uint64_t sum = uint64_t(ar_total(h.hi) ^ salt) << 32 | (ar_total(h.lo) + salt);
#ifdef Q4_EMU
        for (uint32_t p : {p0, p1}) { a.ar.tx[p][row + t] = c0; a.ar.tx[p][row + 256u + t] = c1; if (!lane) a.ar.tx[p][row + 512u + wave] = sum; }
#else
        uint64_t *x0 = a.ar.tx[p0] + row, *x1 = a.ar.tx[p1] + row;
        __builtin_nontemporal_store(c0, x0 + t);
        __builtin_nontemporal_store(c1, x0 + 256u + t);
        __builtin_nontemporal_store(c0, x1 + t);
        __builtin_nontemporal_store(c1, x1 + 256u + t);
        if (!lane) {
            __builtin_nontemporal_store(sum, x0 + 512u + wave);
            __builtin_nontemporal_store(sum, x1 + 512u + wave);
        }
#endif
    }
    uint64_t c0, c1, c2, c3;
    {
        auto same = [](const uint64_t* p) {  // the same in every lane, which the compiler does not see
            const uint64_t x = uint64_t(p);
            return reinterpret_cast<const uint64_t*>(uint64_t(uint32_t(Q4_UNIFORM(uint32_t(x >> 32)))) << 32 | uint32_t(Q4_UNIFORM(uint32_t(x))));
        };
        const uint64_t *r0 = same(a.ar.rx[p0] + row), *r1 = same(a.ar.rx[p1] + row);
#ifdef Q4_EMU
        r0 += t; r1 += t;
        c0 = r0[0]; c1 = r0[256]; c2 = r1[0]; c3 = r1[256];
        __syncthreads();
#else
        const Srd q0 = make_srd(r0, 4096u), q1 = make_srd(r1, 4096u);
        // Even lanes read the checksum of the first peer, odd lanes that of the second.
        const uint64_t *w0 = r0 + 512u + wave, *w1 = r1 + 512u + wave;
        const uint32_t gap = uint32_t(uint64_t(w1) - uint64_t(w0));  // the peers' cells lie in one buffer, the first peer first
        const Srd qs = make_srd(w0, gap + 8u);
        const uint64_t start = __builtin_amdgcn_s_memrealtime();
        bool ok = true;
        for (;;) {
            asm volatile("" : : : "memory");  // the loads may not leave the loop
            auto cell = [&](const Srd& r, uint32_t soff) { return __builtin_bit_cast(uint64_t, buf_ld<uint2, 3>(r, t * 8u, soff)); };
            c0 = cell(q0, 0u); c1 = cell(q0, 2048u); c2 = cell(q1, 0u); c3 = cell(q1, 2048u);
            const uint64_t want = __builtin_bit_cast(uint64_t, buf_ld<uint2, 3>(qs, (lane & 1u) * gap, 0u));
            uint32_t k = (lane * 0x9e3779b1u + 0x165667b1u) | 1u;
            asm("" : "+v"(k));  // otherwise the four multipliers wait in eight registers outside the loop
            const ArSum h0 = ar_mix(c0, c1, k);
            const uint32_t lo0 = ar_total(h0.lo), hi0 = ar_total(h0.hi);
            Q4_SCHED_BARRIER();
            const ArSum h1 = ar_mix(c2, c3, k);
            const uint32_t lo1 = ar_total(h1.lo), hi1 = ar_total(h1.hi);
            const uint32_t lo = lane & 1u ? lo1 : lo0, hi = lane & 1u ? hi1 : hi0;
            // The wave decides as one: a lane that left alone would be missing in the next checksum.
            if (!__builtin_amdgcn_ballot_w64(uint32_t(want) != lo + salt || uint32_t(want >> 32) != (hi ^ salt))) break;
            const uint64_t waited = __builtin_amdgcn_s_memrealtime() - start;  // limits as in m5n::ar_cells
            if (__builtin_amdgcn_ballot_w64(waited > 50000000ull || (waited > 1250ull && __atomic_load_n(a.ar.status, __ATOMIC_RELAXED)))) {
                __atomic_store_n(a.ar.status, 1u, __ATOMIC_RELAXED);
                ok = false;
                break;
            }
        }
        if (__syncthreads_or(!ok)) return;  // no wave may stay at a later barrier alone
#endif
    }
    const uint32_t x0[4] = {uint32_t(c0), uint32_t(c0 >> 32), uint32_t(c1), uint32_t(c1 >> 32)};
    const uint32_t x1[4] = {uint32_t(c2), uint32_t(c2 >> 32), uint32_t(c3), uint32_t(c3 >> 32)};
    const float w_inj = VJ_GLOBAL_PTR(const float, a.hc.inject)[uint64_t(m) * kHc + s];
    float nv[8], ss = 0.0f;
    // Sum in rank order, every card with the rounded values, so all cards get the same bits.
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t sh = (i & 1u) * 16u;
        const float own = value(mine[i / 2u] >> sh), y0 = value(x0[i / 2u] >> sh), y1 = value(x1[i / 2u] >> sh);
        const float sum = me == 0u ? 0.0f + own + y0 + y1 : me == 1u ? 0.0f + y0 + own + y1 : 0.0f + y0 + y1 + own;
        nv[i] = fmaf(sum, w_inj, s_r[i * 256u + t]);
        ss = fmaf(nv[i], nv[i], ss);
        Q4_SCHED_BARRIER();
    }
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) res[i * 256u + t] = nv[i];
    if (!a.hc.next_norm) return;
    ss = vjred::sum64_dpp(ss);
    if (!lane) s_part[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_part[0] + s_part[1] + s_part[2] + s_part[3]) * (1.0f / static_cast<float>(kD)) + a.hc.eps);
    const uint64_t at = uint64_t(m) * kHc + s;
    const uint32_t hwave = t >> 5, hlane = t & 31u;
#pragma unroll
    for (uint32_t i = 0u; i < 8u; ++i) {
        const uint32_t idx = i * 256u + t, grp = i * 8u + hwave;
        const float y = nv[i] * inv * s_w[idx];
        VJ_GLOBAL_PTR(float, a.hc.next_xn)[at * kD + idx] = y;
        quant32_halfwave(y, VJ_GLOBAL_PTR(int8_t, a.hc.next_xq) + at * kD + idx, hlane == 0u ? VJ_GLOBAL_PTR(float, a.hc.next_xd) + at * 64u + grp : nullptr,
                         hlane == 0u ? VJ_GLOBAL_PTR(int32_t, a.hc.next_xs) + at * 64u + grp : nullptr);
        Q4_SCHED_BARRIER();
    }
}
extern "C" __global__ __launch_bounds__(256) void vj_q4_ar_compact(const ArHcCombineKA a) { ar_hc_combine_impl<true,false,true>(a); }
#ifndef Q4_EMU
extern "C" __global__ __launch_bounds__(256) void vj_q4_ar_trace(const ArHcCombineKA a) { ar_hc_combine_impl<true,false,false,true>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_ar_hc_combine(const ArHcCombineKA a) { ar_hc_combine_impl<false>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_ar_hc_receive(const ArHcCombineKA a) { ar_hc_combine_impl<false,true>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_ar_hc_ahead(const ArHcCombineKA a) { ar_hc_combine_impl<true>(a); }
#endif
