// SPDX-License-Identifier: AGPL-3.0-only
// Qwen4-35B-A3B MoE + Shared Expert kernels for gfx906:
//   1. vj_q4_router_logits: exact BF16 [256, 2048] router + FP32 shared_expert_gate scalar dot (65 WGs x M).
//   2. vj_q4_router_topk:   softmax over ALL 256 experts -> top-8 -> renormalize -> sigmoid(sh_gate) (M WGs).
//   3. vj_q4_moe_up:        fused gate+up + SiLU(gate)*up + Q8/xs quantize for all 9*M active slots (8 experts + shared).
//   4. vj_q4_moe_down:      fused weighted sum of all 9 slots directly into out[M, 2048] (zero atomics, zero temp buffer!).
#include "ops/kernels/q4/q4_dev.hiph"

using namespace vegajet::q4;

// 1. Exact BF16/F32 router logits [M, 256] + shared expert scalar gate [M].
// Batched template TM=1 (M=1) and TM=4 (M=2..32: streams router weights ONCE per 4 chats!).
// Uses 512-float LDS tiles (4 tiles x 512 = 2048 -> TM*2 KB LDS <= 8 KB!).
// Grid: (n_experts/4 + 1, ceil(M / TM)), block: 256 threads.
template <uint32_t TM>
__device__ __forceinline__ void router_logits_impl(const RouterLogitsKA& a) {
    __shared__ float4 s_x[TM * 128u]; // TM * 512 floats = TM * 2 KB (8 KB at TM=4!)
    __shared__ float s_w[4];
    const uint32_t tid = threadIdx.x;
    const uint32_t bx = blockIdx.x;
    const uint32_t m_base = blockIdx.y * TM;
    const uint32_t m_rem = m_base < a.M ? (a.M - m_base) : 0u;
    const uint32_t m_cur = m_rem < TM ? m_rem : TM;
    if (m_cur == 0u) return;

    const uint32_t n_exp_wgs = (a.n_experts + 3u) >> 2;
    const float* x_base = VJ_GLOBAL_PTR(const float, a.x) + uint64_t(m_base) * kD;

    if (bx == n_exp_wgs) {
        // Shared expert scalar gate dot product for all m_cur rows
        const float4* wg = reinterpret_cast<const float4*>(VJ_GLOBAL_PTR(const float, a.w_sh_gate));
#pragma unroll 1
        for (uint32_t t = 0u; t < m_cur; ++t) {
            const float4* x4 = reinterpret_cast<const float4*>(x_base + uint64_t(t) * kD);
            const float4 g0 = wg[tid], g1 = wg[tid + 256u];
            const float4 x0 = x4[tid], x1 = x4[tid + 256u];
            float acc = fmaf(g0.x, x0.x, fmaf(g0.y, x0.y, fmaf(g0.z, x0.z, g0.w * x0.w)));
            acc = fmaf(g1.x, x1.x, fmaf(g1.y, x1.y, fmaf(g1.z, x1.z, fmaf(g1.w, x1.w, acc))));
            acc = vjred::sum64_dpp(acc);
            if ((tid & 63u) == 0u) s_w[tid >> 6] = acc;
            __syncthreads();
            if (tid == 0u) VJ_GLOBAL_PTR(float, a.sh_gate)[m_base + t] = sigmoid_dev(s_w[0] + s_w[1] + s_w[2] + s_w[3]);
            __syncthreads();
        }
        return;
    }

    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t e = (bx << 2) + wave;
    const bool in = e < a.n_experts;

    float acc[TM];
#pragma unroll
    for (uint32_t t = 0u; t < TM; ++t) acc[t] = 0.0f;

    const Srd sw = a.is_f32 ? make_srd(VJ_GLOBAL_PTR(const void, a.w_router), a.n_experts * kD * 4u)
                            : make_srd(VJ_GLOBAL_PTR(const void, a.w_router), a.n_experts * kD * 2u);

    // 4 tiles of 512 floats = 2048 floats
#pragma unroll 1
    for (uint32_t k0 = 0u; k0 < kD; k0 += 512u) {
        for (uint32_t i = tid; i < (m_cur << 7); i += 256u) {
            const uint32_t t = i >> 7;
            const uint32_t c = i & 127u;
            s_x[i] = reinterpret_cast<const float4*>(x_base + uint64_t(t) * kD + k0)[c];
        }
        __syncthreads();

        if (in) {
            if (a.is_f32) {
                // 64 lanes x 2 float4s = 512 floats
                const uint32_t blk0 = (k0 >> 2) + (lane << 1);
                const float4 w0 = buf_ld<float4, 3>(sw, blk0 << 4, e * (kD * 4u));
                const float4 w1 = buf_ld<float4, 3>(sw, (blk0 + 1u) << 4, e * (kD * 4u));
                Q4_SCHED_BARRIER();
#pragma unroll 1
                for (uint32_t t = 0u; t < TM; ++t) {
                    const uint32_t tc = t < m_cur ? t : 0u;
                    const float4 xa = s_x[tc * 128u + (lane << 1)];
                    const float4 xb = s_x[tc * 128u + ((lane << 1) | 1u)];
                    acc[t] = fmaf(w0.x, xa.x, fmaf(w0.y, xa.y, fmaf(w0.z, xa.z, fmaf(w0.w, xa.w, acc[t]))));
                    acc[t] = fmaf(w1.x, xb.x, fmaf(w1.y, xb.y, fmaf(w1.z, xb.z, fmaf(w1.w, xb.w, acc[t]))));
                    Q4_SCHED_BARRIER();
                }
            } else {
                // 64 lanes x 8 bf16 (1 uint4 = 16 B) = 512 floats
                const uint32_t blk = (k0 >> 3) + lane;
                const uint4 w8 = buf_ld<uint4, 3>(sw, blk << 4, e * (kD * 2u));
                Q4_SCHED_BARRIER();
#pragma unroll 1
                for (uint32_t t = 0u; t < TM; ++t) {
                    const uint32_t tc = t < m_cur ? t : 0u;
                    const float4 xa = s_x[tc * 128u + (lane << 1)];
                    const float4 xb = s_x[tc * 128u + ((lane << 1) | 1u)];
                    acc[t] = fmaf(bf16_bits_to_f32(uint16_t(w8.x & 0xFFFFu)), xa.x, acc[t]);
                    acc[t] = fmaf(bf16_bits_to_f32(uint16_t(w8.x >> 16)),     xa.y, acc[t]);
                    acc[t] = fmaf(bf16_bits_to_f32(uint16_t(w8.y & 0xFFFFu)), xa.z, acc[t]);
                    acc[t] = fmaf(bf16_bits_to_f32(uint16_t(w8.y >> 16)),     xa.w, acc[t]);
                    acc[t] = fmaf(bf16_bits_to_f32(uint16_t(w8.z & 0xFFFFu)), xb.x, acc[t]);
                    acc[t] = fmaf(bf16_bits_to_f32(uint16_t(w8.z >> 16)),     xb.y, acc[t]);
                    acc[t] = fmaf(bf16_bits_to_f32(uint16_t(w8.w & 0xFFFFu)), xb.z, acc[t]);
                    acc[t] = fmaf(bf16_bits_to_f32(uint16_t(w8.w >> 16)),     xb.w, acc[t]);
                    Q4_SCHED_BARRIER();
                }
            }
        }
        __syncthreads();
    }

    if (in) {
        vjred::sum<TM>(acc, 64u, lane);
        if (lane < m_cur) VJ_GLOBAL_PTR(float, a.logits)[uint64_t(m_base + lane) * a.n_experts + e] = acc[0];
    }
}

extern "C" __global__ __launch_bounds__(256) void vj_q4_router_logits(const RouterLogitsKA a) { router_logits_impl<1u>(a); }
// Eight input rows share each weight load. The last group per tile does the shared gate.
// Adds up in the order of vj_q4_router_fused_m1, so one row and several rows give the same bits.
extern "C" __global__ __launch_bounds__(256) void vj_q4_router_logits_m8(const RouterLogitsKA a) {
    __shared__ float s_w[8][4];  // [input row][wave]
    const uint32_t bx = blockIdx.x;
    const uint32_t m_base = blockIdx.y * 8u;
    if (bx > a.n_experts || m_base >= a.M) return;
    const uint32_t m_cur = (a.M - m_base) < 8u ? (a.M - m_base) : 8u;
    const uint32_t tid = threadIdx.x;
    const bool gate = bx == a.n_experts;
    const float4* x4 = reinterpret_cast<const float4*>(VJ_GLOBAL_PTR(const float, a.x) + uint64_t(m_base) * kD);
    float4 w0, w1;
    if (gate || a.is_f32) {
        const float4* w = reinterpret_cast<const float4*>(gate ? VJ_GLOBAL_PTR(const float, a.w_sh_gate) : VJ_GLOBAL_PTR(const float, a.w_router) + uint64_t(bx) * kD);
        w0 = w[tid], w1 = w[tid + 256u];
    } else {
        const uint2* w = reinterpret_cast<const uint2*>(VJ_GLOBAL_PTR(const uint16_t, a.w_router) + uint64_t(bx) * kD);
        const uint2 b0 = w[tid], b1 = w[tid + 256u];
        w0 = float4{bf16_bits_to_f32(uint16_t(b0.x & 0xFFFFu)), bf16_bits_to_f32(uint16_t(b0.x >> 16)), bf16_bits_to_f32(uint16_t(b0.y & 0xFFFFu)), bf16_bits_to_f32(uint16_t(b0.y >> 16))};
        w1 = float4{bf16_bits_to_f32(uint16_t(b1.x & 0xFFFFu)), bf16_bits_to_f32(uint16_t(b1.x >> 16)), bf16_bits_to_f32(uint16_t(b1.y & 0xFFFFu)), bf16_bits_to_f32(uint16_t(b1.y >> 16))};
    }
    auto product = [&](uint32_t t, float4 x0, float4 x1) {
        float acc = 0.0f;
        if (gate || a.is_f32) {
            acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, w0.w * x0.w)));
            acc = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, fmaf(w1.z, x1.z, fmaf(w1.w, x1.w, acc))));
        } else {
            acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc); acc = fmaf(w0.z, x0.z, acc); acc = fmaf(w0.w, x0.w, acc);
            acc = fmaf(w1.x, x1.x, acc); acc = fmaf(w1.y, x1.y, acc); acc = fmaf(w1.z, x1.z, acc); acc = fmaf(w1.w, x1.w, acc);
        }
        acc = vjred::sum64_dpp(acc);
        if ((tid & 63u) == 0u) s_w[t][tid >> 6] = acc;
    };
#pragma unroll 1
    for (uint32_t t = 0; t < m_cur; t += 2u) {
        const float4* x = x4 + t * 512u + tid;
        const float4 a0 = x[0], a1 = x[256];
        const bool pair = t + 1u < m_cur;
        const float4 b0 = pair ? x[512] : float4{}, b1 = pair ? x[768] : float4{};
        Q4_SCHED_BARRIER();
        product(t, a0, a1);
        if (pair) product(t + 1u, b0, b1);
    }
    __syncthreads();
    if (tid < m_cur) {
        const float tot = s_w[tid][0] + s_w[tid][1] + s_w[tid][2] + s_w[tid][3];
        if (gate) VJ_GLOBAL_PTR(float, a.sh_gate)[m_base + tid] = sigmoid_dev(tot);
        else VJ_GLOBAL_PTR(float, a.logits)[uint64_t(m_base + tid) * a.n_experts + bx] = tot;
    }
}

// F32 router: use each activation for two experts before moving on.
// Keep the gate as an independent final row, including odd expert counts.
template<bool Fold>
__device__ __forceinline__ void router_pair8(const RouterLogitsKA& a) {
    __shared__ float part[2][8][4];
    const uint32_t first = blockIdx.y * 8u, e = blockIdx.x * 2u, tid = threadIdx.x;
    if (e > a.n_experts || first >= a.M) return;
    const uint32_t count = a.M - first < 8u ? a.M - first : 8u;
    const auto* x = reinterpret_cast<const float4*>(VJ_GLOBAL_PTR(const float, a.x)) + first*512u + tid;
    const auto* router = reinterpret_cast<const float4*>(VJ_GLOBAL_PTR(const float, a.w_router));
    const auto* gate = reinterpret_cast<const float4*>(VJ_GLOBAL_PTR(const float, a.w_sh_gate));
    const auto* p = (e == a.n_experts ? gate : router + e*512u) + tid;
    const auto* q = (e+1 >= a.n_experts ? gate : router + (e+1)*512u) + tid;
    const float4 w0 = p[0], w1 = p[256], u0 = q[0], u1 = q[256];
    auto dot = [](float4 w, float4 u, float4 a0, float4 a1) {
        float v = fmaf(w.x,a0.x,fmaf(w.y,a0.y,fmaf(w.z,a0.z,w.w*a0.w)));
        v = fmaf(u.x,a1.x,fmaf(u.y,a1.y,fmaf(u.z,a1.z,fmaf(u.w,a1.w,v))));
        return Fold ? v : vjred::sum64_dpp(v);
    };
#pragma unroll 1
    for (uint32_t t = 0; t < count; t += 2) {
        const auto* b = x + 512u*t;
        const auto* c = t+1 < count ? b+512 : b;
        const float4 a0=b[0], a1=b[256];
        float4 b0{}, b1{};
        if constexpr (!Fold) { b0=c[0]; b1=c[256]; }
        Q4_SCHED_BARRIER();
        const float v0=dot(w0,w1,a0,a1), v1=dot(u0,u1,a0,a1);
        if constexpr (Fold) {
            Q4_SCHED_BARRIER();
            b0=c[0]; b1=c[256];
        }
        const float v2=dot(w0,w1,b0,b1), v3=dot(u0,u1,b0,b1);
        if constexpr (Fold) {
            // Reduce two experts x two tokens together. Lanes 0..3 own
            // the four partials in the same xor-1/2/4/8/16/32 tree.
            float v[4] = {v0,v1,v2,v3};
            vjred::sum<4>(v,64u,tid&63u);
            if ((tid&63u) < 4u) part[tid&1u][t+((tid>>1)&1u)][tid>>6] = v[0];
        } else if (!(tid & 63u)) {
            part[0][t][tid>>6]=v0; part[1][t][tid>>6]=v1;
            part[0][t+1][tid>>6]=v2; part[1][t+1][tid>>6]=v3;
        }
    }
    __syncthreads();
    const uint32_t j = tid >> 3, t = tid & 7u;
    if (j < 2 && t < count && e+j <= a.n_experts) {
        const float v = part[j][t][0]+part[j][t][1]+part[j][t][2]+part[j][t][3];
        if (e+j == a.n_experts) VJ_GLOBAL_PTR(float, a.sh_gate)[first+t] = sigmoid_dev(v);
        else VJ_GLOBAL_PTR(float, a.logits)[(first+t)*a.n_experts+e+j] = v;
    }
}

extern "C" __global__ __launch_bounds__(256) void vj_q4_router_logits_pair8(const RouterLogitsKA a) { router_pair8<false>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_router_logits_fold(const RouterLogitsKA a) { router_pair8<true>(a); }

// Best top_k of 256 values, all threads together: every wave offers its largest value (lowest thread on a tie), the group takes the
// largest of the four (lowest wave on a tie), the winner drops out. Same choice as a scan from expert 0 upwards. Weights sum to 1.
__device__ __forceinline__ void pick_top(float p, uint32_t tid, uint32_t top_k, float* s_w, uint32_t* s_i, uint32_t* o_idx, float* o_w) {
#ifdef Q4_EMU
    __shared__ float s_p[256];
#endif
    float sum_top = 0.0f, kept = 0.0f;
#pragma unroll 1
    for (uint32_t k = 0u; k < top_k; ++k) {
        float m = vjred::max32_dpp(p);
        m = fmaxf(m, __shfl_xor(m, 32, 64));
#ifdef Q4_EMU
        __syncthreads();
        s_p[tid] = p;
        __syncthreads();
        uint32_t first = 0u;
        while (s_p[(tid & ~63u) + first] != m) ++first;
        __syncthreads();
#else
        const uint32_t first = uint32_t(__builtin_ctzll(__ballot(p == m)));
#endif
        if ((tid & 63u) == 0u) s_w[tid >> 6] = m, s_i[tid >> 6] = (tid & ~63u) + first;
        __syncthreads();
        float bv = s_w[0];
        uint32_t bi = s_i[0];
        for (uint32_t w = 1u; w < 4u; ++w) if (s_w[w] > bv) bv = s_w[w], bi = s_i[w];
        if (tid == bi) p = -2.0f;
        if (tid == k) kept = bv;
        if (tid == 0u) o_idx[k] = bi;
        sum_top += bv;
        __syncthreads();
    }
    if (tid < top_k) o_w[tid] = kept * (sum_top > 0.0f ? 1.0f / sum_top : 1.0f);
}

// Single-wave (64-lane) softmax + top-K over up to 256 experts: ZERO barriers, ZERO LDS on GPU!
// Matches pick_top / vj_q4_router_fused_m1 bit-for-bit (se0+se1+se2+se3 order and lowest-id ties).
template<bool Packed = false>
__device__ __forceinline__ uint32_t softmax_topk_wave64(
    bool active, const float* lg, uint32_t n_experts, uint32_t top_k, uint32_t lane,
    uint32_t* o_idx, float* o_w) {
#ifdef Q4_EMU
    __shared__ float s_p_emu[8][256];
    const uint32_t wave_emu = threadIdx.x >> 6;
#else
    if (!active) return 0;
#endif
    uint32_t winner = 0;
    float p0 = -1.0f, p1 = -1.0f, p2 = -1.0f, p3 = -1.0f;
    if (active) {
        const Srd slg = make_srd(lg, n_experts * 4u);
        const float v0 = (lane < n_experts) ? buf_ld<float, 1>(slg, lane << 2, 0u) : -3.40282347e+38f;
        const float v1 = ((lane + 64u) < n_experts) ? buf_ld<float, 1>(slg, (lane + 64u) << 2, 0u) : -3.40282347e+38f;
        const float v2 = ((lane + 128u) < n_experts) ? buf_ld<float, 1>(slg, (lane + 128u) << 2, 0u) : -3.40282347e+38f;
        const float v3 = ((lane + 192u) < n_experts) ? buf_ld<float, 1>(slg, (lane + 192u) << 2, 0u) : -3.40282347e+38f;
        Q4_SCHED_BARRIER();

        float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        mx = vjred::max32_dpp(mx);
        const float gmax = fmaxf(mx, __shfl_xor(mx, 32, 64));

        const float ev0 = (lane < n_experts) ? expf(v0 - gmax) : 0.0f;
        const float ev1 = ((lane + 64u) < n_experts) ? expf(v1 - gmax) : 0.0f;
        const float ev2 = ((lane + 128u) < n_experts) ? expf(v2 - gmax) : 0.0f;
        const float ev3 = ((lane + 192u) < n_experts) ? expf(v3 - gmax) : 0.0f;

        const float se0 = vjred::sum64_dpp(ev0);
        const float se1 = vjred::sum64_dpp(ev1);
        const float se2 = vjred::sum64_dpp(ev2);
        const float se3 = vjred::sum64_dpp(ev3);
        const float inv_sum = 1.0f / (se0 + se1 + se2 + se3);

        if (lane < n_experts) p0 = ev0 * inv_sum;
        if ((lane + 64u) < n_experts) p1 = ev1 * inv_sum;
        if ((lane + 128u) < n_experts) p2 = ev2 * inv_sum;
        if ((lane + 192u) < n_experts) p3 = ev3 * inv_sum;
    }

    float sum_top = 0.0f, kept = 0.0f;
#pragma unroll 1
    for (uint32_t k = 0u; k < top_k; ++k) {
        float bm = -1.0f;
        if (active) {
            const float lm = fmaxf(fmaxf(p0, p1), fmaxf(p2, p3));
            bm = vjred::max32_dpp(lm);
            bm = fmaxf(bm, __shfl_xor(bm, 32, 64));
        }
        uint32_t win_c = 0u, win_l = 0u, bi = 0u;
#ifdef Q4_EMU
        if (active) {
            s_p_emu[wave_emu][lane] = p0;
            s_p_emu[wave_emu][lane + 64u] = p1;
            s_p_emu[wave_emu][lane + 128u] = p2;
            s_p_emu[wave_emu][lane + 192u] = p3;
        }
        __syncthreads();
        if (active) {
            while (bi < 256u && s_p_emu[wave_emu][bi] != bm) ++bi;
            win_c = bi >> 6;
            win_l = bi & 63u;
        }
        __syncthreads();
#else
        const uint64_t b0 = __ballot(p0 == bm);
        const uint64_t b1 = __ballot(p1 == bm);
        const uint64_t b2 = __ballot(p2 == bm);
        const uint64_t b3 = __ballot(p3 == bm);
        if (b0)      { win_c = 0u; win_l = uint32_t(__builtin_ctzll(b0)); }
        else if (b1) { win_c = 1u; win_l = uint32_t(__builtin_ctzll(b1)); }
        else if (b2) { win_c = 2u; win_l = uint32_t(__builtin_ctzll(b2)); }
        else         { win_c = 3u; win_l = uint32_t(__builtin_ctzll(b3)); }
        bi = (win_c << 6) | win_l;
#endif
        if (active) {
            if constexpr (Packed) {
                // No divergent winner branch in the next maximum's dependency
                // chain. Keep the ballot tie break (lowest expert id).
                if (lane == bi) p0 = -2.f;
                if (lane + 64u == bi) p1 = -2.f;
                if (lane + 128u == bi) p2 = -2.f;
                if (lane + 192u == bi) p3 = -2.f;
            } else if (lane == win_l) {
                if (win_c == 0u) p0 = -2.0f;
                else if (win_c == 1u) p1 = -2.0f;
                else if (win_c == 2u) p2 = -2.0f;
                else p3 = -2.0f;
            }
            if (lane == k) { kept = bm; winner = bi; }
            if (!Packed && lane == 0u) o_idx[k] = bi;
            sum_top += bm;
        }
    }
    if (Packed && active && lane < top_k) o_idx[lane] = winner;
    if (active && lane < top_k) o_w[lane] = kept * (sum_top > 0.0f ? 1.0f / sum_top : 1.0f);
    return winner;
}

// 2. Softmax over ALL n_experts (<= 256) -> Top-K (8) -> Renormalize.
// Grid: (M), block: 64 or 256 threads (barrier-free single-wave on GPU!).
extern "C" __global__ __launch_bounds__(256) void vj_q4_router_topk(const RouterTopkKA a) {
    const uint32_t m = blockIdx.x;
    if (m >= a.M) return;
    const uint32_t tid = threadIdx.x;
    softmax_topk_wave64(tid < 64u,
                        VJ_GLOBAL_PTR(const float, a.logits) + uint64_t(m) * a.n_experts,
                        a.n_experts, a.top_k, tid & 63u,
                        VJ_GLOBAL_PTR(uint32_t, a.top_idx) + uint64_t(m) * a.top_k,
                        VJ_GLOBAL_PTR(float, a.top_w) + uint64_t(m) * a.top_k);
}

// 2c. FUSED M <= 4 Router Logits + Shared Gate + Last-WG 4-Wave Parallel Softmax & Top-K!
// Grid: (n_experts + 1, 1, 1) -> 257 WGs; eliminates all 40 vj_q4_router_topk launches at M=2..4!
// Bit-for-bit identical to vj_q4_router_fused_m1!
template<bool Pipeline, bool Eight, bool Pairs>
__device__ __forceinline__ void router_four_logits(const RouterFusedKA& a, uint32_t m_cur) {
    // Two four-wave tiles can share the completion counter and planner.
    constexpr uint32_t rows = Eight ? 8u : 4u;
    __shared__ float s_w[rows][4];

    const uint32_t id = threadIdx.x, tid = Eight ? id & 255u : id;
    const uint32_t first = Eight ? Q4_UNIFORM((id >> 8)*4u) : 0u;
    const uint32_t bx = blockIdx.x;
    const bool gate = (bx == a.n_experts);
    const float4* x4 = reinterpret_cast<const float4*>(VJ_GLOBAL_PTR(const float, a.x));

    float4 w0, w1;
    if (gate) {
        const Srd sw = make_srd(VJ_GLOBAL_PTR(const void, a.w_sh_gate), kD * 4u);
        w0 = buf_ld<float4, 3>(sw, tid << 4, 0u);
        w1 = buf_ld<float4, 3>(sw, (tid + 256u) << 4, 0u);
    } else if (a.is_f32) {
        const Srd sw = make_srd(VJ_GLOBAL_PTR(const void, a.w_router), a.n_experts * kD * 4u);
        const uint32_t ro = bx * (kD * 4u);
        w0 = buf_ld<float4, 3>(sw, tid << 4, ro);
        w1 = buf_ld<float4, 3>(sw, (tid + 256u) << 4, ro);
    } else {
        const Srd sw = make_srd(VJ_GLOBAL_PTR(const void, a.w_router), a.n_experts * kD * 2u);
        const uint32_t ro = bx * (kD * 2u);
        const uint2 b0 = buf_ld<uint2, 3>(sw, tid << 3, ro);
        const uint2 b1 = buf_ld<uint2, 3>(sw, (tid + 256u) << 3, ro);
        w0 = float4{bf16_bits_to_f32(uint16_t(b0.x & 0xFFFFu)), bf16_bits_to_f32(uint16_t(b0.x >> 16)),
                    bf16_bits_to_f32(uint16_t(b0.y & 0xFFFFu)), bf16_bits_to_f32(uint16_t(b0.y >> 16))};
        w1 = float4{bf16_bits_to_f32(uint16_t(b1.x & 0xFFFFu)), bf16_bits_to_f32(uint16_t(b1.x >> 16)),
                    bf16_bits_to_f32(uint16_t(b1.y & 0xFFFFu)), bf16_bits_to_f32(uint16_t(b1.y >> 16))};
    }

    auto product = [&](const float4& x0, const float4& x1) {
        float acc = 0.0f;
        if (gate || a.is_f32) {
            acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, w0.w * x0.w)));
            acc = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, fmaf(w1.z, x1.z, fmaf(w1.w, x1.w, acc))));
        } else {
            acc = fmaf(w0.x, x0.x, acc); acc = fmaf(w0.y, x0.y, acc); acc = fmaf(w0.z, x0.z, acc); acc = fmaf(w0.w, x0.w, acc);
            acc = fmaf(w1.x, x1.x, acc); acc = fmaf(w1.y, x1.y, acc); acc = fmaf(w1.z, x1.z, acc); acc = fmaf(w1.w, x1.w, acc);
        }
        return acc;
    };
    if constexpr (Pairs) {
        // Two independent activation rows per request and wave reduction.
        // The last pair can straddle the tail; never fetch past row M.
        static_assert(Eight && !Pipeline);
#pragma unroll 1
        for (uint32_t t = first; t < first+4u; t += 2) {
            const uint32_t i = (t < m_cur ? t : 0u)*512u + tid;
            const uint32_t j = (t+1 < m_cur ? t+1 : 0u)*512u + tid;
            const float4 a0 = x4[i], a1 = x4[i+256], b0 = x4[j], b1 = x4[j+256];
            Q4_SCHED_BARRIER();
            float v[2] = {product(a0,a1), product(b0,b1)};
            vjred::sum<2>(v, 64u, tid&63u);
            if ((tid&63u) < 2) s_w[t+(tid&1u)][tid>>6] = v[0];
        }
    }
    // Keep the next activation in flight while reducing this logit.
    float4 next0{}, next1{};
    if constexpr (Pipeline) {
        next0 = x4[tid];
        next1 = x4[tid + 256u];
    }
#pragma unroll 1
    for (uint32_t t = first; !Pairs && t < m_cur && t < first+4u; ++t) {
        const float4 x0 = Pipeline ? next0 : x4[t * 512u + tid];
        const float4 x1 = Pipeline ? next1 : x4[t * 512u + tid + 256u];
        if constexpr (Pipeline) {
            if (t+1 < m_cur) {
                next0 = x4[(t+1)*512u + tid];
                next1 = x4[(t+1)*512u + tid + 256u];
            }
        }
        Q4_SCHED_BARRIER();
        const float acc = vjred::sum64_dpp(product(x0,x1));
        if ((tid & 63u) == 0u) s_w[t][tid >> 6] = acc;
    }
    __syncthreads();

    if (id < m_cur) {
        const float tot = s_w[id][0] + s_w[id][1] + s_w[id][2] + s_w[id][3];
        if (gate) VJ_GLOBAL_PTR(float, a.sh_gate)[id] = sigmoid_dev(tot);
        else VJ_GLOBAL_PTR(float, a.logits)[uint64_t(id) * a.n_experts + bx] = tot;
    }
}

template<bool Pipeline, bool Plan = false, bool Packed = false, bool Eight = false, bool Pairs = false, bool Fold = false>
__device__ __forceinline__ void router_four(const RouterFusedKA& a, uint64_t tasks = 0, uint64_t count = 0) {
    __shared__ uint32_t s_is_last;
    constexpr uint32_t rows = Eight ? 8u : 4u;
    const uint32_t m_cur = Q4_UNIFORM(a.M < rows ? a.M : rows);
    const uint32_t id = threadIdx.x, tid = Eight ? id & 255u : id;
    const uint32_t n_wgs = (Fold ? a.n_experts/2 : a.n_experts)+1;
    if (blockIdx.x >= n_wgs || m_cur == 0u) return;
    if constexpr (Fold) {
        // Two F32 experts share both activation rows and one counter increment.
        static_assert(!Eight && Plan);
        router_pair8<true>({a.w_router,a.w_sh_gate,a.x,a.logits,a.sh_gate,m_cur,a.n_experts,1,0});
    } else router_four_logits<Pipeline,Eight,Pairs>(a,m_cur);
    __syncthreads();

    if (id == 0u) {
        __threadfence();
        uint32_t* cnt = VJ_GLOBAL_PTR(uint32_t, a.done_cnt);
        const uint32_t done = __atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL) + 1u;
        s_is_last = (done == n_wgs) ? 1u : 0u;
        if (s_is_last) *cnt = 0u;
    }
    __syncthreads();
    if (!s_is_last) return;

    // One wave per active row in the last workgroup.
    const uint32_t wave = Q4_UNIFORM(id >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t row = wave < m_cur ? wave : 0u;
    const uint32_t expert = softmax_topk_wave64<Packed>(wave < m_cur,
                        VJ_GLOBAL_PTR(const float, a.logits) + uint64_t(row) * a.n_experts,
                        a.n_experts, a.top_k, lane,
                        VJ_GLOBAL_PTR(uint32_t, a.top_idx) + uint64_t(row) * a.top_k,
                        VJ_GLOBAL_PTR(float, a.top_w) + uint64_t(row) * a.top_k);
    if constexpr (Plan) {
        // Each expert occurs at most once in each row: slot+1 fits
        // a nibble. A four-row check has just one task per expert.
        __shared__ uint32_t picks[256], n;
        if (!Eight || id < 256u) picks[tid] = 0;
        if (!id) n = 0;
        __syncthreads();
        if (wave < m_cur && lane < 8) atomicAdd(&picks[expert], (lane+1u) << (wave*4u));
        __syncthreads();
        auto* dst = VJ_GLOBAL_PTR(MoeTask, tasks);
        uint32_t rest = picks[tid];
        // The second tile emits only picks five through eight. Preserve
        // the planner's ascending row order and grouping across tiles.
        if (Eight && id >= 256u) {
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j)
                if (rest) rest &= ~(15u << (__builtin_ctz(rest) & ~3u));
        }
        if (rest) {
            MoeTask task{};
            task.expert_id = tid;
#pragma unroll
            for (uint32_t j = 0; j < 4; ++j) {
                if (rest) {
                    const uint32_t shift = __builtin_ctz(rest) & ~3u;
                    task.m[j] = uint8_t(shift >> 2);
                    task.slot[j] = uint8_t(((rest >> shift) & 15u) - 1u);
                    ++task.count;
                    rest &= ~(15u << shift);
                }
            }
            dst[atomicAdd(&n, 1u)] = task;
        }
        __syncthreads();
        if (!id) {
            dst[n] = MoeTask{0xffffu, uint8_t(m_cur < 4u ? m_cur : 4u), {0,1,2,3}, {8,8,8,8}, {}};
            if (Eight && m_cur > 4u) dst[n+1] = MoeTask{0xffffu, uint8_t(m_cur-4), {4,5,6,7}, {8,8,8,8}, {}};
            VJ_GLOBAL_PTR(uint32_t, count)[0] = n + ((m_cur+3u)>>2);
        }
    }
}

extern "C" __global__ __launch_bounds__(512) void vj_q4_router_rows8(const RouterPlanKA a) {
    router_four<false, true, true, true, true>(a.router, a.tasks, a.n_tasks);
}
extern "C" __global__ __launch_bounds__(512) void vj_q4_router_packed8(const RouterPlanKA a) {
    router_four<false, true, true, true>(a.router, a.tasks, a.n_tasks);
}
extern "C" __global__ __launch_bounds__(256) void vj_q4_router_dual(const RouterPlanKA a) {
    router_four<false, true, true, false, false, true>(a.router, a.tasks, a.n_tasks);
}
extern "C" __global__ __launch_bounds__(256) void vj_q4_router_packed(const RouterPlanKA a) {
    router_four<false, true, true>(a.router, a.tasks, a.n_tasks);
}
extern "C" __global__ __launch_bounds__(256) void vj_q4_router_plan(const RouterPlanKA a) {
    router_four<false, true>(a.router, a.tasks, a.n_tasks);
}
extern "C" __global__ __launch_bounds__(256) void vj_q4_router_fused_m4(const RouterFusedKA a) { router_four<false>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_router_check(const RouterFusedKA a) { router_four<true>(a); }

// 2b. HIGH-OCCUPANCY FUSED M=1 Router Logits + Shared Gate + Last-WG Softmax & Top-K!
// Grid: (n_experts + 1, 1, 1) -> 257 WGs (17 waves/CU!), 1-pass unrolled K=2048, 0 loop!
// Eliminates ALL 40 vj_q4_router_topk launches AND boosts router HBM BW ~3x!
template<bool Pair, bool Wave = false>
__device__ __forceinline__ void router_one(const RouterFusedKA& a) {
    constexpr uint32_t rows = Pair ? 2u : 1u;
    __shared__ float s_w[4*rows];
    __shared__ uint32_t s_is_last;
    __shared__ float4 tile[512];
    const uint32_t tid = threadIdx.x & 255u;
    const uint32_t first = blockIdx.x * rows;
    const uint32_t bx = first + Q4_UNIFORM(threadIdx.x >> 8);
    const uint32_t n_wgs = (a.n_experts + rows) / rows;
    if (first > a.n_experts) return;

    const float4* x4 = reinterpret_cast<const float4*>(VJ_GLOBAL_PTR(const float, a.x));
    if constexpr (Pair) {
        tile[threadIdx.x] = x4[threadIdx.x];
        __syncthreads();
    }
    const float4 x0 = Pair ? tile[tid] : x4[tid];
    const float4 x1 = Pair ? tile[tid+256u] : x4[tid + 256u];

    float acc = 0.0f;
    if (bx >= a.n_experts) {
        const float4* wg = reinterpret_cast<const float4*>(VJ_GLOBAL_PTR(const float, a.w_sh_gate));
        const float4 g0 = wg[tid], g1 = wg[tid + 256u];
        acc = fmaf(g0.x, x0.x, fmaf(g0.y, x0.y, fmaf(g0.z, x0.z, g0.w * x0.w)));
        acc = fmaf(g1.x, x1.x, fmaf(g1.y, x1.y, fmaf(g1.z, x1.z, fmaf(g1.w, x1.w, acc))));
    } else if (a.is_f32) {
        const Srd sw = make_srd(VJ_GLOBAL_PTR(const void, a.w_router), a.n_experts * kD * 4u);
        const uint32_t ro = bx * (kD * 4u);
        const float4 w0 = buf_ld<float4, 3>(sw, tid << 4, ro);
        const float4 w1 = buf_ld<float4, 3>(sw, (tid + 256u) << 4, ro);
        Q4_SCHED_BARRIER();
        acc = fmaf(w0.x, x0.x, fmaf(w0.y, x0.y, fmaf(w0.z, x0.z, w0.w * x0.w)));
        acc = fmaf(w1.x, x1.x, fmaf(w1.y, x1.y, fmaf(w1.z, x1.z, fmaf(w1.w, x1.w, acc))));
    } else {
        const Srd sw = make_srd(VJ_GLOBAL_PTR(const void, a.w_router), a.n_experts * kD * 2u);
        const uint32_t ro = bx * (kD * 2u);
        const uint2 w0 = buf_ld<uint2, 3>(sw, tid << 3, ro);
        const uint2 w1 = buf_ld<uint2, 3>(sw, (tid + 256u) << 3, ro);
        Q4_SCHED_BARRIER();
        acc = fmaf(bf16_bits_to_f32(uint16_t(w0.x & 0xFFFFu)), x0.x, acc);
        acc = fmaf(bf16_bits_to_f32(uint16_t(w0.x >> 16)),     x0.y, acc);
        acc = fmaf(bf16_bits_to_f32(uint16_t(w0.y & 0xFFFFu)), x0.z, acc);
        acc = fmaf(bf16_bits_to_f32(uint16_t(w0.y >> 16)),     x0.w, acc);
        acc = fmaf(bf16_bits_to_f32(uint16_t(w1.x & 0xFFFFu)), x1.x, acc);
        acc = fmaf(bf16_bits_to_f32(uint16_t(w1.x >> 16)),     x1.y, acc);
        acc = fmaf(bf16_bits_to_f32(uint16_t(w1.y & 0xFFFFu)), x1.z, acc);
        acc = fmaf(bf16_bits_to_f32(uint16_t(w1.y >> 16)),     x1.w, acc);
    }

    acc = vjred::sum64_dpp(acc);
    if ((tid & 63u) == 0u) s_w[threadIdx.x >> 6] = acc;
    __syncthreads();
    // Only the publishing wave can run the final election. The emulator
    // uses block-wide barriers to implement wave operations.
#ifdef Q4_EMU
    constexpr bool publish_wave = false;
#else
    constexpr bool publish_wave = Wave;
#endif
    if constexpr (publish_wave) if (threadIdx.x >= 64u) return;
    uint32_t last = 0;
    if (threadIdx.x == 0u) {
        // Both stores are published by the lane that increments done_cnt.
#pragma unroll
        for (uint32_t j=0; j<rows; ++j) {
            const float* p = s_w + 4*j;
            const float tot = p[0] + p[1] + p[2] + p[3];
            if (first+j == a.n_experts) VJ_GLOBAL_PTR(float, a.sh_gate)[0] = sigmoid_dev(tot);
            else if (first+j < a.n_experts) VJ_GLOBAL_PTR(float, a.logits)[first+j] = tot;
        }
        __threadfence();
        uint32_t* cnt = VJ_GLOBAL_PTR(uint32_t, a.done_cnt);
        const uint32_t done = __atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL) + 1u;
        last = done == n_wgs;
        if (last) *cnt = 0u;
        if constexpr (!publish_wave) s_is_last = last;
    }
    if constexpr (publish_wave) last = Q4_UNIFORM(last);
    else {
        __syncthreads();
        last = s_is_last;
    }
    if (!last) return;

    // Same four softmax partials as M4. One wave loads all four stripes
    // with GLC and elects each winner without workgroup barriers.
    softmax_topk_wave64(threadIdx.x < 64u, VJ_GLOBAL_PTR(const float, a.logits),
                        a.n_experts, a.top_k, tid & 63u,
                        VJ_GLOBAL_PTR(uint32_t, a.top_idx), VJ_GLOBAL_PTR(float, a.top_w));
}

extern "C" __global__ __launch_bounds__(256) void vj_q4_router_wave(RouterFusedKA a) {
    a.n_experts = 256u;
    a.top_k = 8u;
    router_one<false, true>(a);
}
extern "C" __global__ __launch_bounds__(256) void vj_q4_router_fused_m1(const RouterFusedKA a) { router_one<false>(a); }
extern "C" __global__ __launch_bounds__(512) void vj_q4_router_pair(const RouterFusedKA a) { router_one<true>(a); }

// 3. Fused MoE + Shared GateUp GEMV + SiLU(gate)*up + DPP Q8/xs Quantize!
// Grid: (ff / 32, 9 * M), block: 256 threads (4 waves).
//   by = m * 9 + slot (slot 0..7 = top-8 experts, slot 8 = shared expert).
//   bx = group of 32 output channels [bx*32 .. bx*32+31] (1 full Q8/xs quantization group!).
// Each wave computes 8 channels (8 iterations): for each channel computes gate and up over K=2048,
// applies silu(gate)*up, stores to s_h[32], then half-wave 0 quantizes all 32 values via DPP!
template <bool ExpQ4, bool ShQ4>
__device__ __forceinline__ void moe_up_impl(const MoeUpKA& a) {
    __shared__ uint4 s_xq[128];
    __shared__ float s_xd[64];
    __shared__ int32_t s_xs[64];
    __shared__ float s_h[32];

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = Q4_UNIFORM(tid >> 6);
    const uint32_t lane = tid & 63u;
    const uint32_t grp = blockIdx.x;   // 0 .. ff/32 - 1
    const uint32_t by = blockIdx.y;    // 0 .. 9*M - 1
    const uint32_t m = by / 9u;
    const uint32_t slot = by - m * 9u;
    if (m >= a.M || grp * 32u >= a.ff) return;

    const int8_t* xq = VJ_GLOBAL_PTR(const int8_t, a.xq) + uint64_t(m) * kD;
    const float* xd = VJ_GLOBAL_PTR(const float, a.xd) + uint64_t(m) * 64u;
    const int32_t* xs = VJ_GLOBAL_PTR(const int32_t, a.xs) + uint64_t(m) * 64u;
    if (tid < 128u) s_xq[tid] = reinterpret_cast<const uint4*>(xq)[tid];
    if (tid < 64u) {
        s_xd[tid] = xd[tid];
        s_xs[tid] = xs[tid];
    }
    __syncthreads();

    const bool is_shared = (slot == 8u);
    const bool is_q4 = is_shared ? ShQ4 : ExpQ4;
    const uint32_t w_row_bytes = is_q4 ? 1024u : 2048u;
    const uint32_t mat_rows = 2u * a.ff;
    const uint64_t mat_q_bytes = uint64_t(mat_rows) * w_row_bytes;
    const uint64_t mat_d_bytes = uint64_t(mat_rows) * 128u;

    const void* wq_base;
    const void* wd_base;
    if (is_shared) {
        wq_base = VJ_GLOBAL_PTR(const void, a.sh_wq);
        wd_base = VJ_GLOBAL_PTR(const void, a.sh_wd);
    } else {
        const uint32_t e = VJ_GLOBAL_PTR(const uint32_t, a.top_idx)[uint64_t(m) * kTopK + slot];
        wq_base = VJ_GLOBAL_PTR(const uint8_t, a.exp_wq) + uint64_t(e) * mat_q_bytes;
        wd_base = VJ_GLOBAL_PTR(const uint8_t, a.exp_wd) + uint64_t(e) * mat_d_bytes;
    }

    const Srd swq = make_srd(wq_base, uint32_t(mat_q_bytes));
    const Srd swd = make_srd(wd_base, uint32_t(mat_d_bytes));

    const uint4 x0 = s_xq[lane << 1];
    const uint4 x1 = s_xq[(lane << 1) | 1u];
    const float xd_l = s_xd[lane];
    const int32_t xs_l = s_xs[lane];

    // 4 waves cover 32 channels (8 iterations of 4 channels)
#pragma unroll 1
    for (uint32_t it = 0u; it < 8u; ++it) {
        const uint32_t loc = (it << 2) + wave; // 0..31
        const uint32_t r_g = grp * 32u + loc;
        const uint32_t r_u = a.ff + r_g;
        float g_acc, u_acc;
        if (is_q4) {
            const uint4 wg = buf_ld<uint4, 3>(swq, lane << 4, r_g * 1024u);
            const uint16_t dg = buf_ld<uint16_t, 3>(swd, lane << 1, r_g * 128u);
            const uint4 wu = buf_ld<uint4, 3>(swq, lane << 4, r_u * 1024u);
            const uint16_t du = buf_ld<uint16_t, 3>(swd, lane << 1, r_u * 128u);
            Q4_SCHED_BARRIER();
            g_acc = (f16_bits_to_f32(dg) * xd_l) * static_cast<float>(dot32_q4_i32(wg, x0, x1, xs_l));
            u_acc = (f16_bits_to_f32(du) * xd_l) * static_cast<float>(dot32_q4_i32(wu, x0, x1, xs_l));
        } else {
            const uint4 wg0 = buf_ld<uint4, 3>(swq, lane << 5, r_g * 2048u);
            const uint4 wg1 = buf_ld<uint4, 3>(swq, (lane << 5) + 16u, r_g * 2048u);
            const uint16_t dg = buf_ld<uint16_t, 3>(swd, lane << 1, r_g * 128u);
            const uint4 wu0 = buf_ld<uint4, 3>(swq, lane << 5, r_u * 2048u);
            const uint4 wu1 = buf_ld<uint4, 3>(swq, (lane << 5) + 16u, r_u * 2048u);
            const uint16_t du = buf_ld<uint16_t, 3>(swd, lane << 1, r_u * 128u);
            Q4_SCHED_BARRIER();
            g_acc = (f16_bits_to_f32(dg) * xd_l) * static_cast<float>(dot16_q8_i32(wg0, x0) + dot16_q8_i32(wg1, x1));
            u_acc = (f16_bits_to_f32(du) * xd_l) * static_cast<float>(dot16_q8_i32(wu0, x0) + dot16_q8_i32(wu1, x1));
        }
        g_acc = vjred::sum64_dpp(g_acc);
        u_acc = vjred::sum64_dpp(u_acc);
        if (lane == 0u) s_h[loc] = silu_dev(g_acc) * u_acc;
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

extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_q4_q8(const MoeUpKA a) { moe_up_impl<true, false>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_q4_q4(const MoeUpKA a) { moe_up_impl<true, true>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_up_q8_q8(const MoeUpKA a) { moe_up_impl<false, false>(a); }

// 4. Fused MoE + Shared Down GEMV + Weighted Sum across all 9 slots directly into out[M, 2048]!
// Grid: (2048 / 16, M) = (128, M) when ff <= 512!
// Wait: ff is 512 (ranks=1) or 192/160 (ranks=3). nb = ff / 32 is 16 (ranks=1) or 6/5 (ranks=3) -> <= 16 groups!
// So 16 lanes cover the ENTIRE row of ff columns in ONE iteration (16 lanes x 32 weights/lane = 512 weights)!
// 256 threads = 16 groups of 16 lanes = 16 output rows per WG -> grid = (128, M) = 512 waves at M=1!
// Reduction across 16 lanes uses pure 4-op DPP (`sum16_dpp`) — ZERO LDS barriers in the inner loop!
template <bool ExpQ4, bool ShQ4>
__device__ __forceinline__ void moe_down_impl(const MoeDownKA& a) {
    // Stage all 9 slots of h_xq/xd/xs for row m in LDS: 9 * (512 + 64 + 64) = 5.76 KB!
    __shared__ uint4 s_hq[9u * 32u];   // 9 * 512 B = 4608 B
    __shared__ float s_hd[9u * 16u];   // 9 * 64 B  = 576 B
    __shared__ int32_t s_hs[9u * 16u]; // 9 * 64 B  = 576 B
    __shared__ uint32_t s_idx[8];
    __shared__ float s_w[9];

    const uint32_t tid = threadIdx.x;
    const uint32_t wg = blockIdx.x; // 0..127 -> 16 rows
    const uint32_t m = blockIdx.y;
    if (m >= a.M) return;

    const uint32_t nb = a.ff >> 5; // 16 (ranks=1) or 6/5 (ranks=3)
    const uint32_t n16 = a.ff >> 4; // 32 or 12/10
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
    if (tid < 8u) {
        s_idx[tid] = VJ_GLOBAL_PTR(const uint32_t, a.top_idx)[uint64_t(m) * kTopK + tid];
        s_w[tid] = VJ_GLOBAL_PTR(const float, a.top_w)[uint64_t(m) * kTopK + tid];
    }
    if (tid == 8u) s_w[8] = VJ_GLOBAL_PTR(const float, a.sh_gate)[m];
    __syncthreads();

    const uint32_t local_r = tid >> 4; // 0..15
    const uint32_t g = tid & 15u;      // 0..15 (group of 32 in 0..ff)
    const uint32_t row = (wg << 4) + local_r;
    if (row >= kD) return;

    const uint32_t exp_rb = ExpQ4 ? (a.ff >> 1) : a.ff;
    const uint32_t sh_rb = ShQ4 ? (a.ff >> 1) : a.ff;
    const uint64_t exp_q_bytes = uint64_t(kD) * exp_rb;
    const uint64_t exp_d_bytes = uint64_t(kD) * (nb << 1);

    float total = 0.0f;

    // Loop over top-8 experts
#pragma unroll 1
    for (uint32_t sl = 0u; sl < 8u; ++sl) {
        const uint32_t e = s_idx[sl];
        const float w_sl = s_w[sl];
        const Srd swq = make_srd(VJ_GLOBAL_PTR(const uint8_t, a.exp_wq) + uint64_t(e) * exp_q_bytes, uint32_t(exp_q_bytes));
        const Srd swd = make_srd(VJ_GLOBAL_PTR(const uint8_t, a.exp_wd) + uint64_t(e) * exp_d_bytes, uint32_t(exp_d_bytes));
        float part = 0.0f;
        if (g < nb) {
            const uint4 x0 = s_hq[sl * 32u + (g << 1)];
            const uint4 x1 = s_hq[sl * 32u + ((g << 1) | 1u)];
            const float xd = s_hd[sl * 16u + g];
            if constexpr (ExpQ4) {
                const uint4 wp = buf_ld<uint4, 3>(swq, g << 4, row * exp_rb);
                const uint16_t d = buf_ld<uint16_t, 3>(swd, g << 1, row * (nb << 1));
                Q4_SCHED_BARRIER();
                part = (f16_bits_to_f32(d) * xd) * static_cast<float>(dot32_q4_i32(wp, x0, x1, s_hs[sl * 16u + g]));
            } else {
                const uint4 w0 = buf_ld<uint4, 3>(swq, g << 5, row * exp_rb);
                const uint4 w1 = buf_ld<uint4, 3>(swq, (g << 5) + 16u, row * exp_rb);
                const uint16_t d = buf_ld<uint16_t, 3>(swd, g << 1, row * (nb << 1));
                Q4_SCHED_BARRIER();
                part = (f16_bits_to_f32(d) * xd) * static_cast<float>(dot16_q8_i32(w0, x0) + dot16_q8_i32(w1, x1));
            }
        }
        total = fmaf(w_sl, sum16_dpp(part), total);
    }

    // Slot 8: shared expert
    {
        const float w_sh = s_w[8];
        const Srd swq = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wq), kD * sh_rb);
        const Srd swd = make_srd(VJ_GLOBAL_PTR(const void, a.sh_wd), kD * (nb << 1));
        float part = 0.0f;
        if (g < nb) {
            const uint4 x0 = s_hq[8u * 32u + (g << 1)];
            const uint4 x1 = s_hq[8u * 32u + ((g << 1) | 1u)];
            const float xd = s_hd[8u * 16u + g];
            if constexpr (ShQ4) {
                const uint4 wp = buf_ld<uint4, 3>(swq, g << 4, row * sh_rb);
                const uint16_t d = buf_ld<uint16_t, 3>(swd, g << 1, row * (nb << 1));
                Q4_SCHED_BARRIER();
                part = (f16_bits_to_f32(d) * xd) * static_cast<float>(dot32_q4_i32(wp, x0, x1, s_hs[8u * 16u + g]));
            } else {
                const uint4 w0 = buf_ld<uint4, 3>(swq, g << 5, row * sh_rb);
                const uint4 w1 = buf_ld<uint4, 3>(swq, (g << 5) + 16u, row * sh_rb);
                const uint16_t d = buf_ld<uint16_t, 3>(swd, g << 1, row * (nb << 1));
                Q4_SCHED_BARRIER();
                part = (f16_bits_to_f32(d) * xd) * static_cast<float>(dot16_q8_i32(w0, x0) + dot16_q8_i32(w1, x1));
            }
        }
        total = fmaf(w_sh, sum16_dpp(part), total);
    }

    if (g == 0u) VJ_GLOBAL_PTR(float, a.out)[uint64_t(m) * kD + row] = total;
}

extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_down_q4_q8(const MoeDownKA a) { moe_down_impl<true, false>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_down_q4_q4(const MoeDownKA a) { moe_down_impl<true, true>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_down_q8_q8(const MoeDownKA a) { moe_down_impl<false, false>(a); }
