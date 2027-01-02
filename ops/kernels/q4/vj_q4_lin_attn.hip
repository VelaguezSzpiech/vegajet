// SPDX-License-Identifier: AGPL-3.0-only
// Qwen4-35B-A3B Linear Attention (Gated DeltaNet) kernels for gfx906:
//   1. vj_q4_lin_conv_l2: causal depthwise Conv1d (kernel=4, SiLU) + per-head L2 norm on Q and K.
//   2. vj_q4_lin_gdn: ONE-PASS in-register Gated DeltaNet recurrence + RMSNorm + sigmoid(z) gate + Q8/xs quantize!
//      Each WG = 256 threads = 16 v-rows x 16 k-lanes (each thread holds 8 floats = 2x float4 of S[v][k] in VGPRs).
//      Loops over all tokens of a sequence in the batch/chunk while S stays in registers (32x less HBM in prefill!).
#include "ops/kernels/q4/q4_dev.hiph"

using namespace vegajet::q4;

// 1. FUSED Causal Conv1d(k=4) + SiLU + Per-head L2 Norm on Q and K!
// Grid: (2 * qk_heads + v_heads, n_seqs), block: 128 threads (1 head of 128 dims per WG!).
// Eliminates all 30 separate vj_q4_lin_l2 launches AND halves Q/K global traffic!
extern "C" __global__ __launch_bounds__(128) void vj_q4_lin_conv(const LinAttnStepKA a) {
    __shared__ float s_w[2];
    const uint32_t tid = threadIdx.x; // 0..127
    const uint32_t h = blockIdx.x;    // 0 .. 2*qk_heads + v_heads - 1
    const uint32_t seq_idx = blockIdx.y;
    const uint32_t total_heads = 2u * a.qk_heads + a.v_heads;
    if (h >= total_heads || seq_idx >= a.n_seqs) return;

    const uint32_t c = h * kLinHeadDim + tid;
    const bool do_l2 = (h < 2u * a.qk_heads);

    const uint32_t* seq_ids = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids);
    const uint32_t* starts = VJ_GLOBAL_PTR(const uint32_t, a.seq_starts);
    const uint32_t row_beg = starts[seq_idx];
    const uint32_t row_end = starts[seq_idx + 1u];
    const uint32_t sid = seq_ids[row_beg];

    const float* cw = VJ_GLOBAL_PTR(const float, a.conv_w) + uint64_t(c) * 4u;
    const float w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];

    // 4-slot ring buffer: conv_state[sid, 4, conv_dim], slot = pos & 3 (zero read/write race across WGs!)
    float* h_base = VJ_GLOBAL_PTR(float, a.conv_state) + uint64_t(sid) * 4u * a.conv_dim + c;
    const uint32_t* pos_arr = VJ_GLOBAL_PTR(const uint32_t, a.positions);
    const uint32_t pos0 = pos_arr[row_beg];
    float h0 = h_base[((pos0 + 1u) & 3u) * a.conv_dim];
    float h1 = h_base[((pos0 + 2u) & 3u) * a.conv_dim];
    float h2 = h_base[((pos0 + 3u) & 3u) * a.conv_dim];

    float* snap = (a.verify_mode && a.conv_snap)
                      ? (VJ_GLOBAL_PTR(float, a.conv_snap) + uint64_t(sid) * (3u + kQ4MaxCheck) * a.conv_dim + c)
                      : nullptr;
    if (snap) {
        snap[0u] = h0;
        snap[a.conv_dim] = h1;
        snap[2u * a.conv_dim] = h2;
    }

    float* qkv_base = VJ_GLOBAL_PTR(float, a.qkv);
#pragma unroll 1
    for (uint32_t m = row_beg; m < row_end; ++m) {
        const uint32_t tok_i = m - row_beg;
        const uint32_t pos = pos_arr[m];
        float* ptr = qkv_base + uint64_t(m) * a.qkv_stride + c;
        const float x = *ptr;
        if (snap && tok_i < kQ4MaxCheck) snap[(3u + tok_i) * a.conv_dim] = x;
        float y = silu_dev(fmaf(w3, x, fmaf(w2, h2, fmaf(w1, h1, w0 * h0))));
        if (do_l2) {
            const float ss = vjred::sum64_dpp(y * y);
            if ((tid & 63u) == 0u) s_w[tid >> 6] = ss;
            __syncthreads();
            const float inv = rsqrtf(s_w[0] + s_w[1] + a.eps);
            y *= inv;
            __syncthreads();
        }
        *ptr = y;
        h_base[(pos & 3u) * a.conv_dim] = x;
        h0 = h1;
        h1 = h2;
        h2 = x;
    }
}

// Verification: one pair of waves per row. Load the complete receptive
// field before overwriting either the input or the four-slot history.
// A single barrier protects both the in-place updates and the L2 sums.
extern "C" __global__ __launch_bounds__(512) void vj_q4_lin_conv_check(const LinAttnStepKA a) {
    __shared__ float sums[8];
    const uint32_t t = threadIdx.x, h = blockIdx.x, u = Q4_UNIFORM(t >> 7);
    const uint32_t c = h*kLinHeadDim + (t & 127u);
    const uint32_t* starts = VJ_GLOBAL_PTR(const uint32_t, a.seq_starts);
    const uint32_t first = starts[blockIdx.y], end = starts[blockIdx.y+1];
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[first];
    const uint32_t* positions = VJ_GLOBAL_PTR(const uint32_t, a.positions) + first;
    const uint32_t p = positions[0];
    const bool active = first+u < end;
    const bool norm = h < 2u*a.qk_heads;
    const float* w = VJ_GLOBAL_PTR(const float, a.conv_w) + c*4u;
    float* hist = VJ_GLOBAL_PTR(float, a.conv_state) + uint64_t(sid)*4u*a.conv_dim+c;
    float* src = VJ_GLOBAL_PTR(float, a.qkv) + uint64_t(first)*a.qkv_stride+c;
    float* snap = a.conv_snap ? VJ_GLOBAL_PTR(float, a.conv_snap)+uint64_t(sid)*(3u+kQ4MaxCheck)*a.conv_dim+c : nullptr;
    float x = 0.f, y = 0.f;
    if (active) {
        auto input = [&](uint32_t j) {
            return j < 3u ? hist[((p+j+1u)&3u)*a.conv_dim] : src[(j-3u)*a.qkv_stride];
        };
        const float h0 = input(u), h1 = input(u+1), h2 = input(u+2);
        x = src[u*a.qkv_stride];
        y = silu_dev(fmaf(w[3], x, fmaf(w[2], h2, fmaf(w[1], h1, w[0]*h0))));
        if (snap) {
            if (!u) {
                snap[0] = h0;
                snap[a.conv_dim] = h1;
                snap[2u*a.conv_dim] = h2;
            }
            snap[(3u+u)*a.conv_dim] = x;
        }
        if (norm) {
            const float ss = vjred::sum64_dpp(y*y);
            if (!(t&63u)) sums[t>>6] = ss;
        }
    }
    __syncthreads();
    if (active) {
        if (norm) y *= rsqrtf(sums[u*2]+sums[u*2+1]+a.eps);
        src[u*a.qkv_stride] = y;
        hist[(positions[u]&3u)*a.conv_dim] = x;
    }
}

// Each wave pair owns four consecutive positions, sharing the three
// overlapping inputs. Only the last four positions write the ring.
extern "C" __global__ __launch_bounds__(256) Q4_SIX_WAVES void vj_q4_lin_conv_check8(const LinAttnStepKA a) {
    __shared__ float sums[16];
    const uint32_t t = threadIdx.x, h = blockIdx.x, u = Q4_UNIFORM(t >> 7);
    const uint32_t c = h*kLinHeadDim + (t & 127u);
    const uint32_t* starts = VJ_GLOBAL_PTR(const uint32_t, a.seq_starts);
    const uint32_t first = starts[blockIdx.y], rows = starts[blockIdx.y+1]-first;
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[first];
    const uint32_t p = VJ_GLOBAL_PTR(const uint32_t, a.positions)[first];
    const float* w = VJ_GLOBAL_PTR(const float, a.conv_w) + c*4u;
    float* hist = VJ_GLOBAL_PTR(float, a.conv_state) + uint64_t(sid)*4u*a.conv_dim+c;
    float* src = VJ_GLOBAL_PTR(float, a.qkv) + uint64_t(first)*a.qkv_stride+c;
    float* snap = VJ_GLOBAL_PTR(float, a.conv_snap) + uint64_t(sid)*(3u+kQ4MaxCheck)*a.conv_dim+c;
    const bool norm = h < 2u*a.qk_heads;
    auto input = [&](uint32_t j) {
        return j < 3u ? hist[((p+j+1u)&3u)*a.conv_dim] : src[(j-3u)*a.qkv_stride];
    };
    float x[4]{}, y[4]{};
    if (4*u < rows) {
        float a0 = input(4*u), a1 = input(4*u+1), a2 = input(4*u+2);
        if (!u) {
            snap[0] = a0;
            snap[a.conv_dim] = a1;
            snap[2*a.conv_dim] = a2;
        }
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            const uint32_t row = 4*u+i;
            if (row >= rows) continue;
            x[i] = src[row*a.qkv_stride];
            snap[(3+row)*a.conv_dim] = x[i];
            y[i] = silu_dev(fmaf(w[3], x[i], fmaf(w[2], a2, fmaf(w[1], a1, w[0]*a0))));
            a0 = a1; a1 = a2; a2 = x[i];
            if (norm) {
                const float ss = vjred::sum64_dpp(y[i]*y[i]);
                if (!(t&63u)) sums[2*row+((t>>6)&1u)] = ss;
            }
        }
    }
    __syncthreads();
#pragma unroll
    for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t row = 4*u+i;
        if (row < rows) {
            if (row+4 >= rows) hist[((p+row)&3u)*a.conv_dim] = x[i];
            if (norm) y[i] *= rsqrtf(sums[2*row]+sums[2*row+1]+a.eps);
            src[row*a.qkv_stride] = y[i];
        }
    }
}

// 2. Per-head L2 norm on Q and K (2 * qk_heads heads of dim 128 per row m).
// Grid: (2 * qk_heads, M), block: 128 threads (2 waves, 1 thread per dim).
extern "C" __global__ __launch_bounds__(128) void vj_q4_lin_l2(const LinAttnStepKA a) {
    __shared__ float s_w[2];
    const uint32_t tid = threadIdx.x; // 0..127
    const uint32_t h = blockIdx.x;    // 0 .. 2*qk_heads - 1 (first qk_heads = Q, next = K)
    const uint32_t m = blockIdx.y;
    if (h >= 2u * a.qk_heads || m >= a.M) return;

    float* ptr = VJ_GLOBAL_PTR(float, a.qkv) + uint64_t(m) * a.qkv_stride + h * kLinHeadDim;
    const float v = ptr[tid];
    float ss = vjred::sum64_dpp(v * v);
    if ((tid & 63u) == 0u) s_w[tid >> 6] = ss;
    __syncthreads();
    const float inv = rsqrtf(s_w[0] + s_w[1] + a.eps);
    ptr[tid] = v * inv;
}

// 3. ONE-PASS In-Register Gated DeltaNet + RMSNorm + Sigmoid(z) Gate + Q8/xs Quantize!
// Grid: (v_heads_local, n_seqs), block: 256 threads (16 v-rows x 16 k-lanes).
// Split: grid (8 * v_heads_local, n_seqs), one group per block of 16 v-rows (they do not depend on each other); the readout replaces the
// value it came from in qkv (nobody else reads it) and vj_q4_lin_norm does the rest.
// State layout: ssm_state[seq, hv, v (0..127), k (0..127)] -> 16 threads along k read/write 256B coalesced float4 bursts!
template <bool SingleTok, bool VerifyMode, bool HasReplay, bool Split = false>
__device__ __forceinline__ void lin_gdn_impl(const LinAttnStepKA& a) {
    __shared__ float s_out[Split ? 4u : (SingleTok ? 1u : (VerifyMode ? kQ4MaxCheck : kMaxBatch)) * kLinHeadDim];
    __shared__ float s_norm_part[4];

    const uint32_t tid = threadIdx.x;
    const uint32_t r_sub = tid >> 4;  // 0..15 (v row inside 16-row tile)
    const uint32_t c_sub = tid & 15u; // 0..15 (k group: owns k = c_sub*4..+3 and 64+c_sub*4..+3)
    const uint32_t hv = Split ? blockIdx.x >> 3 : blockIdx.x;
    const uint32_t seq_idx = blockIdx.y;
    if (hv >= a.v_heads || seq_idx >= a.n_seqs) return;

    const uint32_t* seq_ids = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids);
    const uint32_t* starts = VJ_GLOBAL_PTR(const uint32_t, a.seq_starts);
    const uint32_t row_beg = starts[seq_idx];
    const uint32_t n_tok = SingleTok ? 1u : (starts[seq_idx + 1u] - row_beg);
    const uint32_t sid = seq_ids[row_beg];

    const uint32_t hk = hv >> 1;
    const uint32_t k_off_base = a.qk_heads * kLinHeadDim;
    const uint32_t v_off_base = 2u * a.qk_heads * kLinHeadDim;

    const float dt_b = VJ_GLOBAL_PTR(const float, a.dt_bias)[hv];
    const float ssm_a_v = VJ_GLOBAL_PTR(const float, a.ssm_a)[hv];
    const float* qkv_base = VJ_GLOBAL_PTR(const float, a.qkv);
    const float* alpha_base = VJ_GLOBAL_PTR(const float, a.alpha);
    const float* beta_base = VJ_GLOBAL_PTR(const float, a.beta_in);

    float* S_head = VJ_GLOBAL_PTR(float, a.ssm_state) +
                    (uint64_t(sid) * a.v_heads + hv) * (kLinHeadDim * kLinHeadDim);

    const uint32_t pend = (HasReplay && a.pend_n) ? VJ_GLOBAL_PTR(const uint32_t, a.pend_n)[sid] : 0u;
    const uint32_t n_pend = pend & 255u, bank = pend >> 8;  // rows to replay come from `bank`, new rows go to the other one
    const uint32_t kdim_loc = a.qk_heads * kLinHeadDim;
    const uint32_t vdim_loc = a.v_heads * kLinHeadDim;
    const uint64_t base = uint64_t(sid * 2u + bank) * kQ4MaxCheck;
    float* pk_seq = ((HasReplay || VerifyMode) && a.pend_k) ? VJ_GLOBAL_PTR(float, a.pend_k) + base * kdim_loc : nullptr;
    float* pv_seq = ((HasReplay || VerifyMode) && a.pend_v) ? VJ_GLOBAL_PTR(float, a.pend_v) + base * vdim_loc : nullptr;
    float* pgb_seq = ((HasReplay || VerifyMode) && a.pend_gb) ? VJ_GLOBAL_PTR(float, a.pend_gb) + base * 2u * a.v_heads : nullptr;
    const int32_t other = bank ? -int32_t(kQ4MaxCheck) : int32_t(kQ4MaxCheck);

    constexpr float kQScale = 0.0883883476f;

#pragma unroll 1
    for (uint32_t vt = Split ? (blockIdx.x & 7u) : 0u; vt < (Split ? (blockIdx.x & 7u) + 1u : 8u); ++vt) {
        const uint32_t vi = (vt << 4) + r_sub;
        float4* Srow = reinterpret_cast<float4*>(S_head + uint64_t(vi) * kLinHeadDim);
        float4 s0 = Srow[c_sub];
        float4 s1 = Srow[16u + c_sub];

        if constexpr (HasReplay) {
            // Phase 0: Replay any accepted pending draft tokens from the previous verify step in-register!
#pragma unroll 1
            for (uint32_t p = 0u; p < n_pend; ++p) {
                const float4* k4 = reinterpret_cast<const float4*>(pk_seq + uint64_t(p) * kdim_loc + hk * kLinHeadDim);
                const float v_val = pv_seq[uint64_t(p) * vdim_loc + hv * kLinHeadDim + vi];
                const float decay = pgb_seq[uint64_t(p) * 2u * a.v_heads + hv * 2u + 0u];
                const float beta  = pgb_seq[uint64_t(p) * 2u * a.v_heads + hv * 2u + 1u];
                const float4 k0 = k4[c_sub];
                const float4 k1 = k4[16u + c_sub];
                s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
                s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
                float vp = fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w)));
                vp = fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, fmaf(s1.w, k1.w, vp))));
                vp = sum16_dpp(vp);
                const float delta = (v_val - vp) * beta;
                s0.x = fmaf(delta, k0.x, s0.x); s0.y = fmaf(delta, k0.y, s0.y);
                s0.z = fmaf(delta, k0.z, s0.z); s0.w = fmaf(delta, k0.w, s0.w);
                s1.x = fmaf(delta, k1.x, s1.x); s1.y = fmaf(delta, k1.y, s1.y);
                s1.z = fmaf(delta, k1.z, s1.z); s1.w = fmaf(delta, k1.w, s1.w);
                Q4_SCHED_BARRIER();
            }
        }

#pragma unroll 1
        for (uint32_t t = 0u; t < n_tok; ++t) {
            const uint32_t m = row_beg + t;
            const float* qkv_m = qkv_base + uint64_t(m) * a.qkv_stride;
            const float4* k4 = reinterpret_cast<const float4*>(qkv_m + k_off_base + hk * kLinHeadDim);
            const float v_val = qkv_m[v_off_base + hv * kLinHeadDim + vi];

            const float beta = sigmoid_dev(beta_base[uint64_t(m) * a.v_heads + hv]);
            const float decay = expf(ssm_a_v * softplus_dev(alpha_base[uint64_t(m) * a.v_heads + hv] + dt_b));

            // Phase 1: decay + k dot + rank-1 delta update (k0/k1 die before q0/q1 load -> -8 VGPRs!)
            const float4 k0 = k4[c_sub];
            const float4 k1 = k4[16u + c_sub];
            if constexpr (VerifyMode) {
                if (t >= 1u && t < kQ4MaxCheck && pk_seq) {
                    const int32_t pi = int32_t(t) - 1 + other;
                    if (vt == 0u && r_sub == 0u) {
                        if ((hv & 1u) == 0u) {
                            float4* dst_k4 = reinterpret_cast<float4*>(pk_seq + int64_t(pi) * kdim_loc + hk * kLinHeadDim);
                            dst_k4[c_sub] = k0;
                            dst_k4[16u + c_sub] = k1;
                        }
                        if (c_sub == 0u) {
                            pgb_seq[int64_t(pi) * 2u * a.v_heads + hv * 2u + 0u] = decay;
                            pgb_seq[int64_t(pi) * 2u * a.v_heads + hv * 2u + 1u] = beta;
                        }
                    }
                    if (c_sub == 0u) pv_seq[int64_t(pi) * vdim_loc + hv * kLinHeadDim + vi] = v_val;
                }
            }
            s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
            s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;

            float vp = fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w)));
            vp = fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, fmaf(s1.w, k1.w, vp))));
            vp = sum16_dpp(vp);

            const float delta = (v_val - vp) * beta;
            s0.x = fmaf(delta, k0.x, s0.x); s0.y = fmaf(delta, k0.y, s0.y);
            s0.z = fmaf(delta, k0.z, s0.z); s0.w = fmaf(delta, k0.w, s0.w);
            s1.x = fmaf(delta, k1.x, s1.x); s1.y = fmaf(delta, k1.y, s1.y);
            s1.z = fmaf(delta, k1.z, s1.z); s1.w = fmaf(delta, k1.w, s1.w);
            if constexpr (VerifyMode) {
                if (t == 0u) {
                    Srow[c_sub] = s0;
                    Srow[16u + c_sub] = s1;
                }
            }
            Q4_SCHED_BARRIER();

            // Phase 2: query readout from updated S
            const float4* q4 = reinterpret_cast<const float4*>(qkv_m + hk * kLinHeadDim);
            const float4 q0 = q4[c_sub];
            const float4 q1 = q4[16u + c_sub];
            float ov = fmaf(s0.x, q0.x, fmaf(s0.y, q0.y, fmaf(s0.z, q0.z, s0.w * q0.w)));
            ov = fmaf(s1.x, q1.x, fmaf(s1.y, q1.y, fmaf(s1.z, q1.z, fmaf(s1.w, q1.w, ov))));
            ov = sum16_dpp(ov);

            if constexpr (Split) {
                if (c_sub == 0u) VJ_GLOBAL_PTR(float, a.qkv)[uint64_t(m) * a.qkv_stride + v_off_base + hv * kLinHeadDim + vi] = ov * kQScale;
            } else {
                if (c_sub == 0u) s_out[t * kLinHeadDim + vi] = ov * kQScale;
            }
            Q4_SCHED_BARRIER();
        }

        if constexpr (!VerifyMode) {
            Srow[c_sub] = s0;
            Srow[16u + c_sub] = s1;
        }
    }
    if constexpr (Split) return;
    __syncthreads();

    const float* norm_w = VJ_GLOBAL_PTR(const float, a.ssm_norm);
    const float* z_base = VJ_GLOBAL_PTR(const float, a.z);
    int8_t* oxq_base = VJ_GLOBAL_PTR(int8_t, a.out_xq);
    float* oxd_base = VJ_GLOBAL_PTR(float, a.out_xd);
    int32_t* oxs_base = VJ_GLOBAL_PTR(int32_t, a.out_xs);
    const uint32_t vdim = a.v_heads * kLinHeadDim;

    const float nw = tid < kLinHeadDim ? norm_w[tid] : 0.0f;
    const uint32_t hwave = tid >> 5;
    const uint32_t hlane = tid & 31u;

#pragma unroll 1
    for (uint32_t t = 0u; t < n_tok; ++t) {
        const uint32_t m = row_beg + t;
        const float ov = tid < kLinHeadDim ? s_out[t * kLinHeadDim + tid] : 0.0f;
        const float ss = vjred::sum64_dpp(ov * ov);
        if ((tid & 63u) == 0u) s_norm_part[tid >> 6] = ss;
        __syncthreads();
        const float inv = rsqrtf((s_norm_part[0] + s_norm_part[1]) * (1.0f / 128.0f) + a.eps);

        if (tid < kLinHeadDim) {
            const float zv = z_base[uint64_t(m) * a.z_stride + hv * kLinHeadDim + tid];
            const float y = (ov * inv * nw) * sigmoid_dev(zv);
            const uint64_t out_off = uint64_t(m) * vdim + hv * kLinHeadDim;
            const uint64_t grp_off = (uint64_t(m) * vdim + hv * kLinHeadDim) >> 5;
            quant32_halfwave(y,
                             &oxq_base[out_off + tid],
                             hlane == 0u ? &oxd_base[grp_off + hwave] : nullptr,
                             hlane == 0u ? &oxs_base[grp_off + hwave] : nullptr);
        }
        __syncthreads();
    }
}

// 3b. 1-Wave/WG Split In-Register Gated DeltaNet (32 WGs per v-head = 384 WGs on rank 0, 320 on ranks 1-2!).
// Grid: (32 * v_heads_local, n_seqs), block: 64 threads (4 v-rows x 16 k-lanes), ZERO LDS!
// Eliminates 2x CU tail imbalance (96 WGs -> 384 WGs) and overlaps k0,k1,q0,q1,v,alpha,beta loads in 1 burst!
template <bool VerifyMode, bool HasReplay, bool EarlyGates = false, bool LaneGates = false, uint32_t Waves = 1>
__device__ __forceinline__ void lin_gdn_split_impl(const LinAttnStepKA& a) {
    // Several chats provide enough groups even with four slices per group.
    // All waves use the same head and sequence, but own disjoint V rows.
    const uint32_t tid = threadIdx.x & 63u;
    const uint32_t stripe = blockIdx.x * Waves + Q4_UNIFORM(threadIdx.x >> 6);
    const uint32_t r_sub = tid >> 4;   // 0..3 (v row inside 4-row slice)
    const uint32_t c_sub = tid & 15u;  // 0..15 (k group: owns k = c_sub*4..+3 and 64+c_sub*4..+3)
    const uint32_t hv = Q4_UNIFORM(stripe >> 5);
    const uint32_t slice = Q4_UNIFORM(stripe & 31u);
    const uint32_t seq_idx = Q4_UNIFORM(blockIdx.y);
    if (hv >= a.v_heads || seq_idx >= a.n_seqs) return;

    const uint32_t vi = (slice << 2) + r_sub;
    const uint32_t* seq_ids = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids);
    const uint32_t* starts = VJ_GLOBAL_PTR(const uint32_t, a.seq_starts);
    const uint32_t row_beg = Q4_UNIFORM(starts[seq_idx]);
    const uint32_t n_tok = Q4_UNIFORM(starts[seq_idx + 1u] - row_beg);
    const uint32_t sid = Q4_UNIFORM(seq_ids[row_beg]);

    const uint32_t hk = Q4_UNIFORM(hv >> 1);
    const uint32_t k_off_base = Q4_UNIFORM(a.qk_heads * kLinHeadDim);
    const uint32_t v_off_base = Q4_UNIFORM(2u * a.qk_heads * kLinHeadDim);

    const float dt_b = VJ_GLOBAL_PTR(const float, a.dt_bias)[hv];
    const float ssm_a_v = VJ_GLOBAL_PTR(const float, a.ssm_a)[hv];
    const float* alpha_base = VJ_GLOBAL_PTR(const float, a.alpha);
    const float* beta_base = VJ_GLOBAL_PTR(const float, a.beta_in);

    float* S_head = VJ_GLOBAL_PTR(float, a.ssm_state) +
                    (uint64_t(sid) * a.v_heads + hv) * (kLinHeadDim * kLinHeadDim);
    const Srd s_ssm = make_srd(S_head, kLinHeadDim * kLinHeadDim * 4u);
    const Srd s_qkv = make_srd(VJ_GLOBAL_PTR(const void, a.qkv), a.M * a.qkv_stride * 4u);
    const uint32_t voff_s = ((vi << 7) + (c_sub << 2)) << 2;
    const uint32_t voff_k = c_sub << 4;

    // Issue state loads immediately so they overlap with pending-bank setup and first token loads!
    float4 s0 = buf_ld<float4>(s_ssm, voff_s, 0u);
    float4 s1 = buf_ld<float4>(s_ssm, voff_s, 256u);

    const uint32_t pend = Q4_UNIFORM((HasReplay && a.pend_n) ? VJ_GLOBAL_PTR(const uint32_t, a.pend_n)[sid] : 0u);
    const uint32_t n_pend = Q4_UNIFORM(pend & 255u);
    const uint32_t bank = Q4_UNIFORM(pend >> 8);
    const uint32_t kdim_loc = Q4_UNIFORM(a.qk_heads * kLinHeadDim);
    const uint32_t vdim_loc = Q4_UNIFORM(a.v_heads * kLinHeadDim);
    const uint64_t base = uint64_t(sid * 2u + bank) * kQ4MaxCheck;
    float* pk_seq = ((HasReplay || VerifyMode) && a.pend_k) ? VJ_GLOBAL_PTR(float, a.pend_k) + base * kdim_loc : nullptr;
    float* pv_seq = ((HasReplay || VerifyMode) && a.pend_v) ? VJ_GLOBAL_PTR(float, a.pend_v) + base * vdim_loc : nullptr;
    float* pgb_seq = ((HasReplay || VerifyMode) && a.pend_gb) ? VJ_GLOBAL_PTR(float, a.pend_gb) + base * 2u * a.v_heads : nullptr;
    const int32_t other = bank ? -int32_t(kQ4MaxCheck) : int32_t(kQ4MaxCheck);

    constexpr float kQScale = 0.0883883476f;

    if constexpr (HasReplay) {
#pragma unroll 1
        for (uint32_t p = 0u; p < n_pend; ++p) {
            const float4* k4 = reinterpret_cast<const float4*>(pk_seq + uint64_t(p) * kdim_loc + hk * kLinHeadDim);
            const float v_val = pv_seq[uint64_t(p) * vdim_loc + hv * kLinHeadDim + vi];
            const float decay = pgb_seq[uint64_t(p) * 2u * a.v_heads + hv * 2u + 0u];
            const float beta  = pgb_seq[uint64_t(p) * 2u * a.v_heads + hv * 2u + 1u];
            const float4 k0 = k4[c_sub];
            const float4 k1 = k4[16u + c_sub];
            Q4_SCHED_BARRIER();
            s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
            s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
            float vp = fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w)));
            vp = fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, fmaf(s1.w, k1.w, vp))));
            vp = sum16_dpp(vp);
            const float delta = (v_val - vp) * beta;
            s0.x = fmaf(delta, k0.x, s0.x); s0.y = fmaf(delta, k0.y, s0.y);
            s0.z = fmaf(delta, k0.z, s0.z); s0.w = fmaf(delta, k0.w, s0.w);
            s1.x = fmaf(delta, k1.x, s1.x); s1.y = fmaf(delta, k1.y, s1.y);
            s1.z = fmaf(delta, k1.z, s1.z); s1.w = fmaf(delta, k1.w, s1.w);
        }
    }

    const uint32_t q_head_b = Q4_UNIFORM((hk * kLinHeadDim) << 2);
    const uint32_t k_head_b = Q4_UNIFORM((k_off_base + hk * kLinHeadDim) << 2);
    const uint32_t v_head_b = Q4_UNIFORM((v_off_base + hv * kLinHeadDim) << 2);
    const uint32_t voff_vi = vi << 2;

    // Prefill carries the next K stripe across the recurrent dependency.
    // Verification keeps its original load schedule and replay stores.
    float4 next_k0{}, next_k1{};
    auto fetch_k = [&](uint32_t off) {
        next_k0 = buf_ld<float4>(s_qkv, voff_k, off + k_head_b);
        next_k1 = buf_ld<float4>(s_qkv, voff_k, off + k_head_b + 256u);
    };
    // Direct offsets within the alternate bank fit in 32 bits. Avoid
    // carrying per-lane addresses for the current bank into verification.
    const uint32_t write_base = (sid*2u + (bank^1u))*kQ4MaxCheck;
    // Carry only the uniform alpha/beta inputs across the recurrence.
    // K can then use the registers released by the previous output dot.
    float ahead_a = 0.f, ahead_b = 0.f;
    auto fetch_gates = [&](uint32_t m) {
        ahead_a = alpha_base[uint64_t(m) * a.v_heads + hv];
        ahead_b = beta_base[uint64_t(m) * a.v_heads + hv];
    };
    // Stage gates in wave-sized pages. Only gates are refreshed; the
    // recurrent state stays in registers across the page boundary.
    float lane_beta = 0.f, lane_decay = 0.f;
#ifdef Q4_EMU
    __shared__ float beta_lanes[64*Waves], decay_lanes[64*Waves];
#endif
    auto stage_gates = [&](uint32_t page) {
        if (page + tid < n_tok) {
            const uint32_t i = (row_beg + page + tid) * a.v_heads + hv;
            lane_beta = sigmoid_dev(beta_base[i]);
            lane_decay = expf(ssm_a_v * softplus_dev(alpha_base[i] + dt_b));
        }
#ifdef Q4_EMU
        beta_lanes[threadIdx.x] = lane_beta;
        decay_lanes[threadIdx.x] = lane_decay;
        __syncthreads();
#endif
    };
    if constexpr (LaneGates) stage_gates(0);
    if (EarlyGates && n_tok) fetch_gates(row_beg);
    if (!LaneGates && !EarlyGates && !VerifyMode && n_tok) fetch_k(row_beg * a.qkv_stride * 4u);
#pragma unroll 1
    for (uint32_t t = 0u; t < n_tok; ++t) {
        const uint32_t m = Q4_UNIFORM(row_beg + t);
        const uint32_t m_qkv_b = Q4_UNIFORM(m * a.qkv_stride * 4u);

        if constexpr (LaneGates || EarlyGates || VerifyMode) fetch_k(m_qkv_b);
        const float4 k0 = next_k0, k1 = next_k1;
        const float v_val = buf_ld<float>(s_qkv, voff_vi, m_qkv_b + v_head_b);
        const float a_in = LaneGates ? 0.f : EarlyGates ? ahead_a : alpha_base[uint64_t(m) * a.v_heads + hv];
        const float b_in = LaneGates ? 0.f : EarlyGates ? ahead_b : beta_base[uint64_t(m) * a.v_heads + hv];
        if (EarlyGates && !VerifyMode && t+1 < n_tok) fetch_gates(m+1);
        Q4_SCHED_BARRIER();

        float beta, decay;
        if constexpr (LaneGates) {
#ifdef Q4_EMU
            if constexpr (!VerifyMode) if (t == 64u) __syncthreads();
#endif
            static_assert(kMaxPrefill <= 128u && kQ4MaxCheck <= 64u);
            if constexpr (!VerifyMode) if (t == 64u) stage_gates(64u);
            const uint32_t lane = t & 63u;
#ifdef Q4_EMU
            beta = beta_lanes[(threadIdx.x & ~63u)+lane];
            decay = decay_lanes[(threadIdx.x & ~63u)+lane];
#else
            beta = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, lane_beta), lane));
            decay = __builtin_bit_cast(float, __builtin_amdgcn_readlane(__builtin_bit_cast(int, lane_decay), lane));
#endif
        } else {
            beta = sigmoid_dev(b_in);
            decay = expf(ssm_a_v * softplus_dev(a_in + dt_b));
        }

        if constexpr (EarlyGates && VerifyMode) {
            if (t >= 1u && t < kQ4MaxCheck && a.pend_k) {
                const uint32_t out = write_base + t - 1;
                if (!slice && !r_sub) {
                    if (!(hv & 1u)) {
                        auto* keys = reinterpret_cast<float4*>(VJ_GLOBAL_PTR(float, a.pend_k) + out*kdim_loc + hk*kLinHeadDim);
#ifdef Q4_EMU
                        keys[c_sub] = k0;
                        keys[16+c_sub] = k1;
#else
                        const Srd dst = make_srd(keys, kLinHeadDim*4u);
                        using I4 = int __attribute__((ext_vector_type(4)));
                        __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(I4,k0), dst, voff_k, 0, 0);
                        __builtin_amdgcn_raw_buffer_store_b128(__builtin_bit_cast(I4,k1), dst, voff_k, 256, 0);
#endif
                    }
                    if (!c_sub) {
                        float* gb = VJ_GLOBAL_PTR(float, a.pend_gb) + (out*a.v_heads+hv)*2;
                        gb[0] = decay; gb[1] = beta;
                    }
                }
                if (!c_sub) VJ_GLOBAL_PTR(float, a.pend_v)[out*vdim_loc+hv*kLinHeadDim+vi] = v_val;
            }
        } else if constexpr (VerifyMode) {
            if (t >= 1u && t < kQ4MaxCheck && pk_seq) {
                const int32_t pi = int32_t(t) - 1 + other;
                if (slice == 0u && r_sub == 0u) {
                    if ((hv & 1u) == 0u) {
                        float4* dst_k4 = reinterpret_cast<float4*>(pk_seq + int64_t(pi) * kdim_loc + hk * kLinHeadDim);
                        dst_k4[c_sub] = k0;
                        dst_k4[16u + c_sub] = k1;
                    }
                    if (c_sub == 0u) {
                        pgb_seq[int64_t(pi) * 2u * a.v_heads + hv * 2u + 0u] = decay;
                        pgb_seq[int64_t(pi) * 2u * a.v_heads + hv * 2u + 1u] = beta;
                    }
                }
                if (c_sub == 0u) pv_seq[int64_t(pi) * vdim_loc + hv * kLinHeadDim + vi] = v_val;
            }
        }

        // Prefetch q0/q1 while decay + k-dot + sum16_dpp + rank-1 S update execute (~160 cycles)!
        const float4 q0 = buf_ld<float4>(s_qkv, voff_k, m_qkv_b + q_head_b);
        const float4 q1 = buf_ld<float4>(s_qkv, voff_k, m_qkv_b + q_head_b + 256u);

        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;

        float vp = fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w)));
        vp = fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, fmaf(s1.w, k1.w, vp))));
        vp = sum16_dpp(vp);

        const float delta = (v_val - vp) * beta;
        s0.x = fmaf(delta, k0.x, s0.x); s0.y = fmaf(delta, k0.y, s0.y);
        s0.z = fmaf(delta, k0.z, s0.z); s0.w = fmaf(delta, k0.w, s0.w);
        s1.x = fmaf(delta, k1.x, s1.x); s1.y = fmaf(delta, k1.y, s1.y);
        s1.z = fmaf(delta, k1.z, s1.z); s1.w = fmaf(delta, k1.w, s1.w);
        if constexpr (VerifyMode) {
            if (t == 0u) {
                float4* Srow = reinterpret_cast<float4*>(S_head + uint64_t(vi) * kLinHeadDim);
                Srow[c_sub] = s0;
                Srow[16u + c_sub] = s1;
            }
        }
        Q4_SCHED_BARRIER();

        if (EarlyGates && VerifyMode && t+1 < n_tok) fetch_gates(m+1);
        if (!LaneGates && !EarlyGates && !VerifyMode && t + 1u < n_tok) fetch_k(m_qkv_b + a.qkv_stride * 4u);
        // Current K is dead: overlap the next stripe with the output dot.
        float ov = fmaf(s0.x, q0.x, fmaf(s0.y, q0.y, fmaf(s0.z, q0.z, s0.w * q0.w)));
        ov = fmaf(s1.x, q1.x, fmaf(s1.y, q1.y, fmaf(s1.z, q1.z, fmaf(s1.w, q1.w, ov))));
        ov = sum16_dpp(ov);

        if (c_sub == 0u) VJ_GLOBAL_PTR(float, a.qkv)[uint64_t(m) * a.qkv_stride + v_off_base + hv * kLinHeadDim + vi] = ov * kQScale;
    }

    if constexpr (!VerifyMode) {
        float4* Srow = reinterpret_cast<float4*>(S_head + uint64_t(vi) * kLinHeadDim);
        Srow[c_sub] = s0;
        Srow[16u + c_sub] = s1;
    }
}

extern "C" __global__ __launch_bounds__(256) void vj_q4_lin_gdn_m1(const LinAttnStepKA a) { lin_gdn_impl<true, false, false>(a); }
#ifndef Q4_EMU
__attribute__((amdgpu_waves_per_eu(6)))
#endif
extern "C" __global__ __launch_bounds__(64) void vj_q4_gdn_gates(const LinAttnStepKA a) { lin_gdn_split_impl<false, true, true>(a); }
extern "C" __global__ __launch_bounds__(64) void vj_q4_gdn_lanes(const LinAttnStepKA a) { lin_gdn_split_impl<false, true, false, true>(a); }
extern "C" __global__ __launch_bounds__(64) void vj_q4_lin_gdn(const LinAttnStepKA a) { lin_gdn_split_impl<false, true>(a); }
#ifndef Q4_EMU
__attribute__((amdgpu_waves_per_eu(6)))
#endif
extern "C" __global__ __launch_bounds__(64) void vj_q4_verify_gates(const LinAttnStepKA a) { lin_gdn_split_impl<true, true, true>(a); }
extern "C" __global__ __launch_bounds__(256) void vj_q4_verify_quad(const LinAttnStepKA a) { lin_gdn_split_impl<true,true,false,true,4>(a); }
extern "C" __global__ __launch_bounds__(64) void vj_q4_verify_lanes(const LinAttnStepKA a) { lin_gdn_split_impl<true, true, false, true>(a); }
extern "C" __global__ __launch_bounds__(64) void vj_q4_lin_gdn_verify(const LinAttnStepKA a) { lin_gdn_split_impl<true, true>(a); }

// Second half of the split recurrence: RMSNorm + sigmoid(z) gate + Q8/xs of the readouts that stand in the value part of qkv.
// Grid: (v_heads_local, M), block: 128 threads.
extern "C" __global__ __launch_bounds__(128) void vj_q4_lin_norm(const LinAttnStepKA a) {
    __shared__ float s_part[2];
    const uint32_t tid = threadIdx.x, hv = blockIdx.x, m = blockIdx.y;
    if (hv >= a.v_heads || m >= a.M) return;
    const float ov = VJ_GLOBAL_PTR(const float, a.qkv)[uint64_t(m) * a.qkv_stride + (2u * a.qk_heads + hv) * kLinHeadDim + tid];
    const float nw = VJ_GLOBAL_PTR(const float, a.ssm_norm)[tid];
    const float zv = VJ_GLOBAL_PTR(const float, a.z)[uint64_t(m) * a.z_stride + hv * kLinHeadDim + tid];
    const float ss = vjred::sum64_dpp(ov * ov);
    if ((tid & 63u) == 0u) s_part[tid >> 6] = ss;
    __syncthreads();
    const float inv = rsqrtf((s_part[0] + s_part[1]) * (1.0f / 128.0f) + a.eps);
    const float y = (ov * inv * nw) * sigmoid_dev(zv);
    const uint64_t out = (uint64_t(m) * a.v_heads + hv) * kLinHeadDim, grp = (out >> 5) + (tid >> 5);
    quant32_halfwave(y, VJ_GLOBAL_PTR(int8_t, a.out_xq) + out + tid,
                     (tid & 31u) == 0u ? VJ_GLOBAL_PTR(float, a.out_xd) + grp : nullptr,
                     (tid & 31u) == 0u ? VJ_GLOBAL_PTR(int32_t, a.out_xs) + grp : nullptr);
}

// 4. FUSED Single-Token Conv1d(k=4) + SiLU + Q/K L2 Norm + In-Register GDN + RMSNorm + Sigmoid(z) + Q8/xs!
// Eliminates ALL 30 vj_q4_lin_conv launches AND 30 qkv HBM write+read roundtrips for single-token-per-seq decode!
// One group per head: 16 waves own two state rows per 16-lane team.
template<bool Early, bool StageGate = false>
__device__ __forceinline__ void conv_gdn_one(const LinAttnStepKA& a) {
    __shared__ float gate[128], norm[128];
    __shared__ float s_q[kLinHeadDim];
    __shared__ float s_k[kLinHeadDim];
    __shared__ float s_v[kLinHeadDim];
    __shared__ float s_out[kLinHeadDim];
    __shared__ float s_part[4];

    const uint32_t tid = threadIdx.x;
    const uint32_t hv = blockIdx.x;
    const uint32_t seq_idx = blockIdx.y;
    if (hv >= a.v_heads || seq_idx >= a.n_seqs) return;

    // Host dispatch guarantees exactly one row per sequence.
    const uint32_t row_beg = StageGate ? seq_idx : VJ_GLOBAL_PTR(const uint32_t, a.seq_starts)[seq_idx];
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[row_beg];
    const uint32_t pos = VJ_GLOBAL_PTR(const uint32_t, a.positions)[row_beg];
    const uint32_t hk = hv >> 1;
    const uint32_t k_off = a.qk_heads * kLinHeadDim;
    const uint32_t v_off = 2u * a.qk_heads * kLinHeadDim;

    // Stage 0: Race-free 4-slot ring Conv1d + SiLU + L2 norm directly into 1.5 KB LDS!
    // Reads (pos+1..3)&3 (read-only!) and writes disjoint slot (pos&3) -> 100% race-free across all WGs!
    const float* cw_all = VJ_GLOBAL_PTR(const float, a.conv_w);
    const float* qkv_m = VJ_GLOBAL_PTR(const float, a.qkv) + uint64_t(row_beg) * a.qkv_stride;
    float* h_seq = VJ_GLOBAL_PTR(float, a.conv_state) + uint64_t(sid) * 4u * a.conv_dim;
    const uint32_t s0 = (pos + 1u) & 3u, s1 = (pos + 2u) & 3u, s2 = (pos + 3u) & 3u, sd = pos & 3u;
    const bool write_qk = ((hv & 1u) == 0u);

    auto do_conv = [&](uint32_t c, bool update_hist) -> float {
        const float* cw = cw_all + uint64_t(c) * 4u;
        const float h0 = h_seq[s0 * a.conv_dim + c];
        const float h1 = h_seq[s1 * a.conv_dim + c];
        const float h2 = h_seq[s2 * a.conv_dim + c];
        const float x = qkv_m[c];
        const float y = silu_dev(fmaf(cw[3], x, fmaf(cw[2], h2, fmaf(cw[1], h1, cw[0] * h0))));
        if (update_hist) h_seq[sd * a.conv_dim + c] = x;
        return y;
    };

    const uint32_t l128 = tid & 127u;
    const bool is_k = tid >= 128u;
    float y_qk = 0.f;
    if (tid < 256u) {
        y_qk = do_conv((is_k ? k_off : 0u) + hk * kLinHeadDim + l128, write_qk);
        const float ss_qk = vjred::sum64_dpp(y_qk * y_qk);
        if ((tid & 63u) == 0u) s_part[tid >> 6] = ss_qk;
    } else if (tid < 384u) {
        s_v[l128] = do_conv(v_off + hv * kLinHeadDim + l128, true);
    } else if (StageGate && tid < 512u) {
        // Two otherwise idle waves prepare the epilogue beside convolution.
        const float z = VJ_GLOBAL_PTR(const float, a.z)[row_beg * a.z_stride + hv * kLinHeadDim + l128];
        norm[l128] = VJ_GLOBAL_PTR(const float, a.ssm_norm)[l128];
        gate[l128] = sigmoid_dev(z);
    }
    __syncthreads();
    if (tid < 256u) {
        const float inv_qk = is_k ? rsqrtf(s_part[2] + s_part[3] + a.eps) : rsqrtf(s_part[0] + s_part[1] + a.eps);
        if (is_k) s_k[l128] = y_qk * inv_qk;
        else s_q[l128] = y_qk * inv_qk;
    }

    // Stage 1: In-register GDN recurrence reading Q, K, V directly from LDS!
    const uint32_t r_sub = tid >> 4;
    const uint32_t c_sub = tid & 15u;
    const float dt_b = VJ_GLOBAL_PTR(const float, a.dt_bias)[hv];
    const float ssm_a_v = VJ_GLOBAL_PTR(const float, a.ssm_a)[hv];
    const float beta = sigmoid_dev(VJ_GLOBAL_PTR(const float, a.beta_in)[uint64_t(row_beg) * a.v_heads + hv]);
    const float decay = expf(ssm_a_v * softplus_dev(VJ_GLOBAL_PTR(const float, a.alpha)[uint64_t(row_beg) * a.v_heads + hv] + dt_b));

    float* S_head = VJ_GLOBAL_PTR(float, a.ssm_state) +
                    (uint64_t(sid) * a.v_heads + hv) * (kLinHeadDim * kLinHeadDim);
    // Request the first state row before the Q/K publication barrier.
    // Defer the second to the first dot; delay Q until the readout.
    if constexpr (!Early) __syncthreads();
    float4* base = reinterpret_cast<float4*>(S_head) + r_sub * 32u + c_sub;
    const float4 a0 = base[0], a1 = base[16];
    float4 b0{}, b1{};
    if constexpr (!Early) { b0 = base[2048]; b1 = base[2064]; }
    if constexpr (Early) {
        Q4_SCHED_BARRIER();
        __syncthreads();
    }
    const float4 k0 = reinterpret_cast<const float4*>(s_k)[c_sub];
    const float4 k1 = reinterpret_cast<const float4*>(s_k)[16u + c_sub];
    const float4 q0_old = Early ? float4{} : reinterpret_cast<const float4*>(s_q)[c_sub];
    const float4 q1_old = Early ? float4{} : reinterpret_cast<const float4*>(s_q)[16u + c_sub];
    constexpr float kQScale = 0.0883883476f;

#pragma unroll
    for (uint32_t vt = 0u; vt < 2u; ++vt) {
        const uint32_t vi = (vt << 6) + r_sub;
        float4* Srow = reinterpret_cast<float4*>(S_head + uint64_t(vi) * kLinHeadDim);
        float4 s0 = vt ? b0 : a0;
        float4 s1 = vt ? b1 : a1;
        Q4_SCHED_BARRIER();
        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;

        float vp = fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w)));
        vp = fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, fmaf(s1.w, k1.w, vp))));
        vp = sum16_dpp(vp);

        if constexpr (Early) {
            if (!vt) {
                Q4_SCHED_BARRIER();
                b0 = base[2048]; b1 = base[2064];
            }
        }
        const float delta = (s_v[vi] - vp) * beta;
        s0.x = fmaf(delta, k0.x, s0.x); s0.y = fmaf(delta, k0.y, s0.y);
        s0.z = fmaf(delta, k0.z, s0.z); s0.w = fmaf(delta, k0.w, s0.w);
        s1.x = fmaf(delta, k1.x, s1.x); s1.y = fmaf(delta, k1.y, s1.y);
        s1.z = fmaf(delta, k1.z, s1.z); s1.w = fmaf(delta, k1.w, s1.w);
        Srow[c_sub] = s0;
        Srow[16u + c_sub] = s1;

        if constexpr (Early) Q4_SCHED_BARRIER();
        const float4 q0 = Early ? reinterpret_cast<const float4*>(s_q)[c_sub] : q0_old;
        const float4 q1 = Early ? reinterpret_cast<const float4*>(s_q)[16u + c_sub] : q1_old;
        float ov = fmaf(s0.x, q0.x, fmaf(s0.y, q0.y, fmaf(s0.z, q0.z, s0.w * q0.w)));
        ov = fmaf(s1.x, q1.x, fmaf(s1.y, q1.y, fmaf(s1.z, q1.z, fmaf(s1.w, q1.w, ov))));
        ov = sum16_dpp(ov);
        if (c_sub == 0u) s_out[vi] = ov * kQScale;
        Q4_SCHED_BARRIER();
    }
    __syncthreads();

    // Stage 2: RMSNorm + sigmoid(z) gate + DPP Q8/xs quantize!
    const float ov = tid < kLinHeadDim ? s_out[tid] : 0.0f;
    const float ss = vjred::sum64_dpp(ov * ov);
    if (tid == 0u || tid == 64u) s_part[tid >> 6] = ss;
    __syncthreads();
    if (tid < kLinHeadDim) {
        const float inv = rsqrtf((s_part[0] + s_part[1]) * (1.0f / 128.0f) + a.eps);
        const float nw = StageGate ? norm[tid] : VJ_GLOBAL_PTR(const float, a.ssm_norm)[tid];
        const float g = StageGate ? gate[tid] : sigmoid_dev(VJ_GLOBAL_PTR(const float, a.z)[uint64_t(row_beg) * a.z_stride + hv * kLinHeadDim + tid]);
        const float y = (ov * inv * nw) * g;
        const uint32_t vdim = a.v_heads * kLinHeadDim;
        const uint64_t out_off = uint64_t(row_beg) * vdim + hv * kLinHeadDim;
        const uint64_t grp_off = out_off >> 5;
        quant32_halfwave(y,
                         VJ_GLOBAL_PTR(int8_t, a.out_xq) + out_off + tid,
                         (tid & 31u) == 0u ? (VJ_GLOBAL_PTR(float, a.out_xd) + grp_off + (tid >> 5)) : nullptr,
                         (tid & 31u) == 0u ? (VJ_GLOBAL_PTR(int32_t, a.out_xs) + grp_off + (tid >> 5)) : nullptr);
    }
}
extern "C" __global__ __launch_bounds__(1024) void vj_q4_lin_conv_gdn_m1(const LinAttnStepKA a) { conv_gdn_one<false>(a); }
#ifndef Q4_EMU
#define Q4_GDN_OCC __attribute__((amdgpu_waves_per_eu(6)))
#else
#define Q4_GDN_OCC
#endif
extern "C" __global__ __launch_bounds__(1024) Q4_GDN_OCC void vj_q4_gdn_early(const LinAttnStepKA a) { conv_gdn_one<true>(a); }
extern "C" __global__ __launch_bounds__(1024) Q4_GDN_OCC void vj_q4_gdn_stage_gate(const LinAttnStepKA a) { conv_gdn_one<true, true>(a); }
#undef Q4_GDN_OCC
