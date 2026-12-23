// SPDX-License-Identifier: AGPL-3.0-only
// bailingmoe3 (Ling-3.2-Air) KDA recurrent layer core for gfx906: M=1 decode AND chunked verify/prefill
// (T tokens per dispatch, recurrence sequential inside the chunk, state resident in VGPRs).
//
// Math (llama.cpp src/models/bailingmoe3.cpp + ggml_gated_delta_net CPU op, fused_gdn_ar = true default):
//   q,k,v  = SiLU(causal_conv1d_4(x_proj))                  (ggml_ssm_conv, no conv bias)
//   q,k    = l2(q), l2(k)  with build_gdn_l2_norm: rms_norm(x, eps/128) * 1/sqrt(128)
//   g      = gate_lower_bound * sigmoid((f_a.x + dt_bias) * ssm_a[h])   (safe_gate, lb = -5)  [per k-dim]
//   beta   = sigmoid(ssm_beta.x)                                         [per head]
//   S[i][:] *= exp(g[i]);  delta[j] = (v[j] - sum_i S[i][j] k[i]) * beta
//   S[i][j] += k[i] delta[j];  o[j] = (1/sqrt(128)) sum_i S[i][j] q[i]
//   y      = rms_norm(o, eps) * ssm_norm.weight * sigmoid(g_a.x)        (per head, 128 dims)
// The wo GEMV and the input GEMVs are not part of this kernel (existing VegaJet GEMV kernels).
//
// Mapping: one work-group of 1024 threads (16 waves) per head; grid.x = n_head (32).
//   State: ggml layout M[j][i] (k contiguous). Thread t owns k-columns i = 4*(t&31) .. +3 of rows
//   j = (t>>5) + 32m, m = 0..3, i.e. 4 x float4 = 16 floats in VGPRs for the whole chunk. A half-wave
//   covers one 512-byte row, so every state load/store is a fully coalesced dwordx4 access and the
//   head's 64 KiB is in flight at once (32 WGs x 64 KiB read + write = the 4 MiB/layer floor).
//   Row reductions (S k and S q over i) are 5-step ds_swizzle butterflies inside a half-wave.
//   Per token, 768 threads have a side role (conv q/k/v channels, decay, output gate, beta) whose
//   results go through a double-buffered LDS stage; 2 work-group barriers per token.
// No global->LDS loads, no atomics, no fences (no buffer_wbinvl1), no cross-WG communication: each WG
// owns its head's conv channels and state, so in-place state / conv updates are race-free.
#include "vj_ling_common.hiph"

namespace {

using vjling::KdaArgs;

struct alignas(16) KdaStage {
    float q[128];      // conv+SiLU q (pre-l2)
    float k[128];      // conv+SiLU k (pre-l2)
    float v[128];      // conv+SiLU v
    float decay[128];  // exp(g)
    float ogate[128];  // sigmoid(g_a.x)
    float red[4];      // sum of squares partials: q wave0, q wave1, k wave2, k wave3
    float beta;
    float pad[3];
    float osq[16];     // per-wave sum of o^2
};

}  // namespace

extern "C" __global__ __launch_bounds__(1024, 1)
void vj_kda_recur_chunk_kernel(const KdaArgs a) {
    __shared__ KdaStage st[2];

    const uint32_t h    = blockIdx.x;
    const uint32_t tid  = threadIdx.x;
    const uint32_t c    = tid & 31u;     // float4 column group: i = 4c .. 4c+3
    const uint32_t r    = tid >> 5;      // base row j = r + 32 m
    const uint32_t wave = tid >> 6;
    const uint32_t lane = tid & 63u;

    if (a.T == 0u) return;               // uniform: whole work-group exits

    // ---- side role setup (uniform per wave: roles change at multiples of 64 threads, except beta) ----
    // role 0: q ch, 1: k ch, 2: v ch (tid 0..383); 3: decay (384..511); 4: beta (512); 5: out gate (640..767)
    const uint32_t role = tid < 384u ? tid >> 7 : (tid < 512u ? 3u : (tid == 512u ? 4u : (tid >= 640u && tid < 768u ? 5u : 6u)));
    const uint32_t l    = tid & 127u;                       // channel inside the head for roles 0,1,2,3,5
    const uint32_t ch   = h * 128u + l;                     // channel inside d_inner
    const uint32_t d_inner = gridDim.x * 128u;

    // Per-role pointers only; taps / dt_bias / ssm_a are re-read each token (L1-resident, saves VGPRs so
    // the 16-float state, q/k/decay and the conv window fit the 64-VGPR budget of 16 waves/CU).
    const float* wsel = role == 0u ? a.conv_wq : (role == 1u ? a.conv_wk : a.conv_wv);
    const uint32_t conv_row = (role < 3u ? role : 0u) * d_inner + ch;      // [qkv][ch] row of the conv state
    const uint32_t proj_off = role == 0u ? a.off_q + ch : role == 1u ? a.off_k + ch : role == 2u ? a.off_v + ch
                            : role == 3u ? a.off_f + ch : role == 4u ? a.off_beta + h : a.off_g + ch;
    float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;                  // conv window, oldest first (role 0..2)
    if (role < 3u) {
        const float* ci = a.conv_in + static_cast<uint64_t>(conv_row) * 3u;
        c0 = ci[0]; c1 = ci[1]; c2 = ci[2];
    }

    // ---- state: 4 rows x float4 in VGPRs ----
    const uint64_t head_off = static_cast<uint64_t>(h) * (128u * 128u) + static_cast<uint64_t>(r) * 128u + 4u * c;
    float4 s[4];
    {
        const float* sp = a.state_in + head_off;
        #pragma unroll
        for (uint32_t m = 0; m < 4u; ++m) s[m] = *reinterpret_cast<const float4*>(sp + m * 32u * 128u);
    }
    const float eps_l2  = a.eps / 128.0f;                   // build_gdn_l2_norm: rms_norm(x, eps/n)
    const float inv_sqrt_n = 0.08838834764831845f;          // 1/sqrt(128): l2 post-scale and GDN q scale

    for (uint32_t t = 0; t < a.T; ++t) {
        KdaStage& S = st[t & 1u];
        const float* prow = a.proj + static_cast<uint64_t>(t) * a.proj_stride;
        const uint32_t slot = a.T - 1u - t;                 // snapshot slot of the state after token t
        const bool     snap = slot < a.n_snap;

        // ---------------- phase A: side roles ----------------
        if (role < 3u) {
            const float x = prow[proj_off];
            const float4 w = reinterpret_cast<const float4*>(wsel)[ch];
            const float w0 = w.x, w1 = w.y, w2 = w.z, w3 = w.w;
            // ggml_ssm_conv: sumf = 0; sumf += s[tap] * c[tap] for tap 0..3 (window then the new token)
            float acc = c0 * w0;
            acc = fmaf(c1, w1, acc);
            acc = fmaf(c2, w2, acc);
            acc = fmaf(x, w3, acc);
            const float y = vjling::silu_ref(acc);
            c0 = c1; c1 = c2; c2 = x;
            if (snap) {
                float* co = a.conv_out + static_cast<uint64_t>(slot) * a.conv_slot_stride + static_cast<uint64_t>(conv_row) * 3u;
                co[0] = c0; co[1] = c1; co[2] = c2;
            }
            if (role == 2u) {
                S.v[l] = y;
            } else {
                const float ss = vjling::wave_sum64(y * y);
                if (role == 0u) S.q[l] = y; else S.k[l] = y;
                if (lane == 0u) S.red[wave] = ss;           // waves 0,1 = q, waves 2,3 = k
            }
        } else if (role == 3u) {
            const float f = prow[proj_off] + a.dt_bias[ch];           // ggml_add(gate, ssm_dt_b)
            const float z = f * a.ssm_a[h];                      // ggml_mul(gate, ssm_a)
            const float g = vjling::sigmoid_ref(z) * a.gate_lower_bound;   // ggml_scale(sigmoid, lb)
            S.decay[l] = expf(g);                           // ggml_gated_delta_net: expf(g[i])
        } else if (role == 4u) {
            S.beta = vjling::sigmoid_ref(prow[proj_off]);
        } else if (role == 5u) {
            S.ogate[l] = vjling::sigmoid_ref(prow[proj_off]);
        }
        __syncthreads();

        // ---------------- phase B: recurrence on the VGPR-resident state ----------------
        const float inv_q = 1.0f / sqrtf((S.red[0] + S.red[1]) / 128.0f + eps_l2);
        const float inv_k = 1.0f / sqrtf((S.red[2] + S.red[3]) / 128.0f + eps_l2);
        const float  beta = S.beta;
        {
            // pass 1: decay + delta-rule update (k, exp(g), v live; q not yet loaded)
            const float4 kr = *reinterpret_cast<const float4*>(&S.k[4u * c]);
            const float4 dg = *reinterpret_cast<const float4*>(&S.decay[4u * c]);
            const float4 k = make_float4(kr.x * inv_k * inv_sqrt_n, kr.y * inv_k * inv_sqrt_n,
                                         kr.z * inv_k * inv_sqrt_n, kr.w * inv_k * inv_sqrt_n);
            #pragma unroll
            for (uint32_t m = 0; m < 4u; ++m) {
                float4 x = s[m];
                x.x *= dg.x; x.y *= dg.y; x.z *= dg.z; x.w *= dg.w;          // S[i][:] *= exp(g[i])
                float p = x.x * k.x;
                p = fmaf(x.y, k.y, p); p = fmaf(x.z, k.z, p); p = fmaf(x.w, k.w, p);
                const float sk    = vjling::half_sum32(p);                   // sum_i S[i][j] k[i]
                const float delta = (S.v[r + 32u * m] - sk) * beta;
                x.x = fmaf(k.x, delta, x.x); x.y = fmaf(k.y, delta, x.y);    // S[i][j] += k[i] delta[j]
                x.z = fmaf(k.z, delta, x.z); x.w = fmaf(k.w, delta, x.w);
                s[m] = x;
            }
        }
        float ov = 0.0f;                                     // o of row r + 32c (only lanes c < 4 use it)
        float sq = 0.0f;                                     // sum over this lane's 4 rows of o^2
        {
            // pass 2: o[j] = scale * sum_i S[i][j] q[i] on the updated state
            const float4 qr = *reinterpret_cast<const float4*>(&S.q[4u * c]);
            const float4 q = make_float4(qr.x * inv_q * inv_sqrt_n, qr.y * inv_q * inv_sqrt_n,
                                         qr.z * inv_q * inv_sqrt_n, qr.w * inv_q * inv_sqrt_n);
            #pragma unroll
            for (uint32_t m = 0; m < 4u; ++m) {
                const float4 x = s[m];
                float po = x.x * q.x;
                po = fmaf(x.y, q.y, po); po = fmaf(x.z, q.z, po); po = fmaf(x.w, q.w, po);
                const float om = vjling::half_sum32(po) * inv_sqrt_n;        // attn_out[j] = dot * scale
                sq = m == 0u ? om * om : fmaf(om, om, sq);
                ov = (c == m) ? om : ov;
            }
        }
        if (snap) {
            float* sp = a.state_out + static_cast<uint64_t>(slot) * a.state_slot_stride + head_off;
            #pragma unroll
            for (uint32_t m = 0; m < 4u; ++m) *reinterpret_cast<float4*>(sp + m * 32u * 128u) = s[m];
        }

        // per-head RMS of o: rows r + 32m of this half-wave, both halves of the wave, 16 waves
        sq += vjling::xor_f32<32>(sq);
        if (lane == 0u) S.osq[wave] = sq;
        __syncthreads();

        // ---------------- phase C: ssm_norm (RMS, eps) * weight * sigmoid(g_a.x) ----------------
        float tot = 0.0f;
        #pragma unroll
        for (uint32_t w = 0; w < 16u; ++w) tot += S.osq[w];
        const float inv_o = 1.0f / sqrtf(tot / 128.0f + a.eps);
        if (c < 4u) {
            const uint32_t j  = r + 32u * c;
            const float    nw = a.norm_w[j];
            a.out[static_cast<uint64_t>(t) * a.out_stride + h * 128u + j] = ((ov * inv_o) * nw) * S.ogate[j];
        }
        // st[t&1] is rewritten at token t+2 only, after barrier 2 of token t+1 (all phase-C reads done).
    }
}
