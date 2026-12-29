// SPDX-License-Identifier: AGPL-3.0-only
// LOSSY: the matrix of linear attention with 16 bits per value while a chat decodes plainly, so half the bytes are read and written.
// vj_q4_gdn_half is vj_q4_gdn_fast apart from the matrix; vj_q4_half_back returns to 32 bits before anything else uses it.
#include "ops/kernels/q4/q4_dev.hiph"
#include "ops/kernels/q4/q4_abi_attn.hpp"
using namespace vegajet::q4;

__device__ __forceinline__ float4 half4(uint2 c) {
    return {f16_bits_to_f32(uint16_t(c.x)), f16_bits_to_f32(uint16_t(c.x >> 16)), f16_bits_to_f32(uint16_t(c.y)), f16_bits_to_f32(uint16_t(c.y >> 16))};
}
__device__ __forceinline__ uint64_t half_bits(float4 s) {
    const uint32_t lo = uint32_t(f32_to_f16_bits(s.x)) | uint32_t(f32_to_f16_bits(s.y)) << 16, hi = uint32_t(f32_to_f16_bits(s.z)) | uint32_t(f32_to_f16_bits(s.w)) << 16;
    return uint64_t(hi) << 32 | lo;
}

// Keep exactly the multiply, round, then FMA of the original recurrence.
__device__ __forceinline__ float4 gdn_apply(float4 s, float4 k, float delta, float decay) {
    return {fmaf(delta, k.x, s.x * decay), fmaf(delta, k.y, s.y * decay),
            fmaf(delta, k.z, s.z * decay), fmaf(delta, k.w, s.w * decay)};
}

// Plain decode, one group per (head, chat). Same convolution and sum trees
// as vj_q4_gdn_stage_gate. Advance the logical state every token, write the
// entire matrix only every fourth visit. Stagger the write over heads.
__device__ __forceinline__ void gdn_half_impl(const GdnHalfKA& ka) {
    constexpr bool Fast = true;
    const auto& a = ka.a;
    __shared__ float factor[2];
    __shared__ float previous[kGdnLength], delta_out[128];
    __shared__ float gate[128], norm[128], q[128], k[128], v[128], out[128], part[4];
    const uint32_t tid = threadIdx.x, hv = blockIdx.x, m = blockIdx.y, hk = hv >> 1;
    const uint32_t sid = Q4_UNIFORM(VJ_GLOBAL_PTR(const uint32_t, a.seq_ids)[m]);
    const uint32_t pos = Q4_UNIFORM(VJ_GLOBAL_PTR(const uint32_t, a.positions)[m]);
    const uint64_t head = uint64_t(sid) * a.v_heads + hv;
    float* record = VJ_GLOBAL_PTR(float, ka.saved) + head * kGdnLength;
    uint32_t* tag = reinterpret_cast<uint32_t*>(record + 257);
    const uint32_t token = Q4_UNIFORM(*tag);
    const bool half = Q4_UNIFORM(tag[1]);  // the matrix of this head is in ka.half, the 32-bit one is old
    const uint32_t n = pos && (token >> 2) == pos ? token & 3u : 0u;
    const bool commit = ((pos + hv) & 3u) == 3u || n == 3u;
    if (tid < kGdnLength) previous[tid] = record[tid];

    // Request the first state row alongside convolution. Leave the second
    // until its own iteration to fit two 1024-thread groups on each CU.
    const uint32_t r = tid >> 4, c = tid & 15u;
    const uint32_t place = r * 32u + c;
    const Srd small = make_srd(VJ_GLOBAL_PTR(const uint64_t, ka.half) + head * 4096u, 32768u);
    auto load = [&](uint32_t at, float4& s, float4& t) {
        if (half) {
            const uint2 x = buf_ld<uint2>(small, (place + at) * 8u), y = buf_ld<uint2>(small, (place + at + 16u) * 8u);
            Q4_SCHED_BARRIER();
            s = half4(x), t = half4(y);
        } else {
            const Srd full = make_srd(VJ_GLOBAL_PTR(const float4, a.ssm_state) + head * 4096u, 65536u);
            s = buf_ld<float4>(full, (place + at) * 16u), t = buf_ld<float4>(full, (place + at + 16u) * 16u);
        }
    };
    float4 a0{}, a1{};
    load(0u, a0, a1);
    Q4_SCHED_BARRIER();
    const uint32_t k_off = a.qk_heads * 128u, v_off = 2u * k_off;
    const float* cw_all = VJ_GLOBAL_PTR(const float, a.conv_w);
    const float* qkv = VJ_GLOBAL_PTR(const float, a.qkv) + uint64_t(m) * a.qkv_stride;
    float* history = VJ_GLOBAL_PTR(float, a.conv_state) + uint64_t(sid) * 4u * a.conv_dim;
    auto conv = [&](uint32_t c, bool write) {
        const float* cw = cw_all + uint64_t(c) * 4u;
        const float h0 = history[((pos + 1u) & 3u) * a.conv_dim + c];
        const float h1 = history[((pos + 2u) & 3u) * a.conv_dim + c];
        const float h2 = history[((pos + 3u) & 3u) * a.conv_dim + c];
        const float x = qkv[c];
        const float y = silu_dev(fmaf(cw[3], x, fmaf(cw[2], h2, fmaf(cw[1], h1, cw[0] * h0))));
        if (write) history[(pos & 3u) * a.conv_dim + c] = x;
        return y;
    };
    const uint32_t l = tid & 127u;
    const bool is_k = tid >= 128u;
    float y = 0.f;
    if (tid < 256u) {
        y = conv((is_k ? k_off : 0u) + hk * 128u + l, !(hv & 1u));
        const float ss = vjred::sum64_dpp(y * y);
        if (!(tid & 63u)) part[tid >> 6] = ss;
    } else if (tid < 384u) {
        v[l] = conv(v_off + hv * 128u + l, true);
    } else if (tid < 512u) {
        const float z = VJ_GLOBAL_PTR(const float, a.z)[m * a.z_stride + hv * 128u + l];
        norm[l] = VJ_GLOBAL_PTR(const float, a.ssm_norm)[l];
        gate[l] = sigmoid_dev(z);
    }
    auto factors = [&](float& beta, float& decay) {
        const float bias = VJ_GLOBAL_PTR(const float, a.dt_bias)[hv];
        const float coeff = VJ_GLOBAL_PTR(const float, a.ssm_a)[hv];
        beta = sigmoid_dev(VJ_GLOBAL_PTR(const float, a.beta_in)[uint64_t(m) * a.v_heads + hv]);
        decay = expf(coeff * softplus_dev(VJ_GLOBAL_PTR(const float, a.alpha)[uint64_t(m) * a.v_heads + hv] + bias));
    };
    if constexpr (Fast) {
        // Both factors are identical for the entire head. An idle lane
        // computes them once before the existing publication barrier.
        if (tid == 512u) {
            float b, d;
            factors(b, d);
            factor[0] = b; factor[1] = d;
        }
    }
    __syncthreads();
    if (tid < 256u) {
        const float inv = is_k ? rsqrtf(part[2] + part[3] + a.eps) : rsqrtf(part[0] + part[1] + a.eps);
        if (is_k) k[l] = y * inv;
        else q[l] = y * inv;
    }

    float beta, decay;
    if constexpr (Fast) {
        beta = factor[0]; decay = factor[1];
    } else {
        factors(beta, decay);
        Q4_SCHED_BARRIER();
    }
    __syncthreads();
    float4 k0{}, k1{};
    if constexpr (!Fast) {
        k0 = reinterpret_cast<const float4*>(k)[c]; k1 = reinterpret_cast<const float4*>(k)[16 + c];
    }
#pragma unroll
    for (uint32_t vt = 0; vt < 2; ++vt) {
        const uint32_t vi = (vt << 6) + r;
        float4 s0 = a0, s1 = a1;
        if (vt) load(2048u, s0, s1);
        Q4_SCHED_BARRIER();
#pragma unroll 1
        for (uint32_t p = 0; p < n; ++p) {
            const float* prior = previous + p * kGdnRecord;
            const float4* pk = reinterpret_cast<const float4*>(prior);
            s0 = gdn_apply(s0, pk[c], prior[128 + vi], prior[256]);
            s1 = gdn_apply(s1, pk[16 + c], prior[128 + vi], prior[256]);
        }
        Q4_SCHED_BARRIER();
        uint32_t col = c;
        if constexpr (Fast) {
#ifndef Q4_EMU
            asm("" : "+v"(col)); // avoid carrying k and q through the replay loop
#endif
            k0 = reinterpret_cast<const float4*>(k)[col]; k1 = reinterpret_cast<const float4*>(k)[16 + col];
        }
        s0.x *= decay; s0.y *= decay; s0.z *= decay; s0.w *= decay;
        s1.x *= decay; s1.y *= decay; s1.z *= decay; s1.w *= decay;
        float vp = fmaf(s0.x, k0.x, fmaf(s0.y, k0.y, fmaf(s0.z, k0.z, s0.w * k0.w)));
        vp = fmaf(s1.x, k1.x, fmaf(s1.y, k1.y, fmaf(s1.z, k1.z, fmaf(s1.w, k1.w, vp))));
        vp = sum16_dpp(vp);
        if (!Fast && !vt) {
            Q4_SCHED_BARRIER();
        }
        const float delta = (v[vi] - vp) * beta;
        s0.x = fmaf(delta, k0.x, s0.x); s0.y = fmaf(delta, k0.y, s0.y);
        s0.z = fmaf(delta, k0.z, s0.z); s0.w = fmaf(delta, k0.w, s0.w);
        s1.x = fmaf(delta, k1.x, s1.x); s1.y = fmaf(delta, k1.y, s1.y);
        s1.z = fmaf(delta, k1.z, s1.z); s1.w = fmaf(delta, k1.w, s1.w);
        if (commit) {
            uint64_t* cells = VJ_GLOBAL_PTR(uint64_t, ka.half) + head * 4096u + place + vt * 2048u;
            cells[0] = half_bits(s0); cells[16] = half_bits(s1);
        } else if (!c) delta_out[vi] = delta;
        Q4_SCHED_BARRIER();
        const float4 q0 = reinterpret_cast<const float4*>(q)[col], q1 = reinterpret_cast<const float4*>(q)[16 + col];
        float ov = fmaf(s0.x, q0.x, fmaf(s0.y, q0.y, fmaf(s0.z, q0.z, s0.w * q0.w)));
        ov = fmaf(s1.x, q1.x, fmaf(s1.y, q1.y, fmaf(s1.z, q1.z, fmaf(s1.w, q1.w, ov))));
        ov = sum16_dpp(ov);
        if (!c) out[vi] = ov * 0.0883883476f;
        Q4_SCHED_BARRIER();
    }
    __syncthreads();
    if (!commit) {
        float* dst = record + n * kGdnRecord;
        if (tid < 128) dst[tid] = k[tid];
        else if (tid < 256) dst[tid] = delta_out[tid-128];
        else if (tid == 256) dst[256] = decay;
    }
    if (!tid) {
        *tag = commit ? 0u : ((pos + 1u) << 2) | (n + 1u);
        if (commit) tag[1] = 1u;
    }
    const float ov = tid < 128 ? out[tid] : 0.f;
    const float ss = vjred::sum64_dpp(ov * ov);
    if (!tid || tid == 64) part[tid >> 6] = ss;
    __syncthreads();
    if (tid < 128) {
        const float inv = rsqrtf((part[0] + part[1]) * (1.f / 128.f) + a.eps);
        const float value = (ov * inv * norm[tid]) * gate[tid];
        const uint64_t off = (uint64_t(m) * a.v_heads + hv) * 128u + tid;
        quant32_halfwave(value, VJ_GLOBAL_PTR(int8_t, a.out_xq) + off,
                         (tid & 31u) ? nullptr : VJ_GLOBAL_PTR(float, a.out_xd) + (off >> 5),
                         (tid & 31u) ? nullptr : VJ_GLOBAL_PTR(int32_t, a.out_xs) + (off >> 5));
    }
}

extern "C" __global__ __launch_bounds__(1024)
#ifndef Q4_EMU
__attribute__((amdgpu_waves_per_eu(8)))
#endif
void vj_q4_gdn_half(const GdnHalfKA ka) { gdn_half_impl(ka); }

// Grid ((heads + 3) / 4, chats, layers). Only the format changes: tags and pending updates stay for the drain or check that follows.
extern "C" __global__ __launch_bounds__(256) void vj_q4_half_back(const GdnHalfBackKA ka) {
    const auto& a = ka.f;
    __shared__ uint32_t work[4];
    const uint32_t w = Q4_UNIFORM(threadIdx.x >> 6), lane = threadIdx.x & 63u;
    const uint32_t hv = blockIdx.x * 4u + w, layer = blockIdx.z;
    const uint32_t sid = VJ_GLOBAL_PTR(const uint32_t, a.ids)[VJ_GLOBAL_PTR(const uint32_t, a.starts)[blockIdx.y]];
    const uint64_t head = (uint64_t(layer) * a.slots + sid) * a.heads + hv;
    if (!lane) {
        uint32_t on = 0;
        if (hv < a.heads) {
            uint32_t* flag = VJ_GLOBAL_PTR(uint32_t, a.saved) + head * kGdnLength + 258;
            on = *flag;
            if (on) *flag = 0;
        }
        work[w] = on;
    }
    __syncthreads();
    if (!work[w]) return;
    float4* base = VJ_GLOBAL_PTR(float4, VJ_GLOBAL_PTR(const uint64_t, a.ssm_table)[layer]) + (uint64_t(sid) * a.heads + hv) * 4096u;
    const uint2* cells = reinterpret_cast<const uint2*>(VJ_GLOBAL_PTR(const uint64_t, ka.half) + head * 4096u);
#pragma unroll 4
    for (uint32_t i = lane; i < 4096; i += 64u) base[i] = half4(cells[i]);
}
