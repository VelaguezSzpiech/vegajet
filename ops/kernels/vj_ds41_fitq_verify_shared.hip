// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_K7_NO_ENTRIES
#include "vj_ds41_k7_moe.hip"
#include "vj_ds41_fitq_verify.hpp"
using namespace vegajet::ds41k7;
using namespace vegajet::ds41k7::dev;
using namespace fitq_verify;

// One half-wave per activation block, once per token (not per output tile).
extern "C" __global__ __launch_bounds__(256) void vj_ds41_fitq_w4_pack(W4Gu a) {
    unsigned b = blockIdx.y * 160 + blockIdx.x * 8 + (threadIdx.x >> 5), l = threadIdx.x & 31;
    float x = gptr<const float>(a.x)[b * 32 + l];
    float mx = max32(fabsf(x));
    int q = k7_q8_round(x, k7_q8_inv(mx)), sum = sum32_i32(q);
    gptr<int8_t>(a.work)[b * 32 + k7_perm_nibble(l)] = int8_t(q);
    if (!l) gptr<uint2>(a.work + w4_meta)[b] = make_uint2(__float_as_uint(k7_q8_scale(mx)), unsigned(sum));
    __builtin_amdgcn_s_waitcnt(0);
}

namespace {
using Vec = unsigned __attribute__((ext_vector_type(4)));
// Keep the exact five ordered FMAs and half-wave XOR tree. Read packed
// activations through L1, avoiding a 12x128 partial-sum array in LDS.
template <bool Pair> __device__ __forceinline__ float2 project(W4Gu a, unsigned m, unsigned row) {
    unsigned off;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(off) : "v"(row), "s"(2880u));
    auto gate = make_srd(Pair || !blockIdx.y ? a.gate : a.up), up = make_srd(a.up), q = make_srd(a.work);
    float g = 0.f, u = 0.f;
#pragma unroll
    for (unsigned k = 0; k < 160; k += 32) {
        unsigned i = k + (threadIdx.x & 31);
        asm volatile("" : "+v"(i) : "v"(g));
        unsigned p = m * 160 + i;
        uint4 gw = ld_b128<3>(gate, off + 16 * i), uw{};
        unsigned gs = ld_b16<3>(gate, off + 2560 + 2 * i), us = 0;
        if constexpr (Pair) {
            uw = ld_b128<3>(up, off + 16 * i);
            us = ld_b16<3>(up, off + 2560 + 2 * i);
        }
        uint4 x = ld_b128<0>(q, 32 * p), y = ld_b128<0>(q, 32 * p + 16);
        uint2 z = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(q, 8 * p, w4_meta, 0));
        asm volatile(""
                     : "+v"(gs), "+v"(us), "+v"(z.x), "+v"(z.y)
                     : "v"(__builtin_bit_cast(Vec, x)), "v"(__builtin_bit_cast(Vec, y)),
                       "v"(__builtin_bit_cast(Vec, gw)), "v"(__builtin_bit_cast(Vec, uw)));
        __builtin_amdgcn_sched_barrier(0);
        g = fmaf(h2f(gs) * __uint_as_float(z.x), float(dot_q4_bias(gw, x, y) - 8 * int(z.y)), g);
        if constexpr (Pair) u = fmaf(h2f(us) * __uint_as_float(z.x), float(dot_q4_bias(uw, x, y) - 8 * int(z.y)), u);
    }
    return make_float2(sum32(g), sum32(u));
}
__device__ __forceinline__ void activate(W4Gu a, unsigned m, unsigned b, float g, float u) {
    unsigned l = threadIdx.x & 31;
    float x = k7_swiglu(g, u, a.limit), mx = max32(fabsf(x));
    int q = k7_q8_round(x, k7_q8_inv(mx)), sum = sum32_i32(q);
    unsigned dst = (7 * m + 6) * 24 + b;
    gptr<int8_t>(a.eaq)[dst * 32 + k7_perm_nibble(l)] = int8_t(q);
    if (!l) {
        gptr<float>(a.eas)[dst] = k7_q8_scale(mx);
        gptr<int>(a.easum)[dst] = sum;
    }
}
} // namespace

extern "C" __global__ __launch_bounds__(128, 3) void vj_ds41_fitq_w4_gu(W4Gu a) {
    unsigned row = blockIdx.x * 4 + (threadIdx.x >> 5);
#pragma nounroll
    for (unsigned m = 0; m < a.m; ++m) {
        float y = project<false>(a, m, row).x;
        if (!(threadIdx.x & 31)) gptr<float>(a.work + w4_gu)[blockIdx.y * max_m * 768 + m * 768 + row] = y;
    }
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(256) void vj_ds41_fitq_w4_act(W4Gu a) {
    unsigned t = threadIdx.x, l = t & 31, b = blockIdx.x * 8 + (t >> 5), m = blockIdx.y;
    auto gu = gptr<const float>(a.work + w4_gu) + m * 768 + b * 32 + l;
    activate(a, m, b, gu[0], gu[max_m * 768]);
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(1024, 1) void vj_ds41_fitq_w4_gu_act(W4Gu a) {
    __shared__ float2 gu[128];
    unsigned t = threadIdx.x, b = blockIdx.x, stride = a.m > 8 ? 3u : 2u;
#pragma nounroll
    for (unsigned m = blockIdx.y; m < a.m; m += stride) {
        float2 y = project<true>(a, m, b * 32 + (t >> 5));
        if (!(t & 31)) gu[(m / stride) * 32 + (t >> 5)] = y;
    }
    __syncthreads();
    unsigned m = blockIdx.y + (t >> 5) * stride;
    if (t < 128 && m < a.m) activate(a, m, b, gu[t].x, gu[t].y);
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(128, 3) void vj_ds41_fitq_w4_combine(vjds41spec::K7DownArgs a) {
    __shared__ float shared_out[12 * 16], weights[72];
    unsigned t = threadIdx.x, M = a.pad, lane = t & 7, row = blockIdx.x * 16 + (t >> 3), off;
    __builtin_assume(M >= 1 && M <= 12);
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(off) : "v"(row), "s"(432u));
    if (t < 6 * M) {
        int id = gptr<const int>(a.idx)[t];
        float r = gptr<const float>(a.w)[t];
        bool live = k7_slot_active(id, r);
        if (live && unsigned(id) >= a.experts) mark_status(a.status);
        weights[t] = live && unsigned(id) < a.experts ? r : 0.f;
    }
    auto rs = make_srd(a.sh_down_img), q = make_srd(a.eaq);
#pragma nounroll
    for (unsigned m = 0; m < M; ++m) {
        float acc = 0.f;
#pragma unroll
        for (unsigned k = 0; k < 24; k += 8) {
            unsigned i = k + lane;
            asm volatile("" : "+v"(i) : "v"(acc));
            unsigned b = (7 * m + 6) * 24 + i;
            uint4 w = ld_b128<3>(rs, off + 16 * i), x = ld_b128<0>(q, 32 * b), y = ld_b128<0>(q, 32 * b + 16);
            unsigned sc = ld_b16<3>(rs, off + 384 + 2 * i);
            float s = gptr<const float>(a.eas)[b];
            int sum = gptr<const int>(a.easum)[b];
            asm volatile(""
                         : "+v"(sc), "+v"(s), "+v"(sum)
                         : "v"(__builtin_bit_cast(Vec, x)), "v"(__builtin_bit_cast(Vec, y)),
                           "v"(__builtin_bit_cast(Vec, w)));
            __builtin_amdgcn_sched_barrier(0);
            acc = fmaf(h2f(sc) * s, float(dot_q4_bias(w, x, y) - 8 * sum), acc);
        }
        float y = sum8(acc);
        if (!lane) shared_out[m * 16 + (t >> 3)] = y;
    }
    __syncthreads();
    // Four consecutive outputs per lane: six coalesced vector loads.
    unsigned m = t >> 2, col = (t & 3) * 4;
    if (m < M) {
        bool invalid_wire = false;
        float4 v[6];
#pragma unroll
        for (unsigned j = 0; j < 6; ++j)
            v[j] = gptr<const float4>(a.down_img)[(m * 6 + j) * 1280 + blockIdx.x * 4 + (t & 3)];
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (unsigned c = 0; c < 4; ++c) {
            float p[6];
#pragma unroll
            for (unsigned j = 0; j < 6; ++j) {
                float rw = weights[m * 6 + j];
                float y = c == 0 ? v[j].x : c == 1 ? v[j].y : c == 2 ? v[j].z : v[j].w;
                p[j] = rw ? y * rw : 0.f;
                asm("" : "+v"(p[j]));
            }
            const float sum = k7_combine7(p[0], p[1], p[2], p[3], p[4], p[5], shared_out[m * 16 + col + c]);
            invalid_wire |= !vegajet::vmar::ar_finite_half(sum);
            gptr<float>(a.ar.out)[m * 5120 + blockIdx.x * 16 + col + c] = sum;
        }
        // Preserve the sticky FP16 overflow check before the fenced write_out AR.
        if (invalid_wire && a.status) atomicOr(gptr<uint32_t>(a.status), 2u);
    }
    __builtin_amdgcn_s_waitcnt(0);
}
