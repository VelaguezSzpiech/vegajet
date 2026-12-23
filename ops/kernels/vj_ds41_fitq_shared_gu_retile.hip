// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_K7_NO_ENTRIES
#include "vj_ds41_k7_moe.hip"
#include "vj_ds41_fitq_verify.hpp"
using namespace vegajet::ds41k7;
using namespace vegajet::ds41k7::dev;
using namespace fitq_verify;

// A half-wave owns one row for two tokens. Issue both activation blocks
// with the gate/up pair. Keep K rolled to bound live ranges.
extern "C" __global__ __launch_bounds__(1024, 1) void vj_ds41_fitq_w4_gu_act_retile(W4Gu a) {
    __shared__ float2 gu[64];
    const unsigned t = threadIdx.x, l = t & 31, b = blockIdx.x, first = blockIdx.y * 2;
    unsigned row = b * 32 + (t >> 5), off;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(off) : "v"(row), "s"(2880u));
    auto gate = make_srd(a.gate), up = make_srd(a.up), q = make_srd(a.work);
    float g0 = 0, u0 = 0, g1 = 0, u1 = 0;
    using Vec = unsigned __attribute__((ext_vector_type(4)));
#pragma nounroll
    for (unsigned i = l; i < 160; i += 32) {
        unsigned k = i;
        asm volatile("" : "+v"(k) : "v"(g0));
        uint4 gw = ld_b128<3>(gate, off + 16 * k), uw = ld_b128<3>(up, off + 16 * k);
        unsigned gs = ld_b16<3>(gate, off + 2560 + 2 * k), us = ld_b16<3>(up, off + 2560 + 2 * k);
        // Odd tails duplicate the last valid token but never store the duplicate.
        unsigned p = first * 160 + k, r = p + (first + 1 < a.m ? 160 : 0);
        uint4 x = ld_b128<0>(q, 32 * p), y = ld_b128<0>(q, 32 * p + 16);
        uint4 v = ld_b128<0>(q, 32 * r), w = ld_b128<0>(q, 32 * r + 16);
        uint2 z = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(q, 8 * p, w4_meta, 0));
        uint2 h = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(q, 8 * r, w4_meta, 0));
        asm volatile("" : "+v"(gs), "+v"(us)
                     : "v"(z.x), "v"(z.y), "v"(h.x), "v"(h.y), "v"(__builtin_bit_cast(Vec, x)), "v"(__builtin_bit_cast(Vec, y)),
                       "v"(__builtin_bit_cast(Vec, v)), "v"(__builtin_bit_cast(Vec, w)),
                       "v"(__builtin_bit_cast(Vec, gw)), "v"(__builtin_bit_cast(Vec, uw)));
        __builtin_amdgcn_sched_barrier(0);
        g0 = fmaf(h2f(gs) * __uint_as_float(z.x), float(dot_q4_bias(gw, x, y) - 8 * int(z.y)), g0);
        u0 = fmaf(h2f(us) * __uint_as_float(z.x), float(dot_q4_bias(uw, x, y) - 8 * int(z.y)), u0);
        g1 = fmaf(h2f(gs) * __uint_as_float(h.x), float(dot_q4_bias(gw, v, w) - 8 * int(h.y)), g1);
        u1 = fmaf(h2f(us) * __uint_as_float(h.x), float(dot_q4_bias(uw, v, w) - 8 * int(h.y)), u1);
    }
    float2 a0 = make_float2(sum32(g0), sum32(u0)), a1 = make_float2(sum32(g1), sum32(u1));
    if (!l) {
        gu[t >> 5] = a0;
        gu[32 + (t >> 5)] = a1;
    }
    __syncthreads();
    unsigned m = first + (t >> 5);
    if (t < 64 && m < a.m) {
        float x = k7_swiglu(gu[t].x, gu[t].y, a.limit), mx = max32(fabsf(x));
        int code = k7_q8_round(x, k7_q8_inv(mx)), sum = sum32_i32(code);
        unsigned base;
        asm("v_mul_u32_u24 %0, %1, %2" : "=v"(base) : "v"(m), "s"(168u));
        unsigned dst = base + 144 + b;
        gptr<int8_t>(a.eaq)[dst * 32 + k7_perm_nibble(l)] = int8_t(code);
        if (!l) {
            gptr<float>(a.eas)[dst] = k7_q8_scale(mx);
            gptr<int>(a.easum)[dst] = sum;
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
}
