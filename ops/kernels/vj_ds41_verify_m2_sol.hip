// SPDX-License-Identifier: AGPL-3.0-only
#ifndef VJ_DS41_TRUNK_GEMV_B_CPU_EMU
#define VJ_DENSE_HELPERS_ONLY
#include "vj_ds41_verify_dense_v3.hip"
#define VJ_DS41_MICRO_ROWS_ONLY
#define VJ_DS41_RMS_QUANT_ROW_ONLY
#include "vj_ds41_rms_quant.hip"
#include "vj_ds41_verify_short.hpp"
#endif

namespace vjm2sol {
using namespace vjdensev3;
// Same even/odd byte order as tb_perm_x16_for_w4, one 8-byte load at a time.
VJ_TB_DEV void perm8(unsigned& lo, unsigned& hi) {
    const unsigned even = tb_perm_b32(hi, lo, 0x06040200u);
    hi = tb_perm_b32(hi, lo, 0x07050301u);
    lo = even;
}
VJ_TB_DEV int half_dot(unsigned a, unsigned b, unsigned x0, unsigned x1, unsigned x2, unsigned x3) {
    int d = tb_dot4(unpack4<0>(a), x0, 0);
    d = tb_dot4(unpack4<4>(a), x1, d);
    d = tb_dot4(unpack4<0>(b), x2, d);
    return tb_dot4(unpack4<4>(b), x3, d);
}
#if !VJ_TB_CPU
// One CTA owns 24 output rows of both tokens. Keep all 160 blocks in LDS
// across the K loop; lanes i and i+8 own opposite halves of block i.
struct Cache { uint2 x[2][640]; float scale[2][160]; };
extern "C" __global__ __launch_bounds__(384, 2) __attribute__((amdgpu_num_vgpr(40)))
void vj_ds41_verify_m2_sol(vjshort::Args f) {
    __shared__ Cache c;
    __shared__ unsigned last;
    const auto& a = f.dense;
    const unsigned tid = threadIdx.x, lane = tid & 7, half = (tid >> 3) & 1;
    const unsigned split = (a.rows_a + 23) / 24;
    const bool b = blockIdx.x >= split;
    const unsigned row = (blockIdx.x - (b ? split : 0)) * 24 + tid / 16;
    const auto w = tb_make_srd(b ? a.w_b : a.w_a), ws = tb_make_srd(b ? a.ws_b : a.ws_a);
    const auto x = tb_make_srd(a.x), xs = tb_make_srd(a.xs);
    #pragma unroll
    for (unsigned m = 0; m < 2; ++m) {
        for (unsigned i = tid; i < 640; i += 384) {
            auto v = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(x, m*a.x_tok_bytes + i*8, 0, 0));
            perm8(v.x, v.y);
            c.x[m][i] = v;
        }
        if (tid < 160) c.scale[m][tid] = tb_u2f(tb_ld32_cached(xs, m*a.xs_tok_bytes + tid*4));
    }
    __syncthreads();
    if (row < (b ? a.rows_b : a.rows_a)) {
        float acc[2]{};
        #pragma unroll 2
        for (unsigned i = 0; i < 160; i += 8) {
            const unsigned k = i + lane, p = row*160 + k;
            const auto v = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(w, p*16 + half*8, 0, 3));
            const float s = tb_f16(tb_ld16_stream(ws, p*2));
            #pragma unroll
            for (unsigned m = 0; m < 2; ++m) {
                const uint2 l = c.x[m][4*k + 2*half], h = c.x[m][4*k + 2*half + 1];
                int d = half_dot(v.x, v.y, l.x, l.y, h.x, h.y);
                // Only split the integer dot; |sum| <= 32768. Identical FP32
                // scale, FMA sequence, and 4/2/1 XOR tree to dense_v5_m2.
                d += __shfl_xor(d, 8, 16);
                acc[m] = fmaf(float(d), s*c.scale[m][k], acc[m]);
            }
        }
        #pragma unroll
        for (unsigned m = 0; m < 2; ++m) {
            float y = acc[m];
            y += __shfl_xor(y, 4, 8);
            y += __shfl_xor(y, 2, 8);
            y += __shfl_xor(y, 1, 8);
            if (!(tid & 15)) tb_store_f32(b ? a.y_b : a.y_a, row + m*((b ? a.y_b_tok_bytes : a.y_a_tok_bytes)/4), y);
        }
    }
    // Last arrival only; never spin for workgroups not yet scheduled.
    __threadfence();
    __syncthreads();
    if (!tid) {
        auto p = reinterpret_cast<unsigned __attribute__((address_space(1)))*>(f.counter);
        const unsigned limit = gridDim.x - 1;
        last = __builtin_amdgcn_atomic_inc32(p, limit, __ATOMIC_ACQ_REL, "agent") == limit;
    }
    __syncthreads();
    if (last) {
        __threadfence();
        asm volatile("buffer_wbinvl1_vol" ::: "memory");
        const unsigned wave = tid / 64;
        if (wave < 4) vjrmsq::rms_quant_row<true,4,true>(vjmicro::at(f.rms.rows[0], wave / 2));
        else vjrmsq::rms_quant_row<true,2,true>(vjmicro::at(f.rms.rows[1], wave - 4));
    }
    __builtin_amdgcn_s_waitcnt(0);
}
#endif
} // namespace vjm2sol
