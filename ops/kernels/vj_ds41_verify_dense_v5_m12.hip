// SPDX-License-Identifier: AGPL-3.0-only
#include "vj_ds41_verify_m12.hpp"
#include "vj_ds41_verify_sol_v2.hpp"
#define VJ_DENSE_HELPERS_ONLY
#include "vj_ds41_verify_dense_v3.hip"

namespace vjburst {
using namespace vjdensev3;
// Fill both octets of the existing stage before synchronizing. A trailing
// octet (e.g. K=1280) is neither loaded nor consumed when absent.
// The two token halves share a single weight register tuple. Preserve the
// original octet lane mapping and K order, including for dual projections.
template<unsigned F> struct Tile { Stage<6, F> bank[2]; };
template<unsigned F>
VJ_TB_DEV void stage(Tile<F>& tile, const DualArgs& a, unsigned base, unsigned t) {
    unsigned m = t / 16, k = t % 16;
    if (m >= width || base + k >= a.cols / 32) return;
    unsigned src = m < a.M ? m : 0;
    stage_quantized<6, F>(tile.bank[m / 6], tb_make_srd(a.x), tb_make_srd(a.xs),
                          src * a.x_tok_bytes, src * a.xs_tok_bytes, m % 6, k, base + k);
}
template<unsigned F>
VJ_TB_DEV void product(const Tile<F>& tile, TrunkSrd w, TrunkSrd ws, unsigned block, unsigned lane, float (&acc)[2][6]) {
    auto wt = tb_fetch<F>(w, ws, block * (F == vjdensev3::kQ8 ? 32 : 16), block * 2, 0);
    if constexpr (F == vjdensev3::kW4A8) {
        // Retire the low half before reading the high half: twelve live
        // accumulators plus both uint4 activations otherwise spill on Vega.
        const auto w4 = wt.lo;
        const float scale = tb_f16(wt.scale);
#pragma unroll
        for (unsigned m = 0; m < width; ++m) {
            const auto& s = tile.bank[m / 6];
            const auto x = s.lo[m % 6][lane];
            int d = tb_dot4(unpack4<0>(w4.x), x.x, 0);
            d = tb_dot4(unpack4<4>(w4.x), x.y, d);
            d = tb_dot4(unpack4<0>(w4.y), x.z, d);
            d = tb_dot4(unpack4<4>(w4.y), x.w, d);
#if !VJ_TB_CPU
            asm volatile("" : "+v"(d) :: "memory");
#endif
            const auto y = s.hi[m % 6][lane];
            d = tb_dot4(unpack4<0>(w4.z), y.x, d);
            d = tb_dot4(unpack4<4>(w4.z), y.y, d);
            d = tb_dot4(unpack4<0>(w4.w), y.z, d);
            d = tb_dot4(unpack4<4>(w4.w), y.w, d);
            auto& dst = acc[m / 6][m % 6];
            dst = fmaf(float(d), scale * s.sc[m % 6][lane], dst);
#if !VJ_TB_CPU
            __builtin_amdgcn_sched_barrier(0);
#endif
        }
        return;
    }
    consume<6, F>(wt, tile.bank[0], lane, acc[0]);
#if !VJ_TB_CPU
    __builtin_amdgcn_sched_barrier(0);
#endif
    consume<6, F>(wt, tile.bank[1], lane, acc[1]);
}
#if !VJ_TB_CPU
template<unsigned F> VJ_TB_DEV void run(const DualArgs& a) {
    __shared__ Tile<F> tile;
    static_assert(sizeof(tile) < 16100);
    constexpr unsigned rows = vjsol::rows;
    unsigned split = (a.rows_a + rows - 1) / rows;
    bool second = blockIdx.x >= split;
    const unsigned row = (second ? blockIdx.x - split : blockIdx.x) * rows + threadIdx.x / 8;
    const unsigned n = second ? a.rows_b : a.rows_a, lane = threadIdx.x % 8, blocks = a.cols / 32;
    if (a.format != F || a.cols % 256 || a.flags || a.M <= 6 || a.M > width ||
        gridDim.x != split + (a.rows_b + rows - 1) / rows) return;
    auto w = tb_make_srd(second ? a.w_b : a.w_a), ws = tb_make_srd(second ? a.ws_b : a.ws_a);
    float acc[2][6]{};
#pragma nounroll
    for (unsigned base = 0; base < blocks; base += 16) {
        if (base) __syncthreads();
        stage(tile, a, base, threadIdx.x);
        __syncthreads();
        if (row < n) {
#pragma nounroll
            for (unsigned k = 0; k < 16 && base + k < blocks; k += 8)
                product(tile, w, ws, row * blocks + base + k + lane, k + lane, acc);
        }
    }
    if (row >= n) return;
#pragma unroll
    for (unsigned m = 0; m < width; ++m) {
        float y = acc[m / 6][m % 6];
        y += tb_swz32<0x101F>(y);
        y += tb_swz32<0x081F>(y);
        y += tb_swz32<0x041F>(y);
        if (!lane && m < a.M)
            tb_store_f32(second ? a.y_b : a.y_a, row + m * ((second ? a.y_b_tok_bytes : a.y_a_tok_bytes) / 4), y);
    }
}
#define ENTRY(NAME, F) extern "C" __global__ __launch_bounds__(192, 5) __attribute__((amdgpu_num_vgpr(40))) \
    void vj_verify_dense_v5_m12_##NAME(DualArgs a) { run<vjdensev3::F>(a); __builtin_amdgcn_s_waitcnt(0); }
#ifndef VJ_DENSE_V5_BODY_ONLY
ENTRY(w4a4, kW4A4)
ENTRY(q8, kQ8)
ENTRY(w4a8, kW4A8)
#endif
#undef ENTRY
#endif
} // namespace vjburst
