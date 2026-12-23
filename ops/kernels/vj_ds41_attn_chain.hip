// SPDX-License-Identifier: AGPL-3.0-only
// W4A4 wq_b epilogue plus independent CSA rope/ring workgroups. No grid rendezvous.
#define VJ_DS41_ATTN_CHAIN_ONLY
#include "vj_ds41_trunk_gemv_b.hip"
#include "vj_ds41_rope_ring_device.hpp"

namespace vjds41trunk_b {
VJ_TB_DEV float chain_rotate(float value, float mate, uint32_t row, uint32_t pos, csa_gcf32* tab) {
    const uint32_t d = row & 511u;
    const float angle = static_cast<float>(pos) * tab[(d - 448u) >> 1u];
    float s, c;
    vj_csa::sincosf_local(angle, &s, &c);
    float even, odd;
    const bool hi = (d & 1u) != 0u;
    vj_csa::rope_pair(hi ? mate : value, hi ? value : mate, c, s, 1, &even, &odd);
    return hi ? odd : even;
}

#if defined(VJ_SOL_CHAIN)
// Only the shared rotary helper is needed by the fixed-width strip.
#elif !VJ_TB_CPU
extern "C" __global__ __launch_bounds__(kThreads, 6)
void vj_ds41_attn_chain(vjds41spec::AttnChainArgs a) {
    const uint32_t rows = a.rows, cols = a.cols;
    if (!rows || rows % 512u || !cols || cols > 8192u || (cols & 31u) ||
        a.ring.ring_task >= vjds41spec::kRopeMultiMax) return;
    const uint32_t tiles = rows / kRowsPerWg;
    const uint32_t q_wgs = tiles < kMaxWgs ? tiles : kMaxWgs;
    const uint32_t wg = blockIdx.x;
    if (wg >= q_wgs) {
        vj_csa::attn_chain_rope_ring(a.ring, wg - q_wgs, gridDim.x - q_wgs);
        return;
    }

    __shared__ uint4 s_x[kMaxBlocks];
    __shared__ float s_xs[kMaxBlocks];
    const uint32_t tid = threadIdx.x, nb = cols >> 5;
    const TrunkSrd sx = tb_make_srd(a.x), sxs = tb_make_srd(a.xs);
    for (uint32_t b = tid; b < nb; b += kThreads) {
        s_x[b] = tb_ld128_cached(sx, b << 4);
        s_xs[b] = tb_u2f(tb_ld32_cached(sxs, b << 3));
    }
    __syncthreads();

    const TrunkSrd sw = tb_make_srd(a.w), ssc = tb_make_srd(a.ws);
    const uint32_t sub = tid & 31u, hw = tid >> 5;
    const uint32_t step = q_wgs * kRowsPerWg;
    const csa_gcf32* tab = reinterpret_cast<csa_gcf32*>(a.ring.rope.table[a.ring.ring_task]);
    for (uint32_t r = wg * kRowsPerWg + hw; r < rows; r += step) {
        const uint32_t roff = r * (cols >> 1u);
        float value = tb_half_sum(tb_row_lane<kW4A4>(sw, ssc, s_x, nullptr, s_xs, nullptr, roff, roff >> 3u, sub, nb));
        // Tail starts at row 448 of each 512-row head. Both halves of a wave
        // participate, and exchanging lane bit 5 pairs even and odd outputs.
        const uint32_t d = r & 511u;
        if (d >= 448u) {
            const float mate = __shfl_xor(value, 32, 64);
            if (sub == 0u) value = chain_rotate(value, mate, r, a.ring.start_pos, tab);
        }
        if (sub == 0u) tb_store_f32(a.qh, r, value);
    }
}
#else
// Replay the persistent WGs and half-wave pair ownership with the same lane dot
// and rotary epilogue, then run the fused side/ring lanes on the CPU.
inline int attn_chain_cpu(const vjds41spec::AttnChainArgs& a) {
    uint4 x[kMaxBlocks];
    float xs[kMaxBlocks];
    for (uint32_t b = 0; b < a.cols / 32u; ++b) {
        x[b] = tb_ld128_cached(tb_make_srd(a.x), b << 4);
        xs[b] = tb_u2f(tb_ld32_cached(tb_make_srd(a.xs), b << 3));
    }
    const uint32_t wgs = vj_ds41_trunk_gemv_b_grid(a.rows);
    const auto* tab = reinterpret_cast<csa_gcf32*>(a.ring.rope.table[a.ring.ring_task]);
    for (uint32_t wg = 0; wg < wgs; ++wg) {
        for (uint32_t r = wg * kRowsPerWg; r < a.rows; r += wgs * kRowsPerWg) {
            for (uint32_t h = 0; h < kRowsPerWg; h += 2u) {
                float pair[2];
                for (uint32_t i = 0; i < 2; ++i) {
                    const uint32_t roff = (r + h + i) * (a.cols / 2u);
                    float lane[32];
                    for (uint32_t j = 0; j < 32; ++j)
                        lane[j] = tb_row_lane<kW4A4>(tb_make_srd(a.w), tb_make_srd(a.ws), x, nullptr, xs, nullptr,
                                                     roff, roff >> 3u, j, a.cols / 32u);
                    for (uint32_t n = 16; n; n >>= 1)
                        for (uint32_t j = 0; j < n; ++j) lane[j] += lane[j + n];
                    pair[i] = lane[0];
                }
                const uint32_t row = r + h;
                for (uint32_t i = 0; i < 2; ++i)
                    tb_store_f32(a.qh, row + i, (row & 511u) < 448u ? pair[i]
                                                               : chain_rotate(pair[i], pair[i ^ 1u], row + i, a.ring.start_pos, tab));
            }
        }
    }
    vj_csa::attn_chain_rope_ring(a.ring);
    return 0;
}
#endif
}  // namespace vjds41trunk_b
