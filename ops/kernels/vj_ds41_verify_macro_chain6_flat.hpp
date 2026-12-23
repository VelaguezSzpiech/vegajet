// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// VJ_DS41_VERIFY_FLAT_FUSE=1: high-occupancy M<=6 fast path of the macro chain projection.
// Same per-token W4A4 block chain / DOT8 order / fmaf rounding as vjmacro6 (W81), with:
//   * MT-templated consume loop: M<=4 computes 4 token slots instead of always 6 (33% fewer
//     integer dot8 chains and LDS reads at M=2..4), M=5..6 keeps 6;
//   * 3-deep weight rotation: blocks 0,8,16 are fetched before the first consume and each
//     block's registers are reused to prefetch d+3, overlapping HBM latency across three
//     32-element blocks while staying <=40 VGPR;
//   * stage<MT> skips the unused token rows instead of loading token 0 three times.
namespace vjmacro6f {
using namespace vjdensev3;
inline constexpr unsigned kM = 6, kBlocks = 40, kDepth = kBlocks / 8;
struct Image {
    uint4 lo[kM][kBlocks];
    float sc[kM][kBlocks];
};
static_assert(sizeof(Image) == 4800);
VJ_TB_DEV bool fast_ok(unsigned M, unsigned cols) {
    return M >= 1 && M <= kM && cols % 256 == 0 && cols / 32 <= kBlocks;
}
template <unsigned MT>
VJ_TB_DEV void stage(Image& s, TrunkSrd x, TrunkSrd xs, unsigned x_stride, unsigned scale_stride, unsigned M,
                     unsigned nb, unsigned wave, unsigned b) {
    static_assert(MT <= kM);
    const unsigned tid = wave * 64 + b, m = tid / kBlocks, block = tid % kBlocks;
    if (m >= MT || block >= nb) return;
    const unsigned src = m < M ? m : 0;
    const uint4 lo = tb_ld128_cached(x, src * x_stride + block * 16);
    const unsigned sc = tb_ld32_cached(xs, src * scale_stride + block * 8);
    s.lo[m][block] = lo;
    s.sc[m][block] = tb_u2f(sc);
}
#if VJ_TB_CPU
inline int cpu_fault_flat = 0;  // negative-control hook (1 = swap first two weight blocks)
#endif
template <unsigned MT>
VJ_TB_DEV void consume_block(const TrunkBlock w, const Image& s, unsigned blk, float (&acc)[MT]) {
    static_assert(MT <= kM);
    const float scale = tb_f16(w.scale);
    const uint4 wv = w.lo;
#if !VJ_TB_CPU
#pragma unroll
#endif
    for (unsigned m = 0; m < MT; ++m) {
        const uint4 xv = s.lo[m][blk];
        const float xs = s.sc[m][blk];
        int32_t d0 = tb_dot8(wv.x, xv.x, 0);
        int32_t d1 = tb_dot8(wv.z, xv.z, 0);
        d0 = tb_dot8(wv.y, xv.y, d0);
        d1 = tb_dot8(wv.w, xv.w, d1);
        const int32_t d = static_cast<int32_t>(static_cast<uint32_t>(d0) + static_cast<uint32_t>(d1));
        acc[m] = fmaf(float(d), scale * xs, acc[m]);
    }
}
template <unsigned MT>
VJ_TB_DEV void compute40(TrunkSrd w, TrunkSrd ws, const Image& s, unsigned roff, unsigned soff,
                         unsigned lane, float (&acc)[MT]) {
    TrunkBlock a = tb_fetch<vjdensev3::kW4A4>(w, ws, roff, soff, 0);
    TrunkBlock b = tb_fetch<vjdensev3::kW4A4>(w, ws, roff, soff, 8);
    TrunkBlock c = tb_fetch<vjdensev3::kW4A4>(w, ws, roff, soff, 16);
#if VJ_TB_CPU
    if (cpu_fault_flat == 1) {
        consume_block(a, s, lane + 8u, acc);
        consume_block(b, s, lane, acc);
        a = tb_fetch<vjdensev3::kW4A4>(w, ws, roff, soff, 24);
        b = tb_fetch<vjdensev3::kW4A4>(w, ws, roff, soff, 32);
        consume_block(c, s, lane + 16u, acc);
        consume_block(a, s, lane + 24u, acc);
        consume_block(b, s, lane + 32u, acc);
        return;
    }
#endif
    consume_block(a, s, lane, acc);
    asm volatile("" ::: "memory");
    a = tb_fetch<vjdensev3::kW4A4>(w, ws, roff, soff, 24);
    consume_block(b, s, lane + 8u, acc);
    asm volatile("" ::: "memory");
    b = tb_fetch<vjdensev3::kW4A4>(w, ws, roff, soff, 32);
    consume_block(c, s, lane + 16u, acc);
    consume_block(a, s, lane + 24u, acc);
    consume_block(b, s, lane + 32u, acc);
}
template <unsigned MT>
VJ_TB_DEV void compute_rows(TrunkSrd w, TrunkSrd ws, const Image& s, unsigned row, unsigned nb, unsigned lane,
                            float (&acc)[MT]) {
    const unsigned roff = (row * nb + lane) * 16u;
    const unsigned soff = (row * nb + lane) * 2u;
    if (nb == kBlocks) {
        compute40(w, ws, s, roff, soff, lane, acc);
        return;
    }
    const unsigned depth = nb / 8u;
    for (unsigned i = 0; i < depth; ++i) {
        const TrunkBlock b = tb_fetch<vjdensev3::kW4A4>(w, ws, roff, soff, i * 8u);
        consume_block(b, s, lane + i * 8u, acc);
    }
}
} // namespace vjmacro6f
