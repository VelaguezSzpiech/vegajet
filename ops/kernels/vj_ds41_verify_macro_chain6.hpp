// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// W81 M <= 6 fast path of vj_verify_macro_chain (the Q-B projection WGs).
// Include after vj_ds41_verify_dense_v3.hip helpers (GPU, or CPU with
// VJ_DS41_TRUNK_GEMV_B_CPU_EMU) so the CPU parity test runs this exact code.
//
// Baseline W77 observations: the M12 path restages an 8-block slice per K step behind two
// __syncthreads; each s_barrier drains vmcnt(0). The original fast path prefetched all five
// weight blocks into 25 live VGPRs (40 VGPR total / six waves per SIMD) and then emitted a
// branchy unrolled token body whose scheduling links forced the address of every token's LDS
// read to be recomputed, so the five HBM weight loads and the 6-token loop serialized.
//
// W81 changes (same arithmetic and exact same accumulation order):
//   * depth == nb/8 == 5 (cols == 1280, the model shape) dispatches to a branch-free
//     software-pipelined 2-deep weight rotation: two TrunkBlocks are live, the load for block
//     d+2 is issued once block d's registers are consumed, so HBM latency overlaps the two
//     interleaved token blocks and the whole kernel fits in <= 32 VGPR / <= 8 waves per SIMD;
//   * the 4-deep dot8 chain is split into two independent 2-deep integer chains and their
//     uint32 sums added (modular integer addition is associative and bit-exact), halving the
//     dependent dot latency;
//   * the token loop is a plain `#pragma unroll` over the six slots with `#pragma unroll`
//     constant indexing into `Image`, so each token's LDS reads use immediate offsets from one
//     base register (no per-token address arithmetic, no scheduler-link moves);
//   * other fast_ok shapes (cols 256/1024/...) use a compact runtime depth loop.
// Per token the chain (blocks lane, lane+8, ...), the DOT8 order and the
// fmaf(float(d), f16(scale) * sc, acc) step are exactly the baseline consume's, so rows m < M
// are bit-identical to the M12 path.
namespace vjmacro6 {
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
// One activation per thread alongside the prefetched weight blocks.
// A fixed 40-lane pitch avoids both a variable divide and a second load burst.
VJ_TB_DEV void stage(Image& s, TrunkSrd x, TrunkSrd xs, unsigned x_stride, unsigned scale_stride, unsigned M,
                     unsigned nb, unsigned wave, unsigned b) {
    const unsigned tid = wave * 64 + b, m = tid / kBlocks, block = tid % kBlocks;
    if (m >= kM || block >= nb) return;
    const unsigned src = m < M ? m : 0;
    const uint4 lo = tb_ld128_cached(x, src * x_stride + block * 16);
    const unsigned sc = tb_ld32_cached(xs, src * scale_stride + block * 8);
    s.lo[m][block] = lo;
    s.sc[m][block] = tb_u2f(sc);
}
#if VJ_TB_CPU
inline int cpu_fault = 0;  // negative-control hook (1 = swap first two weight blocks)
#endif
// Dot all kM staged token blocks of one 32-element W4A4 block into acc[].
// Hole-free exact chain: the two 2-deep v_dot8 chains sum mod 2^32 to the baseline 4-deep chain.
VJ_TB_DEV void consume_block(const TrunkBlock w, const Image& s, unsigned blk, float (&acc)[kM]) {
    const float scale = tb_f16(w.scale);
    const uint4 wv = w.lo;
#if !VJ_TB_CPU
#pragma unroll
#endif
    for (unsigned m = 0; m < kM; ++m) {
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
// Weight fetch + consume for the 40-block model shape: 2-deep rotation, blocks 0..4 in order.
VJ_TB_DEV void compute40(TrunkSrd w, TrunkSrd ws, const Image& s, unsigned roff, unsigned soff,
                         unsigned lane, float (&acc)[kM]) {
    TrunkBlock a = tb_fetch<vjdensev3::kW4A4>(w, ws, roff, soff, 0);
    TrunkBlock b = tb_fetch<vjdensev3::kW4A4>(w, ws, roff, soff, 8);
#if VJ_TB_CPU
    if (cpu_fault == 1) {
        consume_block(a, s, lane + 8u, acc);
        consume_block(b, s, lane, acc);
        a = tb_fetch<vjdensev3::kW4A4>(w, ws, roff, soff, 16);
        b = tb_fetch<vjdensev3::kW4A4>(w, ws, roff, soff, 24);
        consume_block(a, s, lane + 16u, acc);
        consume_block(b, s, lane + 24u, acc);
        const TrunkBlock c = tb_fetch<vjdensev3::kW4A4>(w, ws, roff, soff, 32);
        consume_block(c, s, lane + 32u, acc);
        return;
    }
#endif
    consume_block(a, s, lane, acc);
    asm volatile("" ::: "memory");  // keep the rotation at two live weight blocks
    a = tb_fetch<vjdensev3::kW4A4>(w, ws, roff, soff, 16);
    consume_block(b, s, lane + 8u, acc);
    asm volatile("" ::: "memory");
    b = tb_fetch<vjdensev3::kW4A4>(w, ws, roff, soff, 24);
    consume_block(a, s, lane + 16u, acc);
    asm volatile("" ::: "memory");
    a = tb_fetch<vjdensev3::kW4A4>(w, ws, roff, soff, 32);
    consume_block(b, s, lane + 24u, acc);
    asm volatile("" ::: "memory");
    consume_block(a, s, lane + 32u, acc);
}
VJ_TB_DEV void compute_rows(TrunkSrd w, TrunkSrd ws, const Image& s, unsigned row, unsigned nb, unsigned lane,
                            float (&acc)[kM]) {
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
} // namespace vjmacro6
