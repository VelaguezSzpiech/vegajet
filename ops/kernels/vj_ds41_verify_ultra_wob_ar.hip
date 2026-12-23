// SPDX-License-Identifier: AGPL-3.0-only
// Exact M=2/3 derivative of wo_b AR v6: optional raw FP32 activation -> W4A4
// in LDS, projection, BAR0 and HC post-update. Same Args, protocol and FP32
// partial mirror. Keep this single-slice path separate from wider schedules.
#define VJ_DENSE_V5_BODY_ONLY
#include "vj_ds41_verify_dense_v5.hip"
#undef VJ_DENSE_V5_BODY_ONLY
#define VJ_AR_V5_BODY_ONLY
#include "vj_ds41_verify_ar_post_v5.hip"
#undef VJ_AR_V5_BODY_ONLY
#include "ops/kernels/vj_ds41_verify_wob_ar_v6.hpp"

#if defined(__HIP_DEVICE_COMPILE__)
namespace vjsol {
// vjsol::product<M, W4A4> for a FULL slice (remaining >= span): the same four tb_fetch bursts, the same
// weight_ready pairing and the same consume<M, F>(weight[i], bank, lane + 8 i, acc) calls in the same
// order, i.e. the identical FMA sequence. It only drops the zero-initialized burst that covers short tail
// slices, which product() keeps loop-carried here (4 spilled VGPRs at M = 6). Launch requires full slices.
template <unsigned M>
__device__ __forceinline__ void product_full_w4a4(const Tile<M, vjdensev3::kW4A4>& tile, TrunkSrd w, TrunkSrd ws,
                                                  unsigned block, unsigned lane, float (&acc)[M]) {
    constexpr unsigned F = vjdensev3::kW4A4, depth = span<F> / 8;
    static_assert(depth == 4);
    TrunkBlock weight[depth];
#pragma unroll
    for (unsigned i = 0; i < depth; ++i) weight[i] = tb_fetch<F>(w, ws, block * 16, block * 2, i * 8);
    __builtin_amdgcn_sched_barrier(0);
    weight_ready<F>(weight[0], weight[1]);
    weight_ready<F>(weight[2], weight[3]);
#pragma nounroll
    for (unsigned i = 0; i < depth; ++i) {
        consume<M, F>(weight[0], tile.bank[0], lane + i * 8, acc);
#pragma unroll
        for (unsigned j = 1; j < depth; ++j) weight[j - 1] = weight[j];
    }
}
} // namespace vjsol
#endif

#if defined(__HIP_DEVICE_COMPILE__)
namespace vjwar6 {
// tid is never held in a VGPR across the dense loop: the wave index lives in an SGPR and the lane
// comes from mbcnt, recombined behind an opaque asm at each use (keeps the dense body at <= 40 VGPRs).
__device__ __forceinline__ uint32_t tid_of(uint32_t wave) {
    uint32_t lane;
    // volatile: never CSE'd or hoisted, so no lane-id VGPR stays live across the dense loop.
    asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\tv_mbcnt_hi_u32_b32 %0, -1, %0" : "=v"(lane));
    return wave * 64u + lane;
}
template <unsigned MaxM>
__device__ __forceinline__ void wob_ar(const Args& A) {
    constexpr unsigned F = vjdensev3::kW4A4;
    const sp::ArArgs& a = A.ar;
    const vjsol::DualArgs& d = A.d;
    // Uniform launch-shape check: every WG of every rank takes the same branch.
    const bool raw = MaxM <= 3 && d.flags == vjdensev3::kFuseQ;
    if (!supported(A, MaxM, raw) || gridDim.x != kTiles || blockDim.x != kThreads) return;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6u), tile = blockIdx.x, M = a.M;
    __shared__ vjsol::Tile<MaxM, F> tl;
    __shared__ __attribute__((aligned(16))) float ybuf[MaxM * kRows];
    __shared__ v5::Weights mix[4 * MaxM];
    __shared__ uint32_t s_ok;
    if (!tid_of(wave)) s_ok = 1u;

    // ---- dense phase: vjsol::run_tile<MaxM, W4A4, false> with row0 = tile * 128 ----
    const unsigned blocks = d.cols / 32u;
    const auto w = vjdensev3::tb_make_srd(d.w_a), ws = vjdensev3::tb_make_srd(d.ws_a);
    float acc[MaxM]{};
#pragma nounroll
    for (unsigned base = 0; base < blocks; base += vjsol::span<F>) {
        if (base) __syncthreads();
        if (raw) {
            // Exactly 256 threads/token: each octet packs one complete 32-float block.
            // Recompute per 128-row tile, not per 24-row dense WG. No new barrier.
            const unsigned tid = tid_of(wave), m = wave / 4, b = tid / 8 % 32, sub = tid % 8;
            if (m < MaxM) {
                const auto v = vjsol::tb_ld128_cached(vjsol::tb_make_srd(d.x),
                    m * d.x_tok_bytes + (base + b) * 128u + sub * 16u);
                vjdensev3::quantize_stage<MaxM, F>(tl.bank[0], v, m, b, sub);
            }
        } else {
            vjsol::stage<MaxM, F>(tl, d, tid_of(wave), base);
        }
        __syncthreads();
        // supported() guarantees blocks % span == 0 (every slice is full) and cols <= kMaxCols; row < 5120,
        // so the 24-bit multiply is exact (keeps the row base a single short-lived VGPR).
        const unsigned t = tid_of(wave), lane = t % 8;
        const unsigned rb = __umul24(tile * kRows + t / 8, blocks) + lane;
        vjsol::product_full_w4a4<MaxM>(tl, w, ws, rb + base, lane, acc);
    }
    {
        const unsigned t = tid_of(wave);
        const unsigned r = t / 8, row = tile * kRows + r;
#pragma unroll
        for (unsigned m = 0; m < MaxM; ++m) {
            float y = acc[m];
            y += vjdensev3::tb_swz32<0x101F>(y);
            y += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(y), 0x4e, 15, 15, false));
            y += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(y), 0xb1, 15, 15, false));
            if (!(t % 8) && m < M) {
                vjdensev3::tb_store_f32(d.y_a, row + m * (d.y_a_tok_bytes / 4), y);
                ybuf[m * kRows + r] = y;
            }
        }
    }
    const uint32_t tid = tid_of(wave);
    // The last wave stages the transposed HC mix (as ar_post_v5 does) while the tile settles.
    const uint32_t mk = tid - (kThreads - 64u);
    if (a.hc && mk < 4u * M) mix[mk] = v5::weights(vjgc<float>(a.comb), vjgc<float>(a.post), mk);
    __syncthreads();

    // ---- push phase: one 256 B FP16 burst (16 lanes x uint4) per token row, to all three peers ----
    if (tid < M * v5::pushes) push_rows(a, tile, tid, ybuf);

    // ---- AR + HC epilogue: unchanged V5 protocol and AR_OPT finish ----
    const bool ok = v5_publish_wait<false>(a, tile, tid, &s_ok);
    v5::finish_opt_t<false>(a, tile, tid, ok, mix);
}
} // namespace vjwar6
#endif

#define VJ_WAR6_ENTRY(MAXM)                                                                                   \
    extern "C" __global__ __launch_bounds__(vjwar6::kThreads, 1)                                              \
        __attribute__((amdgpu_num_vgpr(40))) void vj_ds41_verify_wob_ar_v6_m##MAXM(const vjwar6::Args a) {    \
        VJ_WAR6_BODY(MAXM);                                                                                   \
        __builtin_amdgcn_s_waitcnt(0);                                                                        \
    }
#if defined(__HIP_DEVICE_COMPILE__)
#define VJ_WAR6_BODY(MAXM) vjwar6::wob_ar<MAXM>(a)
#else
#define VJ_WAR6_BODY(MAXM) (void)a
#endif
#ifdef VJ_WAR6_M1_ONLY
VJ_WAR6_ENTRY(1)
#else
VJ_WAR6_ENTRY(2)
VJ_WAR6_ENTRY(3)
#endif
#undef VJ_WAR6_BODY
#undef VJ_WAR6_ENTRY
