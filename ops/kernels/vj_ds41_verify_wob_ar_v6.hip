// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_VERIFY_AR_V6=1: verify wo_b (W4A4) + attention BAR0 AllReduce + HC post-update in one
// dispatch. ABI, geometry and parity argument: vj_ds41_verify_wob_ar_v6.hpp. Shared arithmetic:
//   dense  vjsol::stage / vjdensev3::consume + octet reduction (vj_verify_dense_v5_m{4,6,12}_w4a4)
//   AR     v5_publish_wait + v5::finish_opt_t<false, kThreads>                     (vj_ds41_verify_ar_post_v5_opt)
// The standalone objects are untouched; this object only adds the *_v6 entry points.
#define VJ_DENSE_V5_BODY_ONLY
#include "vj_ds41_verify_dense_v5.hip"
#undef VJ_DENSE_V5_BODY_ONLY
#include <type_traits>

namespace vjsol {
// Join two vjburst 16-block slices in LDS. Fetch a pair of weights per
// slice to leave room for twelve accumulators; lane K order is 0,8,16,24.
VJ_TB_DEV void product_wide(const Tile<12, vjdensev3::kW4A4>& tile, TrunkSrd w, TrunkSrd ws,
                            unsigned block, unsigned lane, float (&acc)[12]) {
    constexpr unsigned F = vjdensev3::kW4A4;
#if !VJ_TB_CPU
#pragma nounroll
#endif
    for (unsigned i = 0; i < span<F>; i += 16) {
        auto wt = tb_fetch<F>(w, ws, block * 16, block * 2, i);
        auto next = tb_fetch<F>(w, ws, block * 16, block * 2, i + 8);
#if !VJ_TB_CPU
        __builtin_amdgcn_sched_barrier(0);
        weight_ready<F>(wt, next);
#pragma nounroll
#endif
        for (unsigned j = 0; j < 16; j += 8) {
            consume<12, F>(wt, tile.bank[0], lane + i + j, acc);
            wt = next;
        }
    }
}
} // namespace vjsol

#if !VJ_TB_CPU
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
#ifdef VJ_WAR6_BODY_ONLY
// Pass the original AR kernarg by reference: copying the dynamic peer table
// out of a reconstructed Args forces a private segment on gfx906.
template <unsigned MaxM, bool AllowUltra>
__device__ __forceinline__ void wob_ar_body(const sp::ArArgs& a, const vjsol::DualArgs& d) {
    constexpr unsigned F = vjdensev3::kW4A4;
#else
template <unsigned MaxM>
__device__ __forceinline__ void wob_ar(const Args& A) {
    constexpr unsigned F = vjdensev3::kW4A4;
    const sp::ArArgs& a = A.ar;
    const vjsol::DualArgs& d = A.d;
    // Uniform launch-shape check: every WG of every rank takes the same branch.
    if (!supported(A, MaxM) || gridDim.x != kTiles || blockDim.x != kThreads) return;
#endif
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6u), tile = blockIdx.x, M = a.M;
    union Storage {
        vjsol::Tile<MaxM, F> tl;
        alignas(16) float ybuf[MaxM * kRows];
    };
    struct Separate {
        vjsol::Tile<MaxM, F> tl;
        alignas(16) float ybuf[MaxM * kRows];
    };
    __shared__ std::conditional_t<(MaxM > 6), Storage, Separate> storage;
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
#ifdef VJ_WAR6_BODY_ONLY
        if (AllowUltra && d.flags == vjdensev3::kFuseQ) {
            // Same octets as ultra_wob_ar; fill padded rows from token zero.
            const unsigned tid = tid_of(wave), m = wave / 4, b = tid / 8 % 32, sub = tid % 8;
            const auto v = vjsol::tb_ld128_cached(vjsol::tb_make_srd(d.x),
                (m < M ? m : 0) * d.x_tok_bytes + (base + b) * 128u + sub * 16u);
            vjdensev3::quantize_stage<MaxM, F>(storage.tl.bank[0], v, m, b, sub);
        } else
#endif
        vjsol::stage<MaxM, F>(storage.tl, d, tid_of(wave), base);
        __syncthreads();
        // supported() guarantees blocks % span == 0 (every slice is full) and cols <= kMaxCols; row < 5120,
        // so the 24-bit multiply is exact (keeps the row base a single short-lived VGPR).
        const unsigned t = tid_of(wave), lane = t % 8;
        const unsigned rb = __umul24(tile * kRows + t / 8, blocks) + lane;
        if constexpr (MaxM == 12) vjsol::product_wide(storage.tl, w, ws, rb + base, lane, acc);
        else vjsol::product_full_w4a4<MaxM>(storage.tl, w, ws, rb + base, lane, acc);
    }
    if constexpr (MaxM > 6) __syncthreads(); // all waves done reading activations before reusing LDS for partials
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
                storage.ybuf[m * kRows + r] = y;
            }
        }
    }
    const uint32_t tid = tid_of(wave);
    // The last wave stages the transposed HC mix (as ar_post_v5 does) while the tile settles.
    const uint32_t mk = tid - (kThreads - 64u);
    if (a.hc && mk < 4u * M) mix[mk] = v5::weights(vjgc<float>(a.comb), vjgc<float>(a.post), mk);
    __syncthreads();

    // ---- push phase: one 256 B FP16 burst (16 lanes x uint4) per token row, to all three peers ----
    if (tid < M * v5::pushes) push_rows(a, tile, tid, storage.ybuf);

    // ---- AR + HC epilogue: unchanged V5 protocol and AR_OPT finish ----
    const bool ok = v5_publish_wait<false>(a, tile, tid, &s_ok);
    // A stride of 256 would repeat quads 256..383 at M=12 (in-place HC).
    v5::finish_opt_t<false, kThreads>(a, tile, tid, ok, mix);
}
} // namespace vjwar6
#endif

#ifndef VJ_WAR6_BODY_ONLY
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
VJ_WAR6_ENTRY(4)
VJ_WAR6_ENTRY(6)
VJ_WAR6_ENTRY(12)
#undef VJ_WAR6_BODY
#undef VJ_WAR6_ENTRY
#endif
#endif // !VJ_TB_CPU
