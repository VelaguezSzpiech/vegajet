// SPDX-License-Identifier: AGPL-3.0-only
// Opt-in VJ_DS41_VERIFY_BAR0_INT8=1 (default OFF): block-scaled INT8 BAR0 wire variant
// of vj_ds41_verify_wob_ar_v6. The dense W4A4 wo_b projection, HC post-update and FP32
// partial mirror are identical; only the 40 attention BAR0 payloads change from 256 B
// FP16 to the exact v5::i8 symmetric block-128 layout (128 int8 + FP16 scale = 132 B).
#define VJ_DENSE_V5_BODY_ONLY
#include "vj_ds41_verify_dense_v5.hip"
#undef VJ_DENSE_V5_BODY_ONLY
#include "ops/kernels/vj_ds41_verify_wob_ar_v6_i8.hpp"

#if !VJ_TB_CPU
#define VJ_AR_V5_BODY_ONLY
#include "vj_ds41_verify_ar_post_v5.hip"
#undef VJ_AR_V5_BODY_ONLY

#if defined(__HIP_DEVICE_COMPILE__)
namespace vjwar6::i8 {
using namespace vjdensev3;
// Full-slice W4A4 products copied from vj_ds41_verify_wob_ar_v6.hip (same FMA order,
// same sequence as vjsol::product; kept in a unique namespace so a TU may include both
// the FP16 and INT8 kernel headers for CPU replay).
VJ_TB_DEV void product_wide(const vjsol::Tile<12, vjdensev3::kW4A4>& tile, TrunkSrd w, TrunkSrd ws,
                            unsigned block, unsigned lane, float (&acc)[12]) {
    constexpr unsigned F = vjdensev3::kW4A4;
#if !VJ_TB_CPU
#pragma nounroll
#endif
    for (unsigned i = 0; i < vjsol::span<F>; i += 16) {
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
template <unsigned M>
__device__ __forceinline__ void product_full_w4a4(const vjsol::Tile<M, vjdensev3::kW4A4>& tile,
                                                  TrunkSrd w, TrunkSrd ws, unsigned block, unsigned lane,
                                                  float (&acc)[M]) {
    constexpr unsigned F = vjdensev3::kW4A4, depth = vjsol::span<F> / 8;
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
// Wave index stays in an SGPR; lane id is regenerated from mbcnt at each use.
__device__ __forceinline__ uint32_t tid_of(uint32_t wave) {
    uint32_t lane;
    asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\tv_mbcnt_hi_u32_b32 %0, -1, %0" : "=v"(lane));
    return wave * 64u + lane;
}

template <unsigned MaxM>
__device__ __forceinline__ void wob_ar_i8(const Args& A) {
    constexpr unsigned F = vjdensev3::kW4A4;
    const sp::ArArgs& a = A.ar;
    const vjsol::DualArgs& d = A.d;
    if (!supported(A, MaxM) || gridDim.x != kTiles || blockDim.x != kThreads) return;
    const uint32_t wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6u), tile = blockIdx.x, M = a.M;
    // ybuf and mix only live after the dense phase, so overlay them on the staging tile.
    // This keeps every instantiation under the 8192 B LDS ceiling.
    union Storage {
        vjsol::Tile<MaxM, F> tl;
        alignas(16) float ybuf[MaxM * kRows];
        v5::Weights mix[4 * MaxM];
    };
    static_assert(sizeof(Storage) <= 8192u, "INT8 wob_ar_v6 tile storage exceeds LDS gate");
    __shared__ Storage storage;
    __shared__ uint32_t s_ok;
    if (!tid_of(wave)) s_ok = 1u;

    const unsigned blocks = d.cols / 32u;
    const auto w = vjdensev3::tb_make_srd(d.w_a), ws = vjdensev3::tb_make_srd(d.ws_a);
    float acc[MaxM]{};
#pragma nounroll
    for (unsigned base = 0; base < blocks; base += vjsol::span<F>) {
        if (base) __syncthreads();
        vjsol::stage<MaxM, F>(storage.tl, d, tid_of(wave), base);
        __syncthreads();
        const unsigned t = tid_of(wave), lane = t % 8;
        const unsigned rb = __umul24(tile * kRows + t / 8, blocks) + lane;
        if constexpr (MaxM == 12) product_wide(storage.tl, w, ws, rb + base, lane, acc);
        else product_full_w4a4<MaxM>(storage.tl, w, ws, rb + base, lane, acc);
    }
    // Every wave must stop reading the staging tile before ybuf overwrites it.
    __syncthreads();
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
    __syncthreads();
    const uint32_t tid = tid_of(wave);
    // ---- INT8 push: 128 B payload + FP16 scale header per token tile, to all peers ----
    const bool valid = push_rows_i8(a, tile, tid, storage.ybuf);
    // All INT8 reads of ybuf retired before the HC mix overlays the same LDS.
    __syncthreads();
    if (a.hc && tid < 4u * M) storage.mix[tid] = v5::weights(vjgc<float>(a.comb), vjgc<float>(a.post), tid);

    // ---- unchanged V5 publish/wait protocol, then INT8 reduce + HC epilogue ----
    const bool ok = v5_publish_wait<false, (MaxM + 1) / 2>(a, tile, tid, &s_ok, valid);
    finish_i8(a, tile, tid, ok, storage.mix);
}
} // namespace vjwar6::i8
#endif

#define VJ_WAR6_I8_ENTRY(MAXM)                                                                                 \
    extern "C" __global__ __launch_bounds__(vjwar6::kThreads, 1)                                                \
        __attribute__((amdgpu_num_vgpr(40))) void vj_ds41_verify_wob_ar_v6_i8_m##MAXM(                          \
            const vjwar6::Args a) {                                                                             \
        vjwar6::i8::wob_ar_i8<MAXM>(a);                                                                         \
        __builtin_amdgcn_s_waitcnt(0);                                                                          \
    }
VJ_WAR6_I8_ENTRY(1)
VJ_WAR6_I8_ENTRY(4)
VJ_WAR6_I8_ENTRY(6)
VJ_WAR6_I8_ENTRY(12)
#undef VJ_WAR6_I8_ENTRY
#endif // !VJ_TB_CPU
