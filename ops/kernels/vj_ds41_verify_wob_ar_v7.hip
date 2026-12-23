// SPDX-License-Identifier: AGPL-3.0-only
// Exact-width V7. Keep V6's octets and collective, but let each wave stream K
// independently. Eight octets in a wave request the SAME eight cached X blocks.
// Only the read-once weight planes use glc+slc. No activation LDS or K barriers.
#define VJ_DENSE_V5_BODY_ONLY
#include "vj_ds41_verify_dense_v5.hip"
#undef VJ_DENSE_V5_BODY_ONLY
#include "vj_ds41_verify_wob_ar_v6.hpp"
#if !VJ_TB_CPU
#define VJ_AR_V5_BODY_ONLY
#include "vj_ds41_verify_ar_post_v5.hip"
#undef VJ_AR_V5_BODY_ONLY
#endif

namespace vjwar7 {
using namespace vjwar6;
using namespace vjds41trunk_b;
struct Activation { uint4 q; float scale; };
VJ_TB_DEV Activation fetch_x(const vjsol::DualArgs& d, TrunkSrd x, TrunkSrd xs, unsigned m, unsigned b) {
#if VJ_TB_CPU
    return {tb_ld128_cached(x, m * d.x_tok_bytes + b * 16),
            tb_u2f(tb_ld32_cached(xs, m * d.xs_tok_bytes + b * 8))};
#else
    // Keep token pitches in the MUBUF scalar offset. Forming a vector
    // address per token keeps 2*M extra VGPRs live across the unrolled K.
    return {__builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(x, b * 16, m * d.x_tok_bytes, 0)),
            tb_u2f(__builtin_amdgcn_raw_buffer_load_b32(xs, b * 8, m * d.xs_tok_bytes, 0))};
#endif
}

// Carry only the uniform wave ID across slices and into the AR phase.
VJ_TB_DEV unsigned tid_of(unsigned wave) {
#if VJ_TB_CPU
    return wave; // replay passes the complete thread index
#else
    unsigned lane;
    asm volatile("v_mbcnt_lo_u32_b32 %0, -1, 0\n\tv_mbcnt_hi_u32_b32 %0, -1, %0" : "=v"(lane));
    return wave * 64 + lane;
#endif
}

// A slice has four lane steps. Unroll enough slices to cover the common K
// without a backedge on narrow batches; stop only at whole-slice boundaries.
// Prefetch inside each slice, never speculate over its end. LLVM tracks every
// VMEM dependency (no hand-coded partial waits).
template<unsigned M>
VJ_TB_DEV void project(const vjsol::DualArgs& d, unsigned tile, unsigned wave, float (&acc)[M]) {
    constexpr unsigned slices = M == 4 ? 3 : M == 6 ? 2 : 1;
    const auto w = tb_make_srd(d.w_a), ws = tb_make_srd(d.ws_a);
    const auto x = tb_make_srd(d.x), xs = tb_make_srd(d.xs);
    const unsigned blocks = d.cols / 32;
#pragma nounroll
    for (unsigned base = 0; base < blocks; base += 32 * slices) {
#pragma unroll
        for (unsigned s = 0; s < slices; ++s) {
            const unsigned start = base + 32 * s;
            if (s && start >= blocks) return;
            const unsigned tid = tid_of(wave), row = tile * kRows + tid / 8;
            const unsigned lane = tid % 8 + start;
#if VJ_TB_CPU
            const unsigned rb = row * blocks + lane;
#else
            const unsigned rb = __umul24(row, blocks) + lane;
#endif
            auto wt = tb_fetch<vjwar6::kW4A4>(w, ws, rb * 16, rb * 2, 0);
            auto cur = fetch_x(d, x, xs, 0, lane);
#pragma unroll
            for (unsigned i = 0; i < 4; ++i) {
                const unsigned b = i * 8;
                const auto q = wt.lo;
                const float scale = tb_f16(wt.scale);
#pragma unroll
                for (unsigned m = 0; m < M; ++m) {
                    const auto a = cur;
                    if (m + 1 < M) cur = fetch_x(d, x, xs, m + 1, lane + b);
                    else if (i < 3) {
                        wt = tb_fetch<vjwar6::kW4A4>(w, ws, rb * 16, rb * 2, b + 8);
                        cur = fetch_x(d, x, xs, 0, lane + b + 8);
                    }
#if !VJ_TB_CPU
                    __builtin_amdgcn_sched_barrier(0);
#endif
                    int dot = tb_dot8(q.x, a.q.x, 0);
                    dot = tb_dot8(q.y, a.q.y, dot);
                    dot = tb_dot8(q.z, a.q.z, dot);
                    dot = tb_dot8(q.w, a.q.w, dot);
                    acc[m] = fmaf(float(dot), scale * a.scale, acc[m]);
#if !VJ_TB_CPU
                    __builtin_amdgcn_sched_barrier(0);
#endif
                }
            }
        }
    }
}

// Token per wave (low 32 lanes). Both the HC row stride and transposed
// weights index are uniform; keep v5's exact rank and in-place update order.
VJ_TB_DEV void finish(const sp::ArArgs& a, unsigned tile, unsigned tid, bool ok, const v5::Weights* mix) {
    if (!tid) vjg<sp::Scratch>(a.scratch)->failed[tile] = !ok;
    if (!ok || (tid & 63) >= v5::quads) return;
    unsigned m = tb_uni32(tid / 64);
    if (m < a.M) v5::consume_t<false>(a, tile, m * v5::quads + (tid & 31), mix);
}

#if defined(__HIP_DEVICE_COMPILE__)
template<unsigned M>
__device__ __forceinline__ void run(const Args& A) {
    const auto& d = A.d;
    const auto& a = A.ar;
    if (a.M != M || !supported(A, M) || gridDim.x != kTiles || blockDim.x != vjwar6::kThreads) return;
    const unsigned tile = blockIdx.x, wave = tb_uni32(threadIdx.x / 64);
    __shared__ float ybuf[M * kRows];
    __shared__ v5::Weights mix[M * 4];
    __shared__ uint32_t ok;
    float acc[M]{};
    project<M>(d, tile, wave, acc);
    const unsigned tid = tid_of(wave), r = tid / 8, row = tile * kRows + r;
#pragma unroll
    for (unsigned m = 0; m < M; ++m) {
        float y = acc[m];
        y += tb_swz32<0x101F>(y);
        y += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(y), 0x4e, 15, 15, false));
        y += __uint_as_float(__builtin_amdgcn_mov_dpp(__float_as_uint(y), 0xb1, 15, 15, false));
        if (!(tid % 8)) {
            tb_store_f32(d.y_a, row + m * b::kDim, y);
            ybuf[m * kRows + r] = y;
        }
    }
    if (!tid) ok = 1u;
    __syncthreads();
    if (tid < M * v5::pushes) push_rows(a, tile, tid, ybuf);
    // Last wave stages HC during the push, visible at the pre-publish barrier.
    const unsigned mk = tid - (vjwar6::kThreads - 64);
    if (a.hc && mk < M * 4) {
        // mk < 48. With rematerialized tid LLVM turns even __umul24(mk,20)
        // into a full v_mul_lo_u32. Pin the short LDS byte offset explicitly.
        static_assert(sizeof(v5::Weights) == 20);
        unsigned off;
        asm("v_mul_u32_u24 %0, 20, %1" : "=v"(off) : "v"(mk));
        *reinterpret_cast<v5::Weights*>(reinterpret_cast<char*>(mix) + off) =
            v5::weights(vjgc<float>(a.comb), vjgc<float>(a.post), mk);
    }
    const bool success = v5_publish_wait<false>(a, tile, tid, &ok);
    finish(a, tile, tid, success, mix);
}
#endif
} // namespace vjwar7

#if !VJ_TB_CPU
#define VJ_WAR7_NAME_(m) vj_ds41_verify_wob_ar_v7_m##m
#define VJ_WAR7_NAME(m) VJ_WAR7_NAME_(m)
extern "C" __global__ __launch_bounds__(vjwar6::kThreads, 1) __attribute__((amdgpu_num_vgpr(40)))
void VJ_WAR7_NAME(VJ_WAR7_M)(const vjwar6::Args a) {
#if defined(__HIP_DEVICE_COMPILE__)
    vjwar7::run<VJ_WAR7_M>(a);
#endif
    __builtin_amdgcn_s_waitcnt(0);
}
#endif
