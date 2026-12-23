// SPDX-License-Identifier: AGPL-3.0-only
// VegaJet: model-universal LDS-tiled Q8_0 x Q8_1 prefill GEMM for gfx906 (native v_dot4_i32_i8).
//
//   y[m][n] = sum_b  f32(wd[n][b]) * f32(xd[m][b]) * (int32 dot of 32 int8 codes)
//
// The point of this kernel is HBM traffic during prefill: a Q8_0 weight tile is read from HBM ONCE and
// reused against every token of the tile (BT tokens), instead of re-streaming the layer's weights per token
// like the M = 1 decode GEMV path does. At BT = 32 that is 32x less weight traffic (x1.0625 B/weight),
// which is what moves prefill from the ~1 TOPS HBM-bound decode rate onto the dp4a/LDS roof.
//
// Four public entry points retain the same 32/64 x 64 output tiles and 4x4 lane tile.
// Internally stream a 32-code block at a time: one LDS panel plus one register
// panel, with 16 (BT32) or 8 (BT64) W bytes and 8 X bytes per producer.
// Grid: (ceil(M/BT), ceil(N/64)) -- blockIdx.x = token tile, blockIdx.y = weight-row tile, so the two
// token tiles of one N tile are dispatched adjacently and hit the same weight sectors in L2.
//
// Every dimension is runtime: N and K arbitrary (K a multiple of 32), M arbitrary. Rows n >= N and tokens
// m >= M are clamped on load and masked on store. Every K panel is full.
// The speculative drain uses an out-of-resource MUBUF offset, not a row overread.
//
// Thread mapping (why it is bank-conflict free):
//   tx = tid & 15 -> weight rows tx, tx+16, tx+32, tx+48      (16 distinct rows per half wave)
//   ty = tid >> 4 -> tokens   ty + NTY*j  (j < 4)             (one token per half wave -> broadcast)
//   LDS pitch 9 is coprime to 32. Each K step broadcasts X per 16 lanes and W across groups.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include <type_traits>

#include "vj_prefill_gemm_abi.hpp"

namespace vjq8 {

#define DEV __device__ __forceinline__

using vjq8_abi::Args;
using vjq8_abi::Desc;

constexpr uint32_t BN = vjq8_abi::kBN;  // 64
constexpr uint32_t RS = 9u;

DEV uint32_t u32s(uint32_t v) { return __builtin_amdgcn_readfirstlane(v); }
DEV uint64_t u64s(uint64_t v) {
    return (uint64_t(__builtin_amdgcn_readfirstlane(uint32_t(v >> 32))) << 32) |
           uint32_t(__builtin_amdgcn_readfirstlane(uint32_t(v)));
}
DEV int32_t dot4(uint32_t a, uint32_t b, int32_t c) {
    return __builtin_amdgcn_sdot4(static_cast<int>(a), static_cast<int>(b), c, false);
}
// Raw (stride-0) buffer view: one 32-bit byte offset per plane, no 64-bit addresses held across the loop.
DEV __amdgpu_buffer_rsrc_t mkr(uint64_t base) {
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(base), static_cast<short>(0), 0x7fffffff,
                                             0x00027000);
}
DEV uint32_t rld16(__amdgpu_buffer_rsrc_t r, uint32_t byte) {
    return __builtin_amdgcn_raw_buffer_load_b16(r, byte, 0, 0);
}
DEV uint32_t rld32(__amdgpu_buffer_rsrc_t r, uint32_t byte) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, byte, 0, 0);
}
DEV float f16f(uint32_t u) { return __half2float(__ushort_as_half(static_cast<uint16_t>(u))); }
// MUBUF store (never a generic flat_store: the ISA gate requires flat_ops == 0 on this object).
DEV void rst32(__amdgpu_buffer_rsrc_t r, uint32_t byte, float v) {
    __builtin_amdgcn_raw_buffer_store_b32(__float_as_uint(v), r, byte, 0u, 0u);
}
DEV float bf16f(uint32_t u) { return __uint_as_float(static_cast<uint32_t>(static_cast<uint16_t>(u)) << 16); }

template <uint32_t BT, bool H16>
struct Smem {
    uint32_t w[BN * RS], x[BT * RS];
    float wd[BN], xd[BT * (H16 ? 2 : 1)];
};

template <uint32_t BT, uint32_t NT, bool H16>
DEV void run(Smem<BT, H16>& sm, Args a) {
    constexpr uint32_t NTY = NT / 16u, TPT = 4, DWW = 8 * BN / NT;
    static_assert(NT == BT * 4 && (BT == 32 || BT == 64));
    const uint32_t tid = threadIdx.x;
    // Read the 96 B descriptor through a MUBUF resource and store y through one too: no generic AS0
    // flat_load/flat_store is emitted anywhere in the object (VegaJet strict gate: flat_ops == 0).
    // Descriptor fields are read once through the constant address space -> uniform scalar loads.
    const uint64_t dbase = a.desc;
    auto cu32 = [](uint64_t b, uint32_t o) {
        return *reinterpret_cast<const uint32_t __attribute__((address_space(4)))*>(b + o);
    };
    auto cu64 = [](uint64_t b, uint32_t o) {
        return *reinterpret_cast<const uint64_t __attribute__((address_space(4)))*>(b + o);
    };
    const uint32_t N = cu32(dbase, 40u), K = cu32(dbase, 44u), M = cu32(dbase, 48u);
    // Launch sanity: the grid must be ceil(M/BT) x ceil(N/BN) and Args::m_tiles must be the grid.x the host
    // actually launched. A stale grid or a stale descriptor (M or N shrank after the descriptor was built)
    // reports Args::status bit 0 instead of computing/writing outside y. Reading the dispatch grid is also
    // what makes the compiler emit hidden_block_count_x, which must sit at offset 24 == the 24 B of explicit
    // kernargs (the host passes kernarg_bytes = 24).
    if (a.m_tiles != gridDim.x || gridDim.x * BT < M || gridDim.y * BN < N) {
        if (tid == 0u && a.status)
            __builtin_amdgcn_raw_buffer_store_b32(1u, mkr(u64s(a.status)), 0u, 0u, 0u);
        return;
    }
    const uint32_t wld = cu32(dbase, 52u), xld = cu32(dbase, 56u);
    const uint32_t wds_ld = cu32(dbase, 60u), wds_bs = cu32(dbase, 64u);
    const uint32_t xds_ld = cu32(dbase, 68u), xds_bs = cu32(dbase, 72u);
    const uint32_t yld = cu32(dbase, 76u);
    const bool bfw = (cu32(dbase, 80u) & vjq8_abi::kFlagWScaleBf16) != 0u;

    const __amdgpu_buffer_rsrc_t rw = mkr(cu64(dbase, 0u));
    const __amdgpu_buffer_rsrc_t rws = mkr(cu64(dbase, 8u));
    const __amdgpu_buffer_rsrc_t rx = mkr(cu64(dbase, 16u));
    const __amdgpu_buffer_rsrc_t rxs = mkr(cu64(dbase, 24u));
    const __amdgpu_buffer_rsrc_t ry = mkr(cu64(dbase, 32u));

    const uint32_t m0 = blockIdx.x * BT;
    const uint32_t n0 = blockIdx.y * BN;
    const uint32_t tx = tid & 15u;   // 0..15 -> weight rows tx + 16i
    const uint32_t ty = tid >> 4;    // 0..NTY-1 -> tokens ty + NTY*j

    // Per-thread global load bases (rows clamped: tail rows/tokens re-read the last one, never stored).
    const uint32_t wl = tid & (BN - 1u);              // weight row within the tile
    const uint32_t wsub = tid / BN;                   // 0..QW-1 dword slice of the row
    const uint32_t wgrow = min(n0 + wl, N - 1u);
    const uint32_t wbase = wgrow * wld + wsub * (DWW * 4u);
    const uint32_t xl = tid & (BT - 1u);              // activation row within the tile
    const uint32_t xsub = tid / BT;                   // 0..QX-1
    const uint32_t xgrow = min(m0 + xl, M - 1u);
    const uint32_t xbase = xgrow * xld + xsub * 8u;

    float acc[TPT][4];
    #pragma unroll
    for (uint32_t j = 0; j < TPT; ++j)
        #pragma unroll
        for (uint32_t i = 0; i < 4u; ++i) acc[j][i] = 0.0f;

    // A block is exactly 32 codes. The producer's slice is already in wbase/xbase.
    using W = std::conditional_t<BT == 32, uint4, uint2>;
    struct Panel { W w; uint2 x; uint32_t wd, xd; };
    const uint32_t blocks = K >> 5;
    auto fetch = [&](uint32_t b) {
        constexpr uint32_t oob = 0x7fffffffu; // resource size, exclusive
        const bool ok = b < blocks;
        const uint32_t wo = ok ? wbase + b*32u : oob;
        Panel p;
        if constexpr (BT == 32)
            p.w = __builtin_bit_cast(uint4, __builtin_amdgcn_raw_buffer_load_b128(rw, wo, 0, 0));
        else
            p.w = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(rw, wo, 0, 0));
        p.x = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(rx, ok ? xbase+b*32u : oob, 0, 0));
        p.wd = rld16(rws, ok ? wgrow*wds_ld + b*wds_bs : oob);
        p.xd = rld32(rxs, ok ? xgrow*xds_ld + b*xds_bs + (H16 ? (xsub & 1u)*4u : 0u) : oob);
        return p;
    };
    Panel cur = fetch(0);
#pragma unroll 1
    for (uint32_t kt = 0; kt < blocks; ++kt) {
        uint32_t* w = sm.w + wl*RS + wsub*DWW;
        w[0] = cur.w.x; w[1] = cur.w.y;
        if constexpr (BT == 32) { w[2] = cur.w.z; w[3] = cur.w.w; }
        uint32_t* x = sm.x + xl*RS + xsub*2u;
        x[0] = cur.x.x; x[1] = cur.x.y;
        if (tid < BN) sm.wd[tid] = bfw ? bf16f(cur.wd) : f16f(cur.wd);
        if (tid < BT*(H16 ? 2u : 1u)) sm.xd[tid] = __uint_as_float(cur.xd);
        __syncthreads();
        cur = fetch(kt+1u);
        __builtin_amdgcn_sched_barrier(0);

        // ---- 4x4 micro-tile: 4 rows x 4 tokens, one int32 dot per 32-element block. With H16 the block is
        //      split into its two 16-element halves, each with its own activation scale: same integer dots,
        //      same per-half float combine order as vj_gemm_q8_dp4a_tiled_64x32_kernel (sub = 0..7).
        #pragma unroll
        for (uint32_t b = 0u; b < 1u; ++b) {
            #pragma unroll
            for (uint32_t half = 0u; half < (H16 ? 2u : 1u); ++half) {
                if constexpr (BT == 32) {
                    // Halve live integer dots to pay for next-panel registers.
                    #pragma unroll
                    for (unsigned pair = 0; pair < 4; pair += 2) {
                        int32_t dp[2][4];
                        #pragma unroll
                        for (uint32_t j = 0; j < 2; ++j)
                            #pragma unroll
                            for (uint32_t i = 0; i < 4u; ++i) dp[j][i] = 0;

                        #pragma unroll
                        for (uint32_t k = 0u; k < (H16 ? 4u : 8u); ++k) {
                            const uint32_t idx = b * 8u + half * 4u + k;
                            const uint32_t wr0 = sm.w[(tx + 0u) * RS + idx];
                            const uint32_t wr1 = sm.w[(tx + 16u) * RS + idx];
                            const uint32_t wr2 = sm.w[(tx + 32u) * RS + idx];
                            const uint32_t wr3 = sm.w[(tx + 48u) * RS + idx];
                            const uint32_t xr0 = sm.x[(ty + pair*NTY + 0u * NTY) * RS + idx];
                            const uint32_t xr1 = sm.x[(ty + pair*NTY + 1u * NTY) * RS + idx];
                            dp[0][0] = dot4(wr0, xr0, dp[0][0]);
                            dp[0][1] = dot4(wr1, xr0, dp[0][1]);
                            dp[0][2] = dot4(wr2, xr0, dp[0][2]);
                            dp[0][3] = dot4(wr3, xr0, dp[0][3]);
                            dp[1][0] = dot4(wr0, xr1, dp[1][0]);
                            dp[1][1] = dot4(wr1, xr1, dp[1][1]);
                            dp[1][2] = dot4(wr2, xr1, dp[1][2]);
                            dp[1][3] = dot4(wr3, xr1, dp[1][3]);
                            // Bound the live dot-product operands: without this the list scheduler hoists the LDS
                            // reads of the whole unrolled block and the kernel needs 71 VGPRs instead of 64.
                            __builtin_amdgcn_sched_barrier(0);
                        }
                        const float wd0 = sm.wd[b * BN + tx + 0u];
                        const float wd1 = sm.wd[b * BN + tx + 16u];
                        const float wd2 = sm.wd[b * BN + tx + 32u];
                        const float wd3 = sm.wd[b * BN + tx + 48u];
                        const uint32_t xb = H16 ? (b * 2u + half) * BT : b * BT;
                        const float xd0 = sm.xd[xb + ty + pair*NTY + 0u * NTY];
                        const float xd1 = sm.xd[xb + ty + pair*NTY + 1u * NTY];
                        acc[pair+0][0] = fmaf(wd0 * xd0, static_cast<float>(dp[0][0]), acc[pair+0][0]);
                        acc[pair+0][1] = fmaf(wd1 * xd0, static_cast<float>(dp[0][1]), acc[pair+0][1]);
                        acc[pair+0][2] = fmaf(wd2 * xd0, static_cast<float>(dp[0][2]), acc[pair+0][2]);
                        acc[pair+0][3] = fmaf(wd3 * xd0, static_cast<float>(dp[0][3]), acc[pair+0][3]);
                        acc[pair+1][0] = fmaf(wd0 * xd1, static_cast<float>(dp[1][0]), acc[pair+1][0]);
                        acc[pair+1][1] = fmaf(wd1 * xd1, static_cast<float>(dp[1][1]), acc[pair+1][1]);
                        acc[pair+1][2] = fmaf(wd2 * xd1, static_cast<float>(dp[1][2]), acc[pair+1][2]);
                        acc[pair+1][3] = fmaf(wd3 * xd1, static_cast<float>(dp[1][3]), acc[pair+1][3]);
                        __builtin_amdgcn_sched_barrier(0);
                    }
                } else {
                    int32_t dp[TPT][4];
                    #pragma unroll
                    for (uint32_t j = 0; j < TPT; ++j)
                        #pragma unroll
                        for (uint32_t i = 0; i < 4u; ++i) dp[j][i] = 0;

                    #pragma unroll
                    for (uint32_t k = 0u; k < (H16 ? 4u : 8u); ++k) {
                        const uint32_t idx = b * 8u + half * 4u + k;
                        const uint32_t wr0 = sm.w[(tx + 0u) * RS + idx];
                        const uint32_t wr1 = sm.w[(tx + 16u) * RS + idx];
                        const uint32_t wr2 = sm.w[(tx + 32u) * RS + idx];
                        const uint32_t wr3 = sm.w[(tx + 48u) * RS + idx];
                        const uint32_t xr0 = sm.x[(ty + 0u * NTY) * RS + idx];
                        const uint32_t xr1 = sm.x[(ty + 1u * NTY) * RS + idx];
                        const uint32_t xr2 = sm.x[(ty + 2u * NTY) * RS + idx];
                        const uint32_t xr3 = sm.x[(ty + 3u * NTY) * RS + idx];
                        dp[0][0] = dot4(wr0, xr0, dp[0][0]);
                        dp[0][1] = dot4(wr1, xr0, dp[0][1]);
                        dp[0][2] = dot4(wr2, xr0, dp[0][2]);
                        dp[0][3] = dot4(wr3, xr0, dp[0][3]);
                        dp[1][0] = dot4(wr0, xr1, dp[1][0]);
                        dp[1][1] = dot4(wr1, xr1, dp[1][1]);
                        dp[1][2] = dot4(wr2, xr1, dp[1][2]);
                        dp[1][3] = dot4(wr3, xr1, dp[1][3]);
                        dp[2][0] = dot4(wr0, xr2, dp[2][0]);
                        dp[2][1] = dot4(wr1, xr2, dp[2][1]);
                        dp[2][2] = dot4(wr2, xr2, dp[2][2]);
                        dp[2][3] = dot4(wr3, xr2, dp[2][3]);
                        dp[3][0] = dot4(wr0, xr3, dp[3][0]);
                        dp[3][1] = dot4(wr1, xr3, dp[3][1]);
                        dp[3][2] = dot4(wr2, xr3, dp[3][2]);
                        dp[3][3] = dot4(wr3, xr3, dp[3][3]);
                        // Bound the live dot-product operands: without this the list scheduler hoists the LDS
                        // reads of the whole unrolled block and the kernel needs 71 VGPRs instead of 64.
                        __builtin_amdgcn_sched_barrier(0);
                    }
                    const float wd0 = sm.wd[b * BN + tx + 0u];
                    const float wd1 = sm.wd[b * BN + tx + 16u];
                    const float wd2 = sm.wd[b * BN + tx + 32u];
                    const float wd3 = sm.wd[b * BN + tx + 48u];
                    const uint32_t xb = H16 ? (b * 2u + half) * BT : b * BT;
                    const float xd0 = sm.xd[xb + ty + 0u * NTY];
                    const float xd1 = sm.xd[xb + ty + 1u * NTY];
                    const float xd2 = sm.xd[xb + ty + 2u * NTY];
                    const float xd3 = sm.xd[xb + ty + 3u * NTY];
                    acc[0][0] = fmaf(wd0 * xd0, static_cast<float>(dp[0][0]), acc[0][0]);
                    acc[0][1] = fmaf(wd1 * xd0, static_cast<float>(dp[0][1]), acc[0][1]);
                    acc[0][2] = fmaf(wd2 * xd0, static_cast<float>(dp[0][2]), acc[0][2]);
                    acc[0][3] = fmaf(wd3 * xd0, static_cast<float>(dp[0][3]), acc[0][3]);
                    acc[1][0] = fmaf(wd0 * xd1, static_cast<float>(dp[1][0]), acc[1][0]);
                    acc[1][1] = fmaf(wd1 * xd1, static_cast<float>(dp[1][1]), acc[1][1]);
                    acc[1][2] = fmaf(wd2 * xd1, static_cast<float>(dp[1][2]), acc[1][2]);
                    acc[1][3] = fmaf(wd3 * xd1, static_cast<float>(dp[1][3]), acc[1][3]);
                    acc[2][0] = fmaf(wd0 * xd2, static_cast<float>(dp[2][0]), acc[2][0]);
                    acc[2][1] = fmaf(wd1 * xd2, static_cast<float>(dp[2][1]), acc[2][1]);
                    acc[2][2] = fmaf(wd2 * xd2, static_cast<float>(dp[2][2]), acc[2][2]);
                    acc[2][3] = fmaf(wd3 * xd2, static_cast<float>(dp[2][3]), acc[2][3]);
                    acc[3][0] = fmaf(wd0 * xd3, static_cast<float>(dp[3][0]), acc[3][0]);
                    acc[3][1] = fmaf(wd1 * xd3, static_cast<float>(dp[3][1]), acc[3][1]);
                    acc[3][2] = fmaf(wd2 * xd3, static_cast<float>(dp[3][2]), acc[3][2]);
                    acc[3][3] = fmaf(wd3 * xd3, static_cast<float>(dp[3][3]), acc[3][3]);
                }
            }
        }
        __syncthreads();
    }

    // ---- store: 16 consecutive rows of one token per half wave (64 B segments), masked tails ----
    #pragma unroll
    for (uint32_t j = 0; j < TPT; ++j) {
        const uint32_t tok = m0 + ty + j * NTY;
        if (tok < M) {
            const uint32_t yrow = (tok * yld + n0 + tx) * 4u;
            if (n0 + tx + 0u < N) rst32(ry, yrow, acc[j][0]);
            if (n0 + tx + 16u < N) rst32(ry, yrow + 64u, acc[j][1]);
            if (n0 + tx + 32u < N) rst32(ry, yrow + 128u, acc[j][2]);
            if (n0 + tx + 48u < N) rst32(ry, yrow + 192u, acc[j][3]);
        }
    }
}

}  // namespace vjq8

extern "C" __global__ __launch_bounds__(128, 4)
void vj_prefill_gemm_q8_32x64_kernel(vjq8_abi::Args a) {
    __shared__ vjq8::Smem<32, false> sm;
    vjq8::run<32, 128, false>(sm, a);
}

extern "C" __global__ __launch_bounds__(256, 4)
void vj_prefill_gemm_q8_64x64_kernel(vjq8_abi::Args a) {
    __shared__ vjq8::Smem<64, false> sm;
    vjq8::run<64, 256, false>(sm, a);
}

// Same shapes for activation planes whose 32-block carries two 16-element scales (VegaJet "Q8_1_16",
// x_d_stride16 != 0 in the generic Q8 GEMM: 2 floats per 32-block instead of {d, s}).
extern "C" __global__ __launch_bounds__(128, 4)
void vj_prefill_gemm_q8_32x64_h16_kernel(vjq8_abi::Args a) {
    __shared__ vjq8::Smem<32, true> sm;
    vjq8::run<32, 128, true>(sm, a);
}

extern "C" __global__ __launch_bounds__(256, 4)
void vj_prefill_gemm_q8_64x64_h16_kernel(vjq8_abi::Args a) {
    __shared__ vjq8::Smem<64, true> sm;
    vjq8::run<64, 256, true>(sm, a);
}
