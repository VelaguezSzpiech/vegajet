// SPDX-License-Identifier: AGPL-3.0-only
// Four tokens x two W4 rows per wave. Two v3_m12 WGs share one activation tile.
#define VJ_VERIFY_HELPERS_ONLY
#include "vj_ds41_verify_gu_woa_v3.hpp"
#include "vj_ds41_verify_woa_pair12.hpp"

namespace vjverify::pair12 {
using namespace vjverify::dev;
using namespace vjverify::v3;
static_assert(sizeof(WoAArgs) == kKernargBytes && sizeof(Q8Block) == 3 * sizeof(uint4));

// Keep the v3 xor tree, including the first cross-half addition. Within a 16-lane
// row, rotate by eight is xor 8; within a quad, 0x4e/0xb1 are xor 2/1.
VJ_V_DEV float reduce(float v) {
    v += __shfl_xor(v, 32, 64);
    v += __int_as_float(__builtin_amdgcn_ds_swizzle(__float_as_int(v), 0x401f));
    v += __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x128, 15, 15, true));
    return sum8(v);
}

extern "C" __global__ __launch_bounds__(vjverify::pair12::kThreads) __attribute__((amdgpu_num_vgpr(40)))
void vj_woa_w4_verify_pair12(WoAArgs a) {
    __shared__ uint4 tile[kPanel][64 * 3];
    const auto& g = a.base;
    if (!shape_ok(g.m, g.rows, g.dg) || !a.scratch || !g.weights || !g.out || !g.o ||
        gridDim.x != g.rows / kRows || blockDim.x != vjverify::pair12::kThreads) return;
    const unsigned wave = __builtin_amdgcn_readfirstlane(threadIdx.x >> 6), lane = threadIdx.x & 63;
    const unsigned row = blockIdx.y * g.rows + blockIdx.x * kRows + wave;
    const auto w = make_srd(g.weights);
    const auto scales = make_srd(g.weights + uint64_t(gridDim.y) * g.rows * kBlocks * 16);
    const auto x = make_srd(a.scratch + uint64_t(blockIdx.y) * kTokens * kBlocks * sizeof(Q8Block));
#pragma unroll 1
    for (unsigned t = 0; t < kTokens; t += kPanel) {
        float acc[kPanel][2] = {};
#pragma unroll 1
        for (unsigned b = 0; b < kBlocks; b += 64) {
            // Stage both weight rows and the three contiguous stripes of one token
            // in a single VMEM burst. Retire the last tile before overwriting it.
            const unsigned wb = row * kBlocks + b + lane;
            const unsigned h0 = ld_b16<3>(scales, wb * 2);
            const unsigned h1 = ld_b16<3>(scales, (wb + 8 * kBlocks) * 2);
            const uint4 w0 = ld_b128<3>(w, wb * 16);
            const uint4 w1 = ld_b128<3>(w, (wb + 8 * kBlocks) * 16);
            uint4 x0{}, x1{}, x2{};
            if (wave < kPanel) {
                const unsigned src = ((t + wave) * kBlocks + b) * sizeof(Q8Block) + lane * 16;
                x0 = ld_b128<0>(x, src);
                x1 = ld_b128<0>(x, src + 1024);
                x2 = ld_b128<0>(x, src + 2048);
            }
            __builtin_amdgcn_sched_barrier(0); // issue scales before starting nibble extraction
            __syncthreads();
            if (wave < kPanel) {
                tile[wave][lane] = x0;
                tile[wave][lane + 64] = x1;
                tile[wave][lane + 128] = x2;
            }
            __syncthreads();
            const float s0 = h2f(h0), s1 = h2f(h1);
#pragma unroll
            for (unsigned i = 0; i < kPanel; ++i) {
                // Consume each Q8 half for both rows before reading the next half.
                const uint4 lo = tile[i][3 * lane];
                int d0 = dot_q4_bias_lo(w0, lo), d1 = dot_q4_bias_lo(w1, lo);
                __builtin_amdgcn_sched_barrier(0); // keep only one uint4 of activations live
                asm volatile("" ::: "memory");
                const uint4 hi = tile[i][3 * lane + 1];
                d0 = dot_q4_bias_hi(w0, hi, d0);
                d1 = dot_q4_bias_hi(w1, hi, d1);
                const uint4 md = tile[i][3 * lane + 2];
                const float xs = __uint_as_float(md.x);
                const int sum = static_cast<int>(md.y);
                acc[i][0] = fmaf(float(d0 - sum), s0 * xs, acc[i][0]);
                acc[i][1] = fmaf(float(d1 - sum), s1 * xs, acc[i][1]);
                __builtin_amdgcn_sched_barrier(0);
                asm volatile("" ::: "memory");
            }
        }
        // Finish all eight wave reductions before narrowing EXEC for the stores.
#pragma unroll
        for (unsigned i = 0; i < kPanel; ++i) {
            acc[i][0] = reduce(acc[i][0]);
            acc[i][1] = reduce(acc[i][1]);
        }
        if (lane == 0) {
#pragma unroll
            for (unsigned i = 0; i < kPanel; ++i) {
#pragma unroll
                for (unsigned r = 0; r < 2; ++r) {
                    const uint64_t dst = uint64_t(t + i) * g.out_stride + row + 8 * r;
                    if (g.flags & 2u) gptr<float>(g.out)[dst] = acc[i][r];
                    else {
                        uint32_t u = __float_as_uint(acc[i][r]);
                        u = (u & 0x7fffffffu) > 0x7f800000u ? u | 0x00400000u : u + 0x7fffu + ((u >> 16) & 1u);
                        gptr<uint16_t>(g.out)[dst] = uint16_t(u >> 16);
                    }
                }
            }
        }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
}
} // namespace vjverify::pair12
