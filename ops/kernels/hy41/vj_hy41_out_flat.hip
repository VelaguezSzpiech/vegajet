// SPDX-License-Identifier: AGPL-3.0-only
// vj_hy41_q8_row1_nb8 for the ffn output of one row (core/hy41_trips_step.hpp, @trips2): one Q8 matrix of 8 blocks a row, 12 or 13 rows a group, five of them on the way at a time instead of two, as a loop:
// the straight form had 8.7 KB of code (119 lines for both widths) and was 1.05 us SLOWER on the cards than the old kernel (one1, @t2out).
// Same arguments, groups, products and order of sums. Compile with -ffp-contract=off.
#include "ops/kernels/hy41/vj_hy41_flat.hiph"
#ifndef VJ_HY_VGPR
#define VJ_HY_VGPR 48
#endif
#ifndef VJ_HY_RING                  // rows on the way, and copies of a row in the code
#define VJ_HY_RING 5u
#endif
extern "C" __global__ __launch_bounds__(128, 1) __attribute__((amdgpu_num_vgpr(VJ_HY_VGPR))) void vj_hy41_q8_row1_nb8_t(Q8Args in) {
    const Q8Args a = args_burst<Q8Args>(in);
    const Q8Seg& s = a.s[0];
    const uint32_t g = q8s::uniform(blockIdx.x), t = threadIdx.x;
    const uint32_t more = g < s.rem ? 1u : 0u, first = g * s.q + (more ? g : s.rem);
    if (q8s::uniform((a.abi ^ kQ8Abi) | (a.nseg ^ 1u) | (s.q ^ 12u) | (s.shape ^ (8u | 1u << 8 | kQ8Store << 16 | kFmtQ8 << 24)) | uint32_t(g >= s.wg_end))) return;
    __shared__ float part[13u * 8u];
    const uint64_t w = s.w + uint64_t(first) * 2176u;
    ring_q8<8u, VJ_HY_RING>(s.x, w, 12u + more, t, part);
    __syncthreads();
    if (t >= 12u + more) return;
    const float* const p = part + t * 8u;
    float v = p[0];
    UN for (uint32_t b = 1u; b < 8u; ++b) v += p[b];
    gp<float>(s.y)[first + t] = v;
}
