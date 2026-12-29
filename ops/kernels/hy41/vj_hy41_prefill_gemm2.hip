// SPDX-License-Identifier: AGPL-3.0-only
// Q8 products of the batched prefill with TWO rows per lane and 16 tokens per wave: same data, same partial sums, same order as vj_hy41_pre_gemm_q8, so the
// same bits, but every line of x (64 bytes, scalar load) serves 32 multiply-adds instead of 16.
// Why: MEASURED launches never fetch more than 2.4 lines of x per cycle of the card, one row per lane would need 3.5 for full arithmetic (work/scalar_rate.log).
// Matrix, x, y, scratch: as in vj_hy41_prefill_gemm.hip. count u32[2 * groups * ceil(rows / 128)], zero before the first use and left at zero.
// grid: x = ceil(rows / 128), y = 2 * groups * chunks (chunk fastest, then the half of the 32 tokens). rows is a multiple of 64.
#ifndef VJ_HY41_GEMM_BODIES
#define VJ_HY41_GEMM_BODIES
#endif
#include "vj_hy41_prefill_gemm.hip"
#ifndef VJ_FI
#define VJ_FI __device__ __forceinline__
#endif
// Both rows take a column from the same 16 scalars.
VJ_FI void vj_mac2x16(float* a0, float* a1, float q0, float q1, VjF16 x) {
#pragma unroll
    for (int t = 0; t < 16; ++t) a0[t] += q0 * x[t];
#pragma unroll
    for (int t = 0; t < 16; ++t) a1[t] += q1 * x[t];
}
VJ_FI void vj_gemm2_part(const VjHy41GemmArgs& a, uint32_t bx, uint32_t by) {
    const uint32_t part = by % a.chunks, hg = by / a.chunks, grp = hg >> 1, half = hg & 1u, c0 = part * a.chunk, c1 = c0 + a.chunk < a.cols ? c0 + a.chunk : a.cols;
    const uint32_t row0 = bx * 128u + threadIdx.x, row1 = row0 + 64u; const bool two = row1 < a.rows;                  // rows = 64 mod 128: the last group has one row per lane
    const uint64_t wm = a.w + (uint64_t)(grp % a.mats * a.rows) * a.stride, w0 = wm + (uint64_t)row0 * a.stride, w1 = wm + (uint64_t)(two ? row1 : row0) * a.stride;
    uint64_t x = a.x + ((uint64_t)grp * a.x_cols + c0) * 128 + half * 64u;
    float a0[16], a1[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) a0[t] = a1[t] = 0.f;
#pragma nounroll
    for (uint32_t c = c0; c < c1; c += 32, x += 32 * 128) {
        const VjScalarPtr xp = (VjScalarPtr)x; VjU4 q0[2], q1[2];
#pragma unroll
        for (int i = 0; i < 2; ++i) q0[i] = vj_ld<VjU4>(w0 + c + 16 * i), q1[i] = vj_ld<VjU4>(w1 + c + 16 * i);
        const float s0 = vj_h2f(vj_ld<uint16_t>(w0 + a.cols + c / 16)), s1 = vj_h2f(vj_ld<uint16_t>(w1 + a.cols + c / 16));
#pragma unroll
        for (int k = 0; k < 32; k += 4) {
            const uint32_t u = q0[k >> 4][(k >> 2) & 3], v = q1[k >> 4][(k >> 2) & 3];
#ifndef VJ_EMU
            __builtin_amdgcn_sched_barrier(0);                                          // four lines of x at a time, 64 scalar registers
#endif
            const VjF16 x0 = xp[2 * k], x1 = xp[2 * k + 2], x2 = xp[2 * k + 4], x3 = xp[2 * k + 6];
            vj_mac2x16(a0, a1, vj_i8<0>(u) * s0, vj_i8<0>(v) * s1, x0); vj_mac2x16(a0, a1, vj_i8<1>(u) * s0, vj_i8<1>(v) * s1, x1);
            vj_mac2x16(a0, a1, vj_i8<2>(u) * s0, vj_i8<2>(v) * s1, x2); vj_mac2x16(a0, a1, vj_i8<3>(u) * s0, vj_i8<3>(v) * s1, x3);
        }
    }
    const uint64_t o0 = vj_part(a, row0, grp, part) + half * 64u, o1 = vj_part(a, two ? row1 : row0, grp, part) + half * 64u;
#pragma unroll
    for (int t = 0; t < 16; t += 4) { vj_st<VjF4>(o0 + 4 * t, VjF4{a0[t], a0[t + 1], a0[t + 2], a0[t + 3]}); if (two) vj_st<VjF4>(o1 + 4 * t, VjF4{a1[t], a1[t + 1], a1[t + 2], a1[t + 3]}); }
}
VJ_FI void vj_gemm2_join(const VjHy41GemmArgs& a, uint32_t bx, uint32_t by) {
    const uint32_t hg = by / a.chunks, grp = hg >> 1, half = hg & 1u;
#pragma nounroll
    for (uint32_t r = 0; r < 2u; ++r) {
        const uint32_t row = bx * 128u + r * 64u + threadIdx.x; if (row >= a.rows) return;
        VjF4 s[4]; uint64_t p = vj_part(a, row, grp, 0) + half * 64u;
#pragma unroll
        for (int t = 0; t < 4; ++t) s[t] = vj_ld<VjF4>(p + 16 * t);
        for (uint32_t k = 1; k < a.chunks; ++k) { p += 128;
#pragma unroll
            for (int t = 0; t < 4; ++t) s[t] += vj_ld<VjF4>(p + 16 * t); }
        if (a.flags & kTokenMajor) {
#pragma unroll
            for (int t = 0; t < 16; ++t) vj_st<float>(a.y + uint64_t(grp) * a.y_rows * 128 + ((half * 16u + t) * a.y_rows + row) * 4u, s[t >> 2][t & 3]);
        } else {
#pragma unroll
            for (int t = 0; t < 4; ++t) vj_st<VjF4>(a.y + (((uint64_t)grp * a.y_rows + row) << 7) + half * 64u + 16 * t, s[t]);
        }
    }
}
#ifndef VJ_EMU
VJ_FI void vj_gemm2(const VjHy41GemmArgs& a, uint32_t bx, uint32_t by) {
    vj_gemm2_part(a, bx, by);
    uint32_t n = 0; auto* cnt = (__attribute__((address_space(1))) uint32_t*)a.count + (by / a.chunks * ((a.rows + 127u) / 128u) + bx);
    __syncthreads();
    if (threadIdx.x == 0) n = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    n = __builtin_amdgcn_readfirstlane(n);
    if (n != a.chunks) return;
    vj_gemm2_join(a, bx, by);
    if (threadIdx.x == 0) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
extern "C" __global__ VJ_WAVE void vj_hy41_pre_gemm2_q8(VjHy41GemmArgs a) { vj_gemm2(a, blockIdx.x, blockIdx.y); }
#endif
