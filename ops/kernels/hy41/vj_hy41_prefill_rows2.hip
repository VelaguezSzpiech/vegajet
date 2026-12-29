// SPDX-License-Identifier: AGPL-3.0-only
// All dense products of the batched prefill with two rows per lane and 16 tokens per wave (why: vj_hy41_prefill_gemm2.hip). One kernel per weight format:
// up to three matrices for one x, any number of rows (a card's share), one matrix per head (mats > 1, one output). Partial sums as in vj_hy41_prefill_gemm.hip,
// so the same bits for the same chunk.
//   Q8: row = int8 q[cols] | fp16 scale[cols / 32].  F32, BF16: row = values.   x [group][x_cols][32], y [group][y_rows][32] or with kTokenMajor [token][y_rows]
//   scratch f32[sum of groups * rows[i]][chunks][32]; count u32[2 * groups * units], units = sum of ceil(rows[i] / 128), zero before and after
// grid: x = units, y = 2 * groups * chunks (chunk fastest, then the half of the 32 tokens)
#ifndef VJ_HY41_GEMM_BODIES
#define VJ_HY41_GEMM_BODIES
#endif
#include "vj_hy41_prefill_gemm.hip"
#ifndef VJ_FI
#define VJ_FI __device__ __forceinline__
#endif
struct VjRows2Args { uint64_t x, scratch, count, w[3], y[3]; uint32_t rows[3], y_rows[3], flags[3], cols, groups, stride, chunk, chunks, mats, x_cols; };
struct VjRows2 { uint64_t w, y, scratch, count; uint32_t rows, y_rows, flags, bx, units; };
template <class M> VJ_FI VjRows2 vj_rows2_sub(M& m,          // M: the arguments, also in constant memory
                                              uint32_t bx) {
    const uint32_t u0 = (m.rows[0] + 127u) >> 7, u1 = u0 + ((m.rows[1] + 127u) >> 7), u2 = u1 + ((m.rows[2] + 127u) >> 7), i = bx >= u1 ? 2u : bx >= u0 ? 1u : 0u;
    const uint64_t before = i == 2u ? m.rows[0] + m.rows[1] : i == 1u ? m.rows[0] : 0u;
    return VjRows2{i == 2u ? m.w[2] : i == 1u ? m.w[1] : m.w[0], i == 2u ? m.y[2] : i == 1u ? m.y[1] : m.y[0], m.scratch + m.groups * before * m.chunks * 128ull, m.count,
                   i == 2u ? m.rows[2] : i == 1u ? m.rows[1] : m.rows[0], i == 2u ? m.y_rows[2] : i == 1u ? m.y_rows[1] : m.y_rows[0], i == 2u ? m.flags[2] : i == 1u ? m.flags[1] : m.flags[0], bx - (i == 2u ? u1 : i == 1u ? u0 : 0u), u2};
}
template <class M> VJ_FI uint64_t vj_rows2_at(M& m, const VjRows2& a, uint32_t grp, uint32_t row, uint32_t part, uint32_t half) { return a.scratch + ((((uint64_t)grp * a.rows + row) * m.chunks + part) << 7) + half * 64u; }
VJ_FI void vj_rows2_mac(float* a0, float* a1, float q0, float q1, VjF16 x) {
#pragma unroll
    for (int t = 0; t < 16; ++t) a0[t] += q0 * x[t];
#pragma unroll
    for (int t = 0; t < 16; ++t) a1[t] += q1 * x[t];
}
#ifndef VJ_EMU
#define VJ_ROWS2_CUT() __builtin_amdgcn_sched_barrier(0)                                // four lines of x at a time, 64 scalar registers
#else
#define VJ_ROWS2_CUT() (void)0
#endif
template <int KIND> VJ_FI void vj_rows2_part(const VjRows2Args& m, const VjRows2& a, uint32_t by) {
    const uint32_t part = by % m.chunks, hg = by / m.chunks, grp = hg >> 1, half = hg & 1u, c0 = part * m.chunk, c1 = c0 + m.chunk < m.cols ? c0 + m.chunk : m.cols;
    const uint32_t row0 = a.bx * 128u + threadIdx.x, row1 = row0 + 64u; const bool h0 = row0 < a.rows, h1 = row1 < a.rows;           // rows behind the end: read the last one, store nothing
    const uint64_t wm = a.w + (uint64_t)(grp % m.mats * a.rows) * m.stride, w0 = wm + (uint64_t)(h0 ? row0 : a.rows - 1u) * m.stride, w1 = wm + (uint64_t)(h1 ? row1 : a.rows - 1u) * m.stride;
    uint64_t x = m.x + ((uint64_t)grp * m.x_cols + c0) * 128 + half * 64u; float a0[16], a1[16];
#pragma unroll
    for (int t = 0; t < 16; ++t) a0[t] = a1[t] = 0.f;
#pragma nounroll
    for (uint32_t c = c0; c < c1; c += 32, x += 32 * 128) {
        const VjScalarPtr xp = (VjScalarPtr)x;
        if constexpr (KIND == 1) {
            VjU4 q0[2], q1[2];
#pragma unroll
            for (int i = 0; i < 2; ++i) q0[i] = vj_ld<VjU4>(w0 + c + 16 * i), q1[i] = vj_ld<VjU4>(w1 + c + 16 * i);
            const float s0 = vj_h2f(vj_ld<uint16_t>(w0 + m.cols + c / 16)), s1 = vj_h2f(vj_ld<uint16_t>(w1 + m.cols + c / 16));
#pragma unroll
            for (int k = 0; k < 32; k += 4) {
                const uint32_t u = q0[k >> 4][(k >> 2) & 3], v = q1[k >> 4][(k >> 2) & 3]; VJ_ROWS2_CUT();
                const VjF16 x0 = xp[2 * k], x1 = xp[2 * k + 2], x2 = xp[2 * k + 4], x3 = xp[2 * k + 6];
                vj_rows2_mac(a0, a1, vj_i8<0>(u) * s0, vj_i8<0>(v) * s1, x0); vj_rows2_mac(a0, a1, vj_i8<1>(u) * s0, vj_i8<1>(v) * s1, x1);
                vj_rows2_mac(a0, a1, vj_i8<2>(u) * s0, vj_i8<2>(v) * s1, x2); vj_rows2_mac(a0, a1, vj_i8<3>(u) * s0, vj_i8<3>(v) * s1, x3);
            }
        } else {
#pragma unroll
            for (int b = 0; b < 32; b += 4) {
                float p[4], q[4];
                if constexpr (KIND == 2) {
                    const VjU2 u = vj_ld<VjU2>(w0 + (c + b) * 2), v = vj_ld<VjU2>(w1 + (c + b) * 2);
#pragma unroll
                    for (int k = 0; k < 4; ++k) p[k] = vj_bf2f(u[k >> 1] >> (16 * (k & 1))), q[k] = vj_bf2f(v[k >> 1] >> (16 * (k & 1)));
                } else {
                    const VjF4 u = vj_ld<VjF4>(w0 + (c + b) * 4), v = vj_ld<VjF4>(w1 + (c + b) * 4);
#pragma unroll
                    for (int k = 0; k < 4; ++k) p[k] = u[k], q[k] = v[k];
                }
                VJ_ROWS2_CUT(); const VjF16 x0 = xp[2 * b], x1 = xp[2 * b + 2], x2 = xp[2 * b + 4], x3 = xp[2 * b + 6];
                vj_rows2_mac(a0, a1, p[0], q[0], x0); vj_rows2_mac(a0, a1, p[1], q[1], x1); vj_rows2_mac(a0, a1, p[2], q[2], x2); vj_rows2_mac(a0, a1, p[3], q[3], x3);
            }
        }
    }
    const uint64_t o0 = vj_rows2_at(m, a, grp, h0 ? row0 : 0u, part, half), o1 = vj_rows2_at(m, a, grp, h1 ? row1 : 0u, part, half);
#pragma unroll
    for (int t = 0; t < 16; t += 4) { if (h0) vj_st<VjF4>(o0 + 4 * t, VjF4{a0[t], a0[t + 1], a0[t + 2], a0[t + 3]}); if (h1) vj_st<VjF4>(o1 + 4 * t, VjF4{a1[t], a1[t + 1], a1[t + 2], a1[t + 3]}); }
}
template <class M> VJ_FI void vj_rows2_join(M& m, const VjRows2& a, uint32_t by) {
    const uint32_t hg = by / m.chunks, grp = hg >> 1, half = hg & 1u;
#pragma nounroll
    for (uint32_t r = 0; r < 2u; ++r) {
        const uint32_t row = a.bx * 128u + r * 64u + threadIdx.x; if (row >= a.rows) return;
        VjF4 s[4]; uint64_t p = vj_rows2_at(m, a, grp, row, 0, half);
#pragma unroll
        for (int t = 0; t < 4; ++t) s[t] = vj_ld<VjF4>(p + 16 * t);
        for (uint32_t k = 1; k < m.chunks; ++k) { p += 128;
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
template <int KIND> VJ_FI void vj_rows2(const VjRows2Args& first) {
    vj_rows2_part<KIND>(first, vj_rows2_sub(first, blockIdx.x), blockIdx.y);
    // The arguments once more from memory: what only the end needs must not hold scalar registers during the products.
    uint64_t k = (uint64_t)__builtin_amdgcn_kernarg_segment_ptr(); asm volatile("" : "+s"(k));
    const __attribute__((address_space(4))) VjRows2Args& m = *(const __attribute__((address_space(4))) VjRows2Args*)k; const VjRows2 a = vj_rows2_sub(m, blockIdx.x);
    uint32_t n = 0; auto* cnt = (__attribute__((address_space(1))) uint32_t*)a.count + (blockIdx.y / m.chunks * a.units + blockIdx.x);
    __syncthreads();
    if (threadIdx.x == 0) n = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    n = __builtin_amdgcn_readfirstlane(n);
    if (n != m.chunks) return;
    vj_rows2_join(m, a, blockIdx.y);
    if (threadIdx.x == 0) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
extern "C" __global__ VJ_WAVE void vj_hy41_pre_rows2_q8(VjRows2Args m) { vj_rows2<1>(m); }
extern "C" __global__ VJ_WAVE void vj_hy41_pre_rows2_f32(VjRows2Args m) { vj_rows2<0>(m); }
extern "C" __global__ VJ_WAVE void vj_hy41_pre_rows2_bf16(VjRows2Args m) { vj_rows2<2>(m); }
#endif
