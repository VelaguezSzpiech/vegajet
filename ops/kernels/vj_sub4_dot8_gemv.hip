// SPDX-License-Identifier: AGPL-3.0-only
// VJ-304: Standalone wave64 VJQ3_DOT8 / VJQ2_DOT8 group64 GEMV kernels with Q8 activations.
//
// Weight layout (docs/specs/VJQ_SUB4.md):
//   - 32-weight block b, 3 (Q3) or 2 (Q2) uint32_t code words per block:
//     * word 0: bits 0..1 of weights 0..15  at 4*(p/2) + 2*(p%2)
//     * word 1: bits 0..1 of weights 16..31 at 4*(p/2) + 2*(p%2)
//     * word 2 (Q3): bit 2 of all 32 weights at 4*(p/2) + 2*h + (k%2)
//   - group64 metadata: w_dm[row * (cols/64) + (b >> 1)] = fp16(scale) | (fp16(zero) << 16)
//   - Q8 activations: x_q8[cols] (int8_t), x_ds[cols/32] (float2{scale, sum_x})
//
// Grid:  (rows, 1, 1)
// Block: (64, 1, 1) -- single wave64 per row, 0 B LDS, 0 B private spill.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>

// Keep the existing default. Explicit candidates are measured with --op gemv.
#define VJ_TUNE_SUB4_MIN_WG 4

namespace {

__device__ __forceinline__ uint64_t uniform_u64(uint64_t v) {
    const uint32_t lo = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v));
    const uint32_t hi = __builtin_amdgcn_readfirstlane(static_cast<uint32_t>(v >> 32));
    return (static_cast<uint64_t>(hi) << 32) | lo;
}

__device__ __forceinline__ int32_t sdot4(uint32_t w, uint32_t x, int32_t acc) {
    return __builtin_amdgcn_sdot4(static_cast<int32_t>(w), static_cast<int32_t>(x), acc, false);
}

// Reorder two nibble-packed stripes (even=[0,2,4,6,8,10,12,14], odd=[1,3,5,7,9,11,13,15])
// into four contiguous int8x4 words ([0..3], [4..7], [8..11], [12..15]) and accumulate sdot4.
__device__ __forceinline__ int32_t dot16_q8(uint32_t even, uint32_t odd, uint4 x, int32_t acc) {
    const uint32_t e_lo = even & 0x0F0F0F0Fu;
    const uint32_t e_hi = (even >> 4) & 0x0F0F0F0Fu;
    const uint32_t o_lo = odd & 0x0F0F0F0Fu;
    const uint32_t o_hi = (odd >> 4) & 0x0F0F0F0Fu;

    const uint32_t e02 = __builtin_amdgcn_perm(e_hi, e_lo, 0x05010400u);
    const uint32_t e8a = __builtin_amdgcn_perm(e_hi, e_lo, 0x07030602u);
    const uint32_t o13 = __builtin_amdgcn_perm(o_hi, o_lo, 0x05010400u);
    const uint32_t o9b = __builtin_amdgcn_perm(o_hi, o_lo, 0x07030602u);

    const uint32_t w0123 = __builtin_amdgcn_perm(o13, e02, 0x05010400u);
    const uint32_t w4567 = __builtin_amdgcn_perm(o13, e02, 0x07030602u);
    const uint32_t w89ab = __builtin_amdgcn_perm(o9b, e8a, 0x05010400u);
    const uint32_t wcdef = __builtin_amdgcn_perm(o9b, e8a, 0x07030602u);

    acc = sdot4(w0123, x.x, acc);
    acc = sdot4(w4567, x.y, acc);
    acc = sdot4(w89ab, x.z, acc);
    return sdot4(wcdef, x.w, acc);
}

template <int Bits>
__device__ __forceinline__ void sub4_dot8_gemv_impl(
    const uint32_t* __restrict__ w_qs,
    const uint32_t* __restrict__ w_dm,
    const int8_t*   __restrict__ x_q8,
    const float2*   __restrict__ x_ds,
    float*          __restrict__ y_out,
    uint32_t rows,
    uint32_t cols) {
    const uint32_t row = blockIdx.x;
    const uint32_t lane = threadIdx.x;
    if (row >= rows || cols == 0u || (cols & 63u) != 0u) return;

    const uint32_t nb = cols >> 5;
    const uint32_t ng = cols >> 6;
    const uint32_t* w_row = reinterpret_cast<const uint32_t*>(
        uniform_u64(reinterpret_cast<uint64_t>(w_qs) + static_cast<uint64_t>(row) * nb * Bits * sizeof(uint32_t)));
    const uint32_t* dm_row = reinterpret_cast<const uint32_t*>(
        uniform_u64(reinterpret_cast<uint64_t>(w_dm) + static_cast<uint64_t>(row) * ng * sizeof(uint32_t)));
    const uint4* x4 = reinterpret_cast<const uint4*>(x_q8);

    float acc = 0.0f;
    #pragma nounroll
    for (uint32_t b = lane; b < nb; b += 64u) {
        const uint32_t w0 = w_row[b * Bits + 0u];
        const uint32_t w1 = w_row[b * Bits + 1u];
        uint32_t p = w0 & 0x33333333u;
        uint32_t q = (w0 >> 2) & 0x33333333u;
        uint32_t r = w1 & 0x33333333u;
        uint32_t s = (w1 >> 2) & 0x33333333u;
        if constexpr (Bits == 3) {
            const uint32_t w2 = w_row[b * 3u + 2u];
            p |= (w2 << 2) & 0x44444444u;
            q |= (w2 << 1) & 0x44444444u;
            r |= w2 & 0x44444444u;
            s |= (w2 >> 1) & 0x44444444u;
        }

        const uint4 xa = x4[b * 2u];
        const uint4 xb = x4[b * 2u + 1u];
        int32_t dp = dot16_q8(p, q, xa, 0);
        dp = dot16_q8(r, s, xb, dp);

        const uint32_t meta = dm_row[b >> 1];
        const float2 ds = x_ds[b];
        const float scale = __half2float(__ushort_as_half(static_cast<uint16_t>(meta & 0xFFFFu)));
        const float zero = __half2float(__ushort_as_half(static_cast<uint16_t>(meta >> 16)));
        acc = fmaf(scale, fmaf(ds.x, static_cast<float>(dp), -zero * ds.y), acc);
    }

    #pragma unroll
    for (int offset = 32; offset > 0; offset >>= 1) {
        acc += __shfl_xor(acc, offset, 64);
    }
    if (lane == 0u) {
        y_out[row] = acc;
    }
}

} // namespace

extern "C" __global__ __launch_bounds__(64, VJ_TUNE_SUB4_MIN_WG)
void vj_sub4_q3_dot8_gemv(
    const uint32_t* __restrict__ w_qs,
    const uint32_t* __restrict__ w_dm,
    const int8_t*   __restrict__ x_q8,
    const float2*   __restrict__ x_ds,
    float*          __restrict__ y_out,
    uint32_t rows,
    uint32_t cols) {
    sub4_dot8_gemv_impl<3>(w_qs, w_dm, x_q8, x_ds, y_out, rows, cols);
}

extern "C" __global__ __launch_bounds__(64, VJ_TUNE_SUB4_MIN_WG)
void vj_sub4_q2_dot8_gemv(
    const uint32_t* __restrict__ w_qs,
    const uint32_t* __restrict__ w_dm,
    const int8_t*   __restrict__ x_q8,
    const float2*   __restrict__ x_ds,
    float*          __restrict__ y_out,
    uint32_t rows,
    uint32_t cols) {
    sub4_dot8_gemv_impl<2>(w_qs, w_dm, x_q8, x_ds, y_out, rows, cols);
}
