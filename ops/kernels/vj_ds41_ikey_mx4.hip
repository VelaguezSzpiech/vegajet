// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_IKEY_MXFP4=1 (opt-in): packed MXFP4 indexer-key (ikey) rows for DeepSeek V4.1 CSA.
//
// The fp32 ikey row written by vj_ds41_fp4_row(_fast) mode 0 is E2M1 * UE8M0-32, stored dequantised at 4 B per
// element (512 B per 128-wide row). Every value is exactly e2m1 * 2^k, so this object stores the codes instead:
//     row = [64 B E2M1 nibbles (low nibble = even element)] ++ [4 B UE8M0 scales]  = 68 B at dim 128 (7.53x)
// and the readers decode e2m1_dec_lut(code) * e8m0_dec(scale), which is bit-identical to the stored fp32 value,
// in the identical per-lane accumulation order: every score, mask and top-512 selection is bit-identical to the
// fp32 path (100% top-k overlap by construction, not by tolerance).
//
// Kernels (all 256 threads; the default fp32 objects vj_ds41_csa / vj_ds41_verify_idx_m(12) are unchanged):
//   vj_ds41_ikey_mx4_write        Fp4RowArgs ABI (src, dst, rows, dim, mode = 2, dst_stride); one 32-lane group
//                                 per 32-element block (vj_ds41_fp4_row_fast mode 0 math), grid = cdiv(blocks, 8)
//   vj_ds41_idx_score_mx4         vj_ds41_idx_score ABI (iq, ikey, iw, score, n, heads, dim); grid = n_max
//   vj_ds41_ikey_mx4_write_m(12)  vjidx::Args twins of vj_ds41_fp4_row_fast_m(12)  (batched verify / prefill)
//   vj_ds41_idx_score_mx4_m(12)   vjidx::Args twins of vj_ds41_idx_score_m(12)
#include "vj_ds41_csa_common.hpp"
#include "vj_ds41_verify_idx.hpp"

namespace {

template <class T>
__device__ __forceinline__ T* mx4_gptr(uint64_t va) {
    using Global = T __attribute__((address_space(1)))*;
    return (T*)reinterpret_cast<Global>(va);
}

// One 32-lane group quantises one 32-element block of row r; even lanes store a nibble pair, lane 0 the scale.
__device__ __forceinline__ void ikey_mx4_write_body(const float* __restrict__ src, uint8_t* __restrict__ dst,
                                                    uint32_t rows, uint32_t dim, uint32_t mode, uint32_t dst_stride,
                                                    uint32_t tid) {
    if (mode != 2u || dim == 0u || (dim & 127u)) return;  // dword-aligned rows: dim % 128 == 0
    const uint32_t nb = dim >> 5;
    const uint32_t group = tid >> 5;
    if (group >= rows * nb) return;
    const uint32_t lane = tid & 31u;
    const uint32_t r = group / nb;
    const uint32_t b = group - r * nb;
    const uint32_t stride = dst_stride ? dst_stride : vj_csa::ikey_mx4_row_bytes(dim);
    const float x = src[(size_t)r * dim + b * 32u + lane];
    float amax = vj_csa::absf(x);
#pragma unroll
    for (uint32_t off = 16u; off >= 1u; off >>= 1) {
        const float o = __shfl_xor(amax, static_cast<int>(off), 32);
        if (o > amax) amax = o;
    }
    const float floor_v = 6.0f * vj_csa::pow2i(-126);
    if (amax < floor_v) amax = floor_v;
    float s;
    const uint8_t sb = vj_csa::e8m0_ceil_byte(amax * (1.0f / 6.0f), &s);
    float t = x / s;
    if (t > 6.0f) t = 6.0f;
    if (t < -6.0f) t = -6.0f;
    const uint32_t code = vj_csa::e2m1_enc(t) & 0x0fu;
    const uint32_t hi = (uint32_t)__shfl_xor(static_cast<int>(code), 1, 32);
    uint8_t* drow = dst + (size_t)r * stride;
    if ((lane & 1u) == 0u) drow[b * 16u + (lane >> 1)] = (uint8_t)(code | (hi << 4));
    if (lane == 0u) drow[(dim >> 1) + b] = sb;
}

// vj_ds41_idx_score over packed rows: block t, 8 lanes per head, the exact head-dot / 32-slot head-sum order.
__device__ __forceinline__ void idx_score_mx4_body(const float* __restrict__ iq, const uint32_t* __restrict__ ikey,
                                                   const float* __restrict__ iw, float* __restrict__ score,
                                                   uint32_t n, uint32_t heads, uint32_t dim,
                                                   uint32_t key_index = blockIdx.x) {
    __shared__ float hs[32];
    const uint32_t t = blockIdx.x;
    if (t >= n || dim == 0u || heads == 0u || (dim & 127u)) return;
    const uint32_t tid = threadIdx.x;
    const uint32_t head_lane = tid >> 3;
    const uint32_t lane8 = tid & 7u;
    const uint32_t* krow = ikey + (size_t)key_index * (vj_csa::ikey_mx4_row_bytes(dim) >> 2);
    float my = 0.0f;
    for (uint32_t hb = 0u; hb < heads; hb += 32u) {
        const uint32_t h = hb + head_lane;
        float dot = 0.0f;
        if (h < heads) dot = vj_csa::ikey_mx4_dot_lane8(iq + (size_t)h * dim, krow, lane8, dim);
        dot += __shfl_xor(dot, 1, 64);
        dot += __shfl_xor(dot, 2, 64);
        dot += __shfl_xor(dot, 4, 64);
        if (h < heads && lane8 == 0u) my += (dot > 0.0f ? dot : 0.0f) * iw[h];
    }
    if (lane8 == 0u) hs[head_lane] = my;
    __syncthreads();
    if (tid == 0u) {
        float s = 0.0f;
#pragma unroll
        for (int h = 0; h < 32; ++h) s += hs[h];
        const float factor = 1.0f / sqrtf((float)dim * (float)heads);
        score[t] = s * factor;
    }
}

}  // namespace

#ifndef VJ_IKEY_TREE
extern "C" __global__ __launch_bounds__(256) void vj_ds41_ikey_mx4_write(
    const float* __restrict__ src, void* __restrict__ dst, uint32_t rows, uint32_t dim,
    uint32_t mode, uint32_t dst_stride) {
    ikey_mx4_write_body(src, (uint8_t*)dst, rows, dim, mode, dst_stride, blockIdx.x * blockDim.x + threadIdx.x);
    __builtin_amdgcn_s_waitcnt(0);  // terminal drain (strict-gate audit), as the batched twins
}

extern "C" __global__ __launch_bounds__(256) void vj_ds41_idx_score_mx4(
    const float* __restrict__ iq, const float* __restrict__ ikey, const float* __restrict__ iw,
    float* __restrict__ score, uint32_t n, uint32_t heads, uint32_t dim) {
    idx_score_mx4_body(iq, (const uint32_t*)ikey, iw, score, n, heads, dim);
    __builtin_amdgcn_s_waitcnt(0);
}

// Batched twins: same vjidx::Args packing as vj_ds41_fp4_row_fast_m / vj_ds41_idx_score_m (and the _m12 names
// the wide verifier resolves); the kernel bodies are the scalar ones above.
#define VJ_IKEY_MX4_BATCHED(WRITE, SCORE)                                                                      \
    extern "C" __global__ __launch_bounds__(256, 6) void WRITE(vjidx::Args a) {                                 \
        const unsigned m = blockIdx.y;                                                                          \
        if (!a.publish(m, gridDim.y)) return;                                                                   \
        ikey_mx4_write_body(mx4_gptr<float>(a.row(0, m)), mx4_gptr<uint8_t>(a.destination(m)), a.param[0],    \
                            a.param[1], a.param[2], a.param[3], blockIdx.x * blockDim.x + threadIdx.x);         \
        __builtin_amdgcn_s_waitcnt(0);                                                                          \
    }                                                                                                           \
    extern "C" __global__ __launch_bounds__(256, 6) void SCORE(vjidx::Args a) {                                 \
        const unsigned m = blockIdx.y;                                                                          \
        idx_score_mx4_body(mx4_gptr<float>(a.row(0, m)), mx4_gptr<uint32_t>(a.base[1]),                         \
                           mx4_gptr<float>(a.row(2, m)), mx4_gptr<float>(a.row(3, m)), a.visible(m), a.param[1], \
                           a.param[2]);                                                                         \
        __builtin_amdgcn_s_waitcnt(0);                                                                          \
    }
VJ_IKEY_MX4_BATCHED(vj_ds41_ikey_mx4_write_m, vj_ds41_idx_score_mx4_m)
VJ_IKEY_MX4_BATCHED(vj_ds41_ikey_mx4_write_m12, vj_ds41_idx_score_mx4_m12)
#undef VJ_IKEY_MX4_BATCHED
#endif
