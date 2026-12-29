// Hy4.1 batched prefill: FP32 products with the activations in SGPRs.
// One wave = 64 rows of the matrix, 32 tokens. A weight is unpacked once and multiplied with 32 tokens. x is [group][column][32].
// A wave takes `chunk` columns and leaves its partial in scratch; the wave that arrives last at (group, 64 rows) adds the partials in column
// order (same bits whatever the arrival) and writes y: no second launch, no barrier. Short sums also keep relL2 below 1e-6.
//   Q8:  row = int8 q[cols] | fp16 scale[cols / 32], stride bytes per row (core/hy41_layout.hpp).   F32: row = f32[cols]
//   y:   [group][row][32], the x of a next product, or with kTokenMajor [group * 32 + token][row]
//   scratch f32[groups][rows][chunks][32]; count u32[groups * rows / 64], zero before the first use and left at zero
// grid: x = rows / 64, y = groups * chunks (chunk runs fastest). rows and chunk are multiples of 64, cols of 64.
#ifndef VJ_HY41_PRE_GEMM_HIP
#define VJ_HY41_PRE_GEMM_HIP
#include "vj_hy41_prefill_common.hiph"
#define VJ_WAVE __attribute__((amdgpu_flat_work_group_size(64, 64)))
#define VJ_FI __device__ __forceinline__
typedef float VjF16 __attribute__((ext_vector_type(16)));
typedef const __attribute__((address_space(4))) VjF16* VjScalarPtr;
enum { kTokenMajor = 1u };
struct VjHy41GemmArgs { uint64_t w, x, y, scratch, count; uint32_t cols, rows, groups, stride, chunk, chunks, flags, mats, x_cols, y_rows; };
// mats > 1: group g takes matrix g % mats (one matrix per head, one after the other). x_cols, y_rows: distance of the groups in x and y (cols and rows if dense)
// acc[t] += q * x[k][t] for 32 tokens, x straight from SGPRs
VJ_FI void vj_mac32(float* acc, float q, VjScalarPtr xp) {
#ifndef VJ_EMU
    // Do not schedule five 16-SGPR loads together at the end of the tile.
    __builtin_amdgcn_sched_barrier(0);
#endif
    const VjF16 xa = xp[0], xc = xp[1];
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[t] += q * xa[t];
#pragma unroll
    for (int t = 0; t < 16; ++t) acc[16 + t] += q * xc[t];
}
VJ_FI float vj_bf2f(uint32_t b) { uint32_t u = (b & 0xffffu) << 16; float f; __builtin_memcpy(&f, &u, 4); return f; }
VJ_FI uint64_t vj_part(const VjHy41GemmArgs& a, uint32_t row, uint32_t grp, uint32_t k) { return a.scratch + ((((uint64_t)grp * a.rows + row) * a.chunks + k) << 7); }
struct VjHy41GemmMultiArgs {
    uint64_t x, scratch, count;
    uint64_t w[3], y[3];
    uint32_t rows[3], flags[3];
    uint32_t cols, groups, stride, chunk, chunks, n_out;
};
VJ_FI VjHy41GemmArgs vj_gemm_multi_sub(const VjHy41GemmMultiArgs& m, uint32_t& bx_local) {
    const uint32_t b0 = m.rows[0] >> 6, b1 = b0 + (m.rows[1] >> 6);
    uint32_t idx = 0;
    if (blockIdx.x >= b1) { idx = 2; bx_local = blockIdx.x - b1; }
    else if (blockIdx.x >= b0) { idx = 1; bx_local = blockIdx.x - b0; }
    else { idx = 0; bx_local = blockIdx.x; }
    uint64_t sc = m.scratch, cnt = m.count;
    if (idx >= 1) { sc += (uint64_t)m.groups * m.rows[0] * m.chunks * 128ull; cnt += (uint64_t)m.groups * b0 * 4ull; }
    if (idx >= 2) { sc += (uint64_t)m.groups * m.rows[1] * m.chunks * 128ull; cnt += (uint64_t)m.groups * (m.rows[1] >> 6) * 4ull; }
    return VjHy41GemmArgs{m.w[idx], m.x, m.y[idx], sc, cnt, m.cols, m.rows[idx], m.groups, m.stride, m.chunk, m.chunks, m.flags[idx], 1u, m.cols, m.rows[idx]};
}
// cut: the last `cut` rows of a.rows do not exist (a card's share need not be a multiple of 64): their lanes read the last real row and store nothing.
// by: the group's place in y, for launches whose first groups do something else (vj_hy41_prefill_split.hip).
template <int KIND> VJ_FI void vj_gemm_part_kind_bx(const VjHy41GemmArgs& a, uint32_t bx, uint32_t cut = 0, uint32_t by = blockIdx.y) {
    const uint32_t row = bx * 64 + threadIdx.x, grp = by / a.chunks, part = by % a.chunks, c0 = part * a.chunk, c1 = c0 + a.chunk < a.cols ? c0 + a.chunk : a.cols;
    uint32_t wr = row; if (cut) wr = row < a.rows - cut ? row : a.rows - cut - 1;
    const uint64_t w = a.w + (uint64_t)(grp % a.mats * a.rows + wr) * a.stride; uint64_t x = a.x + ((uint64_t)grp * a.x_cols + c0) * 128;
    float acc[32];
#pragma unroll
    for (int t = 0; t < 32; ++t) acc[t] = 0.f;
#pragma nounroll
    for (uint32_t c = c0; c < c1; c += 64, x += 64 * 128) {
        const VjScalarPtr xp = (VjScalarPtr)x;
        if constexpr (KIND == 1) {
            VjU4 q[4]; const uint32_t sc = vj_ld<uint32_t>(w + a.cols + c / 16);
#pragma unroll
            for (int i = 0; i < 4; ++i) q[i] = vj_ld<VjU4>(w + c + 16 * i);
#pragma unroll
            for (int k = 0; k < 64; k += 4) {
                const float s = vj_h2f(sc >> (k < 32 ? 0 : 16)); const uint32_t v = q[k >> 4][(k >> 2) & 3];
                vj_mac32(acc, vj_i8<0>(v) * s, xp + 2 * k); vj_mac32(acc, vj_i8<1>(v) * s, xp + 2 * k + 2); vj_mac32(acc, vj_i8<2>(v) * s, xp + 2 * k + 4); vj_mac32(acc, vj_i8<3>(v) * s, xp + 2 * k + 6);
            }
        } else if constexpr (KIND == 2) {
#pragma unroll
            for (int b = 0; b < 64; b += 16) {
                VjU4 q[2];
#pragma unroll
                for (int i = 0; i < 2; ++i) q[i] = vj_ld<VjU4>(w + (c + b + 8 * i) * 2);
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const uint32_t v = q[k >> 3][(k >> 1) & 3] >> (16 * (k & 1));
                    vj_mac32(acc, vj_bf2f(v), xp + 2 * (b + k));
                }
            }
        } else {
#pragma unroll
            for (int b = 0; b < 64; b += 16) {
                VjF4 q[4];
#pragma unroll
                for (int i = 0; i < 4; ++i) q[i] = vj_ld<VjF4>(w + (c + b + 4 * i) * 4);
#pragma unroll
                for (int k = 0; k < 16; ++k) vj_mac32(acc, q[k >> 2][k & 3], xp + 2 * (b + k));
            }
        }
    }
    const uint64_t o = vj_part(a, row, grp, part);
#pragma unroll
    for (int t = 0; t < 32; t += 4) vj_st<VjF4>(o + 4 * t, VjF4{acc[t], acc[t + 1], acc[t + 2], acc[t + 3]});
}
template <int KIND> VJ_FI void vj_gemm_part_kind(const VjHy41GemmArgs& a) { vj_gemm_part_kind_bx<KIND>(a, blockIdx.x); }
template <bool Q8> VJ_FI void vj_gemm_part(const VjHy41GemmArgs& a) { vj_gemm_part_kind<Q8 ? 1 : 0>(a); }
VJ_FI void vj_gemm_join_bx(const VjHy41GemmArgs& a, uint32_t bx, uint32_t cut = 0, uint32_t by = blockIdx.y) {
    const uint32_t row = bx * 64 + threadIdx.x, grp = by / a.chunks; if (cut && row >= a.rows - cut) return; VjF4 s[8]; uint64_t p = vj_part(a, row, grp, 0);
#pragma unroll
    for (int t = 0; t < 8; ++t) s[t] = vj_ld<VjF4>(p + 16 * t);
    for (uint32_t k = 1; k < a.chunks; ++k) { p += 128;
#pragma unroll
        for (int t = 0; t < 8; ++t) s[t] += vj_ld<VjF4>(p + 16 * t); }
    if (a.flags & kTokenMajor) {
#pragma unroll
        for (int t = 0; t < 32; ++t) {
            // Only the offset within one tile (32 x y_rows) is 32 bit.
            const uint32_t within = t * a.y_rows + row;
            vj_st<float>(a.y + uint64_t(grp) * a.y_rows * 128 + within * 4u, s[t >> 2][t & 3]);
        }
    } else {
#pragma unroll
        for (int t = 0; t < 8; ++t) vj_st<VjF4>(a.y + (((uint64_t)grp * a.y_rows + row) << 7) + 16 * t, s[t]);
    }
}
VJ_FI void vj_gemm_join(const VjHy41GemmArgs& a) { vj_gemm_join_bx(a, blockIdx.x); }
#ifndef VJ_EMU
template <int KIND> VJ_FI void vj_gemm_bx(const VjHy41GemmArgs& a, uint32_t bx, uint32_t cut = 0, uint32_t by = blockIdx.y) {
    vj_gemm_part_kind_bx<KIND>(a, bx, cut, by);
    uint32_t n = 0; auto* cnt = (__attribute__((address_space(1))) uint32_t*)a.count + (by / a.chunks * (a.rows / 64) + bx);
    __syncthreads();
    if (threadIdx.x == 0) n = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    n = __builtin_amdgcn_readfirstlane(n);                       // lane 0 is always active here
    if (n != a.chunks) return;
    vj_gemm_join_bx(a, bx, cut, by);
    if (threadIdx.x == 0) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
template <int KIND> VJ_FI void vj_gemm(const VjHy41GemmArgs& a) { vj_gemm_bx<KIND>(a, blockIdx.x); }
#ifndef VJ_HY41_GEMM_BODIES
extern "C" __global__ VJ_WAVE void vj_hy41_pre_gemm_q8(VjHy41GemmArgs a) { vj_gemm<1>(a); }
extern "C" __global__ VJ_WAVE void vj_hy41_pre_gemm_f32(VjHy41GemmArgs a) { vj_gemm<0>(a); }
extern "C" __global__ VJ_WAVE void vj_hy41_pre_gemm_bf16(VjHy41GemmArgs a) { vj_gemm<2>(a); }
extern "C" __global__ VJ_WAVE void vj_hy41_pre_gemm_q8_multi(VjHy41GemmMultiArgs m) { uint32_t bx = 0; const VjHy41GemmArgs a = vj_gemm_multi_sub(m, bx); vj_gemm_bx<1>(a, bx); }
#endif
#endif
#endif
