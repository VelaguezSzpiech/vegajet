// SPDX-License-Identifier: AGPL-3.0-only
// vj_hy41_split_first2_rows (router part, routed_down part, shared gate/up of up to 4 token rows; same arguments, same bytes written) with one pass over the
// weights: there k groups each read and unpack the same weights, 35 MB from level 2 at k = 4, and level 2 is what it waits for. Here a lane carries VJ_HY_WALK_N token rows down the matrix (products and order of sums of the one-row kernel).
// VJ_HY_WALK_P such parts of three waves share a group. Rows beyond a.rows repeat the last one and write nothing. Nobody waits.
#ifndef VJ_HY_WALK_N
#define VJ_HY_WALK_N 2u
#endif
#ifndef VJ_HY_WALK_P
#define VJ_HY_WALK_P 2u
#endif
#ifndef VJ_HY_VGPR
#define VJ_HY_VGPR 64
#endif
#ifndef VJ_HY_NAME
#define VJ_HY_NAME vj_hy41_split_first2_walk
#endif
#include "ops/kernels/hy41/vj_hy41_walk.hiph"
#include "core/hy41_split_rows_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_cells.hiph"
namespace {
constexpr uint32_t kFirstPart = 256u;                                                                // floats of partial sums per token row: 12 for each of up to 20 matrix rows
constexpr uint32_t kFirstRows = VJ_HY_WALK_N * VJ_HY_WALK_P, kFirstThreads = VJ_HY_WALK_P * 192u, kFirstLanes = kFirstThreads / kFirstRows;
static_assert(kFirstRows <= kSplitRowsMax && kFirstLanes >= 48u);
// All arguments but the unused s[3] with one trip to memory.
__device__ __forceinline__ SplitFirstRowsKA first_args(const SplitFirstRowsKA& k) {
#ifdef HY41_EMU
    return k;
#else
    typedef uint32_t S4 __attribute__((ext_vector_type(4)));
    typedef uint32_t S8 __attribute__((ext_vector_type(8)));
    static_assert(offsetof(SplitFirstRowsKA, nseg) == 0xc0 && sizeof(Q8Seg) == 48u);
    SRegs16 a, b; S4 c, e; S8 d; uint64_t f;
    asm volatile("s_load_dwordx16 %0, %6, 0x0\n\ts_load_dwordx16 %1, %6, 0x40\n\ts_load_dwordx4 %2, %6, 0x80\n\ts_load_dwordx8 %3, %6, 0xc0\n\ts_load_dwordx4 %4, %6, 0xe0\n\ts_load_dwordx2 %5, %6, 0xf0\n\ts_waitcnt lgkmcnt(0)"
                 : "=&s"(a), "=&s"(b), "=&s"(c), "=&s"(d), "=&s"(e), "=&s"(f) : "s"(__builtin_amdgcn_kernarg_segment_ptr()));
    SplitFirstRowsKA r;
    auto* o = reinterpret_cast<uint8_t*>(&r);
    __builtin_memcpy(o, &a, 64), __builtin_memcpy(o + 0x40, &b, 64), __builtin_memcpy(o + 0x80, &c, 16), __builtin_memcpy(o + 0xc0, &d, 32), __builtin_memcpy(o + 0xe0, &e, 16), __builtin_memcpy(o + 0xf0, &f, 8);
    return r;
#endif
}
__device__ __forceinline__ float sum12(const float* q) { float v = 0.f; UN for (uint32_t b = 0; b < 12u; ++b) v += q[b]; return v; }
__device__ __forceinline__ void first_walk(const SplitFirstRowsKA& ka) {
    const SplitFirstRowsKA a = first_args(ka);
    __shared__ float part[kFirstRows * kFirstPart];
    const uint32_t g = q8s::uniform(blockIdx.x), tid = threadIdx.x, p = VJ_HY_WALK_P == 1u ? 0u : q8s::uniform(tid / 192u);
    const uint32_t e0 = a.s[0].wg_end, e1 = a.s[1].wg_end, k = a.rows;
    const bool in1 = g >= e0, in2 = g >= e1;
    const uint32_t si = in2 ? 2u : in1 ? 1u : 0u;
    const auto of = [&](auto x, auto y, auto z) { return in2 ? z : in1 ? y : x; };                  // field by field, from registers: a copied struct went to scratch
    Q8Seg s;
    s.w = of(a.s[0].w, a.s[1].w, a.s[2].w), s.x = a.s[0].x, s.y = of(a.s[0].y, a.s[1].y, a.s[2].y);  // the planner merges only launches with one x for all
    s.rows = of(a.s[0].rows, a.s[1].rows, a.s[2].rows), s.wg_end = of(e0, e1, a.s[2].wg_end), s.q = of(a.s[0].q, a.s[1].q, a.s[2].q);
    s.rem = of(a.s[0].rem, a.s[1].rem, a.s[2].rem), s.shape = of(a.s[0].shape, a.s[1].shape, a.s[2].shape);
    const uint32_t mode = (s.shape >> 16) & 255u, fmt = s.shape >> 24, wg0 = si == 0u ? 0u : si == 1u ? e0 : e1;
    Q8Span u = q8_units(g - wg0, s.q, s.rem, mode);
    if (si < 2u && u.first + u.n > s.rows) u.n = s.rows - u.first;                                  // groups of 1 or 2 blocks of 8 rows; the last one may hold one
    // one number, one scalar compare: 1 to 20 matrix rows a group, 1 to kFirstRows token rows, groups of the segment only
    uint32_t bad = (a.abi ^ kQ8Abi) | (a.nseg ^ 3u) | ((s.shape & 0xffffu) ^ (12u | 1u << 8)) | uint32_t(u.n - 1u >= 20u) | uint32_t(u.first >= s.rows * (mode == kQ8SwiGlu ? 2u : 1u)) | uint32_t(k - 1u >= kFirstRows) | uint32_t(g >= s.wg_end) | fmt >> 1;
#ifndef HY41_EMU
    asm volatile("v_readfirstlane_b32 %0, %1" : "=s"(bad) : "v"(bad));
#endif
    if (bad != 0u) return;
    const uint32_t m0 = p * VJ_HY_WALK_N, last = k - 1u, m = m0 < last ? m0 : last;                // first token row of this part
    walk<VJ_HY_WALK_N, 12u, kFirstPart>(s.x + uint64_t(m) * a.x_step, a.x_step, last - m, s.w + uint64_t(u.first) * dense_unit_bytes(12u, fmt), u.n, fmt, tid - p * 192u, part + m0 * kFirstPart);
    __syncthreads();
    const uint32_t r = tid / kFirstLanes, t = tid - r * kFirstLanes;                                // these lanes finish token row r
    if (r >= k) return;
    const bool glu = mode == kQ8SwiGlu;
    const uint32_t outs = glu ? u.n >> 1 : u.n, row0 = glu ? u.first >> 1 : u.first;
    const float* q = part + r * kFirstPart;                                                    // sums of matrix row i from q[i * 12] on
    if (t < outs && row0 + t < s.rows) {
        float v = sum12(q + t * (glu ? 24u : 12u));
        if (glu) v = v / (1.f + expf1(-v)) * sum12(q + t * 24u + 12u);
        gp<float>(s.y + uint64_t(r) * of(a.y_step[0], a.y_step[1], a.y_step[2]))[row0 + t] = v;
    }
    if (si > 1u || t >= u.n / kSplitBlockRows * kSplitBlockCells) return;                           // the sending part of vj_hy41_split_first.hip
    const uint32_t block = t / kSplitBlockCells, c = t - block * kSplitBlockCells, i = block * kSplitBlockRows + c * 3u;
    const uint32_t t01 = a.tag[0] | uint32_t(a.tag[1]) << 16, t23 = a.tag[2] | uint32_t(a.tag[3]) << 16, two = r < 2u ? t01 : t23, tag = r & 1u ? two >> 16 : two & 0xffffu;
    const U4 cell = make_cell(sum12(q + i * 12u), sum12(q + (i + 1u) * 12u), c == 2u ? 0.f : sum12(q + (i + 2u) * 12u), tag);
    const uint32_t first = (si ? a.s[0].rows : 0u) + (g - wg0) * s.q;
    const uint64_t at = uint64_t(r) * a.tx_step + uint64_t((first / kSplitBlockRows + block) * kSplitBlockCells + c) * sizeof(Cell);
    put_cell(a.tx[0] + at, cell);
    put_cell(a.tx[1] + at, cell);
}
}  // namespace
extern "C" __global__ __launch_bounds__(VJ_HY_WALK_P * 192, 1) __attribute__((amdgpu_num_vgpr(VJ_HY_VGPR))) void VJ_HY_NAME(SplitFirstRowsKA a) { first_walk(a); }
