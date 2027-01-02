// SPDX-License-Identifier: AGPL-3.0-only
// Hy4.1 Flash, lane split, part B: this card's rows of router and routed_down (arguments: SplitFirstKA). The products are the kernel of
// vj_hy41_ffn_early with the same flags: the same row, the same order of sums, the same bits. Then each group sends its rows; nobody waits.
#define VJ_HY_FMTS 3
#define VJ_HY_NB 12
#define VJ_HY_WHOLE_GROUP
#ifdef VJ_SPLIT_ROWS          // core/hy41_split_rows_abi.hpp: several token rows, neighbouring groups read the same weights
#define VJ_HY_NAME vj_hy41_split_first2_rows
#define VJ_HY_ARGS vegajet::hy41::SplitFirstRowsKA
#define VJ_HY_GROUP (blockIdx.x / a.rows)
#define VJ_HY_MOVE(args, seg, si) const uint32_t vj_m = blockIdx.x % (args).rows; seg.x += uint64_t(vj_m) * (args).x_step; seg.y += uint64_t(vj_m) * (args).y_step[si]
#define VJ_HY_TAIL(args, segment, thread, lds) send_rows(args, segment, thread, lds)
#elif defined(VJ_SPLIT_LOG)
#ifdef VJ_SPLIT_SHARED
#define VJ_HY_NAME vj_hy41_split_first2_log
#else
#define VJ_HY_NAME vj_hy41_split_first_log
#endif
#define VJ_HY_ARGS vegajet::hy41::SplitFirstLogKA
#define VJ_HY_HEAD(args) const uint64_t vj_begin = now()          // kept in scalars and written at the end: a store here would cost vector registers
#define VJ_HY_TAIL(args, segment, thread, lds) send_rows(args, segment, thread, lds, vj_begin)
#else
#ifdef VJ_SPLIT_SHARED     // segment 2 is the shared gate/up product: its groups start behind the ones that send, and send nothing
#define VJ_HY_NAME vj_hy41_split_first2
#else
#define VJ_HY_NAME vj_hy41_split_first
#endif
#define VJ_HY_ARGS vegajet::hy41::SplitFirstKA
#define VJ_HY_TAIL(args, segment, thread, lds) send_rows(args, segment, thread, lds, blockIdx.x)
#endif
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "core/hy41_split_abi.hpp"
#ifdef VJ_SPLIT_ROWS
#include "core/hy41_split_rows_abi.hpp"
#endif
#include "ops/kernels/hy41/vj_hy41_cells.hiph"
namespace {
using namespace vegajet::hy41;
// lds: the partial sums of the group; row i of the group is the sum of its nb values from (i + 1) * nb on, added as in the product kernel.
__device__ __forceinline__ void send_rows(const SplitFirstKA& a, uint32_t si, uint32_t t, const float* lds, uint32_t group) {
#ifdef VJ_SPLIT_SHARED
    if (si > 1u) return;
#endif
    constexpr uint32_t nb = VJ_HY_NB;
    const uint32_t wg0 = si ? a.s[0].wg_end : 0u, q = si ? a.s[1].q : a.s[0].q, row0 = (group - wg0) * q;     // q rows a group, no rest
    if (t >= q / kSplitBlockRows * kSplitBlockCells) return;
    const uint32_t block = t / kSplitBlockCells, c = t - block * kSplitBlockCells, r = block * kSplitBlockRows + c * 3u;
    const auto value = [&](uint32_t i) {
        float v = 0.f;
#pragma unroll
        for (uint32_t b = 0u; b < nb; ++b) v += lds[(i + 1u) * nb + b];
        return v;
    };
    const U4 cell = make_cell(value(r), value(r + 1u), c == 2u ? 0.f : value(r + 2u), a.tag);
    const uint32_t first = (si ? a.s[0].rows : 0u) + row0;
    const uint64_t at = uint64_t((first / kSplitBlockRows + block) * kSplitBlockCells + c) * sizeof(Cell);
    put_cell(a.tx[0] + at, cell);
    put_cell(a.tx[1] + at, cell);
}
#ifdef VJ_SPLIT_ROWS
__device__ __forceinline__ void send_rows(const SplitFirstRowsKA& r, uint32_t si, uint32_t t, const float* lds) {
    send_rows(split_first_row(r, blockIdx.x % r.rows), si, t, lds, blockIdx.x / r.rows);
}
#endif
#ifdef VJ_SPLIT_LOG
__device__ __forceinline__ uint64_t now() {
#ifdef HY41_EMU
    return 1ull;
#else
    return __builtin_amdgcn_s_memrealtime();
#endif
}
__device__ __forceinline__ void send_rows(const SplitFirstLogKA& k, uint32_t si, uint32_t t, const float* lds, uint64_t begin) {
    send_rows(k.a, si, t, lds, blockIdx.x);
    if (t) return;
    auto* log = tp<uint64_t>(k.log) + blockIdx.x;
    log[0] = begin, log[kSplitRLogSent] = now();
}
#endif
}  // namespace
#include "ops/kernels/hy41/vj_hy41_q8_row1.hip"
