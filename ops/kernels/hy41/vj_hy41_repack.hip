// SPDX-License-Identifier: AGPL-3.0-only
// Experts of one card between the order of the file and the 64-row tiles of the decode engine (rule: vj_hy41_repack_abi.hpp). One wave = 64 rows, two blocks of 256 columns. No wait, no shared memory, no floating point.
// Always from the weights into scratch, then vj_hy41_repack_copy back to the same place.
#include <hip/hip_runtime.h>
#include "ops/kernels/hy41/vj_hy41_repack_abi.hpp"
using namespace vegajet::hy41::repack;
#define VJ_RP(name, groups, call) extern "C" __global__ __launch_bounds__(64, 1) void name(RepackKA a) { if (a.abi != kAbi || blockIdx.x >= groups(a.experts)) return; call(a, blockIdx.x, threadIdx.x); }
#define VJ_RG(G, U) VJ_RP(vj_hy41_repack_gu_##G##_##U, gu_groups, (gu_lane<G, U>))
VJ_RG(16, 16) VJ_RG(22, 22) VJ_RG(22, 18) VJ_RG(18, 18) VJ_RG(21, 21) VJ_RG(23, 23)
VJ_RP(vj_hy41_repack_down_18, down_groups, down_lane<18>)
VJ_RP(vj_hy41_repack_down_21, down_groups, down_lane<21>)
VJ_RP(vj_hy41_repack_down_23, down_groups, down_lane<23>)
extern "C" __global__ __launch_bounds__(64, 1) void vj_hy41_repack_q8(Q8KA a) { if (a.abi != kAbi || blockIdx.x >= q8_groups(a.rows, a.cols)) return; q8_lane(a, blockIdx.x, threadIdx.x); }
extern "C" __global__ __launch_bounds__(256, 1) void vj_hy41_repack_rows(RowsKA a) { if (a.abi != kAbi) return; rows_lane(a, blockIdx.x, threadIdx.x); }
extern "C" __global__ __launch_bounds__(256, 1) void vj_hy41_repack_widen(WidenKA a) { if (a.abi != kAbi) return; widen_lane(a, blockIdx.x, threadIdx.x); }
// 4 KiB a wave, 16 bytes a lane
extern "C" __global__ __launch_bounds__(256, 1) void vj_hy41_repack_copy(CopyBackKA a) {
    const uint64_t at = (uint64_t(blockIdx.x) * 256u + threadIdx.x) * 16u; if (at >= a.words * 4u) return;
    *reinterpret_cast<Quad*>(a.to + at) = *reinterpret_cast<const Quad*>(a.from + at);
}
// Lane j of wave k of a piece takes the words k * 64 + j, k * 64 + j + waves * 64, ...
extern "C" __global__ __launch_bounds__(64, 1) void vj_hy41_repack_hash(HashKA a) {
    if (a.abi != kAbi || blockIdx.x >= a.pieces * a.waves) return;
    const uint32_t piece = blockIdx.x / a.waves, words = uint32_t(a.stride / 4u), step = a.waves * 64u; const uint8_t* p = reinterpret_cast<const uint8_t*>(a.from + uint64_t(piece) * a.stride); uint32_t x = 0, y = 0;
    for (uint32_t i = blockIdx.x % a.waves * 64u + threadIdx.x; i < words; i += step) hash_word(x, y, r32(p + uint64_t(i) * 4u), i);
    uint32_t* q = reinterpret_cast<uint32_t*>(a.to) + (uint64_t(blockIdx.x) * 64u + threadIdx.x) * 2u; q[0] = x, q[1] = y;
}
