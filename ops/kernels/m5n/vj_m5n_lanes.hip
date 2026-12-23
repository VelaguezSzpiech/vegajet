// SPDX-License-Identifier: AGPL-3.0-only
// The launches of a step over several chats whose work depends on a row's chat or position. Each group calls the body of
// the one-chat kernel with arguments that make its row look like row b of a one-chat call: the caches start at the lane's
// first row and `pos` is the row's position minus b (modulo 2^32). The arithmetic is therefore that of the one-chat path.
#define VJ_GEMV_ROWS 2
#define VJ_STAGE1_LANES vj_m5n_stage1_lanes
#define VJ_ROUTER_TOPK(args, t) router_topk_wg(args, make_uint3(t, 0u, 0u))
#include "ops/kernels/m5n/vj_m5n_lanes_body.hiph"
#include "ops/kernels/m5n/vj_m5n_stage2_lanes.hiph"


#if defined(VJ_M5N_PART2) || defined(M5N_EMU)  // compiled as vj_m5n_lanes2.hip: one file would pass 64 KB of code
extern "C" __global__ __launch_bounds__(256, 6) void vj_m5n_stage2_lanes_m4(const Stage2LanesKA) { stage2_lanes<4u>(); }
extern "C" __global__ __launch_bounds__(256, 6) void vj_m5n_stage2_lanes_m8(const Stage2LanesKA) { stage2_lanes<8u>(); }
#endif
#ifndef VJ_M5N_PART2
extern "C" __global__ __launch_bounds__(256, 5) void vj_m5n_up_lat_fast_m8(const UpLatFastKA) { up_lat_fast<8u>(); }

extern "C" __global__ __launch_bounds__(64) void vj_m5n_idx_score_lanes(const IdxScoreLanesKA) {
    const auto* k = VJ_KERNARG(IdxScoreLanesKA);
    m5n::IdxScoreArgs a = *(const m5n::IdxScoreArgs*)&k->a;
    const RowAt r = row_at(*(const LaneRows*)&k->rows, blockIdx.x);
    a.ikey += size_t(r.lane) * k->rows.lane_rows * m5n::kIkeyRow;
    a.pos = r.pos - blockIdx.x;
    idx_score_wg(a, make_uint3(blockIdx.x, blockIdx.y, 0u));
}
extern "C" __global__ __launch_bounds__(256) void vj_m5n_idx_select_lanes(const IdxSelectLanesKA) {
    const auto* k = VJ_KERNARG(IdxSelectLanesKA);
    m5n::IdxSelectArgs a = *(const m5n::IdxSelectArgs*)&k->a;
    a.pos = row_at(*(const LaneRows*)&k->rows, blockIdx.x).pos - blockIdx.x;
    idx_select_wg(a, make_uint3(blockIdx.x, 0u, 0u));
}
static_assert(kLaneChunkLds == kChunkPartial * 4u);
extern "C" __global__ __launch_bounds__(256, 5) void vj_m5n_attn_chunk_lanes(const AttnChunkLanesKA) {
    extern __shared__ __attribute__((aligned(16))) uint8_t lds[];  // kLaneChunkLds bytes
    const auto* k = VJ_KERNARG(AttnChunkLanesKA);
    m5n::AttnChunkArgs a = *(const m5n::AttnChunkArgs*)&k->a;
    const RowAt r = row_at(*(const LaneRows*)&k->rows, blockIdx.x);
    a.kv += size_t(r.lane) * k->rows.lane_rows * m5n::kKvRow;
    a.pos = r.pos - blockIdx.x;
    attn_chunk_wg<false, 3u>(a, make_uint3(blockIdx.x, blockIdx.y, 0u), reinterpret_cast<float*>(lds));
}
extern "C" __global__ __launch_bounds__(256) void vj_m5n_attn_merge_lanes(const AttnMergeLanesKA) {  // grid (nh, M)
    const auto* k = VJ_KERNARG(AttnMergeLanesKA);
    AttnMergeQ8KA a = *(const AttnMergeQ8KA*)&k->a;
    a.a.pos = row_at(*(const LaneRows*)&k->rows, blockIdx.y).pos - blockIdx.y;
    attn_merge_wg(a.a, make_uint3(blockIdx.x, blockIdx.y, 0u));
    const size_t at = (size_t(blockIdx.y) * a.a.nh + blockIdx.x) * m5n::kHeadDim + threadIdx.x;
    fastm::store_q8_lane(a.a.out[at], a.xq + at, (threadIdx.x & 31u) == 0u ? a.xd + (at >> 5) : nullptr);
}
#endif
