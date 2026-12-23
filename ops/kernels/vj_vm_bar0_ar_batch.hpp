// SPDX-License-Identifier: AGPL-3.0-only
// DeepSeek-H: batched multi-workgroup push-only AllReduce over peer BAR0 mappings.
//
// WHY THIS EXISTS
// The Hy4 M = 1 decode path runs two BAR0 AllReduces per layer (after attn_output and after the FFN
// output) -- 84 per token at 42 layers. Both are tile-pipelined single-token AllReduces over
// vmar::ArTileDesc (vj_vm_ar.hpp): `rows` contiguous FP32 rows are packed 2-per-u32 onto a FP16 wire,
// pushed into slot [me] of every peer's receive buffer, flagged per tile, then reduced in card order.
//
// For a speculative verify of M tokens the same 84 AllReduces must each carry M x rows values. Doing
// that as M sequential per-token AllReduces repeats, M times, everything that is latency and not
// bandwidth:
//   * M x the flag stores and M x the (bounded GLC poll) waits,
//   * M x the system-scope release fence,
//   * M x the threadfence + s_waitcnt drain before each flag,
// while the payload only grows linearly -- the part that a wide vector store handles for free.
//
// This kernel keeps the M = 1 wire protocol EXACTLY (same epoch/bank scheme, same peer receive
// buffers, same 64-tile flag layout, same card-order FP32 reduction) and only changes the payload
// shape: one tile covers all M tokens, so a launch has the same number of tiles, the same number of
// flags and the same single release fence per tile as the M = 1 AllReduce. Each lane then moves one
// 8-row group (16 B FP16 wire / 32 B FP32 wire) instead of a single element, so the payload per lane
// is 8x or 4x wider.
//
// Numerics: the reduction is `((v_card0 + v_card1) + v_card2)` of the same FP16-wire values as
// vmar::ar_reduce_elem, in the same card order, so a batch row is bit-identical to the M = 1 row it
// replaces. The Q8 tail reuses vj_hy4_post_straight.hip's quant() formula verbatim; because a lane
// owns 8 consecutive rows the 32-row block max is a 4-lane butterfly (ds_swizzle xor 1, xor 2)
// instead of a 32-lane one -- max is exact and commutative, so the scale and every code are the same.
#pragma once

#include <cstddef>
#include <cstdint>

#include "ops/kernels/vj_vm_ar.hpp"  // kPeerFlagU32Stride, kMaxCards, ar_f16_to_f32 (host + device)

#if defined(__HIPCC__) || defined(__HIP__)
#define VJ_AB_HD __host__ __device__ __forceinline__
#else
#define VJ_AB_HD inline
#endif

namespace vegajet::vmar {

constexpr uint32_t kArBatchMaxM = 8u;      // tokens per AllReduce (verify width B + 1 <= 8)
constexpr uint32_t kArBatchMaxCards = 4u;  // same peer count as ArTileDesc
constexpr uint32_t kArRowsPerGroup = 8u;   // rows one lane moves in one vector store
constexpr uint32_t kArMaxTilesFlag = 64u;  // flag array holds 64 isolated 16 B lines per sender

enum ArWire : uint32_t {
    kArWireF32 = 0u,  // FP32 wire: 4 B/row, one lane stores 2 x 16 B per 8-row group
    kArWireF16 = 1u,  // FP16 wire: 2 B/row, one lane stores 1 x 16 B per 8-row group (the M = 1 wire)
};

// Receive-buffer layout, in rows, for (bank, card c, token m):
//   bank * n * M * row_stride + c * (M * row_stride) + m * row_stride
// i.e. card-major, then token, then row -- the M = 1 layout with each card's single token slot
// widened to M token slots. ArBatchDesc is a strict superset of ArTileDesc's fields plus the batch
// triples, so a host that already builds an ArTileDesc only has to fill M / part_st / out_st /
// q8_rows / q8_st / s8_st / wire (and keep its buffers zeroed).
struct alignas(16) ArBatchDesc {
    uint64_t partial;   // this card's FP32 partials, token m at partial + m * part_st
    uint64_t out;       // reduced FP32 rows [m][rows], token m at out + m * out_st
    uint64_t peer_rx[kArBatchMaxCards];    // card c's receive buffer as mapped on this card
    uint64_t peer_flag[kArBatchMaxCards];  // card c's flag array as mapped on this card
    uint64_t rx;        // this card's receive buffer
    uint64_t flag;      // this card's flag array
    uint64_t q8;        // optional [m][q8_rows] int8; 0 = no quantized tail
    uint64_t s8;        // optional [m][q8_rows/32] FP32 scales
    uint32_t me, n, rows, tile_rows, epoch;
    // batch fields
    uint32_t M;          // tokens in this AllReduce, 1..kArBatchMaxM
    uint32_t part_st;    // per-token byte stride of `partial`
    uint32_t out_st;     // per-token byte stride of `out`
    uint32_t row_stride; // rows per (card, token) slot in the receive buffer, >= rows, % 8 == 0
    uint32_t q8_rows;    // leading rows whose reduced value is quantized (multiple of tile_rows)
    uint32_t q8_st, s8_st;
    uint32_t wire;       // ArWire
    uint32_t splits;     // workgroups pushing one tile (1..8); the last arrival owns the flags and the reduce
    uint64_t counters;   // u32[tiles] scratch, must be 0; self-resetting via atomicInc (splits > 1 only)
    uint32_t reserved[4];
};
static_assert(sizeof(ArBatchDesc) % 16 == 0, "ArBatchDesc ABI");
static_assert(offsetof(ArBatchDesc, me) == 112, "ArBatchDesc: ArTileDesc prefix + q8/s8 tail");
static_assert(sizeof(ArBatchDesc) == 192, "ArBatchDesc is exactly 192 B");

template <class D>
VJ_AB_HD uint32_t ar_batch_tiles(const D& d) {
    return (d.rows + d.tile_rows - 1u) / d.tile_rows;
}
// Rows actually covered by tile t (the last tile may be short).
template <class D>
VJ_AB_HD uint32_t ar_batch_tile_rows(const D& d, uint32_t t) {
    const uint32_t r0 = t * d.tile_rows;
    const uint32_t rest = d.rows - r0;
    return rest < d.tile_rows ? rest : d.tile_rows;
}
// The four helpers below are templated on the descriptor type so a kernel can pass the constant-memory
// (address_space(4)) reference it reads its kernarg through, instead of forcing a 192 B generic-address-space copy
// (which is what pushed an earlier build to private_segment_fixed_size = 208 and would put a 4-field descriptor in
// scratch). Host callers pass ArBatchDesc and deduce D = ArBatchDesc.
// Byte offset of (card, token, row) inside a receive buffer.
template <class D>
VJ_AB_HD uint64_t ar_batch_slot(const D& d, uint32_t c, uint32_t m, uint32_t r) {
    const uint64_t bank = uint64_t(d.epoch & 1u) * d.n * d.M * d.row_stride;
    return (bank + uint64_t(c) * d.M * d.row_stride + uint64_t(m) * d.row_stride + r) *
           (d.wire == kArWireF16 ? 2u : 4u);
}
// Byte offset of element r of token m in the FP32 partial / output.
VJ_AB_HD uint64_t ar_batch_elem(uint64_t base, uint32_t st, uint32_t m, uint32_t r) {
    return base + uint64_t(m) * st + uint64_t(r) * 4u;
}
// Flag word for (sender, tile): the M = 1 layout, so one flag covers all M tokens of the tile. No descriptor field
// is involved (the stride is the wire's own kPeerFlagU32Stride), so d is accepted only for symmetry with the other
// index helpers.
template <class D>
VJ_AB_HD uint64_t ar_batch_flag(const D& /*d*/, uint32_t sender, uint32_t t) {
    return uint64_t(sender) * kPeerFlagU32Stride + uint64_t(t & 63u) * 16u;
}
// A descriptor is dispatchable if the shape is inside every kernel assumption.
template <class D>
VJ_AB_HD bool ar_batch_fits(const D& d) {
    return d.M >= 1u && d.M <= kArBatchMaxM && d.n >= 2u && d.n <= kArBatchMaxCards && d.rows >= 1u &&
           d.tile_rows >= kArRowsPerGroup && (d.tile_rows % kArRowsPerGroup) == 0u && (d.rows % kArRowsPerGroup) == 0u &&
           d.row_stride >= d.rows && (d.row_stride % kArRowsPerGroup) == 0u && ar_batch_tiles(d) <= kArMaxTilesFlag &&
           d.wire <= kArWireF16 && (d.q8 == 0u) == (d.s8 == 0u) && (d.q8_rows == 0u || (d.q8_rows % d.tile_rows) == 0u) &&
           d.q8_rows <= d.rows && d.splits >= 1u && d.splits <= 8u && (d.part_st % 32u) == 0u &&
           (d.out_st % 32u) == 0u && (d.s8_st % 4u) == 0u;
}

}  // namespace vegajet::vmar
