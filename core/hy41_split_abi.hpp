// SPDX-License-Identifier: AGPL-3.0-only
// Lane split, part A: attn_q_a, attn_kv_a_mqa and indexer.attn_k are read once over the three cards instead of once per card.
// The three matrices form a stack of tiles of 64 rows (q8s layout, 48 records a tile): q_a 0..15, kv_a 16..24, index_k 25..26. Each card computes
// its tiles in the launch that also reads its share of attn_gate and pushes them as cells into the split area of both peers. No group waits
// there. The NEXT launch (vj_hy41_split_norm) collects them and does the work of vj_hy41_query_norm. Rows are computed exactly as before.
#pragma once
#include "core/hy41_step_abi.hpp"
#include "ops/kernels/hy41/vj_hy41_q8_abi.hpp"
#include <cstddef>

namespace vegajet::hy41 {
constexpr uint32_t kSplitTileRows = 64u, kSplitTileCells = 22u;     // 64 values = 21 cells of three and one with a single value
constexpr uint32_t kSplitQa = kQRank / kSplitTileRows, kSplitKv = kKvRow / kSplitTileRows, kSplitIk = kIdxDim / kSplitTileRows;
HY41_HD constexpr uint32_t split_tiles(uint32_t l) { return kSplitQa + kSplitKv + (is_sparse(l) ? kSplitIk : 0u); }
// Uneven on purpose: with whole heads per card the shares even out the time of the attention half (from core trace1, proofs/hy41_split_q).
HY41_HD constexpr Range split_range(uint32_t l, uint32_t card) {
    if (is_sparse(l)) return card == 0u ? Range{0u, 7u} : card == 1u ? Range{7u, 6u} : Range{13u, 14u};
    return card == 0u ? Range{0u, 4u} : card == 1u ? Range{4u, 10u} : Range{14u, 11u};
}
constexpr uint32_t kSplitMaxTiles = 14u;
static_assert(split_range(0, 2).end() == split_tiles(0) && split_range(2, 2).end() == split_tiles(2));
static_assert(split_range(0, 0).count <= kSplitMaxTiles && split_range(0, 2).count <= kSplitMaxTiles && split_range(2, 2).count <= kSplitMaxTiles);

// Split area of a card's inbox, behind the page with the status word: [layer & 1][from card][cells]. Two layers never share a half, and a card
// can only send the next half after it has passed two exchanges that need this card, so nothing is overwritten before it has been taken.
constexpr uint64_t kSplitAt = kInboxBytes + 4096u, kSplitBox = uint64_t(kSplitMaxTiles) * kSplitTileCells * sizeof(Cell);
constexpr uint64_t kSplitAreaBytes = 2ull * kCards * kSplitBox, kSplitInboxBytes = kSplitAt + ((kSplitAreaBytes + 4095u) & ~4095ull);
HY41_HD constexpr uint64_t split_box(uint32_t l, uint32_t from) { return kSplitAt + ((l & 1u) * kCards + from) * kSplitBox; }

// Groups 0..tiles-1: tiles first..first+tiles-1 of the stack; then gate_tiles groups of the gate. 256 threads. All weights in q8s order.
struct alignas(8) SplitInKA {
    uint64_t x;
    uint64_t w[4], y[4];                  // q_a, kv_a, index_k (whole matrices and vectors), gate (this card's share)
    uint64_t tx[2];                       // this card's box on the lower and on the higher peer
    uint32_t first, tiles, gate_tiles, tag;
};
static_assert(sizeof(SplitInKA) == 104);
struct SplitNormKA {
    QueryNormKA q;                        // qa, kv: the own tiles are read there, the others come as cells
    uint64_t ik;                          // sparse layers: the whole index_k vector is written here (own tiles are there already)
    uint64_t rx[2], status;               // boxes of the lower and the higher peer
    uint32_t card, tag;
    uint32_t begin[kCards], count[kCards];   // tiles of each card
};
static_assert(sizeof(QueryNormKA) == 64 && sizeof(SplitNormKA) == 128);
// Measuring copies of both kernels (arm form @log): the same work, and times of the card's 25 MHz clock into 64 u64 per layer:
// [g] tile g begins, [14+g] tile g sent; [32] split_norm begins, [33] all cells there, [34+i] the last cell of incoming tile i is there.
struct SplitInLogKA { SplitInKA a; uint64_t log; };
struct SplitNormLogKA { SplitNormKA a; uint64_t log; };
constexpr uint32_t kSplitLogWords = 64u, kSplitLogSent = 14u, kSplitLogNorm = 32u;
constexpr uint64_t kSplitLogBytes = uint64_t(kLayers) * kSplitLogWords * 8u;
static_assert(2u * kSplitMaxTiles + kSplitLogNorm + 2u <= kSplitLogWords);
constexpr uint32_t kSplitNormThreads = 1024u;
static_assert(2u * kSplitMaxTiles * kSplitTileCells <= kSplitNormThreads);   // one thread takes one cell

// Part B (split_r): router and routed_down are read once over the three cards. Launch "first": this card's rows of both, every group sends its
// rows as cells. Launch "pick": one group collects 512 logits and 1536 values of u and chooses the 16 experts; the shared gate/up product runs
// beside it without a barrier. Rows are cut in blocks of 8: three cells, the last with two values. Message: router blocks, then u blocks.
constexpr uint32_t kSplitBlockRows = 8u, kSplitBlockCells = 3u, kSplitPickThreads = 512u;
HY41_HD constexpr Range split_router(uint32_t card) { return card == 0u ? Range{0u, 168u} : card == 1u ? Range{168u, 168u} : Range{336u, 176u}; }
HY41_HD constexpr Range split_u(uint32_t card) { return card == 2u ? Range{1040u, 496u} : Range{card * 520u, 520u}; }     // bytes even out the router rows
constexpr uint32_t kSplitRMaxCells = (176u + 520u) / kSplitBlockRows * kSplitBlockCells;
constexpr uint64_t kSplitRBox = kSplitRMaxCells * sizeof(Cell);
constexpr uint64_t kSplitRAt = kSplitAt + kSplitAreaBytes;                 // behind the area of part A
constexpr uint64_t kSplitAllBytes = kSplitRAt + ((2ull * kCards * kSplitRBox + 4095u) & ~4095ull);
HY41_HD constexpr uint64_t split_r_box(uint32_t l, uint32_t from) { return kSplitRAt + ((l & 1u) * kCards + from) * kSplitRBox; }
HY41_HD constexpr uint32_t split_r_cells(uint32_t card) { return (split_router(card).count + split_u(card).count) / kSplitBlockRows * kSplitBlockCells; }
static_assert(split_router(2).end() == kExperts && split_u(2).end() == kLatent);
static_assert(split_r_cells(0) <= kSplitRMaxCells && split_r_cells(1) <= kSplitRMaxCells && split_r_cells(2) <= kSplitRMaxCells);
static_assert(split_r_cells(0) + split_r_cells(1) <= 2u * kSplitPickThreads && split_r_cells(1) + split_r_cells(2) <= 2u * kSplitPickThreads && split_r_cells(0) + split_r_cells(2) <= 2u * kSplitPickThreads);   // a lane takes one or two

// The first 200 bytes are a Q8Args: segment 0 router rows, segment 1 routed_down rows; q = 8 rows a group, rem = 0.
struct alignas(8) SplitFirstKA {
    Q8Seg s[4];                                      // s[2], s[3] unused: zero
    uint32_t nseg, abi;
    uint64_t tx[2];
    uint32_t tag, pad;
#ifdef __HIPCC__
    __host__ __device__
#endif
    operator Q8Args() const { Q8Args q; __builtin_memcpy(&q, this, sizeof q); return q; }
};
static_assert(sizeof(SplitFirstKA) == 224 && offsetof(SplitFirstKA, nseg) == offsetof(Q8Args, nseg) && offsetof(SplitFirstKA, tx) == sizeof(Q8Args));
struct SplitPickKA {
    uint64_t logits, u;                              // whole vectors; this card's rows are there already, u is completed here
    uint64_t rx[2], status, bias, ids, w, slots, gate, up, down;
    uint32_t gate_stride, up_stride, down_stride;
    float scale;
    uint32_t card, tag;
};
static_assert(sizeof(SplitPickKA) == 120);
// Measuring copies (@log), the same work, 25 MHz clock into kSplitRLogWords u64 per layer: [g] group g of the first launch (or of vj_hy41_ffn_early) begins,
// [320+g] it has sent / ends; [640] pick (or today's choice) begins, [641] all cells there, [642] pick (choice) ends; [648+i] block i of the incoming ones is there (lower peer's blocks, then the higher one's).
struct alignas(8) SplitFirstLogKA {
    SplitFirstKA a; uint64_t log;
#ifdef __HIPCC__
    __host__ __device__
#endif
    operator Q8Args() const { return a; }
};
struct SplitPickLogKA { SplitPickKA a; uint64_t log; };
constexpr uint32_t kSplitRLogWords = 832u, kSplitRLogSent = 320u, kSplitRLogPick = 640u, kSplitRLogSeen = 648u;
constexpr uint64_t kSplitRLogBytes = uint64_t(kLayers) * kSplitRLogWords * 8u;
static_assert(sizeof(SplitFirstLogKA) == 232 && sizeof(SplitPickLogKA) == 128 && offsetof(SplitFirstLogKA, log) == 224 && offsetof(SplitPickLogKA, log) == 120);
static_assert(kSplitRMaxCells / kSplitBlockCells <= kSplitRLogSent && kSplitRLogSeen + 2u * kSplitRMaxCells / kSplitBlockCells <= kSplitRLogWords);
}  // namespace vegajet::hy41
