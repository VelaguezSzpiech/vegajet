// SPDX-License-Identifier: AGPL-3.0-only
// Positions from kTopPositions (2048) on, sparse layers. The steps below 2048 do not change by a bit.
//   home    fp16 tiles of positions 0..2047, the cache of the short steps, on every card
//   packed  one record per pool from pool 512 on, all four positions, on every card. The only lasting copy of these rows.
//   stage   two fp16 tiles: the q/k launch writes the fresh rows of a step here, at position pos % 4 of the first row onward
//   region  one per token row, fp16 tiles: the 511 chosen pools in the order of the merge (the same on every card), then the own pool, then room for the rows of a draft block
// Order: q/k -> pack -> (index store, scan, merge to global pools) -> gather -> attention core on the region as if the position were
// 2044 + pos % 4 with the whole cache in use. So the core, its merged forms and the draft attention are the launches of the short steps.
// Every row, the newest too, is read as it was packed: a row computed as a draft and the same row computed alone give the same bits,
// and rows of refused drafts are simply packed again.
// Record: groups of 64 values a position share one fp16 scale (8 latent groups and the rotary one). top = 127, 31 or 15, value = q * scale.
//   kFar8: u32 q8[576]                        | fp16 scale[9][4]      2376 bytes
//   kFar6: u16 low[512], u8 high[512], u32 q8[64] | fp16 scale[9][4]  1864 bytes      q + 32 in 6 bits: four low nibbles a value, two high bits a value
//   kFar5: u16 low[512], u8 high[256], u32 q8[64] | fp16 scale[9][4]  1608 bytes      q + 16 in 5 bits: four low nibbles a value, one high bit a value, two values a byte
#pragma once
#include "core/hy41_attn_layout.hpp"
#include "core/hy41_layout.hpp"
#include <stdint.h>
namespace vegajet::hy41::far {
enum Format : uint32_t { kFar8 = 0, kFar6 = 1, kFar5 = 2 };
constexpr uint32_t kFirstPool = kTopPositions / kPool, kGroups = 9, kRowsMax = 4, kStageTiles = 2, kRoomPools = 3;
constexpr uint32_t kRegionTiles = kTopPools + kRoomPools;                      // 515, the widest pool list of a draft block
constexpr uint64_t kTileBytes = uint64_t(kKvRow) * kPool * 2u, kRegionBytes = kRegionTiles * kTileBytes, kStageBytes = kStageTiles * kTileBytes;
constexpr uint32_t kScaleBytes = kGroups * kPool * 2u;
HY41_HD constexpr uint32_t rotary_at(uint32_t f) { return f == kFar8 ? kKvRank * 4u : f == kFar6 ? kKvRank * 3u : kKvRank * 5u / 2u; }
HY41_HD constexpr uint32_t body(uint32_t f) { return f == kFar8 ? kKvRow * 4u : rotary_at(f) + kRot * 4u; }
HY41_HD constexpr uint32_t record(uint32_t f) { return body(f) + kScaleBytes; }
static_assert(record(kFar8) == 2376 && record(kFar6) == 1864 && record(kFar5) == 1608);
HY41_HD constexpr uint32_t pools(uint32_t context) { const uint32_t n = (context + kPool - 1u) / kPool; return n > kFirstPool ? n - kFirstPool : 0u; }
HY41_HD constexpr uint64_t packed_bytes(uint32_t context, uint32_t f) { return uint64_t(pools(context)) * record(f); }
HY41_HD constexpr bool is_far(uint32_t pos) { return pos >= kTopPositions; }
HY41_HD constexpr uint32_t near_pos(uint32_t pos) { return kTopPositions - kPool + pos % kPool; }      // what the core is told
HY41_HD constexpr uint32_t near_anchor(uint32_t anchor) { return near_pos(anchor - 1u) + 1u; }          // of a draft block behind the row anchor - 1
// Fresh rows of positions pos .. pos + rows - 1: group g packs those of pool pos / 4 + g. Other rows of the record stay as they are.
// row: how many rows of this pass come before pos (the stage starts with the pool of the first one). Two groups; one without rows does nothing.
struct PackKA { uint64_t stage, packed; uint32_t pos, rows, format, row; };
static_assert(sizeof(PackKA) == 32);
HY41_HD constexpr uint32_t pack_groups(uint32_t pos, uint32_t rows) { return (pos % kPool + rows + kPool - 1u) / kPool; }
// sel: u32[512] global pools, the own one last. 64 groups of 256, eight pools each.
struct GatherKA { uint64_t home, packed, sel, region; uint32_t format, pools; };             // pools: records of the packed cache
static_assert(sizeof(GatherKA) == 40);
constexpr uint32_t kGatherGroups = 64;
// One group per row and head. All destinations are the original stripe scan scratch buffers.
struct QueryRow { uint64_t x, qa, rope, tmp; };
struct QueryKA { uint64_t proj, norm, qb; QueryRow row[kRowsMax]; };
static_assert(sizeof(QueryKA) == 152);
// Raw index rows of all rows of a pass and, when one of them completes a pool, its key and screen on the cards that hold the pool. One group for the pass:
// the row that completes a pool needs the raw rows of the ones before it. reset: u32[nsync] set to zero, one per row, or 0.
struct StoreKA { uint64_t ik[kRowsMax], pool_rope[kRowsMax], reset[kRowsMax], k_norm, value, gate, ape, c_norm, raw, keys, screen; uint32_t pos, rows, card, nsync; };
static_assert(sizeof(StoreKA) == 176);
HY41_HD constexpr bool holds_key(uint32_t pos, uint32_t card) { const uint32_t o = cache_owner(pos); return o == kCards || o == card; }
}  // namespace vegajet::hy41::far
