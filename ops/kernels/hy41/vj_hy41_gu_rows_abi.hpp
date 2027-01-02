// SPDX-License-Identifier: AGPL-3.0-only
// Expert gate/up with SwiGLU for k = 1..4 rows (verify step): launch arguments and share of the work. List of the distinct experts: DownList (vj_hy41_down_rows_abi.hpp).
//
// ENTRY: an expert with one or two of the rows it serves. Three or four rows make two entries (few experts do, and activations of four rows do not fit the registers).
// Pairs come first: entries 0 .. n4-1 rows 0,1 and n4 .. 2 n4-1 rows 2,3 of the experts with four rows, then rows 0,1 of the experts with three and two. Then the
// singles: row 2 of the experts with three rows, then the experts with one.
// TILE: 16 units (gate row | up row) of an entry, 32 an entry. One group per compute unit takes a run of whole tiles; its teams of three waves (12 superblocks,
// 16 lanes each, as in the one-row kernel) divide its units evenly by cost. Block sums stay in local memory, all lanes finish the tiles together:
// silu(gate) * up * weight of the expert in this row, 16 columns at a time split as vj_hy41_down_row1_* does it. The k-row down kernel reads exactly that.
#pragma once
#include "ops/kernels/hy41/vj_hy41_down_rows_abi.hpp"
namespace vegajet::hy41 {
constexpr uint32_t kGuRowsAbi = 0x47524f57u, kGrGroups = 60u, kGrTile = 16u, kGrTiles = kGuUnits / kGrTile;
#ifndef VJ_GR_TEAMS
#define VJ_GR_TEAMS 5
#endif
constexpr uint32_t kGrTeams = VJ_GR_TEAMS, kGrThreads = kGrTeams * 192u, kGrMaxRows = 48u;      // tile rows of a group: 48 x 16 x 12 sums = 36 KB
struct alignas(8) GuRowsKA {
    uint64_t w;      // packed units, expert e at e * stride
    uint64_t list;   // DownList
    uint64_t u;      // f32[k][u_step]
    uint64_t wt;     // f32[k][16]
    uint64_t x;      // u32[64][32][16], see DownRowsKA
    uint64_t boost;  // u32[64]; every launch sets or clears each bit of the rows it has
    uint32_t stride, u_step, rows, abi;
    float clamp; uint32_t pad;
};
static_assert(sizeof(GuRowsKA) == 72);
// Cost of a unit of a pair and of a single: decoding once, products per row.
constexpr uint32_t kGrPair = 3u, kGrOne = 2u;
struct GrPlan { uint32_t pairs, ones, cost; };                            // entries, cost of all tiles
VJ_HY_FN constexpr GrPlan gr_plan(uint32_t counts) {
    const uint32_t D = counts & 255u, n2 = (counts >> 8) & 255u, n3 = (counts >> 16) & 255u, n4 = counts >> 24;
    const uint32_t p = n2 + n4, s = n3 - n4 + D - n2;
    return {p, s, kGrTiles * (p * kGrPair + s * kGrOne)};
}
// First thing (tile or unit) whose cost begins at or after c, when `pairs` things of cost kGrPair come first.
VJ_HY_FN constexpr uint32_t gr_at(uint32_t pairs, uint32_t c) {
    const uint32_t e = pairs * kGrPair;
    return c <= e ? (c + kGrPair - 1u) / kGrPair : pairs + (c - e + kGrOne - 1u) / kGrOne;
}
VJ_HY_FN constexpr uint32_t gr_tile(const GrPlan& p, uint32_t group) { return gr_at(p.pairs * kGrTiles, p.cost * group / kGrGroups); }
// Place of an entry in the list, and by how many bits its places are shifted: byte 0 (and 1) after the shift are row << 4 | slot.
struct GrEntry { uint32_t at, shift; };
VJ_HY_FN constexpr GrEntry gr_entry(uint32_t counts, uint32_t i, uint32_t pairs) {
    const uint32_t n2 = (counts >> 8) & 255u, n3 = (counts >> 16) & 255u, n4 = counts >> 24;
    if (i < pairs) return i < n4 ? GrEntry{i, 0u} : i < 2u * n4 ? GrEntry{i - n4, 16u} : GrEntry{i - n4, 0u};
    const uint32_t s = i - pairs;
    return s < n3 - n4 ? GrEntry{n4 + s, 16u} : GrEntry{n2 + s - (n3 - n4), 0u};
}
}  // namespace vegajet::hy41
