// SPDX-License-Identifier: AGPL-3.0-only
// Arm switch engram3 in a pass over k = 2..4 rows: close, Engram rows, product, mixing and site of the layers 1, 11, 21, 31 in three launches instead of five.
//   vj_hy41_rkt_engram_rows      as before
//   vj_hy41_rows_q8s8s_kK        the product of vj_hy41_rows_q8s8_kK; its first kEn3SendGroups groups send this card's partials of all rows as lines (what the close did)
//   vj_hy41_site_engram_rows_x   vj_hy41_site_engram_x for k rows: grid x = the groups of a row that mix, y = rows. The product comes from this card's own memory.
// The product stays whole on every card: shared out, its cells would need the x8 link of card 1 for longer than the product takes there (decode3/work/NOTES.md).
#pragma once
#include "core/hy41_engram2_abi.hpp"
#include "core/hy41_line.hpp"
#include "ops/kernels/hy41/vj_hy41_rows_abi.hpp"
namespace vegajet::hy41 {
constexpr uint32_t kEn3SendGroups = 2u * kSiteRowsMax, kEn3SendWaves = 8u;      // group 2 r + h: waves h * 8 .. h * 8 + 7 of the columns of row r; idle for rows that are not there
static_assert(kEn3SendWaves * 2u == kCells / 64u);
struct RowsQ8sSendKA {
    RowsQ8sKA q;                 // wg_end counts the groups of the product alone
    uint64_t partial, tx[2];     // of row 0; both peers in card order, row r a box of cells further
    uint32_t tag, rows;
};
// Row r: partial, streams, post, out and the boxes as in site_row_args; sync kEn2SyncBytes further, the product kv_step bytes.
struct En3RowsKA { SiteKA s; uint64_t kv, kv_step, rows, kv_b, gate, scale, gamma; };
static_assert(sizeof(RowsQ8sSendKA) == 160 && sizeof(En3RowsKA) == sizeof(En3SiteKA) && offsetof(En3RowsKA, kv) == offsetof(En3SiteKA, box) && offsetof(En3RowsKA, kv_b) == offsetof(En3SiteKA, kv_b));
}  // namespace vegajet::hy41
