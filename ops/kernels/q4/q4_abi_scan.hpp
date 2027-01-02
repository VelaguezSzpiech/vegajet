// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/q4/q4_abi.hpp"
namespace vegajet::q4 {
// Retain the full 32-bit dispatch tag. The stock layout packs two 16-bit
// IDs below it; the opt-in long ABI uses two independent tagged cells.
constexpr uint32_t kScanIdsPerCell = kQsaMaxBlocks > 65536u ? 1u : 2u;
constexpr uint32_t kScanCells = kIdxMaxBlocks / kScanIdsPerCell;
static_assert(kScanIdsPerCell * kScanCells == kIdxMaxBlocks);
struct ScanShareKA {
    uint64_t positions;   // [M] u32
    uint64_t top_blocks;  // [M, 512] u32
    uint64_t tx[2];       // cells on the peers that need the selection, or 0
    uint64_t rx;          // own cells [32, kScanCells], or 0
    uint64_t status;      // u32, set when a wait takes too long
    uint32_t M, first, count, tag;  // rows first .. first + count - 1 were scanned here
    uint32_t blocks, pad; // selected blocks per row, even
};
}  // namespace vegajet::q4
