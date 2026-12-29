// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ops/kernels/q4/q4_abi.hpp"
namespace vegajet::q4 {
constexpr uint32_t kScanCells = 256u;  // u64 cells per row, two block numbers each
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
