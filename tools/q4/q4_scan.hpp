// SPDX-License-Identifier: AGPL-3.0-only
// VJ_Q4_SCAN_SPLIT: every card scans the index of some chats. The value is the share of card 1 in percent (1 = default). That card has no keys
// and values (VJ_Q4_KV_SPLIT) and would wait. It gets its own copy of the index: about 1.2 GB for 30 chats of 128K.
#pragma once
#include "ops/kernels/q4/q4_abi_scan.hpp"
#include <algorithm>
#include <cstdint>
#include <cstdlib>
namespace vegajet::q4 {
static_assert(kScanCells * 2u == kIdxMaxBlocks && kQsaMaxBlocks - 1u == UINT16_MAX);
inline uint32_t scan_split() {
    static const uint32_t v = [] { const char* e = std::getenv("VJ_Q4_SCAN_SPLIT"); const int p = e ? std::atoi(e) : 0; return p <= 0 ? 0u : p == 1 ? 47u : uint32_t(p > 100 ? 100 : p); }();
    return v;
}
struct ScanRows { uint32_t first, count; };
inline ScanRows scan_rows(uint32_t card, uint32_t M) {
    const char* now = std::getenv("VJ_Q4_SCAN_MID");  // another share for a test within one load
    const uint32_t mid = (M * (now ? std::min(100u, uint32_t(std::atoi(now))) : scan_split()) + 50u) / 100u, low = (M - mid) / 2u;
    return card == 0u ? ScanRows{0u, low} : card == 1u ? ScanRows{low, mid} : ScanRows{low + mid, M - low - mid};
}
}  // namespace vegajet::q4
