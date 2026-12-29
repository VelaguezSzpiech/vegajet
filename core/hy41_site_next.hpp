// SPDX-License-Identifier: AGPL-3.0-only
// A mixing site and the product that reads its output in one launch (ops/kernels/vj_hy41_site_next.hip). The groups 0..11 are the site, the others the product:
// they hold their weights in registers before the site has written the input, and wait for the line `ready` on their own card.
#pragma once
#include "core/hy41_ffn_abi.hpp"
#include "core/hy41_lin.hpp"
namespace vegajet::hy41 {
constexpr uint32_t kReadyWords = 16;                              // u32 each, one per wave that writes the input; all in one 64-byte line
constexpr uint64_t kReadyAt = (kSiteSyncBytes + 63u) & ~63ull;    // behind the sums of the groups: site.sync needs kReadyAt + 64 bytes, on a 64-byte grid
constexpr uint64_t kSiteSyncAlloc = kReadyAt + 64u;               // what an arm must allocate for site.sync
struct SiteIn4KA {                                                // LinInKA without what the site knows already: x is site.s.out
    SiteKA site;
    uint64_t w[4], y[4];
    uint8_t end[4]; uint32_t nseg;                                // end[i]: groups of the product up to segment i
    uint64_t d, qd;
};
static_assert(sizeof(SiteIn4KA) == 256);
}  // namespace vegajet::hy41
