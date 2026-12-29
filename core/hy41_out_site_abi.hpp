// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hy41_ffn_abi.hpp"
namespace vegajet::hy41 {
struct OutSiteKA { SiteKA site; uint64_t w,x,counters; };
// The same for a q8s product of 3072 rows (48 groups of 64 rows): six groups make the three thirds of one site tile.
struct Q8sSiteKA { SiteKA site; uint64_t w,x,counters; uint32_t recs,pad; };
constexpr unsigned kQ8sSiteTile=6,kQ8sSiteGrid=kSiteGroups*kQ8sSiteTile;
static_assert(sizeof(Q8sSiteKA)==200 && kQ8sSiteGrid*64==kDim);
// Rows 64*tile .. +63 of group g: the six groups of a site tile follow each other.
#if defined(__HIP__) || defined(__CUDACC__)
__host__ __device__
#endif
inline unsigned q8s_site_rows(unsigned g) { const unsigned j=g%kQ8sSiteTile; return (j>>1)*16u+2u*(g/kQ8sSiteTile)+(j&1u); }
constexpr unsigned kOutSiteTile=16,kOutSiteGrid=kSiteGroups*kOutSiteTile;
static_assert(sizeof(OutSiteKA)==192 && kSiteThreads==128 && kOutSiteGrid*8==kCells);
}
