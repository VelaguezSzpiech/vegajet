// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hy41_ordered_split_step.hpp"
namespace vegajet::hy41 {
constexpr uint64_t kQuadBytes=uint64_t(kMaxHeads)*kWindow*sizeof(float)+uint64_t(kWindow)*kKvRank*2;
static_assert(kWindow==512 && kKvRank==512 && kKvRow==576 && kWindowRing==1024);
// Validate the real rank-local plain slot first. Scratch must be a dedicated
// allocation, not another subspan of a slab. Emit two barriered launches.
template<class Contains>
bool quad_pair(const Launch& x,unsigned rank,uint64_t scratch,uint64_t capacity,
               Contains contains,Launch (&out)[2]) {
    if(!x.what || std::strcmp(x.what,"attend") || x.layer>=kLayers || is_sparse(x.layer) ||
       !scratch || (scratch&7) || capacity<kQuadBytes || scratch>UINT64_MAX-kQuadBytes ||
       rank>=kCards || !contains(rank,scratch,kQuadBytes)) return false;
    Launch pair[2]{};
    if(ordered_pair(x,scratch,capacity,pair)!=2) return false;
    const auto checked=[&](unsigned c,uint64_t p,uint64_t n){
        if(p!=scratch && p<scratch+kQuadBytes && scratch<p+n) return false;
        return contains(c,p,n);
    };
    if(!ordered_pair_check(rank,pair,2,scratch,capacity,checked)) return false;
    SliceKA b{}; std::memcpy(&b,pair[0].ka,sizeof b);
    if(b.a.sparse || b.a.sel || b.n!=kWindow || b.a.pos+1!=b.first+kWindow ||
       pair[0].gx!=32*b.a.nh || pair[1].gx!=2*b.a.nh) return false;
    pair[0].kernel="vj_hy41_quad_scores";
    pair[1].kernel="vj_hy41_quad_values";
    out[0]=pair[0]; out[1]=pair[1];
    return true;
}
} // namespace vegajet::hy41
