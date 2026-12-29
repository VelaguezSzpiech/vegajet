// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hy41_ordered_step.hpp"
#include "core/hy41_slice.hpp"
namespace vegajet::hy41 {
constexpr uint64_t kOrderedScratch = uint64_t(kMaxHeads)*kTopPositions*sizeof(float);
// Short contexts retain the one-launch ordered arm. Return zero on refusal.
// Barriers are required before each launch and before the following projection.
inline unsigned ordered_pair(Launch x, uint64_t tmp, uint64_t capacity, Launch (&pair)[2], bool pipe=false) {
    if (!ordered_step(x)) return 0;
    AttendKA a{}; std::memcpy(&a,x.ka,sizeof a);
    if (a.pos<256) { pair[0]=x; return 1; }
    const unsigned first=!a.sparse && a.pos>=kWindow ? a.pos+1-kWindow : 0;
    const unsigned n=a.sel ? kTopPositions-kPool+1+a.pos%kPool : a.pos+1-first;
    const uint64_t used=uint64_t(a.nh)*n*4;
    if (!tmp || (tmp&3) || capacity<used || used>UINT64_MAX-tmp) return 0;
    const SliceKA b{a,tmp,first,n,(n+63)/64,0};
    pair[0]={"vj_hy41_ordered_scores",a.nh*((n+15)/16),1,256,sizeof b,x.layer,x.what,{}};
    pair[1]={pipe && !a.sel?"vj_hy41_ordered_pipe":"vj_hy41_ordered_values",a.nh*2,1,256,sizeof b,x.layer,x.what,{}};
    for (auto& y:pair) std::memcpy(y.ka,&b,sizeof b);
    return 2;
}
// Check the exact lists before activation. Scratch must be the dedicated
// rank-local allocation, disjoint from all four inputs and the final output.
template<class Contains>
inline bool ordered_pair_check(unsigned rank, const Launch (&pair)[2], unsigned count,
                               uint64_t tmp, uint64_t capacity, Contains contains,
                               const uint32_t* pools=nullptr,unsigned npools=0,bool pipe=false) {
    const Launch& x=pair[0];
    if (!x.kernel || x.layer>=kLayers || rank>=kCards) return false;
    if (count==1) {
        if (std::strcmp(x.kernel,"vj_hy41_ordered") || x.bytes!=sizeof(AttendKA)) return false;
        AttendKA a{}; std::memcpy(&a,x.ka,sizeof a);
        return a.pos<256 && a.sparse==unsigned(is_sparse(x.layer)) &&
            ordered_check(rank,x.gx,x.gy,x.block,x.ka,x.bytes,contains,pools,npools);
    }
    if (count!=2 || x.bytes!=sizeof(SliceKA) || !pair[1].kernel) return false;
    SliceKA b{}; std::memcpy(&b,x.ka,sizeof b); const auto& a=b.a;
    if (!ordered_check(rank,a.nh,1,1024,&a,sizeof a,contains,pools,npools)) return false;
    Launch src{"vj_hy41_attend",a.nh,1,256,sizeof a,x.layer,x.what,{}},expected[2];
    std::memcpy(src.ka,&a,sizeof a);
    if (ordered_pair(src,tmp,capacity,expected,pipe)!=2) return false;
    for (unsigned i=0;i<2;++i) {
        const auto& p=pair[i]; const auto& e=expected[i];
        if (std::strcmp(p.kernel,e.kernel) || p.layer!=e.layer || p.gx!=e.gx || p.gy!=1 ||
            p.block!=256 || p.bytes!=sizeof b || std::memcmp(p.ka,e.ka,sizeof b)) return false;
    }
    const uint64_t bytes=uint64_t(a.nh)*b.n*4;
    if (!contains(rank,tmp,bytes)) return false;
    const auto separate=[&](uint64_t p,uint64_t n){return tmp+bytes<=p || p+n<=tmp;};
    return separate(a.qh,a.nh*kKvRow*4ull) && separate(a.lat,a.nh*kKvRank*4ull) &&
        separate(a.sinks,a.nh*4ull) && (!a.sel || separate(a.sel,kTopPools*4ull)) &&
        separate(a.cache,uint64_t(a.sparse?(a.pos/kPool+1)*kPool:kWindowRing)*kCacheRowBytes);
}
} // namespace vegajet::hy41
