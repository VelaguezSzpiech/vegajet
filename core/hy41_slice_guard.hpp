// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hy41_ordered_step.hpp"
#include "core/hy41_slice_step.hpp"
#include <vector>
namespace vegajet::hy41 {
// Final-list preflight for the measured real-engine slice baseline, M=1.
// Pass the dedicated slice allocation returned by alloc_fused, never a slab.
// The runner must also check every other dispatch and bind the checked bytes.
template<class PlacedT,class Contains>
bool slice_final_check(const std::vector<PlacedT>& list,unsigned rank,unsigned layers,unsigned pos,
                       const StepBuffers& b,const CardWeights& w,uint64_t scratch,uint64_t capacity,
                       Contains contains) {
    if(rank>=kCards || !layers || layers>kLayers || pos>=kTopPositions || !scratch || (scratch&3) ||
       capacity<kSliceBytes || scratch>UINT64_MAX-kSliceBytes || !contains(rank,scratch,kSliceBytes)) return false;
    unsigned next=0;
    for(size_t i=0;i<list.size();++i) {
        const auto& x=list[i].x;
        if(!x.what || !x.kernel) return false;
        if(std::strcmp(x.what,"attend")) {
            if(!std::strncmp(x.kernel,"vj_hy41_slice",13) || !std::strcmp(x.kernel,"vj_hy41_attend")) return false;
            continue;
        }
        if(next>=layers) return false;
        const auto hr=head_range(next,rank);
        const bool sp=is_sparse(next);
        const auto sink=w.layer[next].sinks;
        if(!sink || sink>UINT64_MAX-hr.begin*4ull) return false;
        const AttendKA a{b.qh,sp?b.sparse[next]:b.window[next],sink+hr.begin*4ull,b.lat,0,pos,hr.count,sp,0};
        const auto local=[&](unsigned c,uint64_t p,uint64_t n) {
            return (p+n<=scratch || scratch+kSliceBytes<=p) && contains(c,p,n);
        };
        if(!ordered_check(rank,a.nh,1,1024,&a,sizeof a,local)) return false;
        Launch src{"vj_hy41_attend",a.nh,1,256,sizeof a,uint16_t(next),"attend",{}},want[2]{};
        std::memcpy(src.ka,&a,sizeof a);
        const unsigned n=slice_step(src,scratch,kSliceBytes,want);
        if(!n || n>list.size()-i) return false;
        for(unsigned j=0;j<n;++j) {
            const auto& p=list[i+j]; const auto& y=p.x;
            if(!p.barrier || p.covers!=(j?0u:1u) || !y.what || !y.kernel || std::strcmp(y.what,"attend") ||
               std::strcmp(y.kernel,want[j].kernel) || y.layer!=next || y.gx!=want[j].gx || y.gy!=1 ||
               y.block!=want[j].block || y.bytes!=sizeof(SliceKA) || std::memcmp(y.ka,want[j].ka,y.bytes)) return false;
        }
        i+=n-1;
        ++next;
    }
    return next==layers;
}
} // namespace vegajet::hy41
