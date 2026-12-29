// SPDX-License-Identifier: AGPL-3.0-only
// One-row TP3 list adapter. Call after fused_arm, before recording packets.
// This validates only the replacement; the caller must still preflight the
// entire final list over the same card allocations before activating queues.
#pragma once
#include "core/hy41_ordered_split_step.hpp"
#include <vector>
namespace vegajet::hy41 {
// Reject missing/duplicated layers and stale pointers even if another local
// allocation could contain a tensor of the same size. No indexed GPU lists.
template<class PlacedT,class Contains>
bool ordered_list(std::vector<PlacedT>& list, unsigned rank, unsigned layers, unsigned pos,
                  const StepBuffers& b, const CardWeights& w, uint64_t tmp, uint64_t capacity,
                  Contains contains, bool split_long, bool pipe=false) {
    if ((pipe && !split_long) || rank>=kCards || !layers || layers>kLayers || pos>=kTopPositions) return false;
    std::vector<PlacedT> result;
    result.reserve(list.size()+layers);
    unsigned next=0;
    for (const auto& p:list) {
        const Launch& x=p.x;
        if (!x.what || !x.kernel) return false;
        if (std::strcmp(x.what,"attend")) {
            if (!std::strcmp(x.kernel,"vj_hy41_attend") || !std::strncmp(x.kernel,"vj_hy41_ordered",15)) return false;
            result.push_back(p);
            continue;
        }
        if (next>=layers || x.layer!=next || p.covers!=1 || !p.barrier || x.bytes!=sizeof(AttendKA)) return false;
        const auto hr=head_range(next,rank);
        const bool sp=is_sparse(next);
        const auto sink=w.layer[next].sinks;
        if (!sink || sink>UINT64_MAX-hr.begin*sizeof(float)) return false;
        const AttendKA expected{b.qh,sp?b.sparse[next]:b.window[next],sink+hr.begin*sizeof(float),b.lat,0,pos,hr.count,sp,0};
        if (std::memcmp(x.ka,&expected,sizeof expected)) return false;
        Launch pair[2]{};
        unsigned count=1;
        if (split_long) {
            count=ordered_pair(x,tmp,capacity,pair,pipe);
            if (!ordered_pair_check(rank,pair,count,tmp,capacity,contains,nullptr,0,pipe)) return false;
        } else {
            pair[0]=x;
            if (!ordered_step(pair[0]) || !ordered_check(rank,pair[0].gx,pair[0].gy,pair[0].block,
                                                        pair[0].ka,pair[0].bytes,contains)) return false;
        }
        for (unsigned i=0;i<count;++i) result.push_back({pair[i],true,i?0u:1u});
        ++next;
    }
    if (next!=layers) return false;
    list.swap(result);
    return true;
}
// Check the final serialized launch records against a trusted, separately
// checked base list. No later rewrite may reorder a dependency or substitute a
// different scratch, even when both spans belong to this rank. Does not replace
// the runner's allocation/peer checks on every non-attention launch.
template<class PlacedT,class Contains>
bool ordered_final_check(const std::vector<PlacedT>& base, const std::vector<PlacedT>& final,
                         unsigned rank,unsigned layers,unsigned pos,const StepBuffers& b,
                         const CardWeights& w,uint64_t tmp,uint64_t capacity,
                         Contains contains,bool split_long,bool pipe=false) {
    auto expected=base;
    if (!ordered_list(expected,rank,layers,pos,b,w,tmp,capacity,contains,split_long,pipe) ||
        expected.size()!=final.size()) return false;
    for (size_t i=0;i<final.size();++i) {
        const auto& p=final[i]; const auto& e=expected[i];
        const auto& x=p.x; const auto& y=e.x;
        if (p.covers!=e.covers || p.barrier!=e.barrier || !x.kernel || !x.what ||
            std::strcmp(x.kernel,y.kernel) || std::strcmp(x.what,y.what) ||
            x.layer!=y.layer || x.gx!=y.gx || x.gy!=y.gy || x.block!=y.block ||
            x.bytes!=y.bytes || x.bytes>sizeof x.ka || std::memcmp(x.ka,y.ka,x.bytes)) return false;
    }
    return true;
}
} // namespace vegajet::hy41
