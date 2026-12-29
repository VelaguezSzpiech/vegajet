// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "core/hy41_ordered_list.hpp"
#include "core/hy41_slice_guard.hpp"
#include <string>
#include <string_view>
namespace vegajet::hy41 {
// Single-rank, one-list authorization. The caller routes all slice/ordered
// dispatches here and every other launch to its normal allocation checker.
// A failed dispatch invalidates the list. Never reset an unfinished binding.
class AttnBinding {
    struct Record {
        std::string name;
        unsigned gx,block,bytes;
        unsigned char args[sizeof(SliceKA)];
    };
    std::vector<Record> pending;
    size_t cursor=0;
    unsigned owner=kCards;
    bool failed=false;
    template<class P> bool save(const std::vector<P>& list,unsigned rank,unsigned layers) {
        std::vector<Record> records;
        for(const auto& p:list) {
            const auto& x=p.x;
            if(!handles(x.kernel)) continue;
            if(std::strcmp(x.what,"attend") || x.bytes>sizeof(SliceKA) || x.gy!=1) return false;
            Record r{x.kernel,x.gx,x.block,x.bytes,{}};
            std::memcpy(r.args,x.ka,x.bytes);
            records.push_back(r);
        }
        if(records.size()<layers || records.size()>2*layers) return false;
        pending.swap(records); owner=rank; cursor=0;
        return true;
    }
public:
    static bool handles(std::string_view k) {
        return k.substr(0,13)=="vj_hy41_slice" || k.substr(0,15)=="vj_hy41_ordered";
    }
    template<class P,class Contains>
    bool bind_slice(const std::vector<P>& list,unsigned rank,unsigned layers,unsigned pos,
                    const StepBuffers& b,const CardWeights& w,uint64_t scratch,Contains contains) {
        return !failed && owner==kCards &&
            slice_final_check(list,rank,layers,pos,b,w,scratch,kSliceBytes,contains) && save(list,rank,layers);
    }
    template<class P,class Contains>
    bool bind_ordered(std::vector<P>& list,unsigned rank,unsigned layers,unsigned pos,
                      const StepBuffers& b,const CardWeights& w,uint64_t scratch,Contains contains,
                      bool split,bool pipe=false) {
        if(failed || owner!=kCards) return false;
        auto next=list;
        if(!ordered_list(next,rank,layers,pos,b,w,scratch,kOrderedScratch,contains,split,pipe) ||
           !save(next,rank,layers)) return false;
        list.swap(next);
        return true;
    }
    bool dispatch(unsigned rank,const char* name,unsigned gx,unsigned gy,unsigned block,
                  const void* ptr,unsigned bytes) {
        if(failed || owner!=rank || !name || !ptr || cursor>=pending.size()) {failed=true; return false;}
        const auto& r=pending[cursor];
        if(r.name!=name || gx!=r.gx || gy!=1 || block!=r.block || bytes!=r.bytes ||
           std::memcmp(ptr,r.args,bytes)) {failed=true; return false;}
        ++cursor;
        return true;
    }
    bool finish(unsigned rank) {
        if(failed || rank>=kCards || owner!=rank || cursor!=pending.size()) {failed=true; return false;}
        pending.clear(); owner=kCards; cursor=0;
        return true;
    }
};
} // namespace vegajet::hy41
