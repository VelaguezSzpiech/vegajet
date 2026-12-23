// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ds41_tag_mri.hpp"
#include <array>
#include <ostream>
namespace vegajet::ds41_iq1m {
// One replay step only. Never compare wall-clock origins between cards.
// A null label starts a new interval group, excluding host pauses (e.g.
// SDMA wait and the reference projections in paired capture).
struct IqMri {
    struct Tag { const char* name; unsigned layer; };
    static constexpr unsigned limit=ds41tagmri::kMaxStamps;
    std::array<Tag,limit> tags;
    unsigned n=0;
    bool mark(unsigned l,const char* name) {
        if(n==limit || l>=40 || (name && (!n || tags[n-1].layer!=l))) return false;
        tags[n++]={name,l};
        return true;
    }
    bool save(std::ostream& out,const uint64_t* ticks,unsigned pos,unsigned rank) const {
        if(!n || !ticks || !ticks[0] || !tags[n-1].name) return false;
        for(unsigned j=1;j<n;j++) {
            if(ticks[j]<=ticks[j-1]) return false;
            if(auto name=tags[j].name) {
                auto delta=ticks[j]-ticks[j-1];
                out<<pos<<' '<<rank<<' '<<tags[j].layer<<' '<<name<<' '<<delta<<' '
                   <<ds41tagmri::ticks_to_us(delta)<<'\n';
            }
        }
        return out.good();
    }
};
}
