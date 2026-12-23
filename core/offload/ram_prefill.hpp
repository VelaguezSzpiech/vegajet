// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_iq.hpp"

namespace vegajet::ds41_iq1m {
// FP32 reference schedule. One pin per distinct (expert,rank), but retain
// the original M1 reduction order inside each row. Output buffers are
// indexed by absolute row within this tile, NOT by phase arrival order.
struct PrefillStripe {
    unsigned row, count, gu_type, down_type;
    bool add, last;
    uint16_t ids[6]; // same stable phase order as the slots on every rank
    IqPhase::Slot slots[3][6];
};

// Submit may retain a stripe through drain. Drain MUST quiesce all readers,
// including on a failed submit. False from drain is fatal: keep leases pinned
// and tear down the session. Reserve the entire context prefix before entry.
template<class Submit,class Drain>
bool prefill_routes(ram::Tier& tier,const RamImage& image,unsigned layer,
                    const RoutedRow* rows,unsigned count,Submit submit,Drain drain) {
    if (!rows || !count || count>64 || layer>=40 || image.permanent.size()!=15360 ||
        image.layout.size()!=46080) return false;
    for (unsigned i=0;i<count;i++) for (unsigned j=0;j<6;j++) {
        auto id=rows[i].ids[j];
        if (id>=384 || !std::isfinite(rows[i].weights[j])) return false;
        for (unsigned k=0;k<j;k++) if (rows[i].ids[k]==id) return false;
    }
    auto cold=[&](unsigned id){return !image.permanent[layer*384+id];};
    const auto ok=ram::Result::ok;
    std::vector<PrefillStripe> stripes(2*count);
    for (unsigned first=0;first<count;) {
        // A whole row always fits. Cut BEFORE it if all its cold experts
        // together would exceed the 36 ordinary slots on any rank.
        unsigned end=first, n[2]{}, index[384]{};
        uint32_t ids[2][384];
        for (;end<count;end++) {
            unsigned more=0;
            for (auto id:rows[end].ids) more+=cold(id) && !index[id];
            if (n[1]+more>36) break;
            for (auto id:rows[end].ids) if (!index[id]) {
                unsigned phase=cold(id);
                ids[phase][n[phase]]=id;
                index[id]=++n[phase]; // one-based, relative to phase
            }
        }
        ram::Batch resident(tier,3), missing(tier,3);
        if (n[1] && missing.submit(layer,ids[1],n[1])!=ok) return false;
        bool issued=false;
        auto run=[&](unsigned phase,ram::Batch& b) {
            if (!n[phase]) return true;
            if (b.wait()!=ok) return false;
            for (unsigned i=first;i<end;i++) {
                auto& p=stripes[2*i+phase];
                p.row=i;
                for (unsigned j=0;j<6;j++) {
                    unsigned id=rows[i].ids[j];
                    if (cold(id)!=phase) continue;
                    for (unsigned r=0;r<3;r++) {
                        auto& l=b.data()[3*(index[id]-1)+r];
                        auto& x=image.layout[3*(layer*384+id)+r];
                        if (!l.data || l.rank!=r || l.bytes!=x.total_bytes || x.gate_type!=x.up_type) return false;
                        if (!p.count && !r) { p.gu_type=x.gate_type; p.down_type=x.down_type; }
                        if (p.gu_type!=x.gate_type || p.down_type!=x.down_type) return false;
                        auto base=uintptr_t(l.data);
                        p.slots[r][p.count]={base+x.gate_off,base+x.up_off,base+x.down_off,
                                             x.inter_len,rows[i].weights[j]};
                    }
                    p.ids[p.count++]=uint16_t(id);
                }
                if (!p.count) continue;
                p.add=phase && p.count<6;
                p.last=phase || p.count==6;
                issued=true;
                if (!submit(static_cast<const PrefillStripe&>(p))) return false;
            }
            return true;
        };
        bool success=(!n[0] || resident.submit(layer,ids[0],n[0])==ok) &&
                     run(0,resident) && run(1,missing);
        if (issued && !drain()) return false;
        auto a=resident.complete(), b=missing.complete();
        if (!success || a!=ok || b!=ok) return false;
        first=end;
    }
    return true;
}
} // namespace vegajet::ds41_iq1m
