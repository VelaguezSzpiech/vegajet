// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_engine.hpp"
#include "ram_depth.hpp"
#include "ops/kernels/vj_ds41_iq1m_abi.hpp"
#include <cmath>

namespace vegajet::ds41_iq1m {
struct RoutedRow { uint32_t ids[6]; float weights[6]; };
struct IqPhase {
    using Slot=ds41_iq1m_abi::IqSlotDesc;
    using Task=ds41_iq1m_abi::IqBatchTask;
    // M1: slots[0..count), Down.add_to_out=add. M>1: GU maps token to
    // token*6+position; Down maps that index to itself, NOT the token.
    // Quantize only initialized rows using the corresponding shard widths.
    // Combine all six ordered partials once, after the last phase.
    struct Rank {
        Slot slots[6];
        Task gu[36],down[36];
    } rank[3];
    uint32_t rows,count,gu_type,down_type;
    bool add,last;
};

// One serialized dispatcher. Submit receives all three ranks at once. Its
// descriptor storage stays valid through drain. Drain MUST quiesce readers
// even on a failed submission (fatal device loss => abort, not reuse).
template<class Submit,class Drain>
bool routed(ram::Tier& tier,const RamImage& image,uint32_t layer,const RoutedRow* rows,
            unsigned m,Submit submit,Drain drain,bool split=true,ram::Routes* routes=nullptr,uint64_t step=0,
            ram::VerifyTraffic<>* traffic=nullptr) {
    if (traffic && (traffic->layers!=layer || (layer && traffic->rows!=m))) return false;
    if (!rows || !m || m>6 || layer>=40 || image.permanent.size()!=15360 || image.layout.size()!=46080) return false;
    struct Group {
        uint32_t ids[36];
        unsigned n=0;
        struct Uses { unsigned count=0,pos[6]; } uses[36];
    } groups[2];
    for (unsigned i=0;i<m;i++) for (unsigned j=0;j<6;j++) {
        auto id=rows[i].ids[j];
        if (id>=384 || !std::isfinite(rows[i].weights[j])) return false;
        auto& g=groups[!split || !image.permanent[layer*384+id]];
        unsigned u=0;
        while (u<g.n && g.ids[u]!=id) ++u;
        if (u==g.n) g.ids[g.n++]=id;
        auto& uses=g.uses[u];
        if (uses.count && uses.pos[uses.count-1]/6==i) return false;
        uses.pos[uses.count++]=6*i+j;
    }
    if (routes) for (unsigned i=0;i<m;i++) if (!routes->row(step,layer,rows[i].ids,6)) return false;
    ram::Batch hot(tier,3),cold(tier,3);
    auto ok=ram::Result::ok;
    std::array<size_t,108> misses;
    if (groups[1].n && cold.submit(layer,groups[1].ids,groups[1].n,traffic?misses.data():nullptr)!=ok) return false;
    if (groups[0].n && hot.submit(layer,groups[0].ids,groups[0].n)!=ok) { cold.complete(); return false; }
    IqPhase phases[2]; // only active descriptors initialized
    bool issued=false;
    auto run=[&](unsigned phase,ram::Batch& batch) {
        auto& g=groups[phase];
        if (!g.n) return true;
        if (batch.wait()!=ok) return false;
        auto& p=phases[phase];
        p.rows=m; p.count=g.n; p.add=m==1 && phase && groups[0].n; p.last=phase || !groups[1].n;
        for (unsigned u=0;u<g.n;u++) for (unsigned r=0;r<3;r++) {
            auto& x=image.layout[(layer*384+g.ids[u])*3+r];
            auto a=batch.data()[u*3+r];
            if (!a.data || a.bytes!=x.total_bytes || a.rank!=r || x.gate_type!=x.up_type) return false;
            if (!u && !r) { p.gu_type=x.gate_type; p.down_type=x.down_type; }
            if (p.gu_type!=x.gate_type || p.down_type!=x.down_type) return false;
            auto base=uintptr_t(a.data);
            auto& dst=p.rank[r];
            auto& use=g.uses[u];
            if (m==1) {
                dst.slots[u]={base+x.gate_off,base+x.up_off,base+x.down_off,x.inter_len,rows[0].weights[use.pos[0]]};
            } else {
                auto& gu=dst.gu[u];
                gu={}; gu.gate_ptr=base+x.gate_off; gu.up_ptr=base+x.up_off; gu.down_ptr=base+x.down_off;
                gu.inter=x.inter_len; gu.m_rows=use.count;
                for (unsigned i=0;i<use.count;i++) {
                    unsigned pos=use.pos[i];
                    gu.act_row[i]=pos/6; gu.out_row[i]=pos; gu.weight[i]=rows[pos/6].weights[pos%6];
                }
                auto& down=dst.down[u];
                down=gu;
                for (unsigned i=0;i<use.count;i++) down.act_row[i]=gu.out_row[i];
            }
        }
        issued=true;
        return submit(static_cast<const IqPhase&>(p));
    };
    bool success=run(0,hot) && run(1,cold);
    if (issued && !drain()) success=false;
    auto a=hot.complete(),b=cold.complete();
    if (!success || a!=ok || b!=ok) return false;
    if (!traffic) return true;
    std::array<size_t,6> end{};
    unsigned u=0;
    for (unsigned i=0;i<m;i++) {
        while (u<groups[1].n && groups[1].uses[u].pos[0]/6==i) ++u;
        end[i]=u;
    }
    return traffic->account(m,end,misses,{14.06,7.16,14.07});
}
} // namespace vegajet::ds41_iq1m
