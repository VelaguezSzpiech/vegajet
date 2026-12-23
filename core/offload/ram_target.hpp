// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ram_iq.hpp"
#include "core/ds41_iq1m_runtime.hpp"

namespace vegajet::ds41_iq1m {
// Transfer the CPU assets once. Device handles and the context callback
// borrow the session; destroy the target before closing the session.
// Adopt is the runtime's AdoptedImage; kept structural for CPU-only tests.
template<class Adopt,class Session>
bool transfer_target(Session& s,Ds41Iq1mPlan plan,Adopt& out) {
    auto& a=s.image;
    if (!s.get() || !a.cpu || s.embedding.size()!=a.cpu || a.permanent!=plan.resident_mask ||
        a.layout.size()!=46080 || plan.layers.size()!=40 || plan.meta.hidden!=5120 ||
        plan.meta.n_experts!=384 || plan.meta.top_k!=6) return false;
    for (size_t i=0;i<a.layout.size();++i) {
        auto& lp=plan.layers[i/(384*3)];
        auto& x=a.layout[i];
        auto r=i%3;
        auto n=a.permanent[i/3]?lp.resident_shard_bytes[r]:
            (i/3%2?lp.cold_odd_shard_bytes[r]:lp.cold_even_shard_bytes[r]);
        if (!n || n!=x.total_bytes || x.gate_type!=lp.gate_type || x.up_type!=lp.up_type || x.down_type!=lp.down_type) return false;
    }
    Adopt dst;
    bool embedding=false;
    for (auto& d:a.dense) {
        if (d.info.mode==DenseSplitMode::CpuRam) {
            if (embedding || d.info.name!="token_embd.weight") return false;
            dst.embd_type=d.info.type;
            embedding=true;
            continue;
        }
        if (dst.dense.count(d.info.name)) return false;
        auto& t=dst.dense[d.info.name];
        t.ggml_type=d.info.type;
        if (t.ggml_type==uint32_t(GgmlType::F32) && d.host_f32.size()*4!=d.info.full_bytes) return false;
        for (unsigned r=0;r<3;r++) {
            const auto& sl=d.slice[r];
            if (!s.base[r] || !sl.bytes || sl.bytes!=d.info.card_bytes[r] || sl.mode!=d.info.mode ||
                !sl.count_elems || sl.offset_elems>UINT32_MAX || sl.count_elems>UINT32_MAX ||
                d.offset[r]>a.hot[r] || sl.bytes>a.hot[r]-d.offset[r]) return false;
            t.handle[r]=s.base[r]+d.offset[r];
            t.slice_off[r]=uint32_t(sl.offset_elems);
            t.slice_len[r]=uint32_t(sl.count_elems);
        }
    }
    if (!embedding) return false;
    for (auto& d:a.dense) if (!d.host_f32.empty()) dst.dense.at(d.info.name).host_f32=std::move(d.host_f32);
    dst.cpu_embedding=std::move(s.embedding);
    dst.reserve_context=[&s](size_t end){return s.reserve_context(end);};
    dst.plan=std::move(plan);
    out=std::move(dst);
    return true;
}

// Engine handles routing and recording. This hook receives the six ids in
// router order. Only M1 is admitted: the batch backend quantizes activations.
struct TargetFfn {
    struct Shared { uint64_t gate,up,down; uint32_t inter; } shared[40][3]{};
    template<class Adopt> bool bind(const Adopt& a) {
        for (unsigned l=0;l<40;l++) {
            auto stem="blk."+std::to_string(l)+".ffn_";
            auto g=a.dense.find(stem+"gate_shexp.weight"),u=a.dense.find(stem+"up_shexp.weight"),d=a.dense.find(stem+"down_shexp.weight");
            if (g==a.dense.end() || u==a.dense.end() || d==a.dense.end()) return false;
            for (unsigned r=0;r<3;r++) {
                auto& w=shared[l][r];
                w={g->second.handle[r],u->second.handle[r],d->second.handle[r],g->second.slice_len[r]};
                if (!w.gate || !w.up || !w.down || w.inter!=768 || w.inter!=u->second.slice_len[r] || w.inter!=d->second.slice_len[r]) return false;
            }
        }
        return true;
    }
    template<class Backend>
    bool run(Backend& backend,ram::Tier& tier,const RamImage& img,const LayerPlan& lp,
             const float* x,const uint32_t* ids,const float* weights,float* y) const {
        auto l=lp.layer;
        if (l>=40 || !x || !ids || !weights || !y || lp.hidden!=5120) return false;
        RoutedRow row;
        std::copy_n(ids,6,row.ids);
        std::copy_n(weights,6,row.weights);
        float partial[3][5120];
        auto submit=[&](const IqPhase& p) {
            if (lp.gate_type!=p.gu_type || lp.down_type!=p.down_type) return false;
            for (unsigned r=0;r<3;r++) {
                auto w=shared[l][r];
                if (!p.add && !backend.run_shared_expert(r,w.gate,w.up,w.down,w.inter,5120,lp.swiglu_clamp_shexp,1,x,false,partial[r])) return false;
                auto first=p.rank[r].slots;
                if (!backend.run_routed_m1(r,l,lp,x,{first,first+p.count},true,partial[r])) return false;
            }
            return true;
        };
        auto drain=[&] {
            bool ok=true;
            for (unsigned r=0;r<3;r++) ok=backend.sync_rank(r) && ok;
            return ok;
        };
        if (!routed(tier,img,l,&row,1,submit,drain)) return false;
        for (unsigned j=0;j<5120;j++) y[j]=partial[0][j]+partial[1][j]+partial[2][j];
        return true;
    }
};
} // namespace vegajet::ds41_iq1m
