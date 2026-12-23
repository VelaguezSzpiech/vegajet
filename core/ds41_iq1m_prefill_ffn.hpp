// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ds41_iq1m_prefill_kfd.hpp"
#include "ds41_iq1m_plan.hpp"
#include "offload/ram_prefill.hpp"
#include "ops/kernels/vj_ds41_iq1m_prefill_pair.hpp"

namespace vegajet::ds41_iq1m {
struct PrefillKfd::Ffn {
    struct Shared { uint64_t gate,up,down; unsigned inter; };
    static constexpr unsigned limit=12, hidden=5120, bytes=hidden*4;
    using Pair=ds41_iq1m_abi::PrefillPair;
    static constexpr unsigned wide_limit=16, wide_stage=344064, workspace=335872;
    static_assert(wide_limit*(bytes+6*(sizeof(IqPhase::Slot)+sizeof(Pair)))<=workspace);
    static_assert(workspace+wide_limit*6*1024*4<=36*bytes);
    static_assert(workspace<=wide_stage && 3*wide_stage<=1024*1024);
    // One dispatch set per completed row group. Ready resident rows may
    // issue before the cold fence. Original row identities drive scatter.
    template<class Backend>
    static bool run(Backend& b,ram::Tier& tier,const RamImage& image,unsigned layer,
                    const LayerPlan& lp,const Shared (&shared)[3],const RoutedRow* routes,
                    unsigned n,const float* input,float* partial[3],bool paired=false,bool wide=false,
                    Posts* posts=nullptr) {
        if (!b.fp32_act_ref_ || !input || !partial || lp.hidden!=hidden || !b.host_stage_.host_ptr ||
            b.flow_.push || b.ready_mask_) return false;
        for (unsigned r=0;r<3;r++) {
            auto& w=shared[r];
            if (!partial[r] || !w.gate || !w.up || !w.down || !w.inter || w.inter>1024 || w.inter%256) return false;
        }
        paired=paired && lp.gate_type==19; // IQ1_S only
        wide=wide && paired;
        if (wide && b.host_stage_.size<3*wide_stage) return false;
        // FFN owns the entire host BO until drain. Repartition only for
        // paired stripes; no other reader may use the M1 offsets here.
        auto stage_offset=[&](unsigned r){return wide?r*wide_stage:b.hstage_[r].x_off;};
        const PrefillStripe* phases[64][2]{};
        unsigned ready[wide_limit],m=0;
        bool poisoned=false;
        auto flush=[&]() {
            if (!m) return true;
            // Pair after the ready permutation, before rank sharding. Each
            // expert has exactly one pin per rank until the whole batch drains.
            Pair jobs[wide_limit*6]; unsigned count=0;
            if (paired) {
                uint8_t open[384]{};
                uint16_t slot=0;
                for (unsigned j=0;j<m;j++) for (auto* p:phases[ready[j]]) if (p) {
                    for (unsigned k=0;k<p->count;k++,slot++) {
                        auto& entry=open[p->ids[k]];
                        if (entry) {jobs[entry-1].second=slot;entry=0;}
                        else {jobs[count]={slot,slot};entry=uint8_t(++count);}
                    }
                }
                if (slot!=6*m) return false;
            }
            poisoned=true; // no release on a partly enqueued dispatch
            for (unsigned r=0;r<3;r++) {
                auto& w=shared[r]; auto& sc=b.scratch_[r];
                auto offset=stage_offset(r);
                uint64_t stage=b.host_stage_.va+offset,ed=sc.ed_f32,y=sc.y_f32,ea=sc.ea_f32;
                auto* host=static_cast<uint8_t*>(b.host_stage_.host_ptr)+offset;
                unsigned widest=0;
                for (unsigned j=0;j<m;j++) {
                    unsigned i=ready[j];
                    std::memcpy(host+j*bytes,input+i*hidden,bytes);
                    unsigned at=m*bytes+j*6*sizeof(IqPhase::Slot);
                    for (auto* p:phases[i]) if (p) {
                        if (paired) for (unsigned k=0;k<p->count;k++) {
                            unsigned width=p->slots[r][k].inter;
                            if (!width || width>1024 || width%256) return false;
                            widest=std::max(widest,width);
                        }
                        unsigned size=p->count*sizeof(IqPhase::Slot);
                        std::memcpy(host+at,p->slots[r],size); at+=size;
                    }
                }
                auto copy=[&](uint64_t dst,uint64_t src,unsigned size) {
                    if (wide) return b.enqueue_memcpy_async(r,dst,src,size);
                    for (unsigned j=0;j<size;j+=65536)
                        if (!b.enqueue_memcpy_async(r,dst+j,src+j,std::min(65536u,size-j))) return false;
                    return true;
                };
                auto launch=[&](const auto& name,unsigned x,unsigned z,const auto& args) {
                    auto* k=b.kernel(r,name);
                    return k && b.dev_.enqueue_kernel(r,*k,256*x,z,1,256,1,1,&args,sizeof(args),true);
                };
                using namespace ds41_iq1m_dense_abi;
                DenseQ5kGuF32Args gu{w.gate,w.up,ed,ea,w.inter,hidden,m,hidden,w.inter,
                                    lp.swiglu_clamp_shexp,kDenseAbiMagic,0};
                DenseF32Args dn{w.down,ea,y,hidden,w.inter,m,1,w.inter,hidden,0,kDenseAbiMagic};
                unsigned tasks=m*(bytes+6*sizeof(IqPhase::Slot));
                if (paired) std::memcpy(host+tasks,jobs,count*sizeof(Pair));
                if (!copy(ed,stage,tasks+count*sizeof(Pair)) ||
                    !launch("vj_ds41_iq1m_dense_q5k_gu_f32",w.inter/8,m,gu) ||
                    !launch("vj_ds41_iq1m_dense_q5k_f32",hidden/8,m,dn)) return false;
                using namespace ds41_iq1m_abi;
                if (paired) {
                    PrefillPairArgs args{ed+m*bytes,ed,ed+workspace,ed+tasks,count,m*6,lp.swiglu_clamp_exp,kAbiMagic};
                    if (!launch("vj_ds41_iq1m_prefill_pair",widest/8,count,args)) return false;
                }
                for (unsigned j=0;j<m;j++) {
                    uint64_t slots=ed+m*bytes+j*6*sizeof(IqPhase::Slot);
                    for (auto* p:phases[ready[j]]) if (p) {
                        unsigned width=0;
                        for (unsigned k=0;k<p->count;k++) width=std::max(width,p->slots[r][k].inter);
                        if (!width || width>kMaxInterShard || width%256) return false;
                        IqGuM1F32Args a{slots,ed+j*bytes,ea,hidden,p->count,kMaxInterShard,
                                        lp.swiglu_clamp_exp,kAbiMagic,0};
                        // Always add: shared has initialized every output row.
                        uint64_t activation=paired ? ed+workspace+(slots-ed-m*bytes)/sizeof(IqSlotDesc)*4096 : ea;
                        IqDownM1F32Args d{slots,activation,y+j*bytes,hidden,p->count,1,kMaxInterShard,kAbiMagic,0};
                        if ((!paired && !launch(lp.gu_m1_f32_symbol,width/8,p->count,a)) ||
                            !launch(lp.down_m1_f32_symbol,hidden/8,1,d)) return false;
                        slots+=p->count*sizeof(IqPhase::Slot);
                    }
                }
                if (!copy(stage,y,m*bytes)) return false;
            }
            __atomic_thread_fence(__ATOMIC_RELEASE);
            unsigned sent=0;
            while (sent<3 && b.dev_.submit_batch(sent)) sent++;
            bool ok=sent==3;
            if (ok && posts) posts->consume();
            for (unsigned r=0;r<sent;r++) ok=b.dev_.wait_idle(r) && ok;
            if (!ok) return false;
            __atomic_thread_fence(__ATOMIC_ACQUIRE);
            for (unsigned r=0;r<3;r++) {
                auto* host=static_cast<const uint8_t*>(b.host_stage_.host_ptr)+stage_offset(r);
                for (unsigned j=0;j<m;j++) std::memcpy(partial[r]+ready[j]*hidden,host+j*bytes,bytes);
            }
            if (posts) for (unsigned j=0;j<m;j++) posts->ready(ready[j]);
            m=0; poisoned=false;
            return true;
        };
        auto collect=[&](const PrefillStripe& p) {
            if (p.gu_type!=lp.gate_type || p.down_type!=lp.down_type || p.row>=n || p.count>6) return false;
            auto& row=phases[p.row];
            if (row[p.add] || p.add!=bool(row[0])) return false;
            row[p.add]=&p;
            if (!p.last) return true;
            if (row[0]->count+(row[1]?row[1]->count:0)!=6) return false;
            ready[m++]=p.row;
            return m<(wide?wide_limit:limit) || flush();
        };
        return prefill_routes(tier,image,layer,routes,n,collect,[&]{return !poisoned && flush();});
    }
};
} // namespace vegajet::ds41_iq1m
