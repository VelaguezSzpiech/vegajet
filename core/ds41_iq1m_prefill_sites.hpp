// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "ds41_iq1m_prefill_kfd.hpp"
#include "ds41_iq1m_runtime.hpp"
#include "ds41_iq1m_query.hpp"
#include "ds41_iq1m_hc_carry.hpp"
#include "ops/kernels/vj_ds41_hc_pre_v2.hpp"

namespace vegajet::ds41_iq1m {
// Exclusive use of the mapped BO across all three ranks; only rank zero
// dispatches here. The ordered return packet may overwrite the upload.
struct PrefillKfd::Sites {
    static constexpr unsigned stride=HcCarry::stream+16+HcCarry::scratch;
    static constexpr unsigned limit=8,capacity=3*(65536+16384)*4;
    static_assert(limit*stride+32<=capacity);
    static_assert(limit*(stride+100+20480+2816*4)<=6*65536*4);
    template<class B,class Args>
    static bool project(B& b,Args a,const char* name,uint64_t weight,unsigned cols,unsigned rows,
                        unsigned n,uint64_t x,uint64_t y,unsigned pitch) {
        a.abi=ds41_iq1m_dense_abi::kDenseAbiMagic;
        a.x_f32=x; a.y_out=y; a.w_ptr=weight; a.rows=rows; a.cols=a.x_stride=cols;
        a.y_stride=pitch; a.m_tokens=n;
        auto* k=b.kernel(0,name);
        return k && weight && b.dev_.enqueue_kernel(0,*k,rows/8*256,n,1,256,1,1,&a,sizeof(a),true);
    }
    template<class B>
    static bool finish(B& b,uint64_t device,unsigned bytes) {
        if (!b.enqueue_memcpy_async(0,b.host_stage_.va,device,bytes) ||
            !b.dev_.submit_batch(0) || !b.dev_.wait_idle(0)) return false;
        __atomic_thread_fence(__ATOMIC_ACQUIRE);
        return true;
    }
    // Projections are independent of the compressor. Read only the suffix
    // whose visible prefix actually exceeds the identity selector.
    template<class B,class Row>
    static bool queries(B& b,Row* rows,const float* x,unsigned pos,unsigned n,unsigned ratio,
                        uint64_t q,uint64_t proj,const float* freq) {
#ifdef __SSE2__
        using namespace ds41_iq1m_dense_abi;
        constexpr unsigned batch=32,in=4*IndexPair::input,out=4*IndexPair::output;
        static_assert(batch*in<=capacity && batch*out<=36*5120*4);
        auto* p=static_cast<uint8_t*>(b.host_stage_.host_ptr);
        if (!p || b.host_stage_.size<capacity || b.peer_post() || !rows || !x || !q || !proj ||
            !freq || !n || n>64 || pos>1048576-n || (ratio!=1 && ratio!=2)) return false;
        unsigned first=std::max(pos,513*ratio-1)-pos;
        const auto src=b.scratch_[0].y_f32, dst=b.scratch_[0].ed_f32;
        constexpr auto bf="vj_ds41_iq1m_dense_bf16";
        for (;first<n;first+=batch) {
            unsigned m=std::min(n-first,batch);
            for (unsigned i=0;i<m;i++) std::memcpy(p+5120*i,rows[first+i].qa,5120);
            std::memcpy(p+5120*m,x+first*5120,20480*m);
            __atomic_thread_fence(__ATOMIC_RELEASE);
            if (!b.enqueue_memcpy_async(0,src,b.host_stage_.va,in*m) ||
                !project(b,DenseBf16Args{},bf,q,1280,4096,m,src,dst,4128) ||
                !project(b,DenseBf16Args{},bf,proj,5120,32,m,src+5120*m,dst+4096*4,4128) ||
                !finish(b,dst,out*m)) return false;
            for (unsigned i=0;i<m;i++) {
                float raw[4096]; auto* result=rows[first+i].query;
                std::memcpy(raw,p+out*i,sizeof(raw));
                transform_query(raw,result,pos+first+i,freq);
                std::memcpy(result+4096,p+out*i+sizeof(raw),128);
            }
        }
        return true;
#else
        return false;
#endif
    }
    static bool hc8_enabled() {
        const char* mode=std::getenv("VJ_IQ_PREFILL_HC8");
        return mode && !std::strcmp(mode,"1");
    }
    template<class B>
    static bool hc(B& b,HcSite* sites,unsigned n,bool lean=false,bool omit_x=false,bool tile=false) {
        using namespace ds41_iq1m_dense_abi;
        auto* p=static_cast<uint8_t*>(b.host_stage_.host_ptr);
        if (!sites || !n || n>64 || !p || b.host_stage_.size<capacity || b.peer_post()) return false;
        const auto* inputs=sites->inputs;
        const auto router=sites->router;
        const auto w=sites->weights;
        if (tile && !lean) return false; // contiguous X and separate scratch bank
        auto* k=b.kernel(0,tile?"vj_ds41_iq1m_prefill_hc8":"vj_ds41_hc_pre_v2");
        if (!k || !w.fn || !w.scale || !w.base || !w.norm || bool(inputs)==bool(router) ||
            (inputs && !inputs->valid())) return false;
        if (omit_x && (!lean || !inputs)) return false;
        unsigned width=inputs?HcInputs::offset(inputs->count()):384;
        // Clear all self-resetting v2 counters once per site. The initial
        // bank covers even the largest subsequent group (including tails).
        const unsigned bank=lean?std::min(n,limit)*HcCarry::scratch:0;
        const unsigned pitch=lean?HcCarry::stream+16:stride;
        if (bank) std::memset(p,0,bank);
        for (unsigned first=0;first<n;first+=limit) {
            unsigned m=std::min(n-first,limit),flags=(m*4+15)&~15u;
            const auto start=b.scratch_[0].y_f32, base=start+bank, status=base+m*pitch;
            const auto coeff=status+flags, data=coeff+96*m;
            const auto x=data+(omit_x?width*m*4:0), y=data+(omit_x?0:m*20480);
            unsigned clear=first?0:bank;
            for (unsigned i=0;i<m;i++) {
                auto& h=sites[first+i];
                if (!h.stream || !h.carry || !h.y || !h.post || !h.pre || !h.comb ||
                    h.router!=router || bool(h.logits)!=bool(router) || bool(h.inputs)!=bool(inputs) ||
                    (tile && (h.iters!=sites->iters || h.norm_eps!=sites->norm_eps || h.hc_eps!=sites->hc_eps)) ||
                    (inputs && (h.inputs->prep || std::memcmp(inputs->weights,h.inputs->weights,sizeof(inputs->weights)))) ||
                    h.weights.fn!=w.fn || h.weights.scale!=w.scale || h.weights.base!=w.base || h.weights.norm!=w.norm)
                    return false;
                auto* dst=p+clear+i*pitch;
                std::memcpy(dst,h.stream,HcCarry::stream);
                std::memcpy(dst+HcCarry::stream,h.carry,16);
                if (!lean) std::memset(dst+HcCarry::stream+16,0,HcCarry::scratch);
            }
            std::memset(p+clear+m*pitch,0,flags);
            __atomic_thread_fence(__ATOMIC_RELEASE);
            if (!b.enqueue_memcpy_async(0,base-clear,b.host_stage_.va,clear+m*pitch+flags)) return false;
            for (unsigned i=0;i<(tile?1:m);i++) {
                auto& h=sites[first+i];
                vjhcv2::VjDs41HcPreV2Args a{};
                a.x=base+i*pitch; a.pre_in=a.x+HcCarry::stream;
                a.scratch=lean?start+i*HcCarry::scratch:a.pre_in+16;
                a.hc_fn=w.fn; a.hc_scale=w.scale; a.hc_base=w.base; a.norm_w=w.norm;
                a.status=status+i*4; a.pre=coeff+i*96; a.post=a.pre+16; a.comb=a.post+16;
                a.y=x+i*20480; a.n=tile?m:1; a.dim=5120; a.iters=h.iters; a.flags=1;
                a.hc_eps=h.hc_eps; a.norm_eps=h.norm_eps;
                if (!b.dev_.enqueue_kernel(0,*k,(tile?49:44)*256,a.n,1,256,1,1,&a,sizeof(a),true)) return false;
            }
            constexpr auto bf="vj_ds41_iq1m_dense_bf16";
            if (inputs) {
                bool pair=inputs->contiguous_qa_kv();
                for (unsigned j=0;j<inputs->count();j+=(j==0 && pair)?2:1) {
                    auto out=y+4*HcInputs::offset(j), weight=inputs->weights[j];
                    DenseF32Args q{}; q.n_groups=1;
                    if (j<2 ? !project(b,q,"vj_ds41_iq1m_dense_q8_0_f32",weight,5120,
                                       j?512:pair?1792:1280,m,x,out,width)
                            : !project(b,DenseBf16Args{},bf,weight,5120,512,m,x,out,width)) return false;
                }
            } else if (!project(b,DenseBf16Args{},bf,router,5120,384,m,x,y,width)) return false;
            if (!finish(b,status,flags+m*(96+(omit_x?0:20480)+width*4))) return false;
            for (unsigned i=0;i<m;i++) {
                uint32_t error;
                std::memcpy(&error,p+i*4,4);
                if (error) return false;
                auto& h=sites[first+i]; auto* c=p+flags+i*96;
                std::memcpy(h.pre,c,16); std::memcpy(h.post,c+16,16); std::memcpy(h.comb,c+32,64);
                if (!omit_x) std::memcpy(h.y,p+(x-status)+i*20480,20480);
                std::memcpy(inputs?h.inputs->data:h.logits,p+(y-status)+i*width*4,width*4);
            }
        }
        return true;
    }
};
} // namespace vegajet::ds41_iq1m
