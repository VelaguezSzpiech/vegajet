// SPDX-License-Identifier: AGPL-3.0-only
// Real runtime, no KFD. Exercise survey resets, step ids and tap transitions
// with deterministic projections and all resident experts (no KV or math test).
#include "tools/ram_t1_trace.hpp"
#include "core/offload/ram_cache.hpp"
#include <cassert>
#include <sstream>
using namespace vegajet;
using namespace ds41_iq1m;
namespace {
struct Fake final: ComputeBackend {
    CsaMode csa_mode() const override {return CsaMode::check;}
    bool attention(const CsaFrame&) override {return true;}
    uint64_t upload_dense(uint32_t,const void*,size_t) override {abort();}
    void* upload_resident_expert(uint32_t,const void*,size_t) override {abort();}
    void* alloc_cold_host(size_t) override {abort();}
    bool run_routed_batch(uint32_t,uint32_t,const LayerPlan&,uint32_t,const float*,const std::vector<ds41_iq1m_abi::IqBatchTask>&,bool,float*) override {abort();}
    using Slots=std::vector<ds41_iq1m_abi::IqSlotDesc>;
    bool run_routed_m1(uint32_t,uint32_t,const LayerPlan&,const float*,const Slots&,bool,float*) override {abort();}
    bool run_shared_expert(uint32_t,uint64_t,uint64_t,uint64_t,uint32_t,uint32_t,float,uint32_t,const float*,bool,float*) override {abort();}
    bool run_dense_gemv(uint32_t,uint32_t,uint64_t,uint32_t n,uint32_t,uint32_t m,const float*,bool,float* y) override {
        std::fill_n(y,n*m,0.f); return true;
    }
    bool sync_rank(uint32_t) override {return true;}
    bool supports_async_ffn() const override {return true;}
    bool ffn_begin_async(uint32_t,uint32_t,const float*) override {return true;}
    bool ffn_enqueue_routed_m1(uint32_t,uint32_t,const LayerPlan&,const Slots& s,bool add,bool cold) override {
        return !add && !cold && s.size()==6;
    }
    bool ffn_enqueue_download(uint32_t,uint32_t) override {return true;}
    bool ffn_submit_async(uint32_t) override {return true;}
    bool ffn_wait_read(uint32_t,uint32_t h,float* y) override {std::fill_n(y,h,.01f);return true;}
};
}
int main() {
    Fake fake;
    ram::Blocking io;
    ram::Cache tier(io,{});
    AdoptedImage a;
    auto& m=a.plan.meta;
    m.hidden=5120; m.n_experts=384; m.top_k=6; m.expert_ff=2304; m.n_layers=40; m.vocab_size=6;
    a.plan.layers.resize(40);
    a.plan.resident_mask.assign(40*384,1);
    a.embd_type=30; a.cpu_embedding.resize(6*5120*2);
    auto& head=a.dense["output.weight"];
    for (unsigned r=0;r<3;r++) {head.handle[r]=r+1;head.slice_len[r]=2;head.slice_off[r]=2*r;}
    std::vector<unsigned char> bytes(4<<20);
    for (unsigned l=0;l<40;l++) {
        a.dense["blk."+std::to_string(l)+".ffn_gate_inp.weight"].handle[0]=l+1;
        auto& lp=a.plan.layers[l];lp.layer=l;lp.hidden=5120;lp.gate_type=lp.up_type=lp.down_type=19;
        for (unsigned e=0;e<6;e++) for(unsigned r=0;r<3;r++)
            assert(tier.add({l,e,r},bytes.data(),bytes.size(),r)==ram::Result::ok);
    }
    T1Trace tap(fake);
    tap.paired=true;
    assert(tap.open(a,"",&tier));
    {
        Ds41Iq1mEngine engine(tap,tier);
        assert(engine.adopt_preloaded(std::move(a)));
        for (unsigned i=0;i<6;i++) {
            engine.reset_sequence();
            if (i==1) assert(engine.record_routes_to("phases.trace"));
            if (i) assert(tap.reset("phases.ffn",i==1?nullptr:&tier));
            if (i==1) assert(tap.record_delta("phases.delta"));
            assert(tap.csa_mode()==(i==1?ComputeBackend::CsaMode::check:ComputeBackend::CsaMode::device));
            assert(tap.attention(CsaFrame{}));
            for (unsigned p=0;p<2;p++) {
                StepMetrics sm;
                std::vector<float> logits;
                tap.clock.begin(tier.stats());
                assert(engine.forward_m1(0,p,logits,&sm));
                assert(sm.step==2*i+p && sm.tier_requests_delta==720 && tap.step(p+1));
                std::ostringstream out;
                if (i!=1) assert(tap.clock.save(out,p,T1Clock::Clock::now()));
            }
        }
        assert(tap.close());
    }
    std::ifstream in("phases.trace");
    for(unsigned i=80;i<480;i++) {
        unsigned n,l,e;
        assert(in>>n>>l && n==i/40 && l==i%40);
        for(unsigned j=0;j<6;j++) assert(in>>e && e==j);
    }
    in>>std::ws;assert(in.eof());
    std::ifstream dump("phases.ffn",std::ios::binary|std::ios::ate);
    assert(dump.tellg()==80*5120*4);
    std::ifstream delta("phases.delta",std::ios::binary);
    for (unsigned j=0;j<80*5120;j++) {
        float value;
        assert(delta.read(reinterpret_cast<char*>(&value),4) && value==.01f+.01f+.01f);
    }
    assert(delta.peek()==EOF);
    std::remove("phases.trace");std::remove("phases.ffn");std::remove("phases.delta");
}
