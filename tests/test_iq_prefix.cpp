// SPDX-License-Identifier: AGPL-3.0-only
// Real GGUF topology with synthetic projections, no KFD. Exercise the same
// adoption, all 40 layers, paired modes, loan order, and local error checks.
#include "core/offload/ram_target.hpp"
#include "core/offload/ram_cache.hpp"
#include "tools/ram_t1_trace.hpp"
#define VJ_DS41_HC_PRE_V2_CPU_EMU 1
#include "ops/kernels/vj_ds41_hc_pre_v2.hip"
#define VJ_IQ_POST_CPU
#include "ops/kernels/vj_ds41_iq1m_peer_post.hip"
#include <cassert>
#define VJ_DS41_CSA_CPU_EMU
#include "ops/kernels/vj_ds41_csa_common.hpp"
using namespace vegajet;
using namespace ds41_iq1m;
namespace {
struct Fake final: ComputeBackend {
    unsigned cursor=0,reserve=0,keys=0,sites=0;
    int fault=0;
    unsigned shared=0,published=0,drained=0;
    bool direct=false;
    float* sink=nullptr;
    unsigned sink_reads=0;
    std::vector<std::vector<float>> resident;
    CsaMode csa_mode() const override { return CsaMode::check; }
    bool chained=false,joined=false,ready=false;
    unsigned consumed=0,projections=0;
    bool inputs=false,peer=false,prepare=true;
    unsigned prepared=0;
    bool prepare_window() const override { return prepare; }
    bool peer_post() const override { return peer; }
    float stream[20480]{},coeff[20]{},mail[3*vjiqpost::stride]{};
    unsigned gathers=0,returns=0;
    PostFlow prev;
    bool input_chain() const override { return inputs; }
    bool ffn_chain() const override {return joined;}
    bool ffn_begin_hc() override {
        assert(joined && ready);ready=false;++consumed;return true;
    }
    CsaMode chain_mode() const override { return chained?CsaMode::check:CsaMode::host; }
    CsaMode hc_mode() const override { return CsaMode::check; }
    CsaMode index_mode() const override { return CsaMode::check; }
    void reset_index() override {cursor=reserve=keys=sites=0;prev={};ready=false;}
    bool publish_keys(unsigned l,unsigned first,unsigned count,const uint8_t* src) override {
        assert(src && count==1 && cursor%40==l && reserve>=(first+1)*(l==20?1:2));
        ++keys;return true;
    }
    bool attention(const CsaFrame& f) override {
        assert(f.ordered(cursor++));
        assert(bool(f.inv_freq)==chained);
        if (direct && prev.direct()) {
            if (f.layer==0) sink=f.rank[0].out;
            for (unsigned r=0;r<3;++r) assert(f.rank[r].out==sink+r*5120);
        }
        for(auto r:f.rank)std::fill_n(r.out,chained?5120:r.heads*512,0.f);
        if(fault==1) f.rank[0].out[0]=1;
        return true;
    }
    bool hc_pre(const HcSite& h) override {
        ++sites;
        if(peer) {
            auto f=h.flow;
            unsigned l=((sites-1)/2)%40;
            assert(f.attention==bool(sites%2) && prev.push==f.consume);
            assert(f.push==(f.attention || (l!=0 && l!=13 && l!=39)));
            if(!f.consume) std::copy_n(h.stream,20480,stream);
            else {
                ++gathers;
                std::fill_n(mail,3*vjiqpost::stride,prev.attention?0.f:.01f);
                vjiqpost::Args arg{uintptr_t(mail),uintptr_t(stream),uintptr_t(coeff),0};
                for(unsigned j=0;j<5120;j++) vjiqpost::lane(arg,j);
                if(f.shadow) assert(!std::memcmp(h.stream,stream,sizeof(stream)));
            }
            if(f.retire) {assert(!f.push);std::copy_n(stream,20480,f.retire);++returns;}
            prev=f;
        }
        vjhcv2::VjDs41HcPreV2Args a{};
        a.x=uintptr_t(peer?stream:h.stream); a.pre_in=uintptr_t(h.carry); a.hc_fn=h.weights.fn;
        a.hc_scale=h.weights.scale; a.hc_base=h.weights.base; a.norm_w=h.weights.norm;
        a.pre=uintptr_t(h.pre);a.post=uintptr_t(h.post);a.comb=uintptr_t(h.comb);a.y=uintptr_t(h.y);
        a.dim=5120;a.n=1;a.flags=1;a.iters=h.iters;a.hc_eps=h.hc_eps;a.norm_eps=h.norm_eps;
        vjhcv2::cpu::run(a);
        std::copy_n(h.post,4,coeff);std::copy_n(h.comb,16,coeff+4);
        assert(bool(h.inputs)==(inputs && sites%2==1));
        if(h.inputs) {
            auto& in=*h.inputs;
            unsigned l=cursor%40;
            assert(in.valid() && in.count()==(l==2 || l==8 || l==14 ? 4u : l==20 ? 3u : 2u));
            projections+=in.count();
            std::fill_n(in.data,HcInputs::offset(in.count()),0.f);
            if(fault==4 && l==2) in.data[2815]=1;
            const bool source=l==2 || l==8 || l==14 || (l>=20 && !(l%4));
            assert(bool(in.prep)==(prepare && !source));
            assert(in.may_skip_y==(peer && !h.flow.shadow && !source));
            if (in.may_skip_y && !in.prep) std::fill_n(h.y,5120,NAN);
            if (in.prep) {
                ++prepared;
                auto& p=*in.prep;
                assert(p.qa_weight && p.kv_weight && p.shadow==h.flow.shadow);
                assert(p.cs[0]==std::cos(float(cursor/40)));
                p.result={};
                vj_csa::window_encode_row(in.data+1280,p.result.window,512);
                if (!p.shadow) {
                    std::fill_n(in.data,1792,NAN);
                    std::fill_n(h.y,5120,NAN);
                }
                if (fault==5) p.result.window[527]^=1;
                if (fault==6) p.result.qa[1279]=1;
            }
        }
        assert(bool(h.router)==(joined && sites%2==0));
        if(h.router) {
            assert(h.logits && !ready); ready=true;
            std::fill_n(h.logits,384,0.f);
            if(fault==3) h.logits[383]=1;
            if(fault==7) h.logits[383]=NAN;
        }
        if(fault==2) h.post[0]=100;
        return true;
    }
    uint64_t upload_dense(uint32_t,const void*,size_t) override {abort();}
    void* upload_resident_expert(uint32_t,const void*,size_t) override {abort();}
    void* alloc_cold_host(size_t) override {abort();}
    bool run_routed_batch(uint32_t,uint32_t,const LayerPlan&,uint32_t,const float*,const std::vector<ds41_iq1m_abi::IqBatchTask>&,bool,float*) override {abort();}
    using Slots=std::vector<ds41_iq1m_abi::IqSlotDesc>;
    bool run_routed_m1(uint32_t,uint32_t,const LayerPlan&,const float*,const Slots&,bool,float*) override {abort();}
    bool run_shared_expert(uint32_t,uint64_t,uint64_t,uint64_t,uint32_t,uint32_t,float,uint32_t,const float*,bool,float*) override {abort();}
    bool run_dense_gemv(uint32_t,uint32_t,uint64_t,uint32_t n,uint32_t,uint32_t m,const float*,bool,float* y) override {
        std::fill_n(y,n*m,0.f);return true;
    }
    bool sync_rank(uint32_t r) override {drained|=1u<<r;return true;}
    bool supports_async_ffn() const override {return true;}
    bool ffn_begin_async(uint32_t r,uint32_t,const float*) override {assert(!joined || r);return true;}
    bool ffn_enqueue_shared(uint32_t r,uint64_t,uint64_t,uint64_t,uint32_t,uint32_t,float) override {
        shared|=1u<<r;return true;
    }
    bool ffn_enqueue_routed_m1(uint32_t,uint32_t,const LayerPlan&,const Slots& s,bool,bool cold) override {return !cold && s.size()==6;}
    bool ffn_enqueue_download(uint32_t,uint32_t) override {return true;}
    bool ffn_submit_async(uint32_t r) override {
        if(fault==7) {assert(shared&(1u<<r));published|=1u<<r;}
        return true;
    }
    bool ffn_wait_read(uint32_t r,uint32_t h,float* y) override {
        if (direct && prev.direct()) {assert(y==sink+r*h);++sink_reads;}
        std::fill_n(y,h,.01f);return true;
    }
};
}
int main(int argc,char** argv) {
    assert(argc==3);
    GgufShardSet g;
    AdoptedImage a;
    PlanOptions opt; opt.placement_path=argv[2];
    std::string err;
    assert(verified_open(g,argv[1],err) && build_plan(g,opt,a.plan,&err));
    Fake fake;
    a.reserve_context=[&](size_t end){fake.reserve=end;return true;};
    for(auto& d:g.build_dense_report().tensors){
        if(d.mode==DenseSplitMode::CpuRam){a.cpu_embedding.resize(d.full_bytes);a.embd_type=d.type;continue;}
        auto& t=a.dense[d.name];t.ggml_type=d.type;
        if(d.type==uint32_t(GgmlType::F32)) {
            t.host_f32.resize(d.full_bytes/4);
            if(d.name.find("_norm.weight")!=std::string::npos) std::fill(t.host_f32.begin(),t.host_f32.end(),1.f);
            if(d.name.find(".hc_")!=std::string::npos) {
                if(d.name.find("_scale")!=std::string::npos)std::fill(t.host_f32.begin(),t.host_f32.end(),.5f);
                else for(unsigned j=0;j<t.host_f32.size();j++)t.host_f32[j]=(int((j*25173u+13849u)>>8&255)-127)*.0001f;
            }
        }
        // AdoptedImage is consumed. Keep device handles alive independently.
        if(!t.host_f32.empty())fake.resident.push_back(t.host_f32);
        for(unsigned r=0;r<3;r++) {
            t.handle[r]=t.host_f32.empty()?1:uintptr_t(fake.resident.back().data());
            t.slice_len[r]=t.host_f32.size();
            if(d.name=="output.weight") { t.slice_len[r]=2;t.slice_off[r]=2*r; }
        }
    }
    ram::Blocking io;ram::Cache tier(io,{});
    a.plan.resident_mask.assign(15360,1);
    std::vector<uint8_t> bytes(4<<20);
    for(unsigned l=0;l<40;l++) for(unsigned e=0;e<6;e++) for(unsigned r=0;r<3;r++)
        assert(tier.add({l,e,r},bytes.data(),bytes.size(),r)==ram::Result::ok);
    T1Trace tap(fake);tap.paired=true;
    assert(tap.open(a,"",&tier));
    Ds41Iq1mEngine engine(tap,tier);
    assert(engine.adopt_preloaded(std::move(a),nullptr,&err));
    for(unsigned i=0;i<14;i++) {
        engine.reset_sequence();
        fake.chained=i>=4;
        fake.joined=i>=7 && i!=9;
        fake.inputs=i>=7 && i!=10;
        fake.peer=i==7 || i==8 || i>=11;
        fake.prepare=fake.peer && i!=13;
        if (i==13) {assert(setenv("VJ_IQ_DIRECT","1",1)==0);fake.direct=true;}
        bool timed=i==0 || i==4 || i==7 || i==13;
        if(i)assert(tap.reset("mock.ffn",timed?&tier:nullptr));
        fake.fault=i==2 || i==6?1:i==3?2:i==9?4:i==10?3:i>=11 && i!=13?i-6:0;
        for(unsigned pos=0;pos<2;pos++) {
            std::vector<float> logits; StepMetrics m;
            tap.prefix={};
            if(timed)tap.clock.begin(tier.stats());
            bool ok=engine.forward_m1(0,pos,logits,&m,&err);
            if(!ok)std::fprintf(stderr,"phase %u %s\n",i,err.c_str());
            if(fake.fault) {assert(!ok && err==(i>=11?"local QA/window mismatch at layer 0":i==9?"local input mismatch: projection 3":i==10?"local router mismatch":i==6?"local chain mismatch":i==2?"local CSA mismatch":"local HC mismatch"));break;}
            assert(ok && tap.step(pos+1));
            assert(tap.prefix.sites==(timed && fake.inputs ? 32u : 0u));
            if(timed){std::ostringstream s;assert(tap.clock.save(s,pos,T1Clock::Clock::now()));}
        }
        if(!fake.fault)assert(fake.cursor==80 && fake.sites==160 && fake.keys==5);
    }
    std::remove("mock.ffn");
    assert(fake.consumed==240 && fake.projections==87*6+8+4);
    assert(fake.prepared==32*4+2);
    assert(fake.sink_reads==2*37*3);
    assert(fake.gathers==77*6 && fake.returns==3*6);
    // Reject a bad route before publishing any packets.
    engine.reset_sequence();fake.fault=7;fake.shared=fake.published=fake.drained=0;
    assert(tap.reset("",&tier));tap.clock.begin(tier.stats());
    std::vector<float> logits; StepMetrics m;
    assert(!engine.forward_m1(0,0,logits,&m,&err) && err=="router failed");
    assert(!fake.shared && !fake.published && !fake.drained);
    assert(tap.close());
    puts("PASS paired metadata-only engine; rejected CSA, HC, attention chain, compressor and router faults before FFN submission");
}
