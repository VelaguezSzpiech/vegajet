// SPDX-License-Identifier: AGPL-3.0-only
// Metadata-only adoption. Real shapes, placement and host compressor;
// synthetic zero weights, emulated packets and no GPU device.
#include "core/ds41_iq1m_prefill_engine.hpp"
#include "core/offload/ram_target.hpp"
#include <cassert>
#include <cstdio>
using namespace vegajet;
using namespace ds41_iq1m;
namespace {
struct Session:ram::Tier {
    RamImage image;
    std::vector<uint8_t> embedding;
    uint64_t base[3]={1ull<<35,2ull<<35,3ull<<35};
    unsigned live=0,issued=0;
    size_t reserved=0;
    bool reserve_context(size_t end) {assert(!live); reserved=std::max(reserved,end);return true;}
    ram::Tier* get(){return this;}
    using R=ram::Result;
    R add(ram::Key,const void*,size_t,uint32_t) override {abort();}
    R fetch(ram::Key k,ram::Lease& a,uint32_t r) override {
        assert(r==k.shard && reserved && k.layer<40 && k.expert<384);
        ++live;
        auto& lay=image.layout[3*(k.layer*384+k.expert)+r];
        a={reinterpret_cast<void*>(base[r]),lay.total_bytes,r,++issued};return R::ok;
    }
    R wait(const ram::Lease&) override {assert(live);return R::ok;}
    R release(const ram::Lease&) override {assert(live);--live;return R::ok;}
    void guess(ram::Key,uint32_t) override {abort();}
    ram::Stats stats() const override {return {};}
};
struct Mock:ComputeBackend {
    alignas(256) uint8_t stage[3][344064],ed[3][737280],y[3][1572864],ea[3][147456];
    alignas(256) uint8_t ring[3][CsaFrame::ring_total],plane[3][4][2000*288],keys[3][4][2000*68];
    struct {void* host_ptr; uint64_t va,size;} host_stage_{stage,uintptr_t(stage),sizeof(stage)};
    struct {uint64_t x_off;} hstage_[3]{};
    struct {uint64_t y_f32,ed_f32,ea_f32;} scratch_[3]{};
    bool fp32_act_ref_=true,chained_=true,split_csa_=true,radix_=true;
    struct {bool push=false;} flow_;
    unsigned ready_mask_=0,sites=0;
    uint64_t kv_cursor_=0,scores_=1,rings_[3],kv_[3][4];
    IndexState index_{};
    Mock& dev_=*this;
    Mock() {
        index_.compact=true;
        for (unsigned r=0;r<3;r++) {
            rings_[r]=uintptr_t(ring[r]);
            hstage_[r]={r*sizeof(stage[r])};
            scratch_[r]={uintptr_t(y[r]),uintptr_t(ed[r]),uintptr_t(ea[r])};
            for (unsigned j=0;j<4;j++) {
                kv_[r][j]=uintptr_t(plane[r][j]);
                if (r) index_.peers[r-1][j]=uintptr_t(keys[r][j]);
                else index_.plane[j].va=uintptr_t(keys[0][j]);
            }
        }
    }
    bool publish_keys(unsigned l,unsigned first,unsigned count,const uint8_t* src) override {
        assert(first+count<=2000 && index_.address(l,first,count));
        for (auto& rank:keys) std::memcpy(rank[IndexState::source(l)]+first*68,src,count*68);
        index_.published(l,first+count);return true;
    }
    bool download_from_vram(unsigned,uint8_t* p,uint64_t src,size_t size) {
        std::memcpy(p,reinterpret_cast<void*>(src),size);return true;
    }
    bool enqueue_memcpy_async(unsigned,uint64_t dst,uint64_t src,unsigned n) {
        std::memcpy(reinterpret_cast<void*>(dst),reinterpret_cast<void*>(src),n);return true;
    }
    const char* kernel(unsigned,const std::string&) {return "k";}
    template<class T> bool enqueue_kernel(unsigned,char,unsigned,unsigned,unsigned,unsigned,unsigned,unsigned,
                                          const T* a,size_t,bool ordered) {
        assert(ordered);
        if constexpr (std::is_same_v<T,vjhcv2::VjDs41HcPreV2Args>) {
            sites+=a->n;
            assert(a->n && a->n<=8 && a->dim==5120 && !(a->x%16) && !(a->y%16) && !(a->pre_in%16));
            for (unsigned i=0;i<a->n;i++) assert(!reinterpret_cast<uint32_t*>(a->status)[i]);
            std::memset(reinterpret_cast<void*>(a->pre),0,96*a->n);
            std::memset(reinterpret_cast<void*>(a->y),0,20480*a->n);
        } else if constexpr (std::is_same_v<T,ds41_iq1m_dense_abi::DenseBf16Args>) {
            for (unsigned i=0;i<a->m_tokens;i++)
                std::fill_n(reinterpret_cast<float*>(a->y_out)+i*a->y_stride,a->rows,a->rows==512?.125f:0.f);
        } else if constexpr (std::is_same_v<T,IndexState::Select>) {
            assert(a->n>512 && a->n<=2000);
            auto* ids=reinterpret_cast<int32_t*>(a->sel);
            for (unsigned j=0;j<512;j++) ids[j]=a->n-512+j;
        } else if constexpr (std::is_same_v<T,PrefillChain::Mla>) {
            auto* ids=reinterpret_cast<int32_t*>(a->sel);
            assert(a->n_sel==std::min(512u,a->cmp_visible));
            for (unsigned j=0;j<a->n_sel;j++) assert(ids[j]==int(a->cmp_visible-a->n_sel+j));
        } else if constexpr (std::is_same_v<T,ds41_iq1m_dense_abi::DenseF32Args>) {
            for (unsigned i=0;i<a->m_tokens;i++) std::fill_n(reinterpret_cast<float*>(a->y_out)+i*a->y_stride,a->rows*a->n_groups,0.f);
        }
        return true;
    }
    bool submit_batch(unsigned){return true;}
    bool wait_idle(unsigned){return true;}
    bool input_chain() const override{return true;}
    bool ffn_chain() const override{return true;}
    CsaMode index_mode() const override{return CsaMode::device;}
    CsaMode hc_mode() const override{return CsaMode::device;}
    CsaMode chain_mode() const override{return CsaMode::device;}
    bool hc_pre(const HcSite& h) override {
        ++sites;
        std::fill_n(h.y,5120,0.f); std::fill_n(h.pre,4,0.f); std::fill_n(h.post,4,0.f); std::fill_n(h.comb,16,0.f);
        if (h.inputs) {assert(h.inputs->valid());std::fill_n(h.inputs->data,1792+512*(h.inputs->count()-2),.125f);}
        else {assert(h.router && h.logits);std::fill_n(h.logits,384,0.f);}
        return true;
    }
    uint64_t upload_dense(uint32_t,const void*,size_t) override {abort();}
    void* upload_resident_expert(uint32_t,const void*,size_t) override {abort();}
    void* alloc_cold_host(size_t) override {abort();}
    bool run_routed_batch(uint32_t,uint32_t,const LayerPlan&,uint32_t,const float*,const std::vector<ds41_iq1m_abi::IqBatchTask>&,bool,float*) override {abort();}
    bool run_routed_m1(uint32_t,uint32_t,const LayerPlan&,const float*,const std::vector<ds41_iq1m_abi::IqSlotDesc>&,bool,float*) override {abort();}
    bool run_shared_expert(uint32_t,uint64_t,uint64_t,uint64_t,uint32_t,uint32_t,float,uint32_t,const float*,bool,float*) override {abort();}
    bool run_dense_gemv(uint32_t,uint32_t,uint64_t,uint32_t n,uint32_t,uint32_t m,const float*,bool,float* dst) override {
        std::fill_n(dst,n*m,0.f);return true;
    }
    bool sync_rank(uint32_t) override {return true;}
};
}
int main(int argc,char** argv) {
    assert(argc==3 || (argc==4 && !std::strcmp(argv[3],"--long")));
    GgufShardSet g; Session s; PlanOptions opt; opt.placement_path=argv[2];
    Ds41Iq1mPlan plan;std::string err;
    assert(verified_open(g,argv[1],err) && s.image.build(g,argv[2],{900000000,900000000,900000000}) && build_plan(g,opt,plan,&err));
    s.embedding.resize(s.image.cpu);
    for (auto& d:s.image.dense) {
        if (d.info.type==uint32_t(GgmlType::F32)) d.host_f32.assign(d.info.full_bytes/4,1.f);
        uint64_t first=0;
        for (unsigned r=0;r<3;r++) {
            auto size=d.info.card_bytes[r];
            // No dense payload read. Only output, shared and Engram use
            // nonreplicated slice lengths in this synthetic backend.
            uint64_t extent=d.info.name=="output.weight"?129280:
                d.info.name.find("engram_kv")!=std::string::npos?6144:2304;
            if (d.info.mode==DenseSplitMode::Replicated) extent=d.host_f32.empty()?1:d.host_f32.size();
            uint64_t n=size*extent/d.info.full_bytes;
            d.slice[r]={d.info.mode,first,n,size};
            if (d.info.mode!=DenseSplitMode::Replicated) first+=n;
        }
    }
    AdoptedImage a;assert(transfer_target(s,std::move(plan),a));
    static Mock b;
    Ds41Iq1mEngine e(b,s);
    assert(e.adopt_preloaded(std::move(a),nullptr,&err));
    unsigned engram=0;
    e.set_engram_provider([&](uint32_t l,int32_t,unsigned pos,std::vector<float>& v,std::string*){
        assert((l==1 || l==14) && pos<s.reserved); ++engram;v.assign(6144,0.f);return true;
    });
    int32_t tokens[64]{};
    unsigned pos=0,events=0;
    const unsigned limit=argc==4?2000:72;
    while (pos<limit) {
        unsigned n=pos?std::min(64u,limit-pos):1;
        std::vector<int32_t> expected(n*8*512,-1);
        for (unsigned i=0;i<n;i++) for (unsigned site=0;site<8;site++) {
            unsigned visible=(pos+i+1)/(site<3?2:1),count=std::min(512u,visible);
            for (unsigned j=0;j<count;j++) expected[(8*i+site)*512+j]=visible-count+j;
        }
        auto emit=[&](unsigned p,const auto& values){assert(values.size()==129280 && p==events++);return true;};
        if (!PrefillEngine::step(e,b,s.image,tokens,pos,n,true,emit,err,expected.data())) {
            std::fprintf(stderr,"FAIL %u: %s\n",pos,err.c_str());return 1;
        }
        pos+=n;
        assert(e.seq_pos()==pos && s.reserved==pos && b.kv_cursor_==pos*40 && !s.live);
    }
    std::vector<uint8_t> bytes;
    assert(PrefillEngine::snapshot(e,b,bytes) && events==pos && engram==2*pos && b.sites==80*pos);
    b.keys[2][3][0]^=1;
    assert(!PrefillEngine::snapshot(e,b,bytes));
    std::printf("PASS whole prefill real shape mock %u rows, poisoned replica rejected\n",pos);
}
