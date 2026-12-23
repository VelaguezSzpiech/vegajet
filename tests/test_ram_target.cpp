// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_target.hpp"
#include <cassert>
#include <functional>
using namespace vegajet;
using namespace vegajet::ds41_iq1m;
struct SessionMock {
    RamImage image;
    Sizes base{4096,8192,12288};
    std::vector<uint8_t> embedding{1,2};
    size_t reserved=0;
    bool get(){return true;}
    bool reserve_context(size_t n){ reserved=n; return n<=1048576; }
};
struct Adoption {
    struct Tensor { uint32_t ggml_type=0,slice_off[3]{},slice_len[3]{}; uint64_t handle[3]{}; std::vector<float> host_f32; };
    std::unordered_map<std::string,Tensor> dense;
    Ds41Iq1mPlan plan;
    std::vector<uint8_t> cpu_embedding;
    uint32_t embd_type=0;
    std::function<bool(size_t)> reserve_context;
};
struct Backend {
    unsigned sync=0,shared=0,expert=0;
    bool run_shared_expert(unsigned r,uint64_t g,uint64_t,uint64_t,unsigned i,unsigned n,float,unsigned m,const float*,bool add,float* y){
        assert(g==(r+1)*4096 && i==768 && n==5120 && m==1 && !add);
        ++shared; std::fill_n(y,n,r+1); return true;
    }
    bool run_routed_m1(unsigned,unsigned l,const LayerPlan&,const float*,const std::vector<IqPhase::Slot>& slots,bool add,float* y){
        assert(l==7 && slots.size()==3 && add); ++expert;
        for (auto s:slots) for (unsigned j=0;j<5120;j++) y[j]+=s.weight;
        return true;
    }
    bool sync_rank(unsigned){++sync;return true;}
};
int main(){
    SessionMock s;
    auto& a=s.image;
    a.cpu=2; a.hot={256,256,256}; a.permanent.resize(15360); a.layout.resize(46080);
    for (unsigned i=0;i<15360;i++) a.permanent[i]=i%2;
    for (auto& x:a.layout) x.total_bytes=4;
    Ds41Iq1mPlan p; p.layers.resize(40); p.meta.hidden=5120; p.meta.n_experts=384; p.meta.top_k=6;
    for (unsigned l=0;l<40;l++) {
        auto& lp=p.layers[l]; lp.layer=l; lp.hidden=5120;
        for (unsigned r=0;r<3;r++) lp.resident_shard_bytes[r]=lp.cold_even_shard_bytes[r]=4;
    }
    a.dense.push_back({{"token_embd.weight",13,DenseSplitMode::CpuRam,2}});
    a.dense.push_back({{"output_norm.weight",0,DenseSplitMode::Replicated,4,{4,4,4}}});
    auto& t=a.dense.back(); t.host_f32={1};
    for (auto& sl:t.slice) sl={DenseSplitMode::Replicated,0,1,4};
    auto* saved=s.embedding.data(); Adoption dst;
    assert(!transfer_target(s,p,dst)); p.resident_mask=a.permanent;
    assert(transfer_target(s,p,dst) && dst.cpu_embedding.data()==saved && dst.reserve_context(513) && s.reserved==513);
    assert(dst.dense.at("output_norm.weight").host_f32[0]==1 && !transfer_target(s,p,dst));
    TargetFfn hook; assert(!hook.bind(dst));
    for (unsigned l=0;l<40;l++) for (auto n:{"gate","up","down"}) {
        auto& d=dst.dense["blk."+std::to_string(l)+".ffn_"+n+"_shexp.weight"];
        for (unsigned r=0;r<3;r++){d.handle[r]=s.base[r];d.slice_len[r]=768;}
    }
    assert(hook.bind(dst));
    Backend b; ram::Blocking io; std::vector<ram::Slot> slots; int space[3][6]{};
    for (unsigned r=0;r<3;r++) for (unsigned j=0;j<3;j++) slots.push_back({r,&space[r][j],4});
    ram::Cache c(io,slots);
    for (unsigned r=0;r<3;r++) for (unsigned j=0;j<6;j++) assert(c.add({7,j,r},&space[r][3+j/2],4,j%2?r:UINT32_MAX)==ram::Result::ok);
    float x[5120]{},y[5120]; RoutedRow row{{0,1,2,3,4,5},{1,2,3,4,5,6}};
    assert(hook.run(b,c,a,p.layers[7],x,row.ids,row.weights,y));
    assert(b.sync==3 && b.shared==3 && b.expert==6);
    for (auto v:y) assert(v==69);
}
