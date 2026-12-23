// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_dfly_reference.hpp"
#include <cassert>
using namespace vegajet;
using namespace ram::dfly;
using namespace ds41_iq1m;
struct Fake {
    struct Arena {
        std::vector<uint8_t> v;
        uintptr_t alloc(size_t n,size_t align) { v.resize(n+align); return align_up(uintptr_t(v.data()),align); }
    } arena[3];
    unsigned pending=0,peak=2;
    bool corrupt=false;
    std::array<int,3> devices() const { return {}; }
    bool drain_requested() const { return false; }
    Arena& vram_arena(unsigned r) { return arena[r]; }
    bool submit_batch(unsigned r) { assert(pending==r); ++pending; return true; }
    bool wait_idle(unsigned r) { assert(pending==3-r); --pending; return true; }
    bool download_from_vram(unsigned,void* p,uintptr_t va,size_t n) { assert(!pending); std::memcpy(p,(void*)va,n); return true; }
    bool upload_to_vram(unsigned,uintptr_t va,const void* p,size_t n) { assert(!pending); std::memcpy((void*)va,p,n); return true; }
    bool run_dense_gemv(unsigned r,unsigned type,uint64_t va,unsigned rows,unsigned k,unsigned m,const float* x,bool add,float* y) {
        assert(type==13 && va==4096*(r+1) && rows==43093+(r==0) && k==5120 && m==1 && !add);
        for (unsigned j=0;j<k;j++) assert(x[j]==8);
        std::fill_n(y,rows,-1.f); y[rows-1]=(r>=peak?1.f:0.f);
        if (corrupt && r==2) y[0]=NAN;
        return true;
    }
    bool sync_rank(unsigned) {return true;}
};
int main() {
    Fake d;
    ReferenceTP<Fake,Fake> bridge(d,d);
    RamImage image;
    size_t rb=ggml_row_bytes(13,5120);
    std::vector<uint8_t> emb(129280*rb);
    image.dense.push_back({{"token_embd.weight",13,DenseSplitMode::CpuRam,emb.size()}, {}});
    image.dense.push_back({{"output.weight",13,DenseSplitMode::RowSplitEven,emb.size(),{43094*rb,43093*rb,43093*rb}}, {}});
    image.slab.fill(43094*rb);
    assert(bridge.open(image,{4096,8192,12288},emb));
    std::vector<float> p[3],h(hidden,2),e[3];
    Addresses part,attn{},next;
    for (unsigned r=0;r<3;r++) {
        p[r].assign(6*hidden,r+1); e[r].assign(hidden,123);
        part[r]=uintptr_t(p[r].data()); next[r]=uintptr_t(e[r].data()); attn[r]=uintptr_t(h.data());
    }
    assert(bridge.gather(part));
    for (auto& row:p) for (unsigned j=0;j<hidden;j++) assert(row[j]==1+(j>=1728)+(j>=3456));
    for (unsigned r=0;r<3;r++) std::fill(p[r].begin(),p[r].end(),float(r+1));
    for (unsigned id: {129279u,86186u,43093u}) {
        uint32_t winner=0;
        assert(bridge.predict(part,attn,next,true,winner) && winner==id);
        --d.peak;
    }
    for (auto& row:e) for (auto v:row) assert(v==0);
    uint32_t token=0;
    d.corrupt=true; assert(!bridge.predict(part,attn,next,false,token));
    assert(bridge.sum(part,6));
    for (auto& row:p) for (auto v:row) assert(v==6);
}
