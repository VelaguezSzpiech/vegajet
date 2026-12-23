// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_dfly_block.hpp"
#include <cassert>
#include <cstdio>
using namespace vegajet;
using namespace ram::dfly;
struct Fake {
    unsigned packets[3]{},sums=0,predicted=0,fail=0;
    struct Arena { uint64_t alloc(size_t,size_t) { return 1ull<<35; } } arena;
    std::array<int,3> devices() const { return {}; }
    bool drain_requested() const { return false; }
    Arena& vram_arena(unsigned) { return arena; }
    bool sdma_upload(unsigned,uint64_t,const void*,size_t) { return true; }
    const char* get_kernel(unsigned,const char* s) { return s; }
    bool enqueue_kernel(unsigned r,const char& symbol,unsigned x,unsigned y,unsigned z,
                        unsigned bx,unsigned by,unsigned bz,const void* ptr,size_t n,bool barrier) {
        assert(x && !(x%256) && y && z==1 && bx==256 && by==1 && bz==1 && barrier);
        ++packets[r];
        std::string name=&symbol;
        if (name=="vj_dfly2_norm") {
            auto& norm=*static_cast<const b6::Norm*>(ptr);
            assert(n==sizeof norm && norm.ready());
            if (norm.mode==b6::Norm::pair && packets[r]>47) {
                auto prev=((r+1ull)<<32)+offsetof(Scratch,previous);
                assert(norm.x2==(predicted?prev:32));
            }
        }
        if (name=="vj_dfly2_fp4_gu") assert(sums%2==1);
        return true;
    }
    bool gather(Addresses) { for (auto v:packets) assert(v==3); return true; }
    bool sum(Addresses,unsigned rows) {
        assert(rows==6 && sums<6);
        for (auto v:packets) assert(v==4+14*(sums/2)+(sums%2?13:7));
        ++sums; return true;
    }
    bool predict(Addresses,Addresses,Addresses,bool more,uint32_t& id) {
        assert(sums==6);
        ++predicted;
        for (auto v:packets) assert(v==50+11*predicted);
        assert(more==(predicted<5));
        id=128000+predicted;
        return fail!=predicted;
    }
};
int main(int argc,char** argv) {
    SafetensorsSet st;
    assert(argc==2 && st.open(argv[1]));
    Fake d;
    Store store;
    assert(store.plan(st,true) && store.load(st,d,store.bytes()));
    std::array<SeedFrame,3> seed;
    std::array<Captured,3> ctx;
    for (unsigned r=0;r<3;r++) {
        seed[r]={uint64_t(r+1)<<32,16,32,48};
        ctx[r]={16,{32,48,64},{80,96,112}};
    }
    uint32_t ids[5]{};
    assert(!draft_block(d,store,d,1048571,5,ctx,seed,ids));
    d.fail=3;
    assert(!draft_block(d,store,d,1048570,5,ctx,seed,ids) && d.predicted==3);
    for (auto id:ids) assert(!id);
    d=Fake{};
    assert(draft_block(d,store,d,1048570,5,ctx,seed,ids));
    for (unsigned i=0;i<5;i++) assert(ids[i]==128001+i);
    std::printf("DERIVED B6 scratch/rank %zu B, local packets/rank %u plus exchanges and head\n",sizeof(Scratch),d.packets[0]);
}
