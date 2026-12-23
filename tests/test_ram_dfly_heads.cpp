// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_dfly_heads.hpp"
#include <cassert>
#include <map>
using namespace vegajet;
using namespace ram::dfly;
struct Fake {
    unsigned packets=0,stage=0;
    bool drain=false;
    std::map<std::string,size_t> weights;
    std::array<int,3> devices() const { return {}; }
    bool drain_requested() const { return drain; }
    const char* get_kernel(unsigned,const char* symbol) { return symbol; }
    uint64_t va(unsigned r,const std::string& n) const {
        return weights.at(n)+r*0x10000000;
    }
    bool enqueue_kernel(unsigned r,const char& symbol,unsigned x,unsigned y,unsigned z,
                        unsigned bx,unsigned by,unsigned bz,const void* ptr,size_t n,bool barrier) {
        assert(x && !(x%256) && y && z==1 && bx==256 && by==1 && bz==1 && barrier);
        ++packets;
        auto h=r==2?16u:24u,first=r*24;
        std::string name=&symbol;
        bool corr=stage>=3;
        auto base=uint64_t(r+1)<<32;
        if (name=="vj_dfly2_context") {
            assert(n==sizeof(b6::Context) && x==640*256 && y==3);
            auto& a=*static_cast<const b6::Context*>(ptr);
            assert(a.keys==base && a.ready());
        } else if (name=="vj_dfly2_attn") {
            auto& a=*static_cast<const b6::Attention*>(ptr);
            assert(n==sizeof(a) && x==h*256 && y==(corr?1u:6u));
            assert(a.heads==h && a.slot==(corr?stage-3:0));
            assert(a.keys==base+(corr?2:stage)*640*512*4);
            if (corr) assert(a.relative==va(r,"c.block_rel_bias")+64*first &&
                             a.gate==base+offsetof(HeadScratch,qkv)+(1792+first)*4);
        } else if (name=="vj_dfly2_norm") {
            auto& a=*static_cast<const b6::Norm*>(ptr);
            assert(n==sizeof(a) && a.groups()*256==x && a.phase==base+offsetof(HeadScratch,phase));
            assert(a.y==base+(corr?offsetof(HeadScratch,correction):offsetof(HeadScratch,block)));
        } else {
            assert(name==(corr?"vj_dfly2_proj_m1":"vj_dfly2_proj_m6"));
            auto& a=*static_cast<const b6::Proj*>(ptr);
            assert(n==sizeof(a) && a.ready(x/4));
            if (a.group) assert(a.xstride==h*512 && a.ystride==h*128 && a.group==1024);
            if (a.ystride==hidden) assert(a.add==corr);
        }
        return true;
    }
};
int main() {
    Fake d;
    for (std::string prefix:{"0.","1.","2.","c."}) for (std::string n:{"qkv","rest","wq_b","wo_a","wo_b","q_norm.weight",
        "kv_norm.weight","attn_sink","block_rel_bias","block_sink","block_gate_bias"}) {
        d.weights[prefix+n]=4096*(1+d.weights.size()); d.weights[prefix+n+".s"]=4096*(1+d.weights.size());
    }
    d.weights["freq"]=0x400000;
    HeadRound round;
    std::array<HeadFrame,3> frames;
    std::array<Captured,3> capture;
    for (unsigned r=0;r<3;r++) {
        frames[r]={uint64_t(r+1)<<32,16,32,48};
        capture[r]={16,{32,48,64},{80,96,112}};
    }
    assert(!round.append(d,d,frames,false,0));
    assert(!round.capture(d,1048571,capture,frames));
    assert(round.capture(d,1048570,capture,frames));
    assert(!round.capture(d,12,capture,frames));
    assert(!round.append(d,d,frames,true,0));
    for (unsigned i=0;i<9;i++) {
        d.stage=i;
        assert(round.append(d,d,frames,i>=3,i>=3?i-3:i));
    }
    assert(d.packets==3*(1+3*6+2+5*6));
    HeadRound bad;
    d.drain=true; assert(!bad.capture(d,100,capture,frames));
    d.drain=false; assert(!bad.capture(d,100,capture,frames));
    std::printf("DERIVED HeadScratch=%zu bytes/rank; %u packets all ranks\n",sizeof(HeadScratch),d.packets);
}
