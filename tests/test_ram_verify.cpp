// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_verify.hpp"
#include "core/offload/ram_iq.hpp"
#include <cassert>
using namespace vegajet;
using namespace ram;
using namespace ds41_iq1m;
namespace {
struct Target {
    RamImage image;
    int src[40][36][3],dst[108];
    Blocking io;
    std::vector<Slot> slots() {
        std::vector<Slot> s;
        for (unsigned j=0;j<108;j++) s.push_back({j%3,dst+j,4});
        return s;
    }
    Cache cache{io,slots()};
    unsigned reject=6,pos=0,n=0,kept=0;
    bool corrupt=false,split=true;
    Head used=Head::raw;
    unsigned ring[128]{},backup[128]{};
    Target() {
        image.permanent.resize(15360); image.layout.resize(46080);
        for (unsigned l=0;l<40;l++) for (unsigned e=0;e<36;e++) {
            image.permanent[l*384+e]=e%2;
            for (unsigned r=0;r<3;r++) {
                src[l][e][r]=int((l*36+e)*3+r);
                assert(cache.add({l,e,r},&src[l][e][r],4,e%2?r:any_rank)==Result::ok);
                image.layout[(l*384+e)*3+r].total_bytes=4;
            }
        }
    }
    bool draft(Head h,unsigned,uint32_t a,unsigned depth,uint32_t* b) {
        used=h;
        for (unsigned j=0;j<depth;j++) b[j]=a+j+1+(j>=reject?100:0);
        return true;
    }
    bool begin(unsigned start,unsigned rows) {
        pos=start; n=rows; std::copy_n(ring,128,backup);
        return cache.reserve_context(pos+n)==Result::ok;
    }
    bool verify(const uint32_t* in,unsigned m,uint32_t* next,VerifyTraffic<>& t) {
        RoutedRow picks[6]{};
        for (unsigned i=0;i<m;i++) {
            next[i]=in[i]+1; ring[(pos+i)%128]=in[i];
            for (unsigned j=0;j<6;j++) picks[i].ids[j]=6*i+j;
        }
        if (corrupt) next[m-1]=UINT32_MAX;
        for (unsigned l=0;l<40;l++) if (!routed(cache,image,l,picks,m,
            [](const IqPhase&){return true;},[]{return true;},split,nullptr,0,&t)) return false;
        return true;
    }
    bool finish(unsigned keep) {
        kept=keep;
        for (unsigned i=keep;i<n;i++) ring[(pos+i)%128]=backup[(pos+i)%128];
        return true;
    }
};
}
int main() {
    Target t;
    Verified out;
    Greedy policy(Head::dfly_fp4);
    assert(policy.step(t,t.cache,0,10,6,300,299,out) && out.proposed==0);
    for (bool split:{false,true}) for (unsigned reject=0;reject<=5;reject++) {
        t.split=split; t.reject=reject;
        assert(policy.step(t,t.cache,127,10,6,300,299,out,5));
        assert(out.emitted==reject+1 && t.kept==out.emitted && t.used==Head::dfly_fp4);
        for (unsigned j=0;j<6;j++) {
            if (j<=reject) assert(out.ids[j]==11+j && t.ring[(127+j)%128]==10+j);
            else assert(t.ring[(127+j)%128]==t.backup[(127+j)%128]);
            assert(out.traffic.cold[j]==40*3*(j+1));
            for (auto v:out.traffic.bytes[j]) assert(v==out.traffic.cold[j]*4);
        }
    }
    assert(!policy.step(t,t.cache,0,10,6,300,299,out,1));
    assert(policy.step(t,t.cache,1048570,10,6,300,299,out,1));
    assert(!policy.step(t,t.cache,1048571,10,6,300,299,out,1));
    assert(policy.step(t,t.cache,1048571,10,6,300,299,out) && out.proposed==0);
    Greedy ds(Head::dspark44);
    assert(!ds.step(t,t.cache,99,10,6,300,299,out,4));
    assert(ds.step(t,t.cache,99,10,6,300,12,out,3) && out.emitted==2 && t.used==Head::dspark44);
    assert(!ds.step(t,t.cache,1048575,10,6,300,299,out,1));
    assert(ds.step(t,t.cache,1048575,10,6,300,299,out) && out.emitted==1);
    assert(!ds.step(t,t.cache,1048576,10,6,300,299,out));
    t.corrupt=true;
    assert(!ds.step(t,t.cache,125,10,6,300,299,out,3) && !t.kept);
    assert(std::equal(t.ring,t.ring+128,t.backup));
}
