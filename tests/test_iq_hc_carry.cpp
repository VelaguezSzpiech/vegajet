// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_hc_carry.hpp"
#include <cassert>
#include <cstdio>
#include <vector>
using vegajet::ds41_iq1m::HcCarry;
int main() {
    vegajet::ds41_iq1m::HcStage stage;
    float a[2]{};
    uint64_t va=0;
    for (unsigned i=1;i<=1024;++i) {
        unsigned first=1+i%2;
        assert(!stage.mask && !stage.take(first,a,va));
        stage.publish(a,i*4096ull+100);
        assert(!stage.take(first,a,va) && stage.begin() && !stage.begin());
        assert(!stage.take(0,a,va) && !stage.take(3,a,va));
        assert(!stage.take(first,a+1,va));
        assert(stage.take(first,a,va) && va==i*4096ull+100);
        assert(!stage.take(first,a,va) && stage.mask);
        va=0;
        assert(stage.take(3-first,a,va) && va==i*4096ull+100 && !stage.mask);
    }
    std::vector<unsigned char> gpu(192*1024,0xff), host(gpu.size());
    vegajet::ds41_iq1m::HcMirror mirror;
    for (unsigned site=0;site<80;++site) {
        HcCarry layout{false,!(site&1),site && site!=2 && site!=28};
        if (layout.consume) {
            mirror.append(host.data());
            assert(layout.skip()+layout.upload()+96==layout.status+layout.y());
            for (unsigned i=0;i<80;i++) assert(host[layout.status+20+i]==site+i);
        }
        const bool compare=layout.consume && site%3==0;
        const unsigned offset=compare ? layout.status : 0;
        std::fill(gpu.begin(),gpu.end(),0);
        std::fill(host.begin(),host.end(),0);
        host[offset]=7; // rank-zero status must survive
        host[offset+100]=19; // first byte of projection activation
        for (unsigned i=0;i<96;i++) gpu[offset+4+i]=site+1+i-16;
        gpu[offset]=1;
        assert(!mirror.join(host.data(),gpu.data(),compare));
        gpu[offset]=0;
        if (compare) {
            gpu[81919]=1;
            assert(!mirror.join(host.data(),gpu.data(),true));
            gpu[81919]=0;
        }
        assert(mirror.join(host.data(),gpu.data(),compare));
        assert(host[offset]==7 && host[offset+100]==19);
        assert(!std::memcmp(host.data()+offset+4,gpu.data()+offset+4,96));
    }
    using vegajet::ds41_iq1m::HcStripe;
    unsigned next=HcStripe::slab;
    for (unsigned site=0;site<80;++site) {
        HcStripe s{!(site&1)};
        assert(next==s.offset(site/2));
        next+=s.weights()+s.norm;
        assert(s.rows()%8==0 && s.weights()==s.rows()*(s.attention?5120/32*34:5120*2));
        for (unsigned mode=0;mode<4;++mode) {
            const bool compare=mode==1;
            const unsigned lead=compare || mode==2 ? HcCarry::status:0;
            const unsigned out=s.attention && mode==3 ? 100:20580;
            auto* p=host.data()+lead;
            auto* q=gpu.data()+(compare?lead:0);
            std::fill(gpu.begin(),gpu.end(),0);
            std::fill(host.begin(),host.end(),0);
            std::memset(p+20,site,80);
            std::memset(p+out,51,2*s.tail()+1);
            std::memset(q+100,69,s.tail());
            q[0]=1;
            assert(!s.join(mirror,host.data(),gpu.data(),lead,compare,out));
            q[0]=0;
            assert(s.join(mirror,host.data(),gpu.data(),lead,compare,out));
            for (unsigned i=0;i<2*s.tail()+1;++i)
                assert(p[out+i]==(i>=s.tail() && i<2*s.tail()?69:51));
            for (auto v:mirror.previous) assert(v==site);
        }
    }
    assert(next==HcStripe::bytes);
    const unsigned ctr[]={1600,22528,22532,22536};
    for (bool resident:{false,true}) for (unsigned token=0;token<64;++token) {
        float carry[4]={1,0,0,0};
        unsigned uploads=0,bytes=0;
        for (unsigned site=0;site<80;++site) {
            bool attn=!(site&1), consume=site && site!=2 && site!=28; // Engram at L1 and L14
            HcCarry a{resident,attn,consume};
            assert(!(a.input()%16) && !((a.status+a.pre(attn))%16));
            assert(a.input()!=a.status+a.pre(attn));
            assert(a.output()==(resident ? 20596 : 20580));
            assert(a.status+a.output()+2816*4<gpu.size());
            if (a.upload()) {
                ++uploads;
                bytes+=a.upload();
                std::memset(host.data(),0,a.skip()+a.upload());
                std::memcpy(host.data()+a.stream,carry,16);
                std::memcpy(gpu.data()+a.skip(),host.data()+a.skip(),a.upload());
            }
            unsigned char* scratch=gpu.data()+a.stream+16;
            unsigned char* reply=gpu.data()+a.status;
            // Stale data is allowed only outside the four arrival/release counters.
            for (auto off:ctr) for(unsigned j=0;j<4;++j) assert(!scratch[off+j]);
            for (unsigned j=0;j<4;++j) assert(!reply[j]);
            if (consume) assert(reply[a.post()]==site);
            std::memset(scratch,0xcc,22548);
            for (auto off:ctr) std::memset(scratch+off,0,4);
            float next[4]={float(site+1),float(token),float(site+3),-5};
            // Worst interleaving: the new mix completes before collapse reads pre_in.
            std::memcpy(reply+a.pre(attn),next,16);
            std::memset(reply+a.post(),site+1,80);
            std::memset(reply+a.y(),0xac,20480+2816*4);
            assert(!std::memcmp(gpu.data()+a.input(),carry,16));
            assert(a.valid(reply,carry));
            if (resident && consume) {
                for (unsigned j=0;j<16;++j) {
                    reply[a.pre(!attn)+j]^=1;
                    assert(!a.valid(reply,carry));
                    reply[a.pre(!attn)+j]^=1;
                }
            }
            std::memcpy(carry,next,16);
        }
        assert(uploads==(resident?3u:80u));
        assert(bytes==3*81920+(resident ? 3*(24592+32) : 80*24592));
    }
    std::puts("PASS HC carry: 10240 sites, ping-pong, restarts, stale data and corruption");
}
