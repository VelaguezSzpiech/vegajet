// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_depth.hpp"
#include <cassert>
using namespace vegajet::ram;
int main() {
    constexpr auto ok=Result::ok;
    int src[24],dst[12];
    std::vector<Slot> slots;
    for (unsigned j=0;j<12;j++) slots.push_back({j%3,dst+j,4});
    Blocking io; Cache c(io,slots); Batch batch(c,3);
    for (unsigned j=0;j<24;j++) {
        unsigned r=j%3, e=(j/3)%4, l=j/12;
        src[j]=j;
        // Rank zero critical in layer 0; rank two in layer 1.
        assert(c.add({l,e,r},src+j,4,e==0 || r!=l*2 ? r : any_rank)==ok);
    }
    VerifyTraffic<3,2> t;
    uint32_t route[]={1,0,1,2,3,2};
    for (unsigned l=0;l<2;l++) {
        assert(t.submit(batch,l,route,3,{1,1,1})==ok && batch.wait()==ok);
        for (unsigned j=0;j<6;j++) for (unsigned r=0;r<3;r++) {
            auto& lease=batch.data()[3*t.index[j]+r];
            assert(*static_cast<const int*>(lease.data)==int(l*12+3*route[j]+r));
        }
        assert(batch.complete()==ok);
    }
    for (unsigned d=0;d<3;d++) {
        assert(t.cold[d]==2*(d+1) && t.bytes[d][0]==4*(d+1) && t.bytes[d][1]==0);
        assert(std::fabs(t.link_us[d]-.008*(d+1))<1e-10);
    }
    auto old=t.bytes;
    assert(t.submit(batch,1,route,3,{1,1,1})==ok && t.bytes==old && batch.complete()==ok);
    Depth<> policy;
    assert(!policy.choose().depth);
    VerifyTraffic<> profile;
    profile.layers=40;
    double costs[]={9500,17180,20360,23680,26890,29230};
    for (unsigned d=0;d<6;d++) {
        profile.rows=d+1;
        profile.link_us[d]=17506.624*(1+.8*d);
        double wait=profile.link_us[d];
        for (unsigned k=0;k<10000;k++) {
            unsigned accepted=0;
            while (accepted<d && k<10000*std::pow(.85,accepted+1)) ++accepted;
            assert(policy.record(profile,accepted,costs[d]+wait,wait));
        }
    }
    assert(policy.choose().depth==2 && std::abs(policy.choose().us_per_token-25608)<10);
    assert(policy.choose(1).depth==1 && policy.choose(0).depth==0);
    assert(!policy.record(profile,6,1,1) && !policy.record(profile,0,1,2));
}
