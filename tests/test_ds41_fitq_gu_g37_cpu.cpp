// SPDX-License-Identifier: AGPL-3.0-only
// CPU only: exact dispatch and first-owner scatter, independent of HIP.
#undef NDEBUG
#include "core/ds41_dispatch_hot.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "ops/kernels/vj_ds41_fitq_verify.hpp"
#include <array>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>

namespace {
using namespace fitq_verify;
using namespace vegajet::vmds41;
constexpr char flag[]="VJ_DS41_FITQ_GU_M12_G37";
constexpr U capacity=slots*max_m, experts=128;
using Ids=std::array<U,capacity>;
// Distinguish frame, mask, first occurrence and bank, including duplicate slots.
using Slot=std::array<U,4>;
using Image=std::array<Slot,capacity>;

bool scatter(const Ids& ids,U m,U grid,Image& out,bool corrupt=false) {
    const U count=m*slots;
    std::array<Group,capacity> groups{};
    for (U p=0;p<count;++p) classify(ids.data(),p,m,experts,&groups[p]);
    std::array<U,capacity> visits{},writes{};
    // Use the active prefix for smaller widths: only M12 is dispatched paired.
    for (U y=0;y<grid;++y) {
        for (U p=y;p<count;p=grid==72 ? count : corrupt ? p+36 : gu_next_job(p)) {
            if (++visits[p]!=1) return false;
            const auto& g=groups[p];
            if (g.id>=experts) {
                out[p]={};
                ++writes[p];
                continue;
            }
            for (U t=0;t<g.count;++t) {
                const U owner=g.owner[t];
                for (U bits=owner&63;bits;bits&=bits-1) {
                    const U dst=((owner>>8)&15)*slots+__builtin_ctz(bits);
                    if (dst>=count || ++writes[dst]!=1) return false;
                    out[dst]={g.id,p,owner,frame_offset(owner,false)};
                }
            }
        }
    }
    for (U p=0;p<count;++p) if (visits[p]!=1 || writes[p]!=1) return false;
    return true;
}

void check(const Ids& ids,U m) {
    Image ref{},linear{},paired{};
    for (U p=0;p<m*slots;++p) if (ids[p]<experts) {
        U first=0, mask=0, token=p/slots;
        while (ids[first]!=ids[p]) ++first;
        for (U j=0;j<slots;++j) if (ids[token*slots+j]==ids[p]) mask|=1u<<j;
        ref[p]={ids[p],first,token*256+mask,token*5136};
    }
    assert(scatter(ids,m,72,linear) && scatter(ids,m,37,paired));
    assert(!std::memcmp(&linear,&ref,sizeof ref));
    assert(!std::memcmp(&paired,&linear,sizeof linear));
    if (m==12) assert(!scatter(ids,m,37,paired,true)); // offset 36 aliases job 36
}

void template_keys() {
    using namespace vegajet;
    vmengine::RankState rank{};
    vmplan::TokenPlan plan{};
    const auto key=[&](U m) {
        return vmengine::ds41hot::ds41_template_key(plan,rank,m,0,1,false,false,false,false,false,false,
                                                   false,false,false,false,false,false,false);
    };
    rank.ds41_g37_generation=7;
    unsetenv(flag);
    auto stock=key(12), m6=key(6);
    setenv(flag,"1",1);
    auto paired=key(12);
    assert(paired.fitq_g37 && !(paired==stock) && key(6)==m6);
    rank.ds41_g37_generation=8;
    assert(!(paired==key(12)) && key(6)==m6);
    vmengine::ds41hot::ds41_bind_template_rank(paired,rank,0,1,false);
    assert(paired==key(12));
    unsetenv(flag);
    assert(key(12)==stock);
}

void dispatch(U m) {
    FitqRoute r{0x10000000,0x20000000,0x30000000,0x40000000,0x50000000,0x60000000,experts,m};
    for (unsigned stage=0;stage<=kFitqRawDownH128Stage;++stage) {
        vegajet::vmling::Dispatch stock;
        unsetenv(flag);
        const bool ok=pack_fitq_route(stage,r,&stock,nullptr);
        if (stage==kFitqBatchGuStage) {
            assert(ok==(m>1));
            if (ok) assert(stock.grid_y==6*m && stock.grid_x==48*512 && stock.wg_x==512 &&
                           stock.kernarg_bytes==88 && stock.symbol==kFitqBatchGu);
        }
        for (auto v : {"1","0","01","true",""}) {
            setenv(flag,v,1);
            vegajet::vmling::Dispatch d;
            assert(pack_fitq_route(stage,r,&d,nullptr)==ok);
            if (!ok) continue;
            const bool paired=m==12 && stage==kFitqBatchGuStage && !std::strcmp(v,"1");
            assert(d.args==stock.args && d.kernarg_bytes==stock.kernarg_bytes && d.wg_x==stock.wg_x);
            assert(d.grid_x==stock.grid_x && d.grid_z==stock.grid_z && d.grid_y==(paired ? 37 : stock.grid_y));
            assert(d.symbol==(paired ? kFitqBatchGuG37 : stock.symbol));
            assert(d.object==(paired ? "vj_ds41_fitq_t3_gu_m_g37.hsaco" : stock.object));
        }
    }
    unsetenv(flag);
}
} // namespace

int main() {
    template_keys();
    std::mt19937 rng(906);
    for (U m=1;m<=max_m;++m) {
        dispatch(m);
        Ids ids{};
        check(ids,m); // every slot the same expert, fanout 1..12
        for (U p=0;p<capacity;++p) ids[p]=p;
        ids[1]=ids[0]; ids[2]=~0u; ids[3]=experts; // duplicate/invalid followed by live jobs
        ids[71]=ids[38]; ids[70]=ids[38]; ids[40]=~0u;
        check(ids,m);
        for (U trial=0;trial<256;++trial) {
            for (auto& id:ids) id=rng()%7 ? rng()%(1+trial%experts) : ~0u;
            check(ids,m);
        }
    }
    std::puts("PASS: M1..12 dispatch and 3096 bit-exact 37/72 routing cases; offset 36 rejected");
}
