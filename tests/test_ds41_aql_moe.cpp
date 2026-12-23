// SPDX-License-Identifier: AGPL-3.0-only
// Standalone: c++ -std=c++17 -I. -ffunction-sections -fdata-sections tests/test_ds41_aql_moe.cpp core/vm_ds41_dispatch.cpp -Wl,--gc-sections -o test_moe
#undef NDEBUG
#include "core/ds41_aql_moe.hpp"
#include "core/kfd_aql.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "ops/kernels/vj_ds41_fitq_act_bridge.hip"
#include "ops/kernels/vj_ds41_fitq_dot4_hdr.hip"
#include <cassert>
#include <cstdio>
using namespace vegajet;
using namespace kfd;

// Dependency edges in ORIGINAL order, independent of production permutation.
// 0 AR, 1 HC, 2 router, 3 groups, 4 input bridge, 5 GU, 6 bridge,
// 7 H128, 8 pack, 9 W4 GU, 10 W4 act, 11 combine, 12 AR, 13 stamp.
static bool ordered(const std::vector<unsigned>& order, const std::vector<uint16_t>& h) {
    unsigned phase[14]{}, p=0;
    for (size_t i=0;i<order.size();++i) phase[order[i]] = (p += (h[i]>>8)&1);
    for (auto [a,b] : {std::pair{0,1},{1,2},{1,4},{1,8},{2,3},{3,5},{4,5},{5,6},{6,7},
                       {3,7},{8,9},{9,10},{2,11},{7,11},{10,11},{11,12},{12,13}})
        if (phase[a]>=phase[b]) return false;
    return true;
}
int main() {
    using namespace ds41moe;
    const char* names[]={"AR","vj_verify_pmc_hc12","vj_ds41_verify_router_onepass_m12","vj_ds41_fitq_groups",
        "vj_ds41_fitq_act_bridge","vj_ds41_fitq_t3_gu_m","vj_ds41_fitq_gu_bridge_m","vj_ds41_fitq_down_h128_m",
        "vj_ds41_fitq_w4_pack","vj_ds41_fitq_w4_gu","vj_ds41_fitq_w4_act","vj_ds41_fitq_w4_combine","AR","vj_kfd_stamp_realtime"};
    LoadedKernel kernels[14]{};
    for (unsigned i=0;i<14;++i) kernels[i].name=names[i];
    for (bool router : {false,true}) {
        std::vector<unsigned> order{0,1,2,3,4,5,6,7,8,9,10,11,12,13};
        std::vector<AqlPrebakedDispatch> d(14);
        for (unsigned i=0;i<14;++i) { d[i].kernel=&kernels[i]; d[i].system_collective=i==0 || i==12; }
        auto base=prebaked_dispatch_headers(d.data(),d.size(),true);
        auto h=base;
        relax(d.data(),h);
        assert(h==base);
        interleave(order.data()+3,router);
        interleave(d.data()+3,router);
        relax(d.data(),h);
        assert(ordered(order,h));
        kernels[5].name=vmds41::kFitqBatchGuG37;
        for (unsigned grid : {36u,37u,72u}) {
            d[6].grid_y=grid;
            auto paired=base;
            relax(d.data(),paired);
            assert(paired==(grid==37 ? h : base));
        }
        kernels[5].name=names[5];
        for (unsigned i=0;i<14;++i) {
            assert(d[i].kernel==&kernels[order[i]]);
            bool clear=i==(router?3:4) || i==5 || i==7 || i==10;
            assert((h[i]^base[i])==(clear?256:0));
        }
        auto corrupt=h;
        corrupt[11]&=~256u;
        assert(!ordered(order,corrupt));
        for (unsigned i=3;i<=11;++i) {
            auto bad=d;
            bad[i].system_collective=1;
            auto t=base;
            relax(bad.data(),t);
            assert(t==base);
            bad=d;
            bad.insert(bad.begin()+i,d.back());
            t=prebaked_dispatch_headers(bad.data(),bad.size(),true);
            auto stamps=t;
            relax(bad.data(),t);
            // An exterior stamp may leave the entire groups-first run intact.
            assert(t[i]==stamps[i] && t[i+1]==stamps[i+1]);
            if (i!=3 || router) assert(t==stamps);
        }
        for (unsigned n=1;n<12;++n) {
            auto t=prebaked_dispatch_headers(d.data(),n,true), saved=t;
            relax(d.data(),t);
            assert(t==saved);
        }
    }
    kernels[9].name=vmds41::kFitqW4GuAct;
    for (bool router : {false,true}) {
        std::vector<AqlPrebakedDispatch> d;
        for (unsigned i : {2,3,4,5,6,7,8,9,11}) {
            d.emplace_back();
            d.back().kernel=&kernels[i];
        }
        interleave(d.data()+1,router);
        auto base=prebaked_dispatch_headers(d.data(),d.size(),true), h=base;
        relax(d.data(),h);
        for (unsigned i=0;i<d.size();++i) {
            bool clear=i==(router?1:2) || i==3 || i==5;
            assert((h[i]^base[i])==(clear?256:0));
        }
        assert(d.back().kernel==&kernels[11] && (h.back()&256));
        d.pop_back(); // truncated before combine: don't relax any packet
        h=prebaked_dispatch_headers(d.data(),d.size(),true);
        auto saved=h;
        relax(d.data(),h);
        assert(h==saved);
    }
    constexpr uint64_t s=0x1000000, bytes=vmds41::kFitqBatchScratch;
    for (unsigned m=2;m<=12;++m) {
        fitq_verify::W4Gu a{1,2,0x2000000,s+plane(m),0x3000000,0x4000000,0x5000000,m,1};
        constexpr uint64_t ids=0x6000000;
        assert(safe_values(a,ids,s,bytes));
        assert(!safe_values(a,s+bytes-1,s,bytes));
        assert(!safe_values(a,ids,UINT64_MAX-8,bytes));
        using namespace vmds41;
        FitqRoute route{0x11000000,0x21000000,0x31000000,a.x,s+12*kFitqScratch,s,16,m};
        auto decode = [&](unsigned stage, auto& args) {
            vmling::Dispatch d;
            std::string why;
            assert(pack_fitq_route(stage,route,&d,&why) && d.args.size()==sizeof args);
            std::memcpy(&args,d.args.data(),sizeof args);
        };
        fitq_act::Args act;
        fitq_hdr::GuArgs gu;
        fitq_verify::GuBridge bridge;
        fitq_hdr::RoutedArgs down;
        decode(0,act);
        decode(kFitqBatchGuStage,gu);
        decode(kFitqBatchBridgeStage,bridge);
        decode(kFitqBatchDownStage,down);
        assert(act.x==a.x && act.out==gu.gate.gemv.act_buf);
        assert(gu.gate.ids==route.ids && down.ids==route.ids);
        assert(gu.gate.gemv.out==bridge.gate && gu.up_out==bridge.up);
        assert(bridge.gate==a.work+plane(m) && bridge.up==bridge.gate+m*6*768*4);
        assert(act.out>=bridge.up+m*6*768*4 && act.out+5136*m==bridge.frames);
        assert(bridge.frames==down.gemv.act_buf && down.gemv.out==s);
        // 8-byte header + 768-byte payload, stride 784; no final pad write.
        assert(bridge.frames+784*6*m-8<=route.ids);
        decode(5,down);
        assert(down.gemv.out==a.work); // negative control: conventional down aliases W4
        vjds41verifyonepass::Args r{a.x,1,0x7000000,2,ids,0x8000000,0,0x9000000,m,128,5120,128,6,0,1,1};
        assert(safe_router(r,a,s,bytes));
        r.count=a.x;
        assert(!safe_router(r,a,s,bytes));
        r.count=s;
        assert(!safe_router(r,a,s,bytes));
    }
    puts("PASS: FITQ phases, header bits, negative controls and M=2..12 VA bounds");
}
