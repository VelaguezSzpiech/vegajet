// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_ds41_dispatch.hpp"
#include "core/vjpack_manifest.hpp"
#include "tests/ds41_plan_fixture.hpp"
#include "ops/kernels/vj_ds41_fitq_gu.hip"
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

// Model the unchanged inverse dispatch on both rotated output pairs.
static void inverse128(float* v,const uint32_t* signs) {
    for (unsigned m=1;m<128;m*=2) for (unsigned j=0;j<128;++j) if (!(j&m)) {
        float a=v[j], b=v[j+m];
        v[j]=a+b; v[j+m]=a-b;
    }
    for (unsigned j=0;j<128;++j)
        v[j]=fitq_hdr::sign(v[j]*0.08838834764831844f,uint64_t(signs),j);
}

namespace {
using namespace fitq_hdr;
using namespace vegajet;
struct Quad { U x,y,z,w; };
// Independent row-at-a-time window decode, without the LDS transpose.
int separate(const U* w,const Quad* x,U row) {
    U start=48*row, first=window_start<12>(start>>5);
    int acc=0;
    for (U t=0;t<320;++t,w+=24) {
        Quad q;
        std::memcpy(&q,w+first,sizeof q);
        Row r=window_decode<12>(q,w[23],start);
        acc+=block(r,x[t].x,x[t].y,x[t].z,x[t].w);
    }
    return acc;
}
void fused(const U* const banks[2],const Quad* x,int (&out)[2][16],bool corrupt) {
    for (U wave=0;wave<4;++wave) {
        int acc[2][2][64]={};
        U words[256]={};
        for (U tile=8*wave;tile<320;tile+=32) {
            Quad q[64];
            for (U l=0;l<64;++l) q[l]=x[tile+(l&7)];
            for (U b=0;b<2;++b) {
                for (U l=0;l<48;++l)
                    std::memcpy(words+m1_store_word(l),banks[b]+24*tile+4*l,4*sizeof(U));
                if (corrupt && b && !tile) words[23]^=0xffffffffu;
                for (U l=0;l<64;++l) m1_pair(words,l,q[l],acc[b][0][l],acc[b][1][l]);
            }
        }
        for (U b=0;b<2;++b) for (U r=0;r<2;++r) {
            auto& a=acc[b][r];
            for (U mask : {1u,2u,7u}) {
                int tmp[64];
                for (U l=0;l<64;++l) tmp[l]=a[l]+a[l^mask];
                std::memcpy(a,tmp,sizeof tmp);
            }
            for (U p=0;p<8;++p) out[b][2*p+r]+=a[8*p];
        }
    }
}
}
int main() {
    using namespace vegajet;
    using namespace fitq_hdr;
    auto env=[](const char* key)->const char* {return !std::strcmp(key,"VJ_DS41_FITQ_GU_FUSE") ? "1" : nullptr;};
    if (!vmplan::ds41_toggles_from_env(env).fitq_gu_fuse ||
        vmplan::ds41_toggles_from_env([](const char*)->const char* {return nullptr;}).fitq_gu_fuse) return 1;
    auto spec=ds41_plan_test::fixture();
    spec.toggles.k7_moe=true;
    for (auto& l:spec.layers) {
        l.fitq_signed=true;
        l.fitq_format=vjpack::manifest::VJ_FMT_FITQ_T3;
    }
    for (bool on:{false,true}) {
        spec.toggles.fitq_gu_fuse=on;
        auto plan=vmplan::lower_ds41(spec,ds41_plan_test::recipe,3);
        std::vector<unsigned> order=on ? std::vector<unsigned>{0,7,3,4,5,6} : std::vector<unsigned>{0,1,2,3,4,5,6};
        size_t n=0,markers=0;
        for (const auto& l:plan.launches) {
            if (l.tag==vmds41::kTagFitq) {
                VJ_CHECK(l.attrs.at("fitq_stage")==order[n++%order.size()]);
                if (on) VJ_CHECK(l.io.front().find("fq2")==std::string::npos);
            }
            markers+=l.attrs.count("fitq_gu_fuse");
        }
        VJ_CHECK(n==40*order.size() && markers==(on ? 40u : 0u));
    }
    vmds41::FitqRoute route{0x100000000,0x200000000,0x300000000,0x400000000,0x500000000,0x600000000,384};
    vmling::Dispatch d;
    std::string why;
    auto pack=[&](U stage,auto& a) {
        if (!vmds41::pack_fitq_route(stage,route,&d,&why) || d.args.size()!=sizeof a || d.kernarg_bytes!=sizeof a) return false;
        std::memcpy(&a,d.args.data(),sizeof a);
        return true;
    };
    RoutedArgs gate{},up{};
    GuArgs gu{};
    unsetenv("VJ_DS41_FITQ_GU_R");
    if (!pack(1,gate) || !pack(2,up) || !pack(vmds41::kFitqGuStage,gu) || d.grid_x!=48*256 ||
        d.grid_y!=6 || d.wg_x!=256 || d.symbol!="vj_ds41_fitq_t3_gu_hdr" || d.object!="vj_ds41_fitq_gu.hsaco" ||
        std::memcmp(&gate,&gu.gate,sizeof gate)) return 1;
    const auto stock = d;
    for (auto v : {"1", "0", "true", "01"}) {
        setenv("VJ_DS41_FITQ_GU_R", v, 1);
        VJ_CHECK(pack(vmds41::kFitqGuStage,gu));
        VJ_CHECK(d.object == (!std::strcmp(v, "1") ? "vj_ds41_fitq_gu_r.hsaco" : stock.object));
        VJ_CHECK(d.symbol == stock.symbol && d.args == stock.args && d.grid_x == stock.grid_x &&
                 d.grid_y == stock.grid_y && d.wg_x == stock.wg_x);
    }
    unsetenv("VJ_DS41_FITQ_GU_R");
    bool used[64]={};
    for (U l=0;l<64;++l) {
        U j=m1_store_word(l);
        VJ_CHECK(j<256 && !(j&3) && !used[j/4]);
        used[j/4]=true;
    }
    std::mt19937 rng(2098987);
    Quad x[320];
    for (auto& q:x) q={U(rng()),U(rng()),U(rng()),U(rng())};
    Header h{0.00391f,0};
    for (U i=0;i<5120;++i) h.sum_q+=reinterpret_cast<const int8_t*>(x)[i];
    U mismatches=0,caught=0,post_mismatches=0;
    int ids[]={383,-1,0,384,13,13};
    for (U slot=0;slot<6;++slot) {
        GemvArgs ref=select_slot(up,slot,ids[slot]), got=gu_up(gu,slot,ids[slot]);
        if (std::memcmp(&ref,&got,sizeof ref)) return 1;
        float separate_y[2][768], fused_y[2][768];
        for (U band=0;band<48;++band) {
            U data[2][320*24];
            for (auto& bank:data) for (auto& v:bank) v=rng();
            const U* banks[]={data[0],data[1]};
            int acc[2][16]={},bad[2][16]={};
            fused(banks,x,acc,false);
            if (!band) fused(banks,x,bad,true);
            for (U b=0;b<2;++b) for (U row=0;row<16;++row) {
                int expected=separate(banks[b],x,row);
                float scale=float(1+rng()%1024)/512;
                float a=epilogue(expected,h,gate.gemv.unit,scale);
                float y=epilogue(acc[b][row],h,gu.gate.gemv.unit,scale);
                separate_y[b][16*band+row]=a;
                fused_y[b][16*band+row]=y;
                mismatches+=expected!=acc[b][row] || std::memcmp(&a,&y,sizeof y)!=0;
                if (!band && b && expected!=bad[b][row]) ++caught;
            }
        }
        for (U i=0;i<768;i+=128) {
            U signs[4];
            for (auto& s:signs) s=rng();
            for (U b=0;b<2;++b) {
                inverse128(separate_y[b]+i,signs);
                inverse128(fused_y[b]+i,signs);
            }
        }
        for (U j=0;j<768;++j) {
            float a=swiglu(separate_y[0][j],separate_y[1][j]);
            float y=swiglu(fused_y[0][j],fused_y[1][j]);
            post_mismatches+=std::memcmp(&a,&y,sizeof y)!=0;
        }
    }
    std::printf("GU outputs=9216 mismatches=%u post=4608 mismatches=%u corruption_detected=%u\n",
                mismatches,post_mismatches,caught);
    return mismatches || post_mismatches || !caught;
}
