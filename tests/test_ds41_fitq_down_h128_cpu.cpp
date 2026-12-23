// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_ds41_dispatch.hpp"
#include "core/vjpack_manifest.hpp"
#include "tests/ds41_plan_fixture.hpp"
#include "ops/kernels/vj_ds41_fitq_down_h128.hip"
#include <random>

namespace {
using namespace vegajet;
using namespace fitq_hdr;

void plans() {
    static auto env=[](const char* k)->const char* {
        return !std::strcmp(k,"VJ_DS41_FITQ_GU_FUSE") || !std::strcmp(k,"VJ_DS41_FITQ_DOWN_H128") ? "1" : nullptr;
    };
    VJ_CHECK(vmplan::ds41_toggles_from_env(env).fitq_down_h128);
    VJ_CHECK(!vmplan::ds41_toggles_from_env([](const char* k) {
        return !std::strcmp(k,"VEGAJET_DS41_VERIFY") ? "12" : env(k);
    }).fitq_down_h128);
    VJ_CHECK(!vmplan::ds41_toggles_from_env([](const char* k)->const char* {
        return !std::strcmp(k,"VJ_DS41_FITQ_DOWN_H128") ? "1" : nullptr;
    }).fitq_down_h128);
    auto spec=ds41_plan_test::fixture();
    auto& t=spec.toggles;
    t.k7_moe=t.fitq_gu_fuse=true;
    auto lower=[&](bool on) {
        t.fitq_down_h128=on;
        return vmplan::lower_ds41(spec,ds41_plan_test::recipe,3);
    };
    auto q3=lower(false), q3_on=lower(true);
    VJ_CHECK(q3.launches.size()==q3_on.launches.size());
    for (size_t j=0;j<q3.launches.size();++j) {
        const auto& a=q3.launches[j]; const auto& b=q3_on.launches[j];
        VJ_CHECK(a.tag==b.tag && a.attrs==b.attrs && a.io==b.io && a.ops==b.ops);
    }
    for (auto& l:spec.layers) {
        l.fitq_signed=true;
        l.fitq_format=vjpack::manifest::VJ_FMT_FITQ_T3;
    }
    for (bool on:{false,true}) {
        auto p=lower(on);
        std::vector<U> order=on ? std::vector<U>{0,7,3,4,8} : std::vector<U>{0,7,3,4,5,6};
        size_t n=0, markers=0;
        for (const auto& l:p.launches) {
            if (l.tag==vmds41::kTagFitq) {
                VJ_CHECK(l.attrs.at("fitq_stage")==order[n++%order.size()]);
                if (on && l.attrs.at("fitq_stage")==8) {
                    VJ_CHECK(l.io.front().find("fq6<")==0 && l.io.front().find(",fq4")!=std::string::npos);
                    VJ_CHECK(vmds41::rank_local_dispatch(l));
                }
            }
            markers+=l.attrs.count("fitq_down_h128");
        }
        VJ_CHECK(n==40*order.size() && markers==(on ? 40u : 0u));
    }
    t.raw_sol_v2=true;
    for (U mask=1;mask<=3;++mask) {
        t.fitq_raw_fuse_in=mask&1;
        t.fitq_raw_fuse_bridge=mask&2;
        std::vector<U> order;
        if (!(mask&1)) order.push_back(0);
        order.push_back(mask&1 ? 13 : 7);
        if (!(mask&2)) order.push_back(12);
        order.push_back(mask&2 ? 14 : 8);
        size_t n=0;
        auto p=lower(true);
        for (const auto& l:p.launches) if (l.tag==vmds41::kTagFitq) {
            U stage=order[n++%order.size()];
            VJ_CHECK(l.attrs.at("fitq_stage")==stage);
            if (stage==13) VJ_CHECK(l.io.front().find(",fq0")==std::string::npos);
            if (stage==14) VJ_CHECK(l.io.front().find("fq6<")==0 && l.io.front().find(",fq1")!=std::string::npos);
        }
        VJ_CHECK(n==40*order.size());
    }
}

// Model the original W18 split-K, including the two padded waves, using
// independent row-at-a-time windows rather than the new pair addressing.
struct Quad { U x,y,z,w; };
int reference(const U* words,const Quad* q,U row) {
    U bit=48*row, first=window_start<12>(bit>>5);
    int partial[4]={};
    for (U tile=0;tile<48;++tile,words+=24) {
        Quad w;
        std::memcpy(&w,words+first,sizeof w);
        Row d=window_decode<12>(w,words[23],bit);
        Quad x=q[tile];
        partial[(tile>>3)&3]+=block(d,x.x,x.y,x.z,x.w);
    }
    return partial[0]+partial[1]+partial[2]+partial[3];
}
void wave(const U* words,const Quad* q,int* out) {
    int acc[2][64]={};
    for (U i=0;i<6;++i) {
        U lds[256]={};
        for (U l=0;l<48;++l) std::memcpy(lds+m1_store_word(l),words+i*192+4*l,4*sizeof(U));
        for (U l=0;l<64;++l) m1_pair(lds,l,q[8*i+(l&7)],acc[0][l],acc[1][l]);
    }
    for (U k=0;k<2;++k) {
        for (U mask:{1u,2u,7u}) {
            int next[64];
            for (U l=0;l<64;++l) next[l]=acc[k][l]+acc[k][l^mask];
            std::memcpy(acc[k],next,sizeof next);
        }
        for (U p=0;p<8;++p) out[2*p+k]=acc[k][8*p];
    }
}
} // namespace

int main() {
    plans();
    vmds41::FitqRoute route{0x100000000,0x200000000,0x300000000,0x400000000,0x500000000,0x600000000,384};
    vmling::Dispatch d;
    std::string why;
    auto pack=[&](U stage,auto& a) {
        VJ_CHECK(vmds41::pack_fitq_route(stage,route,&d,&why));
        VJ_CHECK(d.args.size()==sizeof a && d.kernarg_bytes==sizeof a);
        std::memcpy(&a,d.args.data(),sizeof a);
    };
    RoutedArgs down{}, fused{};
    InverseArgs inv{};
    pack(5,down); pack(6,inv); pack(8,fused);
    VJ_CHECK(d.wg_x==512 && d.grid_x==40*512 && d.grid_y==6 && d.symbol=="vj_ds41_fitq_down_h128" &&
             d.object=="vj_ds41_fitq_down_h128.hsaco");
    VJ_CHECK(down.gemv.out==inv.y && inv.out==route.scratch && fused.gemv.signs_out);
    down.gemv.out=inv.out; down.gemv.signs_out=inv.signs_out;
    VJ_CHECK(!std::memcmp(&down,&fused,sizeof fused));
    GuArgs gu{};
    RawDownArgs raw{};
    pack(vmds41::kFitqRawGuStage,gu);
    VJ_CHECK(d.grid_x==48*512 && d.wg_x==512 && d.grid_y==6 && gu.gate.gemv.act_buf==route.x);
    pack(vmds41::kFitqRawDownStage,raw);
    VJ_CHECK(d.grid_x==20*512 && d.wg_x==512 && d.grid_y==6 && raw.down.gemv.out==route.scratch);
    VJ_CHECK(raw.down.gemv.act_buf==gu.gate.gemv.out && raw.up==gu.up_out);
    VJ_CHECK(raw.signs_gu==gu.gate.gemv.signs_out+640 && raw.signs_in==raw.signs_gu+96);
    VJ_CHECK(raw.down.gemv.signs_out==raw.signs_in+96);
    VJ_CHECK(!vmds41::pack_fitq_route(vmds41::kFitqBatchDownStage,route,&d,&why));
    for (U m=2;m<=12;++m) {
        route.m=m;
        VJ_CHECK(!vmds41::pack_fitq_route(vmds41::kFitqRawGuStage,route,&d,&why));
        VJ_CHECK(!vmds41::pack_fitq_route(vmds41::kFitqRawDownStage,route,&d,&why));
        VJ_CHECK(!vmds41::pack_fitq_route(vmds41::kFitqDownH128Stage,route,&d,&why));
        VJ_CHECK(!vmds41::pack_fitq_route(vmds41::kFitqGuStage,route,&d,&why));
        RoutedArgs split{}, grouped{};
        pack(5,split); pack(6,inv); pack(vmds41::kFitqBatchDownStage,grouped);
        VJ_CHECK(d.wg_x==512 && d.grid_x==40*512 && d.grid_y==6*m && d.symbol=="vj_ds41_fitq_down_h128_m" &&
                 d.object=="vj_ds41_fitq_down_h128_m.hsaco");
        VJ_CHECK(split.gemv.out==inv.y && inv.out==route.scratch && inv.signs_out==fused.gemv.signs_out);
        split.gemv.out=inv.out; split.gemv.signs_out=inv.signs_out;
        VJ_CHECK(!std::memcmp(&split,&grouped,sizeof grouped));
    }
    std::mt19937 rng(0xe95c557);
    int ids[]={383,-1,0,384,13,13};
    U caught=0;
    for (U slot=0;slot<6;++slot) {
        auto g=select_slot(fused,slot,ids[slot]);
        VJ_CHECK(g.out==inv.out+slot*5120*4 && g.act_buf==down.gemv.act_buf+slot*784);
        VJ_CHECK(g.codes==route.down+(U(ids[slot])<384 ? U(ids[slot])*down.stride : 0));
        Quad q[48];
        for (auto& x:q) x={U(rng()),U(rng()),U(rng()),U(rng())};
        Header h{0.00391f,0};
        for (U k=0;k<768;++k) h.sum_q+=reinterpret_cast<const int8_t*>(q)[k];
        U signs[160];
        for (auto& x:signs) x=rng();
        for (U group=0;group<40;++group) {
            float ref[128],lds[128];
            for (U w=0;w<8;++w) {
                U data[48*24];
                for (auto& x:data) x=rng();
                int acc[16];
                wave(data,q,acc);
                for (U r=0;r<16;++r) {
                    int v=reference(data,q,r);
                    VJ_CHECK(acc[r]==v);
                    float scale=float(rng()%1025)/512;
                    ref[w*16+r]=epilogue(v,h,down.gemv.unit,scale);
                    lds[w*16+r]=epilogue(acc[r],h,g.unit,scale);
                }
                if (!w) {
                    data[48*24-1]^=0xffffffffu;
                    int bad[16]; wave(data,q,bad);
                    caught+=std::memcmp(acc,bad,sizeof bad)!=0;
                }
            }
            for (U m=1;m<128;m*=2) for (U j=0;j<128;++j) if (!(j&m)) {
                float a=ref[j], b=ref[j+m]; ref[j]=a+b; ref[j+m]=a-b;
            }
            for (U m=1;m<=32;m*=2) {
                float next[128];
                for (U j=0;j<128;++j) next[j]=lds[j^m]+((j&m) ? -lds[j] : lds[j]);
                std::memcpy(lds,next,sizeof next);
            }
            constexpr float norm=0.08838834764831844f;
            for (U j=0;j<128;++j) {
                U idx=group*128+j;
                float y=j<64 ? lds[j]+lds[j+64] : lds[j-64]-lds[j];
                float got=sign(y*norm,uint64_t(signs),idx);
                float expected=ref[j]*norm;
                if (signs[idx>>5]&(1u<<(idx&31))) expected=-expected;
                VJ_CHECK(!std::memcmp(&got,&expected,4));
            }
        }
    }
    VJ_CHECK(caught==240);
    std::printf("Q3 unchanged, FITQ 240 -> 200 stages; 30720 exact down sums + signed H128 outputs; %u corruptions detected\n",caught);
}
