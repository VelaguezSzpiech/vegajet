// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_ds41_dispatch.hpp"
#include "core/vjpack_manifest.hpp"
#include "tests/ds41_plan_fixture.hpp"
#include "ops/kernels/vj_ds41_fitq_raw_down_h128.hip"
#include "ops/kernels/vj_ds41_fitq_act_bridge.hip"
#include "ops/kernels/vj_ds41_fitq_verify.hpp"
#include <array>
#include <random>

namespace {
using namespace vegajet;
using namespace fitq_hdr;
using namespace vmds41;

void plans() {
    static const char* flag=nullptr;
    auto env=[](const char* k)->const char* {
        if (!std::strcmp(k,"VJ_DS41_FITQ_RAW_DOWN_H128")) return flag;
        return !std::strcmp(k,"VJ_DS41_FITQ_GU_FUSE") || !std::strcmp(k,"VJ_DS41_RAW_SOL_V2") ? "1" : nullptr;
    };
    auto spec=ds41_plan_test::fixture();
    for (auto& l:spec.layers) {
        l.fitq_signed=true;
        l.fitq_format=vjpack::manifest::VJ_FMT_FITQ_T3;
    }
    auto& t=spec.toggles;
    t.k7_moe=t.raw_sol_v2=t.fitq_gu_fuse=true;
    auto lower=[&] { return vmplan::lower_ds41(spec,ds41_plan_test::recipe,3); };
    const auto baseline=lower();
    VJ_CHECK(!vmplan::ds41_toggles_from_env(env).fitq_raw_down_h128);
    for (auto value:{"0","01","true","1"}) {
        flag=value;
        auto parsed=vmplan::ds41_toggles_from_env(env);
        t.fitq_raw_down_h128=parsed.fitq_raw_down_h128;
        t.fitq_down_h128=parsed.fitq_down_h128;
        if (!std::strcmp(value,"1")) break;
        auto off=lower();
        VJ_CHECK(!t.fitq_raw_down_h128 && off.launches.size()==baseline.launches.size());
        for (size_t j=0;j<off.launches.size();++j) {
            auto& a=off.launches[j]; auto& b=baseline.launches[j];
            VJ_CHECK(a.tag==b.tag && a.attrs==b.attrs && a.ops==b.ops && a.io==b.io);
        }
    }
    VJ_CHECK(t.fitq_raw_down_h128 && t.fitq_down_h128);
    for (bool fuse:{false,true}) {
        t.fitq_raw_fuse_in=fuse;
        auto plan=lower();
        std::vector<U> order=fuse ? std::vector<U>{13,12,15} : std::vector<U>{0,7,12,15};
        size_t n=0, marked=0;
        for (auto& l:plan.launches) {
            if (l.tag==kTagFitq) VJ_CHECK(l.attrs.at("fitq_stage")==order[n++%order.size()]);
            if (l.attrs.count("fitq_raw_down_h128")) {
                VJ_CHECK(l.attrs.count("fitq_raw_bridge") && l.attrs.count("fitq_down_h128"));
                ++marked;
            }
        }
        VJ_CHECK(marked==40 && n==40*order.size());
        VJ_CHECK(plan.complete());
    }
    t.raw_sol_v2=false;
    VJ_CHECK(!lower().complete());
    t.raw_sol_v2=true;
    t.fitq_raw_fuse_bridge=true;
    auto bad=lower();
    VJ_CHECK(std::any_of(bad.missing.begin(),bad.missing.end(),[](auto& m) {
        return m.capability.find("RAW_FUSE_BRIDGE=0")!=std::string::npos;
    }));
}

RoutedArgs packets() {
    FitqRoute r{0x100000000,0x200000000,0x300000000,0x400000000,0x500000000,0x600000000,6};
    vmling::Dispatch d;
    std::string why;
    auto pack=[&](U stage,auto& a) {
        VJ_CHECK(pack_fitq_route(stage,r,&d,&why));
        VJ_CHECK(d.args.size()==sizeof a && d.kernarg_bytes==sizeof a && d.grid_y==6);
        std::memcpy(&a,d.args.data(),sizeof a);
    };
    GuArgs gu{}; fitq_verify::GuBridge bridge{}; RoutedArgs orig{},raw{};
    pack(kFitqGuStage,gu);
    pack(kFitqScalarBridgeStage,bridge);
    VJ_CHECK(d.symbol==kFitqBatchBridge && d.wg_x==384 && d.grid_x==384);
    VJ_CHECK(gu.gate.gemv.out==bridge.gate && gu.up_out==bridge.up);
    pack(kFitqDownH128Stage,orig);
    VJ_CHECK(d.wg_x==512 && d.symbol=="vj_ds41_fitq_down_h128");
    pack(kFitqRawDownH128Stage,raw);
    VJ_CHECK(d.symbol==kFitqRawDownH128 && d.object==d.symbol+".hsaco" && d.wg_x==256 && d.grid_x==40*256);
    VJ_CHECK(!std::memcmp(&orig,&raw,sizeof raw) && raw.gemv.act_buf==bridge.frames && raw.gemv.out==r.scratch);
    VJ_CHECK(bridge.signs_in==bridge.signs_out+96 && raw.gemv.signs_out==bridge.signs_in+96);
    VJ_CHECK(raw.ids==r.ids && raw.gemv.codes==r.down && raw.gemv.s_row==r.down+5120*768*3/8);
    r.m=2;
    VJ_CHECK(!pack_fitq_route(kFitqRawDownH128Stage,r,&d,&why));
    VJ_CHECK(!pack_fitq_route(kFitqScalarBridgeStage,r,&d,&why));
    return raw;
}

void transform(float* a,bool wave) {
    if (!wave) {
        for (U d=1;d<128;d*=2) for (U i=0;i<128;++i) if (!(i&d)) {
            float l=a[i],r=a[i+d]; a[i]=l+r; a[i+d]=l-r;
        }
        for (U i=0;i<128;++i) a[i]*=0.08838834764831844f;
    } else {
        for (U d=1;d<64;d*=2) {
            float old[128]; std::memcpy(old,a,sizeof old);
            for (U i=0;i<128;++i) a[i]=fitq_act::butterfly(old[i],old[i^d],i&d);
        }
        for (U i=0;i<64;++i) fitq_act::finish(a[i],a[i+64]);
    }
}
struct Quad { U x,y,z,w; };
struct Frame { Header h; Quad q[48]; };
using Vec=std::array<float,768>;
Frame bridge(Vec g,Vec u,const U* go,const U* di,bool wave) {
    for (U b=0;b<768;b+=128) {
        transform(g.data()+b,wave); transform(u.data()+b,wave);
        for (U j=b;j<b+128;++j) {
            float l=sign(g[j],uint64_t(go),j), r=sign(u[j],uint64_t(go),j);
            float c=std::min(l,10.f);
            float y=wave ? swiglu(l,r) : (c/(1.f+std::exp(-c)))*std::clamp(r,-10.f,10.f);
            g[j]=fitq_act::apply_sign(y,di[j/32],j);
        }
        transform(g.data()+b,wave);
    }
    Frame f{};
    float peak=0;
    for (float v:g) peak=std::max(peak,std::abs(v));
    f.h.act_scale=peak/127.f;
    float inv=wave ? fitq_act::prepare_inv(f.h.act_scale,g.data(),768) : peak ? 1.f/f.h.act_scale : 0.f;
    for (U j=0;j<768;++j) {
        int v=wave ? fitq_act::quant(g[j],inv) : int(std::nearbyint(std::clamp(g[j]*inv,-127.f,127.f)));
        reinterpret_cast<unsigned char*>(f.q)[j]=static_cast<unsigned char>(v);
        f.h.sum_q+=v;
    }
    return f;
}

// Scalar row windows vs four waves, two bands/wave and six shared Q8 bursts.
void project(float* y,const U* codes,const Frame& f,U group,float unit,bool wave) {
    for (U w=0;w<4;++w) for (U half=0;half<2;++half) {
        U base=16*(w+half*4);
        U band=wave ? fitq_raw_h128::band(group,w,half) : group*8+base/16;
        auto data=codes+band*48*24;
        int sums[16]={};
        for (U i=0;i<6;++i) {
            if (wave) {
                U tile[256]={};
                for (U l=0;l<48;++l) std::memcpy(tile+m1_store_word(l),data+i*192+4*l,16);
                for (U l=0;l<64;++l) {
                    U r=2*(l>>3);
                    m1_pair(tile,l,f.q[i*8+(l&7)],sums[r],sums[r+1]);
                }
            } else for (U t=i*8;t<i*8+8;++t) for (U r=0;r<16;++r) {
                Quad v,x=f.q[t]; auto p=data+t*24;
                std::memcpy(&v,p+window_start<12>((48*r)>>5),16);
                sums[r]+=block(window_decode<12>(v,p[23],48*r),x.x,x.y,x.z,x.w);
            }
        }
        for (U r=0;r<16;++r) y[base+r]=epilogue(sums[r],f.h,unit,float((band*16+r)%113+1)/128.f);
    }
    transform(y,wave);
}
} // namespace

int main() {
    plans();
    auto raw=packets();
    std::mt19937 rng(48128);
    std::vector<U> bank(6*raw.stride/4);
    for (auto& v:bank) v=rng();
    U signs[208]; for (auto& v:signs) v=rng();
    int ids[][6]={{5,4,0,1,3,2},{-1,6,2,2,5,0}};
    for (auto& route:ids) for (U slot=0;slot<6;++slot) {
        auto g=select_slot(raw,slot,route[slot]);
        U id=U(route[slot])<6 ? U(route[slot]) : 0;
        VJ_CHECK(g.codes==raw.gemv.codes+id*raw.stride && g.s_row==raw.gemv.s_row+id*raw.stride);
        VJ_CHECK(g.act_buf==raw.gemv.act_buf+slot*784 && g.out==raw.gemv.out+slot*5120*4);
        Vec gate{},up{};
        for (auto v:{&gate,&up}) for (auto& x:*v) x=float(int(rng()%2049)-1024)/64.f;
        auto ref=bridge(gate,up,signs,signs+24,false), frame=bridge(gate,up,signs,signs+24,true);
        VJ_CHECK(!std::memcmp(&ref,&frame,sizeof frame));
        auto codes=bank.data()+id*raw.stride/4;
        for (U group=0;group<40;++group) {
            float a[128],b[128];
            project(a,codes,ref,group,g.unit,false);
            project(b,codes,frame,group,g.unit,true);
            for (U i=0;i<128;++i) {
                U j=group*128+i;
                if (signs[48+j/32]&(1u<<(j%32))) a[i]=-a[i];
                b[i]=sign(b[i],uint64_t(signs+48),j);
            }
            VJ_CHECK(!std::memcmp(a,b,sizeof a));
            if (!group) {
                frame.q[47].w^=0xffffffffu;
                float bad[128]; project(bad,codes,frame,group,g.unit,true);
                frame.q[47].w^=0xffffffffu;
                for (U i=0;i<128;++i) bad[i]=sign(bad[i],uint64_t(signs+48),i);
                VJ_CHECK(std::memcmp(a,bad,sizeof a));
            }
        }
    }
    std::puts("Raw H128: off/dispatch/refusal OK; 12 exact frames, 61440 exact signed outputs, 12 corruptions detected");
}
