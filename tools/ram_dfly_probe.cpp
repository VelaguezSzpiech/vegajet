// SPDX-License-Identifier: AGPL-3.0-only
#include "core/offload/ram_eviction.hpp"
// Coordinator only under guard. All ranks, local B6 MoE (no reduction),
// 18 disjoint selected experts + shared. No checkpoint, no inference.
#include "core/offload/ram_engine.hpp"
#include "core/offload/ram_dfly_launch.hpp"
#include <chrono>
#include <cstdio>
#include <algorithm>
using namespace vegajet;
using namespace ram::dfly;
namespace {
constexpr unsigned shared=18;
unsigned level(unsigned id,unsigned plane,unsigned tile,unsigned g) {
    return ((id*7+plane*3+tile*5+g*11)%13)<5?3:1;
}
// All 64 lanes in a tile are identical. Weight step 1/64 and input
// scale 1/128, so each 64-column group contributes exactly level/128.
float activation(unsigned id,unsigned tile,unsigned token) {
    float a=0,b=0;
    for (unsigned g=0;g<80;g++) {
        a+=level(id,0,tile,g)*(token+1)/128.f;
        b+=level(id,1,tile,g)*(token+1)/128.f;
    }
    a=std::min(10.f,a); b=std::min(10.f,b);
    return a/(1.f+std::exp(-a))*b;
}
float expected(unsigned token,unsigned tile,unsigned width) {
    float sum=0;
    for (unsigned j=0;j<4;j++) {
        unsigned id=j==3?shared:3*token+j;
        float dot=0;
        for (unsigned g=0;g<width/64;g++) dot+=level(id,2,tile,g)*activation(id,g,token);
        sum+=dot*(j==3?1.f:float(j+1)*.25f);
    }
    return sum;
}
struct Rank {
    kfd::Device& dev;
    unsigned r;
    uint64_t base;
    size_t cursor=0;
    static constexpr size_t capacity=256ull<<20;
    template<class T> uint64_t upload(const std::vector<T>& src) {
        auto n=src.size()*sizeof(T);
        uint64_t va=base+cursor;
        if (!base || n>capacity-cursor || dev.drain_requested() || !dev.sdma_upload(r,va,src.data(),n)) return 0;
        cursor+=(n+255)&~size_t(255);
        return va;
    }
    bool build(Jobs& job,unsigned n,bool fp) {
        cursor=0;
        auto& gu=job.gu; auto& dn=job.down;
        gu.inter=dn.inter=n; gu.rows=dn.rows=6;
        unsigned pitch=fp?32:16,groups=n*80;
        std::vector<uint8_t> experts(shared*stride(n,fp));
        std::vector<int8_t> sh(n*hidden);
        for (unsigned plane=0;plane<3;plane++) {
            unsigned cols=plane==2?n:hidden;
            for (unsigned id=0;id<=shared;id++) for (unsigned t=0;t<groups/cols;t++) for (unsigned g=0;g<cols/64;g++) {
                unsigned v=level(id,plane,t,g),at=t*cols+g*64;
                if (id==shared) { std::fill_n(sh.data()+at*64,4096,int8_t(v)); continue; }
                auto p=experts.data()+id*stride(n,fp);
                auto code=p+pitch*(plane*groups+at),sc=p+(3*pitch+2*plane)*groups+2*at;
                std::fill_n(code,64*pitch,fp?(v==3?0x55:0x22):(v==3?0xff:0xaa));
                if (fp) std::fill_n(sc,128,121);
                else for (unsigned l=0;l<64;l++) { sc[2*l]=0; sc[2*l+1]=0x24; } // half 1/64
            }
            auto va=upload(sh);
            if (!plane) gu.shared1=va;
            else if (plane==1) gu.shared3=va;
            else dn.shared2=va;
        }
        gu.experts=dn.experts=upload(experts);
        gu.scale1=gu.scale3=dn.scale2=upload(std::vector<uint16_t>(n*hidden/32,0x2400));
        std::vector<unsigned> ids(shared);
        std::vector<float> weights(shared);
        for (unsigned i=0;i<shared;i++) { ids[i]=i; weights[i]=(i%3+1)*.25f; }
        gu.ids=dn.ids=upload(ids); dn.weights=upload(weights);
        std::vector<int8_t> x(6*hidden);
        for (unsigned i=0;i<x.size();i++) x[i]=int8_t(i/hidden+1);
        gu.xq=upload(x); gu.xs=upload(std::vector<float>(x.size()/32,1.f/128));
        gu.eq=dn.eq=upload(std::vector<int8_t>(24*n));
        gu.es=dn.es=upload(std::vector<float>(24*n/32));
        dn.output=upload(std::vector<float>(6*hidden));
        return job.valid(n);
    }
    bool check(const Jobs& job) {
        std::vector<float> y(6*hidden);
        if (!dev.sdma_download(r,y.data(),job.down.output,y.size()*4)) return false;
        float worst=0;
        for (unsigned m=0;m<6;m++) for (unsigned t=0;t<80;t++) {
            float want=expected(m,t,job.gu.inter);
            for (unsigned j=0;j<64;j++) {
                float got=y[m*hidden+t*64+j];
                if (!std::isfinite(got)) return false;
                worst=std::max(worst,std::fabs(got/want-1));
            }
        }
        std::fprintf(stderr,"MEASURED rank=%u inter=%u maxRel=%g\n",r,job.gu.inter,worst);
        return worst<2e-5f;
    }
};
bool run(kfd::Device& d,const char* path,std::string& err) {
    if (d.devices().size()!=3) return false;
    std::array<uint64_t,3> base;
    for (unsigned r=0;r<3;r++) {
        if (!d.load_hsaco(r,path,&err)) return false;
        base[r]=d.vram_arena(r).alloc(Rank::capacity);
        if (!base[r]) return false;
    }
    if (!ds41_iq1m::prime_uploads(d,base)) return false;
    for (bool fp:{true,false}) {
        std::array<Jobs,3> jobs;
        double total=0;
        for (unsigned l:{0,2}) {
            for (unsigned r=0;r<3;r++) if (!Rank{d,r,base[r]}.build(jobs[r],inter[l][r],fp)) return false;
            using namespace std::chrono;
            steady_clock::time_point start;
            for (unsigned i=0;i<=8;i++) {
                if (i==1) start=steady_clock::now();
                if (!stage_moe(d,jobs,l,fp)) return false;
                for (unsigned r=0;r<3;r++) if (!d.submit_batch(r)) return false;
                for (unsigned r=0;r<3;r++) if (!d.wait_idle(r)) return false;
                if (!i) for (unsigned r=0;r<3;r++) if (!Rank{d,r,base[r]}.check(jobs[r])) return false;
            }
            total+=duration<double,std::micro>(steady_clock::now()-start).count()/8*(l?1:2);
        }
        std::fprintf(stderr,"DERIVED %s 2*layer0+layer2 local TP3 us/B6 incl submission+drain %.2f\n",fp?"fp4":"q2",total);
    }
    return true;
}
}
int main(int argc,char** argv) {
    if (argc!=2) return 2;
    auto before=kfd::Device::release_refusal_count();
    kfd::Device dev;
    std::string err;
    bool ok=dev.init(.375,16,&err) && run(dev,argv[1],err);
    ok=vegajet::ram::check_eviction() && ok;
    dev.shutdown();
    ok=ok && dev.teardown_verified(before);
    std::fprintf(stderr,"B6 probe %s %s\n",ok?"PASS":"FAIL",err.c_str());
    return !ok;
}
