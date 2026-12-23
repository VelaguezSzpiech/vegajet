// SPDX-License-Identifier: AGPL-3.0-only
// CPU: compare the paired row schedule to scalar two-pass FP64. Coordinator
// --tp3: compare the same inputs to the two kernel paths and check counters.
#include "core/ds41_iq1m_kfd_backend.hpp"
#include "core/offload/ram_eviction.hpp"
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa_common.hpp"
#include <array>
#include <cstdio>
#include <random>
#include <vector>
using namespace vegajet;
using namespace ds41_iq1m;
namespace {
// Check both lanes of v_perm_b32(hi,lo,0x07060302) for every finite
// value encodable by either row format. No tolerance for a rounded bit.
bool check_exchange() {
    unsigned tested=0;
    auto exact=[&](float x,float y) {
        uint64_t bits=uint64_t(vj_csa::f2u(y))<<32 | vj_csa::f2u(x);
        uint32_t pair=0;
        for (unsigned j=0;j<4;j++) {
            unsigned byte=(0x07060302u>>(8*j))&255;
            pair|=uint32_t((bits>>(8*byte))&255)<<(8*j);
        }
        tested++;
        return (pair<<16)==vj_csa::f2u(x) && (pair&0xffff0000u)==vj_csa::f2u(y);
    };
    float block[32]{}; uint8_t bytes[32],floor;
    vj_csa::window_quant_block(block,bytes,&floor);
    for (unsigned i=0;i<256;i++) if ((i&127)!=127) {
        float m=vj_csa::e4m3_dec(i);
        for (unsigned j=floor;j<255;j++) {
            float v=m*vj_csa::e8m0_dec(j);
            if (std::isfinite(v) && !exact(v,-v)) return false;
        }
        for (unsigned j=0;j<16;j++) {
            float v=m*vj_csa::e2m1_dec(j);
            if (!exact(v,-v)) return false;
        }
    }
    std::printf("MEASURED CPU exact LDS exchange: %u pairs, minimum window scale byte %u\n",tested,floor);
    return true;
}
struct Case { unsigned pos,visible,n; bool holes; };
constexpr Case cases[]={{0,0,0,false},{127,0,0,false},{127,128,128,true},{254,127,127,false},
                        {511,512,512,false},{512,513,512,true},{1048575,262144,512,true},
                        {1048575,1048576,512,false},{1048575,1048576,512,true}};
struct State {
    float m=-1e30f,l=0,x[512]{};
    void push(const float* q,const float* row) {
        float dot[64]{};
        for (int j=0;j<512;++j) dot[j/8]=std::fma(q[j],row[j],dot[j/8]);
        for (int d:{16,8,4,2,1,32}) for (int j=0;j<64;++j) if (!(j&d)) dot[j]+=dot[j+d];
        float s=dot[0]*(1/std::sqrt(512.f)),mx=std::max(m,s);
        if (s>m) {
            float a=std::exp(m-mx);
            l=std::fma(l,a,1.f);m=mx;
            for (int j=0;j<512;++j) x[j]=std::fma(x[j],a,row[j]);
        } else {
            float b=std::exp(s-mx);
            l+=b;
            for (int j=0;j<512;++j) x[j]=std::fma(row[j],b,x[j]);
        }
    }
};
// The only nonempty compressed range is the last n physical rows. Do not
// upload or initialize a 1M-row plane just to exercise full-width offsets.
bool run(kfd::Device* dev,unsigned rank) {
    constexpr size_t arena=1<<20;
    const uint64_t base=dev?dev->vram_arena(rank).alloc(arena+1048576ull*288,4096):4096;
    if (!base || (dev && !dev->sdma_copy(rank,base,base+4,4))) return false;
    const auto* kernel=dev?dev->get_kernel(rank,"vj_ds41_iq1m_csa_f32"):nullptr;
    if (dev && !kernel) return false;
    const unsigned heads=rank==1?16:24;
    std::mt19937 rng(1214+rank);
    std::vector<uint8_t> window(528*128),cmp(288*512),pkt(CsaFrame::capacity);
    std::vector<float> q(512*heads),out(q.size()),old(q.size()),sink(heads),tmp(512),rows(640*512);
    auto fill=[&](auto& v){for(auto& x:v)x=(int(rng()%2049)-1024)/512.f;};
    for (unsigned j=0;j<128;++j) {fill(tmp);vj_csa::window_encode_row(tmp.data(),window.data()+528*j,512);}
    for (unsigned j=0;j<512;++j) {fill(tmp);vj_csa::fp4_e4m3_pack_row(tmp.data(),cmp.data()+288*j,512);}
    double worst=0;
    for (auto c:cases) {
        fill(q);fill(sink);sink[0]=95;sink.back()=-50;
        CsaFrame f; f.window=window.data();f.pos=c.pos;f.selected=c.n;
        f.rank[rank]={heads,q.data(),sink.data(),out.data()};
        for(unsigned j=0;j<c.n;++j)f.rows[j]=cmp.data()+288*j;
        vjds41spec::MlaLatentArgs a{};
        if(!f.pack(rank,pkt.data(),pkt.size(),base+heads*2048,base,a))return false;
        a.cmp_visible=c.visible; a.cmp=base+arena;
        const unsigned start=c.visible-c.n;
        std::array<bool,640> valid{};
        unsigned lo=c.pos<127?127-c.pos:0, end=128+c.n;
        for(unsigned t=lo;t<end;++t) {
            valid[t]=true;
            if(t<128) {
                auto row=window.data()+528*((c.pos+1+t)&127);
                for(unsigned d=0;d<512;++d)rows[t*512+d]=vj_csa::decode_window_elem(row,d,512);
            } else {
                unsigned j=t-128;
                int32_t id=c.holes && j%7==0 ? -1 : c.holes && j%13==0 ? int32_t(c.visible) : int32_t(start+j);
                std::memcpy(pkt.data()+CsaFrame::ids+4*j,&id,4);
                valid[t]=unsigned(id)<c.visible;
                for(unsigned d=0;d<512;++d) rows[t*512+d]=vj_csa::decode_cmp_elem(f.rows[j],d,512);
            }
        }
        for(unsigned i=0;i<4*heads;++i) if(pkt[CsaFrame::counters+i])return false;
        auto split=a;
        const unsigned split_grid=CsaFrame::split_grid(split,base);
        const unsigned planes=(split.os&1)?8u:4u;
        const auto workspace=split.os&~uint64_t(1);
        if(split_grid!=planes*256*heads || workspace<a.status+f.bytes(rank) ||
           workspace+planes*heads*520*4>base+36*5120*4)return false;
        if(dev) {
            if(c.n && !dev->sdma_upload(rank,a.cmp+288ull*start,cmp.data(),288*c.n))return false;
            for(unsigned rep=0;rep<5;++rep) {
                auto args=rep?split:a;
                unsigned grid=rep?split_grid:256*heads;
                if(!dev->sdma_upload(rank,a.status,pkt.data(),f.bytes(rank)) ||
                   !dev->enqueue_kernel(rank,*kernel,grid,1,1,256,1,1,&args,sizeof(args),true) ||
                   !dev->submit_batch(rank) || !dev->wait_idle(rank))return false;
                uint32_t status=1,counters[24]{};
                if(!dev->download_from_vram(rank,&status,a.status,4) || status ||
                   !dev->download_from_vram(rank,counters,a.status+CsaFrame::counters,4*heads) ||
                   !dev->download_from_vram(rank,out.data(),base,out.size()*4))return false;
                for(unsigned h=0;h<heads;++h)if(counters[h]!=(rep?planes:0u))return false;
                // The split path sums sixteen or thirty-two chains, the single group path four: equal to rounding only.
                // Split runs among themselves must stay bit identical, any race shows here.
                if(rep==1) for(unsigned h=0;h<heads;++h) {
                    double d=0,n=0;
                    for(unsigned j=512*h;j<512*h+512;++j){d+=std::pow(double(out[j])-old[j],2);n+=std::pow(double(old[j]),2);}
                    if(!(std::sqrt(d)<=2e-6*std::sqrt(n))) {
                        std::fprintf(stderr,"split far from single rank=%u pos=%u holes=%u head=%u rel=%.3g\n",rank,c.pos,c.holes,h,std::sqrt(d/n));
                        return false;
                    }
                }
                if(rep<2)old=out;
                else if(std::memcmp(out.data(),old.data(),out.size()*4)) {
                    std::fprintf(stderr,"split differs rank=%u pos=%u holes=%u rep=%u\n",rank,c.pos,c.holes,rep);
                    return false;
                }
            }
        }
        for(unsigned h=0;h<heads;++h) {
            const float* query=q.data()+512*h;
            State plane[4];unsigned seen[640]{};
            for(unsigned i=0;i<4;++i) for(unsigned b=lo+((i-lo)&3);b<end;b+=16)
                for(unsigned pair:{0u,2u}) for(unsigned j=0;j<2;++j) {
                    unsigned t=b+4*(pair+j);
                    if(t<end && valid[t]) { ++seen[t];plane[i].push(query,rows.data()+512*t); }
                }
            double den=std::exp(double(sink[h])),sum[512]{};
            for(unsigned t=0;t<end;++t) {
                if(seen[t]!=unsigned(valid[t]))return false;
                if(!valid[t])continue;
                const float* v=rows.data()+512*t;
                double d=0;for(int j=0;j<512;++j)d+=double(query[j])*v[j];
                double w=std::exp(d/std::sqrt(512.));den+=w;
                for(int j=0;j<512;++j)sum[j]+=w*v[j];
            }
            float mx=sink[h],alpha[4],l=0;
            for(auto& p:plane)mx=std::max(mx,p.m);
            for(int i=0;i<4;++i){alpha[i]=std::exp(plane[i].m-mx);l+=plane[i].l*alpha[i];}
            l+=std::exp(sink[h]-mx);
            double err=0,norm=0;
            for(unsigned j=0;j<512;++j){
                auto pair=[&](int i){return std::fma(plane[i+1].x[j],alpha[i+1],plane[i].x[j]*alpha[i]);};
                float y=dev?out[h*512+j]:(pair(0)+pair(2))/l;
                double ref=sum[j]/den;err+=(ref-y)*(ref-y);norm+=ref*ref;
            }
            double rel=std::sqrt(err/std::max(norm,1e-30));
            if(!(rel<1e-5))return false;
            worst=std::max(worst,rel);
        }
    }
    std::printf("MEASURED %s rank=%u cases=%zu maxHeadRel=%.8g PASS\n",dev?"card":"CPU",rank,std::size(cases),worst);
    return true;
}
}
int main(int argc,char** argv) {
    if (!check_exchange()) return 1;
    if(argc==2 && !std::strcmp(argv[1],"--cpu"))return !(run(nullptr,0)&&run(nullptr,1)&&run(nullptr,2));
    if(argc!=3 || std::strcmp(argv[1],"--tp3"))return 2;
    auto before=kfd::Device::release_refusal_count();
    kfd::Device dev;std::string err;
    bool ok=dev.prepare_compute(.5,64,&err) && dev.num_gpus()==3 && dev.activate_compute_ranks(3,&err);
    if(ok){
        KfdTp3Backend b(dev);
        ok=b.init(argv[2],5120,&err) && b.enable_csa(argv[2],ComputeBackend::CsaMode::device,&err);
        for(unsigned r=0;r<3 && ok;++r)ok=run(&dev,r);
        for(unsigned r=0;r<3;++r)ok=b.sync_rank(r)&&ok;
    }
    ok=ram::check_eviction()&&ok;
    dev.shutdown();ok=dev.teardown_verified(before)&&ok;
    std::fprintf(stderr,"planes probe %s %s\n",ok?"PASS":"FAIL",err.c_str());return !ok;
}
