// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only except --cpu. No weights or long prefill needed for wrap and selection tests.
#include "core/ds41_iq1m_kfd_backend.hpp"
#include "core/offload/ram_eviction.hpp"
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa_common.hpp"
#include <chrono>
#include <random>
#include <cstdio>
using namespace vegajet;
using namespace ds41_iq1m;
static bool run(KfdTp3Backend* backend) {
    std::mt19937 gen(123);
    auto fill=[&](auto& v){for(auto& x:v)x=(int(gen()%2001)-1000)/512.f;};
    std::vector<uint8_t> ring(128*528),cmp(1025*288),packet(CsaFrame::capacity);
    std::vector<float> q(64*512),out(q.size()),s(64),x(512);
    for (unsigned j=0;j<128;j++){fill(x);vj_csa::window_encode_row(x.data(),ring.data()+528*j,512);}
    for (unsigned j=0;j<1025;j++){fill(x);vj_csa::fp4_e4m3_pack_row(x.data(),cmp.data()+288*j,512);}
    for (unsigned pos:{0,7,126,127,128,129,511,512,1024,1048575}) {
        CsaFrame f;
        fill(q);fill(s);s[23]=95;s[40]=-50;
        f.pos=pos;f.window=ring.data(); f.selected=pos==0?0:std::min(512u,pos+1);
        std::fill(out.begin(),out.end(),NAN);
        for (unsigned j=0;j<f.selected;++j) f.rows[j]=cmp.data()+288*(2*j+1);
        unsigned start=0;
        for (unsigned r=0;r<3;r++) {
            unsigned n=r==1?16:24;
            f.rank[r]={n,q.data()+start*512,s.data()+start,out.data()+start*512};start+=n;
            vjds41spec::MlaLatentArgs a{};
            if(!f.pack(r,packet.data(),packet.size(),1,1,a))return false;
        }
        using namespace std::chrono;
        auto t=steady_clock::now();
        if(backend)for(int rep=0;rep<10;rep++)if(!backend->attention(f))return false;
        double us=duration<double,std::micro>(steady_clock::now()-t).count()/10;
        unsigned win=std::min(pos+1,128u),n=win+f.selected;
        std::vector<float> kv(n*512);
        for(unsigned j=0;j<n;j++)for(unsigned d=0;d<512;d++)
            kv[j*512+d]=j<win?vj_csa::decode_window_elem(ring.data()+528*((pos+1-win+j)%128),d,512):
                vj_csa::decode_cmp_elem(f.rows[j-win],d,512);
        double worst=0;
        for(unsigned h=0;h<64;h++) {
            double ref[512]{},den=std::exp(double(s[h]));
            for(unsigned j=0;j<n;j++) {
                double dot=0;
                for(unsigned d=0;d<512;d++)dot+=double(q[h*512+d])*kv[j*512+d];
                double p=std::exp(dot/std::sqrt(512.));den+=p;
                for(unsigned d=0;d<512;d++)ref[d]+=kv[j*512+d]*p;
            }
            double err=0,norm=0;
            for(unsigned d=0;d<512;d++) {
                double y=ref[d]/den;
                if(!backend)out[h*512+d]=float(y);
                err+=std::pow(y-out[h*512+d],2);norm+=y*y;
            }
            double rel=std::sqrt(err/std::max(norm,1e-30));
            if(!std::isfinite(rel))return false;
            worst=std::max(worst,rel);
        }
        std::fprintf(stderr,"MEASURED %s pos=%u selected=%u maxHeadRel=%.8g card_us=%.2f\n",backend?"CSA":"CPU-only cast",pos,f.selected,worst,backend?us:0);
        if(worst>1e-4)return false;
    }
    return true;
}
int main(int argc,char** argv) {
    if(argc==2 && !std::strcmp(argv[1],"--cpu"))return !run(nullptr);
    if(argc!=3 || std::strcmp(argv[1],"--tp3"))return 2;
    auto before=kfd::Device::release_refusal_count();
    kfd::Device dev;
    std::string err;
    bool ok=dev.prepare_compute(.125,64,&err) && dev.num_gpus()==3 && dev.activate_compute_ranks(3,&err);
    if(ok){
        KfdTp3Backend b(dev);
        ok=b.init(argv[2],5120,&err) && b.enable_csa(argv[2],ComputeBackend::CsaMode::device,&err) && run(&b);
        for(unsigned r=0;r<3;r++)ok=b.sync_rank(r) && ok;
    }
    ok=ram::check_eviction() && ok;
    dev.shutdown();ok=dev.teardown_verified(before) && ok;
    std::fprintf(stderr,"CSA probe %s %s\n",ok?"PASS":"FAIL",err.c_str());return !ok;
}
