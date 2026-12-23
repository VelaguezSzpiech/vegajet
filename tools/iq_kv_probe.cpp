// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only except --cpu. Full-rank persistent ring walk past 512
// compressed rows. Zero Q gives a uniform average; optional chain uses
// constant Q5_K rows and analytic RoPE, softmax and grouped projections.
#include "core/ds41_iq1m_kfd_backend.hpp"
#include "core/offload/ram_eviction.hpp"
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa_common.hpp"
#include <chrono>
#include <cstdio>
using namespace vegajet;
using namespace ds41_iq1m;
#ifdef VJ_CHECK_GGML
extern "C" void dequantize_row_q5_K(const void*,float*,int64_t);
#endif
namespace {
using Clock=std::chrono::steady_clock;
bool weights(KfdTp3Backend* b,unsigned rank,CsaFrame::Weights& w) {
    unsigned groups=rank==1?2:3;
    std::vector<uint8_t> data;
    auto matrix=[&](unsigned n,unsigned k,unsigned scale) {
        uint8_t block[176]{};
        block[1]=0x0c; // fp16 2^-12
        std::fill_n(block+4,4,scale); std::fill_n(block+12,4,scale);
        std::fill_n(block+48,128,0x11);
#ifdef VJ_CHECK_GGML
        float v[256]; dequantize_row_q5_K(block,v,256);
        for (auto x:v) if(x!=scale/4096.f)std::abort();
#endif
        for(unsigned j=0;j<n*(k/256);j++)data.insert(data.end(),block,block+176);
    };
    matrix(groups*4096,1280,1);
    auto oa=data.size();
    for (unsigned j=0;j<groups;j++)matrix(1024,4096,j+1);
    auto ob=data.size();
    matrix(5120,groups*1024,rank+1);
    uint64_t va=b?b->upload_dense(rank,data.data(),data.size()):4096;
    w={va,va+oa,va+ob};return va!=0;
}
bool walk(KfdTp3Backend* b,bool chain) {
    std::vector<uint8_t> window(CsaFrame::ring_total),compressed(4*520*288),packet(CsaFrame::capacity);
    std::vector<float> q(24*512),out(64*512);
    // Peer probe mirrors every push to host; the next HC pre verifies all
    // four updated rows before overwriting the old coefficients.
    const bool peer=b && b->peer_post();
    std::vector<float> stream(20480),y(5120);
    float coeff[24]{},carry[4]={1,0,0,0};
    HcSite hsite{{},stream.data(),carry,20,1e-6f,1e-20f,coeff,coeff+4,coeff+8,y.data()};
    if(peer) {
        std::vector<float> zero(24*20480),one(5120,1.f);
        uint64_t z=b->upload_dense(0,zero.data(),zero.size()*4);
        uint64_t n=b->upload_dense(0,one.data(),one.size()*4);
        if(!z || !n)return false;
        hsite.weights={z,z,z,n};
    }
    const bool prepare=b && b->prepare_window();
    HcInputs inputs{};
    HcInputs::Preparation prep{};
    vjiqprep::Packed previous{};
    if (prepare) {
        std::vector<uint8_t> q8(1280*160*34);
        for (unsigned j=0;j<1280*160;++j) {
            q8[34*j+1]=0x14; // 2^-10
            for (unsigned k=0;k<32;++k) q8[34*j+2+k]=uint8_t((j*193u+k*87u+j/37u)%251-125);
        }
        inputs.weights[0]=inputs.weights[1]=b->upload_dense(0,q8.data(),q8.size());
        if (!inputs.weights[0]) return false;
        prep.qa_weight=prep.kv_weight=hsite.weights.norm;
        inputs.prep=&prep;
    }
    float sink[24]{},x[512],freq[32];
    CsaFrame::Weights matrices[3]{};
    if(chain) {
        for(unsigned j=0;j<32;j++)freq[j]=std::pow(10000.f,-float(j)/32);
        std::fill_n(q.begin(),1280,.25f);
        for(unsigned r=0;r<3;r++)if(!weights(b,r,matrices[r]))return false;
    }
    // Synthetic images of exactly representable constant rows; distinct
    // values across adjacent tokens, layers, physical slots and wraps.
    std::array<std::array<uint8_t,528>,32> w{};
    std::array<std::array<uint8_t,288>,32> c{};
    for (unsigned j=0;j<32;j++) {
        std::fill_n(x,512,float(j+1)/8);
        vj_csa::window_encode_row(x,w[j].data(),512);
        vj_csa::fp4_e4m3_pack_row(x,c[j].data(),512);
    }
    using F=CsaFrame;
    uint64_t cursor=0;
    double worst=0;
    auto t=Clock::now();
    for(unsigned pos=0;pos<520;pos++) {
        if(Clock::now()-t>std::chrono::seconds(45))return false;
        for(unsigned l=0;l<40;l++) {
            F f;f.pos=pos;f.layer=l;
            auto* ring=window.data()+l*F::ring_bytes;
            unsigned slot=pos%128;
            auto& current=w[(pos+pos/128+3*l)%32];
            std::memcpy(ring+528*slot,current.data(),528);
            f.window=ring;
            const unsigned src=f.source()?IndexState::source(f.source()):0;
            uint8_t* plane=compressed.data()+src*520*288;
            if(f.ratio()) {
                f.visible=(pos+1)/f.ratio();
                f.selected=std::min(f.visible,512u);
                if(l==f.source() && (pos+1)%f.ratio()==0) {
                    auto* dest=plane+(f.visible-1)*288;
                    std::memcpy(dest,c[(f.visible+src*7)%32].data(),288);
                    f.emitted=dest;
                }
                for(unsigned j=0;j<f.selected;j++)f.indices[j]=j+f.visible-f.selected;
            }
            unsigned h=0;
            if(chain) f.inv_freq=freq;
            for(unsigned r=0;r<3;r++) {
                unsigned n=r==1?16:24;
                f.weight[r]=matrices[r];
                f.rank[r]={n,q.data(),sink,out.data()+(chain?r*5120:h*512)};h+=n;
            }
            if(!f.ordered(cursor) || f.ordered(cursor+1))return false;
            ++cursor;
            if(b) {
                if(peer) {
                    // Adjacent sites use identical inputs to compare compact
                    // readback with paired readback, not accumulated outputs.
                    const bool pack=prepare && l<2;
                    const auto seed=pack ? pos : cursor;
                    for(unsigned d=0;d<20480;d++) stream[d]=float(int((seed+d*97)%257)-128)/256;
                    hsite.flow={true,false,true,true,nullptr};
                    if (pack) {
                        hsite.inputs=&inputs;
                        prep.shadow=l==0;
                        for (unsigned j=0;j<32;++j) {
                            const float angle=float(pos==519?1048575:pos)*freq[j];
                            prep.cs[2*j]=std::cos(angle); prep.cs[2*j+1]=std::sin(angle);
                        }
                    }
                    if(!b->hc_pre(hsite))return false;
                    if (pack && prep.shadow) {
                        // Both RMS weights are one. Replay the raw Q8 GEMV
                        // results from this call, before any TP or KV update.
                        for (unsigned r=0;r<2;++r) {
                            const unsigned n=r?512:1280;
                            float* v=inputs.data+HcInputs::offset(r);
                            double ss=0;
                            for (unsigned j=0;j<n;++j) ss+=double(v[j])*v[j];
                            const float inv=1.f/std::sqrt(float(ss/n)+hsite.norm_eps);
                            for (unsigned j=0;j<n;++j) v[j]*=inv;
                        }
                        auto* kv=inputs.data+1280;
                        for (unsigned j=0;j<64;j+=2) {
                            const float u=kv[448+j],v=kv[449+j],cc=prep.cs[j],ss=prep.cs[j+1];
                            kv[448+j]=u*cc-v*ss; kv[449+j]=u*ss+v*cc;
                        }
                        std::memcpy(previous.qa,inputs.data,sizeof(previous.qa));
                        vj_csa::window_encode_row(kv,previous.window,512);
                    }
                    if (pack && std::memcmp(&prep.result,&previous,sizeof(previous))) {
                        std::fprintf(stderr,"QA/window mismatch at %u shadow=%d\n",pos,int(prep.shadow));
                        return false;
                    }
                    hsite.inputs=nullptr;
                }
                if(!b->attention(f))return false;
                if(peer) {
                    for(unsigned d=0;d<5120;d++) {
                        float v=(out[d]+out[5120+d])+out[10240+d];
                        float old[4]={stream[d],stream[5120+d],stream[10240+d],stream[15360+d]};
                        for(unsigned k=0;k<4;k++) {
                            const float* c=coeff+8+k;
                            stream[k*5120+d]=coeff[4+k]*v+(old[0]*c[0]+old[1]*c[4]+old[2]*c[8]+old[3]*c[12]);
                        }
                    }
                    hsite.flow={false,true,false,true,stream.data()};
                    std::memcpy(carry,coeff,sizeof(carry));
                    if(!b->hc_pre(hsite))return false;
                    carry[0]=1; carry[1]=carry[2]=carry[3]=0;
                }
            } else {
                F::Resident live{uintptr_t(window.data()),uintptr_t(plane)};
                vjds41spec::MlaLatentArgs a{};
                const unsigned r=l%3;
                if(!f.pack(r,packet.data(),f.bytes(r,true),uintptr_t(packet.data()),1,a,&live))return false;
                auto row=(const uint8_t*)(a.qh+f.input(r));
                CsaFrame::Chain plan{};
                if(chain && !f.bind(r,a,131072,262144,plan))return false;
                if(a.win!=uintptr_t(ring) || a.cmp!=uintptr_t(plane) || a.cmp_visible!=f.visible ||
                   std::memcmp(row,current.data(),528) || std::memcmp((void*)a.sel,f.indices,f.selected*4) ||
                   (f.emitted && std::memcmp(row+528,f.emitted,288)))return false;
            }
            if(pos%64==0 || pos==127 || pos>=510) {
                unsigned win=std::min(pos+1,128u);
                double sum=0,den=1,rot=448;
                if(chain)for(auto inv:freq)rot+=2*std::cos(float(pos)*inv);
                auto add=[&](double v){
                    double p=chain?std::exp(v*rot*(1280*.25/4096)/std::sqrt(512.)):1.;
                    den+=p;sum+=v*p;
                };
                for(unsigned j=0;j<win;j++)add(vj_csa::decode_window_elem(ring+528*j,0,512));
                for(unsigned j=0;j<f.selected;j++)add(vj_csa::decode_cmp_elem(plane+288*f.indices[j],0,512));
                if(!(sum/den>0))return false;
                if(b)for(unsigned j=0;j<(chain?3*5120:64*512);j++) {
                    unsigned r=j/5120;
                    double expected=sum/den;
                    // Each head has a constant context before inverse RoPE.
                    // Group g contributes 1024 copies of (g+1)*8*rot/4096.
                    if(chain)expected*=8*rot/4096*(r==1?3:6)*1024*(r+1)/4096;
                    auto y=out[j];
                    double rel=std::abs(y-expected)/expected;
                    if(!(rel<=1e-4)) {std::fprintf(stderr,"mismatch pos=%u L%u expected=%g got=%g\n",pos,l,expected,y);return false;}
                    worst=std::max(worst,rel);
                }
            }
        }
        if(b && (pos==127 || pos==511 || pos==519))std::fprintf(stderr,"MEASURED KV through %u worstRel=%.8g\n",pos,worst);
    }
    std::fprintf(stderr,"MEASURED %s %llu sites, %.4f s incl host\n",b?"resident TP3":"CPU packet check",(unsigned long long)cursor,std::chrono::duration<double>(Clock::now()-t).count());
    return true;
}
}
int main(int argc,char** argv) {
    if(argc==2 && !std::strcmp(argv[1],"--cpu"))return !walk(nullptr,false) || !walk(nullptr,true);
    bool resident=argc==3 && !std::strcmp(argv[1],"--carry");
    bool prepare=argc==3 && !std::strcmp(argv[1],"--prepare");
    bool peer=resident || prepare || (argc==3 && !std::strcmp(argv[1],"--peer"));
    bool chain=peer || (argc==3 && !std::strcmp(argv[1],"--chain"));
    if(argc!=3 || (!chain && std::strcmp(argv[1],"--tp3")))return 2;
    auto before=kfd::Device::release_refusal_count();
    kfd::Device dev;
    std::string err;
    bool ok=dev.prepare_compute(1.0,64,&err) && dev.num_gpus()==3 && dev.activate_compute_ranks(3,&err);
    if(ok){
        KfdTp3Backend b(dev);
        KfdTp3Backend::KvPlanes planes{};
        std::array<uint64_t,4> keys{};
        for(unsigned j=0;j<4;j++) {
            unsigned n=IndexState::limit/(j==3?1:2);
            keys[j]=dev.vram_arena(0).alloc(68ull*n);
            for(unsigned r=0;r<3;r++)planes[r][j]=dev.vram_arena(r).alloc(288ull*n);
        }
        constexpr auto mode=ComputeBackend::CsaMode::device;
        ok=b.init(argv[2],5120,&err) && b.enable_csa(argv[2],mode,&err) &&
           b.enable_index(argv[2],mode,keys,&err) && b.enable_kv(planes) &&
           (!chain || b.enable_chain(argv[2],&err)) &&
           (!peer || (b.enable_hc(argv[2],mode,&err) && b.enable_peer_post(argv[2],&err,resident))) &&
           (!prepare || (b.enable_input_chain() && b.enable_prepare(argv[2],&err))) && walk(&b,chain);
        for(unsigned r=0;r<3;r++)ok=b.sync_rank(r) && ok;
    }
    ok=ram::check_eviction() && ok;
    dev.shutdown();ok=dev.teardown_verified(before) && ok;
    std::fprintf(stderr,"KV probe %s %s\n",ok?"PASS":"FAIL",err.c_str());return !ok;
}
