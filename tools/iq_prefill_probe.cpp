// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only except --cpu. Compare every FP32 partial with the
// existing M1 chain, including the first M1 call after the last tile.
#include "core/ds41_iq1m_kfd_backend.hpp"
#include "core/ds41_iq1m_prefill_kfd.hpp"
#include "core/offload/ram_eviction.hpp"
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa_common.hpp"
#include <chrono>
#include <cstdio>
#include <memory>
#ifdef VJ_CHECK_GGML
extern "C" void dequantize_row_q5_K(const void*,float*,int64_t);
#endif
using namespace vegajet;
using namespace ds41_iq1m;
namespace {
using Clock=std::chrono::steady_clock;
constexpr unsigned length=521, words=5120;
struct Probe {
    CsaFrame::Weights weights[3]{};
    float freq[32],sink[24]{},q[64][1280],output[64][3][words];
    uint8_t window[40][128][528]{},plane[4][length][288]{};
    CsaFrame frames[64];
    std::vector<float> reference;
    bool init(KfdTp3Backend* b) {
        for (unsigned j=0;j<32;j++) freq[j]=std::pow(10000.f,-float(j)/32);
        for (unsigned r=0;r<3;r++) {
            unsigned groups=r==1?2:3;
            std::vector<uint8_t> data;
            auto matrix=[&](unsigned n,unsigned k,unsigned seed) {
                auto offset=data.size();
                data.resize(offset+size_t(n)*(k/256)*176);
                for (unsigned j=0;j<n*(k/256);j++) {
                    unsigned scale=1+(j*13+j/19+seed)%5;
                    auto* block=data.data()+offset+176*j;
                    block[1]=0x0c;
                    std::fill_n(block+4,4,scale); std::fill_n(block+12,4,scale);
                    std::fill_n(block+48,128,0x11);
#ifdef VJ_CHECK_GGML
                    float values[256]; dequantize_row_q5_K(block,values,256);
                    for (auto v:values) if (v!=scale/4096.f) std::abort();
#endif
                }
                return offset;
            };
            matrix(groups*4096,1280,0);
            auto oa=matrix(groups*1024,4096,1);
            auto ob=matrix(words,groups*1024,r+2);
            uint64_t base=b?b->upload_dense(r,data.data(),data.size()):4096;
            if (!base) return false;
            weights[r]={base,base+oa,base+ob};
        }
        if (b) reference.resize(size_t(length)*40*3*words);
        return true;
    }
    void prepare(unsigned i,unsigned pos,unsigned l) {
        CsaFrame& f=frames[i];
        f={}; f.pos=pos; f.layer=l; f.inv_freq=freq;
        for (unsigned j=0;j<1280;j++) q[i][j]=(int((pos*5+l*7+j)%29)-11)/128.f;
        float x[512];
        for (unsigned j=0;j<512;j++) x[j]=(int((pos*31+l*17+j*3)%211)-97)/128.f;
        vj_csa::window_encode_row(x,window[l][pos%128],512);
        f.window=&window[l][0][0];
        if (f.ratio()) {
            f.visible=(pos+1)/f.ratio(); f.selected=std::min(f.visible,512u);
            if (l==f.source() && (pos+1)%f.ratio()==0) {
                auto* dst=plane[IndexState::source(l)][f.visible-1];
                vj_csa::fp4_e4m3_pack_row(x,dst,512); f.emitted=dst;
            }
            for (unsigned j=0;j<f.selected;j++) f.indices[j]=f.visible-f.selected+j;
        }
        for (unsigned r=0;r<3;r++) {
            f.rank[r]={r==1?16u:24u,q[i],sink,output[i][r]}; f.weight[r]=weights[r];
            std::fill_n(output[i][r],words,NAN);
        }
    }
    bool run(KfdTp3Backend* b) {
        if (!init(b)) return false;
        const auto begin=Clock::now();
        for (unsigned pass=0;pass<2;pass++) {
            if (b) b->reset_index();
            PrefillKfd tx;
            double device_us=0;
            for (unsigned start=0;start<length;) {
                if (Clock::now()-begin>std::chrono::seconds(46)) return false;
                const bool tile=pass && start<length-1;
                unsigned n=tile?std::min(start?64u:7u,length-1-start):1;
                if (b && tile && !tx.begin(*b,start,n,start+n)) return false;
                for (unsigned l=0;l<40;l++) {
                    for (unsigned i=0;i<n;i++) {
                        prepare(i,start+i,l);
                        if (!frames[i].ordered(uint64_t(start+i)*40+l)) return false;
                    }
                    if (!b) continue;
                    const auto t=Clock::now();
                    if (!(tile?tx.attention(*b,frames,n):b->attention(frames[0]))) return false;
                    device_us+=std::chrono::duration<double,std::micro>(Clock::now()-t).count();
                    for (unsigned i=0;i<n;i++) for (unsigned r=0;r<3;r++) {
                        auto* ref=reference.data()+(((start+i)*40+l)*3+r)*words;
                        auto* y=output[i][r];
                        if (!pass) {
                            for (unsigned j=0;j<words;j++) if (!std::isfinite(y[j])) return false;
                            std::memcpy(ref,y,words*4);
                        } else if (std::memcmp(ref,y,words*4)) {
                            std::fprintf(stderr,"mismatch pos=%u layer=%u rank=%u\n",start+i,l,r);
                            return false;
                        }
                    }
                }
                if (b && tile && !tx.finish(*b)) return false;
                start+=n;
            }
            if (b) std::fprintf(stderr,"MEASURED %s chain only us/input=%.2f\n",pass?"tile":"M1",device_us/length);
        }
        return true;
    }
};
}
int main(int argc,char** argv) {
    auto probe=std::make_unique<Probe>();
    if (argc==2 && !std::strcmp(argv[1],"--cpu")) return !probe->run(nullptr);
    if (argc!=3 || std::strcmp(argv[1],"--tp3")) return 2;
    auto before=kfd::Device::release_refusal_count();
    kfd::Device dev;
    std::string err;
    bool ok=dev.prepare_compute(1.0,64,&err) && dev.num_gpus()==3 && dev.activate_compute_ranks(3,&err);
    if (ok) {
        KfdTp3Backend b(dev);
        KfdTp3Backend::KvPlanes planes{};
        std::array<uint64_t,4> keys{};
        for (unsigned j=0;j<4;j++) {
            unsigned n=IndexState::limit/(j==3?1:2);
            keys[j]=dev.vram_arena(0).alloc(68ull*n);
            for (unsigned r=0;r<3;r++) planes[r][j]=dev.vram_arena(r).alloc(288ull*n);
        }
        constexpr auto mode=ComputeBackend::CsaMode::device;
        if (PrefillChain::q5x4_enabled()) for (unsigned r=0;r<3 && ok;r++)
            ok=dev.load_hsaco(r,std::string(argv[2])+"/vj_ds41_iq1m_prefill_q5x4.hsaco",&err) &&
               dev.get_kernel(r,"vj_ds41_iq1m_prefill_q5x4");
        ok=ok && b.init(argv[2],5120,&err) && b.enable_csa(argv[2],mode,&err) && b.enable_csa_planes() &&
           b.enable_index(argv[2],mode,keys,&err) && b.enable_kv(planes) && b.enable_chain(argv[2],&err) && probe->run(&b);
        for (unsigned r=0;r<3;r++) ok=b.sync_rank(r) && ok;
    }
    ok=ram::check_eviction() && ok;
    dev.shutdown(); ok=dev.teardown_verified(before) && ok;
    std::fprintf(stderr,"prefill probe %s %s\n",ok?"PASS":"FAIL",err.c_str());
    return !ok;
}
