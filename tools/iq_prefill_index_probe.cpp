// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only except --cpu. Full-size replicated key planes and the
// same causal input in M1 order and layer order. No model or prompts.
#include "core/ds41_iq1m_kfd_backend.hpp"
#include "core/ds41_iq1m_prefill_index.hpp"
#include "core/offload/ram_eviction.hpp"
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"
#include <chrono>
#include <cstdio>
#include <random>
#include <numeric>
using namespace vegajet;
using namespace ds41_iq1m;
namespace {
using I=PrefillKfd::Index;
using Clock=std::chrono::steady_clock;
struct Input {float q[4096],weights[32];int32_t expected[512],ids[512];};
struct Case {unsigned start,n;};
bool run(KfdTp3Backend* b) {
    constexpr unsigned period=257;
    std::mt19937 rng(2026);
    float x[128];
    auto fill=[&]{for (auto& f:x) f=(int(rng()%17)-8)*.25f;};
    std::vector<uint8_t> keys(68*(IndexState::limit+3));
    for (unsigned j=0;j<period;j++) {fill();vj_csa::ikey_mx4_pack_row(x,keys.data()+68*j,128);}
    for (unsigned j=period;j<IndexState::limit+3;j++)
        std::memcpy(keys.data()+68*j,keys.data()+68*(j%period),68);
    auto key=[&](unsigned layer,unsigned n){return keys.data()+68*(n+IndexState::source(layer));};
    auto begin=Clock::now();
    for (Case c: {Case{0,7},{501,17},{1017,16},{8187,9},{16381,9},{32735,64},
                  {65531,11},{524286,3},{1048574,2}}) {
        std::vector<Input> inputs(8*c.n);
        auto get=[&](unsigned site,unsigned i)->Input& {return inputs[site*c.n+i];};
        for (unsigned i=0;i<c.n;i++) {
            std::vector<uint8_t> mask(c.start+i+1);
            for (unsigned s=0;s<8;s++) {
                auto& a=get(s,i);
                unsigned l=I::layers[s],n=(c.start+i+1)/(l<20?2:1);
                for (unsigned h=0;h<32;h++) {
                    fill(); vj_csa::fp4_e8m0_row(x,a.q+128*h,128);
                    a.weights[h]=(l==28 || (l==20 && i%5==1))?0:(int(rng()%17)-8)*.125f;
                }
                if (n<=512) {
                    for (unsigned j=0;j<512;j++) a.expected[j]=j<n?int(j):-1;
                    continue;
                }
                float base[period];
                vj_ds41_cpu_idx_score_mx4(a.q,key(l,0),a.weights,base,period,32,128);
                std::vector<float> score(n);
                for (unsigned j=0;j<n;j++) score[j]=base[j%period];
                vj_ds41_cpu_idx_select(score.data(),a.expected,mask.data(),n,l<20?0:l==20?1:2,8,2048);
                if (!IndexState::valid(a.expected,n)) return false;
            }
        }
        if (!b) continue;
        for (unsigned batch=0;batch<2;batch++) {
            if (Clock::now()-begin>std::chrono::seconds(46)) return false;
            b->reset_index();
            for (unsigned l:{2u,8u,14u,20u}) {
                unsigned n=c.start/(l<20?2:1);
                if (n && !b->publish_keys(l,0,n,key(l,0))) return false;
            }
            for (auto& a:inputs) std::fill_n(a.ids,512,-2);
            auto t=Clock::now();
            if (batch) {
                I index;
                if (!index.begin(*b,c.start,c.n,c.start+c.n)) return false;
                for (unsigned s=0;s<8;s++) {
                    unsigned l=I::layers[s],ratio=l<20?2:1,first=c.start/ratio;
                    unsigned fresh=l>20?0:(c.start+c.n)/ratio-first;
                    I::Query rows[64];
                    for (unsigned i=0;i<c.n;i++) {
                        auto& a=get(s,i); rows[i]={a.q,a.weights,a.ids};
                    }
                    if (!index.select(*b,l,fresh?key(l,first):nullptr,fresh,rows)) return false;
                }
                if (!index.finish(*b)) return false;
            } else {
                for (unsigned i=0;i<c.n;i++) for (unsigned s=0;s<8;s++) {
                    unsigned l=I::layers[s],ratio=l<20?2:1,n=(c.start+i+1)/ratio;
                    if (l<=20 && !((c.start+i+1)%ratio) && !b->publish_keys(l,n-1,1,key(l,n-1))) return false;
                    auto& a=get(s,i);
                    if (n<=512) std::copy_n(a.expected,512,a.ids);
                    else if (!b->select_keys(l,n,a.q,a.weights,a.ids)) return false;
                }
            }
            double us=std::chrono::duration<double,std::micro>(Clock::now()-t).count()/c.n;
            for (unsigned s=0;s<8;s++) for (unsigned i=0;i<c.n;i++) {
                auto& a=get(s,i);
                for (unsigned j=0;j<512;j++) if (a.expected[j]!=a.ids[j]) {
                    std::fprintf(stderr,"mismatch batch=%u pos=%u layer=%u pick=%u got=%d want=%d\n",
                                 batch,c.start+i,I::layers[s],j,a.ids[j],a.expected[j]);
                    return false;
                }
            }
            std::fprintf(stderr,"MEASURED index %s start=%u rows=%u us/input=%.2f\n",batch?"tile":"M1",c.start,c.n,us);
        }
    }
    return true;
}
}
int main(int argc,char** argv) {
    if (argc==2 && !std::strcmp(argv[1],"--cpu")) return !run(nullptr);
    if (argc!=3 || std::strcmp(argv[1],"--tp3")) return 2;
    auto before=kfd::Device::release_refusal_count();
    kfd::Device dev;
    std::string err;
    bool ok=dev.prepare_compute(.25,64,&err) && dev.num_gpus()==3 && dev.activate_compute_ranks(3,&err);
    if (ok) {
        KfdTp3Backend b(dev);
        std::array<uint64_t,4> planes{};
        IndexState::Replicas peers{};
        for (unsigned r=0;r<3;r++) for (unsigned i=0;i<4;i++) {
            auto& target=r?peers[r-1]:planes;
            target[i]=dev.vram_arena(r).alloc(68ull*(IndexState::limit/(i==3?1:2)));
        }
        ok=b.init(argv[2],5120,&err) && b.enable_index(argv[2],ComputeBackend::CsaMode::device,planes,&err,&peers) &&
           b.enable_compact(argv[2],&err,true) && b.enable_radix(argv[2],&err) && run(&b);
        for (unsigned r=0;r<3;r++) ok=b.sync_rank(r) && ok;
    }
    ok=ram::check_eviction() && ok;
    dev.shutdown(); ok=dev.teardown_verified(before) && ok;
    std::fprintf(stderr,"prefill index %s %s\n",ok?"PASS":"FAIL",err.c_str());
    return !ok;
}
