// SPDX-License-Identifier: AGPL-3.0-only
// No model. Coordinator only except --cpu. Full-size key and score planes.
#include "core/ds41_iq1m_kfd_backend.hpp"
#include "core/offload/ram_eviction.hpp"
#define VJ_DS41_CSA_CPU_EMU 1
#include "ops/kernels/vj_ds41_csa.hip"
#include <chrono>
#include <iostream>
#include <cstdio>
#include <random>
#include <numeric>
using namespace vegajet;
using namespace ds41_iq1m;
namespace {
// CPU emulation of the four wave scan and dword gather. Keep the
// independent sort below as the reference for mask AND final picks.
bool compact_cpu(IndexState& s,const std::vector<uint8_t>& mask,
                 const std::vector<uint8_t>& k,std::vector<uint8_t>& packed) {
    unsigned n=mask.size(), base=0;
    for (unsigned start=0;start<n;start+=2048) {
        uint64_t bits[4]{};
        for (unsigned i=0;i<256;i++) if (start+8*i<n && mask[start+8*i])
            bits[i/64]|=1ull<<(i%64);
        for (unsigned i=0;i<256;i++) {
            unsigned w=i/64; uint64_t bit=1ull<<(i%64);
            if (!(bits[w]&bit)) continue;
            unsigned at=base+__builtin_popcountll(bits[w]&(bit-1));
            for (unsigned j=0;j<w;j++) at+=__builtin_popcountll(bits[j]);
            if (at>=2048) return false;
            s.blocks[at]=start/8+i;
        }
        for (auto v:bits) base+=__builtin_popcountll(v);
    }
    s.blocks[2048]=base;
    if (!s.list_valid(n)) return false;
    packed.assign(s.packed_rows(n)*68,0);
    for (unsigned j=0;j<2048;j++) for (unsigned i=0;i<136;i++) {
        unsigned at=136*s.blocks[j]+i;
        if (at<17*n) std::memcpy(packed.data()+4*(136*j+i),k.data()+4*at,4);
    }
    unsigned seen=0;
    for (unsigned i=0;i<n;i++) if (mask[i]) {
        if (seen>=s.packed_rows(n) || std::memcmp(&k[68*i],&packed[68*seen],68)) return false;
        seen++;
    }
    s.compact=true; s.mask_n=n;
    return seen==s.packed_rows(n);
}
// Independent old/new image comparison on the card. Wide dyadic
// exponents and non-dyadic weights make changed sum order observable.
bool compare_image(KfdTp3Backend& b,const char* dir,std::string& err) {
    constexpr unsigned n=IndexState::limit-1, period=4093;
    std::mt19937 gen(980);
    std::vector<uint8_t> keys(68*n);
    float x[128],q[4096],weights[32];
    auto fill=[&]{for (auto& f:x) f=std::ldexp(float(int(gen()%8193)-4096),int(gen()%18)-19);};
    for (unsigned j=0;j<period;j++) { fill(); vj_csa::ikey_mx4_pack_row(x,&keys[68*j],128); }
    for (unsigned j=period;j<n;j++) std::memcpy(&keys[68*j],&keys[68*(j%period)],68);
    for (unsigned j=0;j<32;j++) {
        fill(); vj_csa::fp4_e8m0_row(x,q+128*j,128);
        weights[j]=(int(gen()%8193)-4096)/1237.0f;
    }
    struct Image { std::vector<float> score; std::vector<uint8_t> mask; int32_t ids[512]; } image[2];
    for (unsigned i=0;i<2;i++) {
        auto& m=image[i]; m.score.resize(n); m.mask.resize(n);
        b.reset_index();
        if ((i && !b.enable_radix(dir,&err)) || !b.publish_keys(20,0,n,keys.data()) ||
            !b.select_keys(20,n,q,weights,m.ids) || !b.read_index_image(n,m.score.data(),m.mask.data())) return false;
    }
    b.reset_index();
    for (unsigned j=0;j<n;j++) {
        if (std::memcmp(&image[0].score[j],&image[1].score[j],4) || image[0].mask[j]!=image[1].mask[j]) {
            std::fprintf(stderr,"mismatch row=%u score=%a/%a mask=%u/%u\n",j,image[0].score[j],image[1].score[j],
                         image[0].mask[j],image[1].mask[j]); return false;
        }
    }
    if (std::memcmp(image[0].ids,image[1].ids,2048)) return false;
    std::fprintf(stderr,"MEASURED old/new score, mask and ids bit identical n=%u\n",n);
    return true;
}

bool run(KfdTp3Backend* b) {
    constexpr unsigned period=1031;
    std::mt19937 gen(781);
    // Exact dyadic multiples, deliberately many ties. Score disagreements
    // cannot be attributed to an ambiguous CPU/GPU rounding threshold.
    std::vector<uint8_t> k(68*IndexState::limit);
    float x[128];
    auto fill=[&]{for(auto& a:x)a=(int(gen()%17)-8)*.25f;};
    for (unsigned j=0;j<period;j++){fill();vj_csa::ikey_mx4_pack_row(x,k.data()+68*j,128);}
    for (unsigned j=period;j<IndexState::limit;j++)std::memcpy(k.data()+68*j,k.data()+68*(j%period),68);
    for (unsigned n:{513u,1025u,17001u,32767u,32768u,32769u,IndexState::split_min,IndexState::limit-3,IndexState::limit}) {
        IndexState s;
        std::vector<uint8_t> packed;
        std::vector<uint8_t> mask(n);
        if(b) {
            b->reset_index();
            if (!b->publish_keys(20,0,n-1,k.data())) return false;
            const auto begin=std::chrono::steady_clock::now();
            // Repeated single-row overwrite, including the two replicas if enabled.
            for (int j=0;j<16;j++) if (!b->publish_keys(20,n-1,1,k.data()+68*(n-1))) return false;
            auto us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-begin).count();
            std::fprintf(stderr,"MEASURED index append n=%u us=%.3f\n",n,us/16);
        }
        for (unsigned layer:{2u,20u,24u,28u,32u,36u}) {
            if (layer==2 && n>IndexState::limit/2) continue;
            if (layer==2 && b && !b->publish_keys(2,0,n,k.data())) return false;
            float iq[4096],weights[32],base[period];
            for(unsigned h=0;h<32;h++) {
                fill();vj_csa::fp4_e8m0_row(x,iq+h*128,128);
                weights[h]=(layer==28 || (layer==20 && n==32769))?0:(int(gen()%17)-8)*.125f;
            }
            vj_ds41_cpu_idx_score_mx4(iq,k.data(),weights,base,period,32,128);
            std::vector<float> score(n);
            for(unsigned t=0;t<n;t++)score[t]=base[t%period];
            int32_t ref[512],out[512];
            vj_ds41_cpu_idx_select(score.data(),ref,mask.data(),n,layer==2?0:layer==20?1:2,8,2048);
            if(!IndexState::valid(ref,n) || (layer>=20 && !mask.back()))return false;
            if(layer==20) {
                std::vector<std::pair<float,unsigned>> blocks;
                for(unsigned j=0;j<n;j+=8) {
                    auto end=std::min(n,j+8);
                    float mx=end==n?INFINITY:*std::max_element(score.begin()+j,score.begin()+end);
                    blocks.emplace_back(-mx,j);
                }
                std::sort(blocks.begin(),blocks.end());
                for(unsigned j=0;j<blocks.size();j++) {
                    auto lo=blocks[j].second;
                    for(unsigned i=lo;i<std::min(n,lo+8);i++) if(mask[i]!=(j<2048))return false;
                }
            }
            // Independent sort with lower id first. Build-layer output ignores the mask.
            std::vector<int32_t> ids(n);
            std::iota(ids.begin(),ids.end(),0);
            std::partial_sort(ids.begin(),ids.begin()+512,ids.end(),[&](unsigned i,unsigned j){
                if(layer>20 && mask[i]!=mask[j])return mask[i]>mask[j];
                return score[i]==score[j]?i<j:score[i]>score[j];
            });
            std::sort(ids.begin(),ids.begin()+512);
            if(!std::equal(ids.begin(),ids.begin()+512,ref))return false;
            if (layer>=20 && n>=s.pack_min) {
                if (layer==20) {
                    if (!compact_cpu(s,mask,k,packed)) return false;
                } else {
                    std::vector<float> small(s.packed_rows(n));
                    for (unsigned i=0;i<small.size();i++) small[i]=score[8*s.blocks[i/8]+i%8];
                    vj_ds41_cpu_idx_select(small.data(),out,nullptr,small.size(),0,8,2048);
                    if (!s.remap(out,n) || !std::equal(out,out+512,ref)) return false;
                }
            }
            // Keep the first call (after the CPU sort), then five adjacent
            // samples at the two full-context lengths. Check every replay.
            unsigned reps=b && (n==IndexState::split_min || n==IndexState::limit)?6:1;
            for (unsigned j=0;j<reps;j++) {
                auto t=std::chrono::steady_clock::now();
                if (b && !b->select_keys(layer,n,iq,weights,out)) return false;
                auto us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();
                if (b && !std::equal(out,out+512,ref)) return false;
                std::fprintf(stderr,"MEASURED %s n=%u layer=%u first=%d last=%d card_us=%.2f rep=%u\n",
                             b?"device index":"CPU sort",n,layer,ref[0],ref[511],b?us:0,j);
            }
        }
    }
    return true;
}
}
int main(int argc,char** argv) {
    if(argc==2 && !std::strcmp(argv[1],"--cpu"))return !run(nullptr);
    if(argc!=3) return 2;
    const bool direct=!std::strcmp(argv[1],"--direct");
    const bool distributed=direct || !std::strcmp(argv[1],"--distributed");
    const bool wide=distributed || !std::strcmp(argv[1],"--radix");
    const bool pack=wide || !std::strcmp(argv[1],"--compact");
    if(!pack && std::strcmp(argv[1],"--tp3"))return 2;
    std::fprintf(stderr,"index variant %s\n",argv[1]);
    auto before=kfd::Device::release_refusal_count();
    kfd::Device dev;
    std::string err;
    bool ok=dev.prepare_compute(.25,64,&err) && dev.num_gpus()==3 && dev.activate_compute_ranks(3,&err);
    if(ok){
        KfdTp3Backend b(dev);
        std::array<uint64_t,4> planes{};
        IndexState::Replicas peers{};
        for (unsigned r=0;r<(distributed?3u:1u);r++) for(unsigned j=0;j<4;j++) {
            auto& target=r?peers[r-1]:planes;
            target[j]=dev.vram_arena(r).alloc(68ull*IndexState::limit/(j==3?1:2));
            ok=ok && target[j];
        }
        const bool mri=std::getenv("VJ_IQ_MRI")!=nullptr;
        ok=ok && b.init(argv[2],5120,&err) && b.enable_index(argv[2],ComputeBackend::CsaMode::device,planes,&err,distributed?&peers:nullptr) &&
           (!wide || compare_image(b,argv[2],err)) && (!pack || b.enable_compact(argv[2],&err,direct)) &&
           (!mri || b.start_mri()) && run(&b) &&
           (!mri || (b.finish_mri(std::cout,0) && std::cout.flush().good()));
        for(unsigned r=0;r<3;r++)ok=b.sync_rank(r) && ok;
    }
    ok=ram::check_eviction() && ok;
    dev.shutdown();ok=dev.teardown_verified(before) && ok;
    std::fprintf(stderr,"index probe %s %s\n",ok?"PASS":"FAIL",err.c_str());return !ok;
}
