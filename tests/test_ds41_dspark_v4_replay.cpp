// SPDX-License-Identifier: AGPL-3.0-only
// Offline differential slice, no model files. Build with -ffp-contract=off -pthread -I.
#include "tests/ds41_olora_emu_shim.h"
#define VJ_CPU_EMU 1
#define VJ_DS41_CSA_CPU_EMU
#include "ops/kernels/vj_mla_olora_sliding_delta.hip"
#include "ops/kernels/vj_dspark_ultra_v2.hip"
#include "ops/kernels/vj_dspark_ultra_v3.hip"
#include "ops/kernels/vj_dspark_v4_attention.hip"
#include "ops/kernels/vj_dspark_v4_woa.hip"
#include <array>
#include <cstdio>
#include <random>
namespace v3 = vjdsparkv3;
namespace v4 = vjdsparkv4;
namespace v2 = vjdsparkv2;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"step %u: %s\n",step,#x); return 1; } } while (0)

int main(int argc, char**) {
    // Synthetic prose byte anchors. Each proposal gets a fresh five-row block,
    // a growing context and its own previous Markov winner. One local head.
    constexpr char prose[] = "The rain fell on";
    std::mt19937 rng(41);
    auto sample = [&] { return (int(rng()%2049)-1024)*0x1p-10f; };
    alignas(16) uint8_t window[128][528], block[5][528], w[32*16*18];
    auto kv = [&](uint8_t *p) {
        for (int j=0;j<512;++j) p[j]=(rng()&128u)|(32+rng()%33);
        for (int j=512;j<528;++j) p[j]=124+rng()%4;
    };
    for(auto& row:window) kv(row);
    for(auto& x:w) x=uint8_t(rng());
    std::memset(w+32*16*16,0x24,32*16*2);
    float freq[32], sink=0.25f, q[512], o[512];
    for(unsigned i=0;i<32;++i) freq[i]=std::pow(10000.f,-float(i)/32);
    alignas(16) float embed[128][256], weight[4][256];
    for(auto& r:embed) for(auto& x:r) x=sample();
    for(auto& r:weight) for(auto& x:r) x=sample()*0.02f;
    unsigned prev[2]={32,32}, map[]={32,97,101,116};
    for(unsigned step=0;step<16;++step) {
        const unsigned pos=64+step;
        for(auto& row:block) kv(row);
        for(auto& x:q) x=sample();
        q[448+step]=float(prose[step])/64.f;
        alignas(16) std::array<uint8_t,640> packed[2]{};
        v3::AttentionBatchV3Args a{};
        a.window=uintptr_t(window); a.block=uintptr_t(block); a.sinks=uintptr_t(&sink);
        a.pos=pos; a.block_rows=5; a.heads=a.queries=1; a.scale=1.f/std::sqrt(512.f);
        a.rope_sign_q=1; a.rope_sign_o=-1; a.rope_table=uintptr_t(freq);
        a.query[0].q=uintptr_t(q); a.query[0].out=uintptr_t(o);
        vj_emu_launch(1,256,true,[&]{v3::vj_dspark_attention_v3_batch(a);});
        VjDsparkWoa d{}; d.dg=512; d.rows=32; d.queries=1; d.weights=uintptr_t(w);
        d.x[0]=uintptr_t(o); d.y[0]=uintptr_t(packed[0].data());
        vj_emu_launch(2,256,true,[&]{v2::vj_dspark_woa_prep_v2(d);});
        a.query[0].out=uintptr_t(packed[1].data());
        if(argc>1 && step==0) ++a.pos; // negative control: wrong RoPE and ring extent
        vj_emu_launch(1,256,true,[&]{v4::vj_dspark_v4_attention(a);});
        CHECK(packed[0]==packed[1]);
        float dense[32], scales[2][2]{};
        uint8_t codes[2][16]{};
        d.x[0]=uintptr_t(packed[0].data()); d.y[0]=uintptr_t(dense);
        vj_emu_launch(8,256,true,[&]{v2::vj_dspark_woa_w4_v2(d);});
        vj_emu_launch(1,32,true,[&]{v3::quant_v3<true>(dense[threadIdx.x],0,threadIdx.x,uintptr_t(codes[0]),uintptr_t(scales[0]));});
        v4::Woa wo{}; wo.dense=d; wo.dense.x[0]=uintptr_t(packed[1].data());
        wo.quant.row[0]={uintptr_t(dense),uintptr_t(codes[1]),uintptr_t(scales[1])};
        vj_emu_launch(1,256,true,[&]{v4::vj_dspark_v4_woa(wo);});
        CHECK(!std::memcmp(codes[0],codes[1],16) && !std::memcmp(scales[0],scales[1],8));
        float bias[2][4]{};
        for(unsigned t=0;t<2;++t) {
            // Small deterministic readout in place of the unavailable checkpoint.
            float base[4]={}, me[256];
            for(unsigned i=0;i<32;++i) base[i%4]+=(int((codes[t][i/2]>>(4*(i%2)))&15)^8)-8;
            for(auto& x:base) x*=scales[t][0];
            unsigned next=~0u,status=0,counter=0; uint64_t part=0;
            v3::MarkovStepV3Args m{};
            m.w=uintptr_t(weight); m.bias_out=uintptr_t(bias[t]); m.base_x=uintptr_t(base); m.rowmap=uintptr_t(map);
            m.out_next=uintptr_t(&next); m.table=uintptr_t(embed); m.token_id_ptr=uintptr_t(&prev[t]);
            m.me_out=uintptr_t(me); m.part=uintptr_t(&part); m.counter=uintptr_t(&counter); m.status=uintptr_t(&status);
            m.rows=4; m.cols=256; m.format=vjdsparkstraight::Wave64; m.vocab=128; m.tp_n=1; m.epoch=step+1;
            vj_emu_launch(1,256,true,[&]{v3::vj_dspark_markov_step_v3(m);});
            unsigned best=0;
            for(unsigned i=1;i<4;++i) if(base[i]+bias[t][i]>base[best]+bias[t][best]) best=i;
            CHECK(!status && !counter && next==map[best]); prev[t]=next;
        }
        CHECK(!std::memcmp(bias[0],bias[1],16) && prev[0]==prev[1]);
        std::printf("pos=%u V3=%u V4=%u\n",pos,prev[0],prev[1]); std::fflush(stdout);
    }
}
