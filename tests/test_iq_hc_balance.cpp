// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_hc_carry.hpp"
#include "ops/kernels/vj_ds41_hc_math.hpp"
#include <cassert>
#include <random>
#include <chrono>
#include <cstdio>
using namespace vegajet::ds41_iq1m;
int main() {
#ifdef __SSE2__
    std::mt19937 rng(44);
    std::uniform_real_distribution<float> val(-30,30);
    HcMirror state{};
    unsigned char stage[HcBalance::input+HcBalance::bytes];
    float scale[]={1,1,1},base[24]{},mix[24],pre[4]{},post[4],comb[16],ref[16];
    for (unsigned j=0;j<4096;++j) {
        std::memset(stage,0x55,sizeof(stage));
        HcBalance::pack(stage,state,pre);
        assert(stage[HcBalance::input-1]==0x55 && !std::memcmp(stage+HcBalance::input,pre,16));
        for (unsigned i=HcCarry::status;i<HcCarry::status+20;i++) assert(!stage[i]);
        if (j) {
            assert(!std::memcmp(stage+HcCarry::status+20,post,16));
            assert(!std::memcmp(stage+HcCarry::status+36,ref,64));
        }
        for (float& x:mix) x=val(rng);
        unsigned n=j%2?20:j%41;
        vj_ds41::hc_split_sinkhorn(mix,scale,base,pre,post,ref,n,1e-6f);
        vj_ds41::hc_split_sinkhorn(mix,scale,base,pre,post,comb,0,1e-6f);
        HcBalance::finish(comb,n,1e-6f);
        assert(!std::memcmp(comb,ref,64));
        std::memcpy(state.previous,post,16);
        std::memcpy(state.previous+16,comb,64);
    }
    auto t=std::chrono::steady_clock::now();
    for (unsigned i=0;i<50000;i++) HcBalance::finish(comb,20,1e-6f);
    std::printf("PASS MEASURED CPU %.3f us/site checksum %g\n",
        std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count()/50000,comb[0]);
#endif
}
