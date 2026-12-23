// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_DS41_HC_PRE_V2_CPU_EMU
#include "ops/kernels/vj_ds41_iq1m_prefill_hc8.hip"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
using namespace vjhcv2;

int main() {
    static float fn[24*20480],x[8][20484],y[8][5120],coeff[8][24],gamma[5120],base[24];
    static float scale[]={.1f,.2f,.3f};
    static unsigned status[8],scratch[8][6144];
    std::mt19937 gen(1214);
    auto sample=[&](){return float(int(gen()%8193)-4096)/4096;};
    for (auto& f:fn) f=.01f*sample();
    for (auto& f:gamma) f=1+sample();
    for (auto& f:base) f=sample();
    for (auto& row:x) for (auto& f:row) f=sample();
    VjDs41HcPreV2Args tile{};
    tile.x=uintptr_t(x);tile.pre_in=uintptr_t(x[0]+20480);tile.norm_w=uintptr_t(gamma);
    tile.pre=uintptr_t(coeff);tile.post=tile.pre+16;tile.comb=tile.post+16;
    tile.scratch=uintptr_t(scratch);tile.status=uintptr_t(status);tile.y=uintptr_t(y);
    tile.hc_fn=uintptr_t(fn);tile.hc_scale=uintptr_t(scale);tile.hc_base=uintptr_t(base);
    tile.n=8;tile.dim=5120;tile.flags=kOutF32;tile.iters=20;tile.norm_eps=1e-20f;tile.hc_eps=1e-6f;
    for (unsigned j=0;j<8;j++) {
        unsigned i=(5*j)%8;
        auto a=prefill_row(tile,i);
        assert(a.x==uintptr_t(x[i]) && a.y==uintptr_t(y[i]) && a.n==1 && a.pre_in==uintptr_t(x[i]+20480));
        assert(a.scratch==uintptr_t(scratch[i]) && a.status==uintptr_t(status+i));
        assert(a.pre==uintptr_t(coeff[i]) && a.post==a.pre+16 && a.comb==a.pre+32);
        cpu::run(a);
        float c[24],out[5120];
        a.pre=uintptr_t(c);a.post=a.pre+16;a.comb=a.pre+32;a.y=uintptr_t(out);a.flags|=kIsland;
        cpu::run(a,49);
        assert(!std::memcmp(coeff[i],c,sizeof c) && !std::memcmp(y[i],out,sizeof out));
        // Separately execute HC8's five register stripes, including its
        // 8 half-wave reductions and the final ordered scalar sum.
        auto load=[&](unsigned off){float4 v;std::memcpy(&v,x[i]+off,16);return v;};
        float part[256],raw[5120];
        for (unsigned t=0;t<256;t++) {
            float sq[4]{};
            for (unsigned b=0;b<5;b++) {
                unsigned o=4*(t+256*b);
                auto v=collapse4(load(20480),load(o),load(o+5120),load(o+10240),load(o+15360));
                std::memcpy(raw+o,&v,16);
                for (unsigned k=0;k<4;k++) sq[k]=fmaf(raw[o+k],raw[o+k],sq[k]);
            }
            part[t]=(sq[0]+sq[1])+(sq[2]+sq[3]);
        }
        float sum=0;
        for (unsigned h=0;h<256;h+=32) {
            for (unsigned d=16;d;d>>=1) for (unsigned k=0;k<d;k++) part[h+k]+=part[h+k+d];
            sum+=part[h];
        }
        float inv=1.f/sqrtf(sum/5120.f+tile.norm_eps);
        for (unsigned k=0;k<5120;k++) assert((raw[k]*inv)*gamma[k]==out[k]);
    }
    puts("PASS HC8 FP32 disjoint layout, coefficients and register collapse vs v2");
}
