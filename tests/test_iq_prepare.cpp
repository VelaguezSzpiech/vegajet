// SPDX-License-Identifier: AGPL-3.0-only
// No quantized weights: exact F32 multiplicative RMS weights and reference
// window bytes, including deterministic tails crossing the 128-row boundary.
#define VJ_DS41_CSA_CPU_EMU
#include "ops/kernels/vj_ds41_iq1m_prepare.hip"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <random>
#include <algorithm>
using namespace vjiqprep;
static void run(const float* raw,const float* w,const float* cs,Packed& out) {
    for (unsigned row=0; row<2; ++row) {
        double sums[256]{};
        const unsigned n=row?512:1280;
        for (unsigned i=0;i<256;++i) for (unsigned j=0;j<n/256;++j) {
            float x=raw[row ? 2*i+j : i+256*j];
            sums[i]+=double(x)*x;
        }
        for (unsigned b=0;b<256;b+=64) for (unsigned d=32;d;d>>=1)
            for (unsigned i=b;i<b+d;++i) sums[i]+=sums[i+d];
        float inv=inverse((sums[0]+sums[64])+(sums[128]+sums[192]),n,1.e-20f);
        if (!row) {
            for (unsigned i=0;i<n;++i) out.qa[i]=raw[i]*inv*w[i];
        } else {
            float kv[512];
            for (unsigned i=0;i<n;++i) kv[i]=raw[i]*inv*w[i];
            for (unsigned i=0;i<64;i+=2) rotate(kv[448+i],kv[449+i],cs[i],cs[i+1]);
            for (unsigned b=0;b<512;b+=32) {
                float mx=0,s;
                for (unsigned j=0;j<32;++j) mx=std::max(mx,std::abs(kv[b+j]));
                out.window[512+b/32]=scale(mx,s);
                for (unsigned j=0;j<32;++j) out.window[b+j]=encode(kv[b+j],s);
            }
        }
        raw+=n; w+=n;
    }
}
int main() {
    std::mt19937 rng(1214);
    std::normal_distribution<float> rand;
    for (unsigned trial=0;trial<4096;++trial) {
        const unsigned pos=trial<512 ? trial : rng()%1048576;
        float raw[1792],w[1792],cs[64];
        for (unsigned i=0;i<1792;++i) {
            raw[i]=trial==0 ? 0.f : trial==1 ? -0.f : rand(rng)*std::ldexp(1.f,int(trial%40)-35);
            w[i]=1.f+0.125f*rand(rng);
        }
        for (unsigned j=0;j<32;++j) {
            float a=float(pos)*std::pow(trial&1?10000.f:160000.f,-float(j)/32);
            cs[2*j]=std::cos(a); cs[2*j+1]=std::sin(a);
        }
        Packed out;
        run(raw,w,cs,out);
        for (unsigned row=0;row<2;++row) {
            const unsigned start=row?1280:0,n=row?512:1280;
            double sum=0;
            for (unsigned j=start;j<start+n;++j) sum+=double(raw[j])*raw[j];
            float inv=1.f/std::sqrt(float(sum/n)+1.e-20f);
            for (unsigned j=start;j<start+n;++j) raw[j]=raw[j]*inv*w[j];
        }
        assert(!std::memcmp(out.qa,raw,5120));
        for (unsigned i=0;i<64;i+=2) {
            float x=raw[1728+i],y=raw[1729+i];
            raw[1728+i]=x*cs[i]-y*cs[i+1];
            raw[1729+i]=x*cs[i+1]+y*cs[i];
        }
        uint8_t ref[528];
        vj_csa::window_encode_row(raw+1280,ref,512);
        assert(!std::memcmp(out.window,ref,528));
    }
    std::puts("PASS QA+window: 4096 Wave64 simulations, scalar QA and FP8 window bitwise equal");
}
