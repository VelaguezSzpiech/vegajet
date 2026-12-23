// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_handoff.hpp"
#include <cassert>
#include <cstdio>
#include <random>
#include <chrono>
#if defined(__SSE2__) && !defined(__FAST_MATH__)
using namespace vegajet::ds41_iq1m;
static void ref(const float* x,const float* g,float* y,unsigned n) {
    double ss=0;
    for (unsigned j=0;j<n;j++) ss+=double(x[j])*x[j];
    const float inv=1.0f/std::sqrt(float(ss/n)+1e-6f);
    for (unsigned j=0;j<n;j++) y[j]=x[j]*inv*g[j];
}
int main() {
    std::mt19937 rng(126);
    std::normal_distribution<float> z;
    float q[1280],k[512],g[1280],qa[1280],kv[512],a[1280],b[512];
    uint8_t exact[528],out[528];
    for(unsigned i=0;i<10000;i++) {
        for (auto& x:q) x=z(rng);
        for (auto& x:k) x=z(rng);
        for (auto& x:g) x=z(rng);
        ref(q,g,a,1280); ref(k,g,b,512);
        handoff::norms(q,k,g,g,1e-6f,qa,kv);
        assert(!std::memcmp(qa,a,sizeof(a)) && !std::memcmp(kv,b,sizeof(b)));
        if (i%2) for (auto& x:kv) {auto u=uint32_t(rng()); std::memcpy(&x,&u,4);}
        if (i%3==0) for (unsigned j=0;j<512;j++) kv[j]=(j&1?-1.f:1.f)*std::ldexp(float(j%32),int(i%201)-100);
        vj_csa::window_encode_row(kv,exact,512); handoff::window(kv,out);
        assert(!std::memcmp(exact,out,528));
    }
    for (unsigned i=0;i<126;i++) {
        float m=(vj_csa::e4m3_dec(i)+vj_csa::e4m3_dec(i+1))/2;
        for (float sign:{1.f,-1.f}) {
            float x[]={m*sign,std::nextafter(m*sign,0.f),std::nextafter(m*sign,sign*500),sign*0.f};
            auto v=handoff::codes(_mm_loadu_ps(x)); int codes[4]; std::memcpy(codes,&v,16);
            for (int j=0;j<4;j++) assert(codes[j]==vj_csa::e4m3_enc(x[j]));
        }
    }
    using Clock=std::chrono::steady_clock;
    for (int fast:{0,1}) {
        auto start=Clock::now();
        for (int j=0;j<10000;j++) {
            if (fast) {handoff::norms(q,k,g,g,1e-6f,qa,kv); handoff::window(kv,out);}
            else {ref(q,g,qa,1280);ref(k,g,kv,512);vj_csa::window_encode_row(kv,out,512);}
            asm volatile(""::"m"(out),"m"(qa):"memory");
        }
        std::printf("PASS MEASURED CPU fast=%d %.3f us/site\n",fast,std::chrono::duration<double,std::micro>(Clock::now()-start).count()/10000);
    }
}
#else
int main() {}
#endif
