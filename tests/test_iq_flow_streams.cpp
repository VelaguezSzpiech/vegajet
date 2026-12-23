// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_streams.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
int main() {
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
    if (!__builtin_cpu_supports("fma")) return 0;
    namespace s=vegajet::ds41_iq1m::streams;
    constexpr unsigned H=s::width;
    std::mt19937 g(42); std::normal_distribution<float> d;
    std::vector<float> z(23*H+1),ref(4*H),kv(5*H);
    float* x=z.data()+1; const float* w=x+4*H;
    const float* p[]={w+4*H,w+9*H,w+14*H};
    double us=0;
    for (unsigned n=0;n<256;++n) {
        for (auto& a:z) a=n?d(g):-0.f;
        if (n%3==1) for (unsigned i=0;i<5*H;++i) x[13*H+i]=-p[0][i];
        std::memcpy(ref.data(),x,H*16);
        std::fill(kv.begin(),kv.end(),0.f);
        for (auto v:p) for (unsigned i=0;i<5*H;++i) kv[i]+=v[i];
        auto m=s::reduce(x,w,p);
        for (unsigned c=0;c<4;++c) {
            float sx=0,sk=0,sd=0;
            for (unsigned j=c*H;j<(c+1)*H;++j) {
                sx=std::fmaf(x[j],x[j],sx);sk=std::fmaf(kv[j],kv[j],sk);
                sd=std::fmaf(x[j]*w[j],kv[j],sd);
            }
            assert(sx==m.x[c] && sk==m.k[c] && sd==m.dot[c]);
            float gate=vj_ds41::engram_gate(vj_ds41::engram_dot(sd,sx,sk,H,1e-20f));
            for (unsigned j=0;j<H;++j) ref[c*H+j]=vj_ds41::engram_delta(x[c*H+j],gate,kv[4*H+j]);
        }
        auto t=std::chrono::steady_clock::now();
        s::inject(x,w,p,1e-20f);
        us+=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-t).count();
        assert(!std::memcmp(ref.data(),x,H*16));
    }
    std::printf("MEASURED 256 exact Engram updates %.2f us/site\n",us/256);
#endif
}
