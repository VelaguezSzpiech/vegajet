// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_screen.hpp"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <random>
using vegajet::ds41_iq1m::screen_six;
int main() {
#if defined(__SSE2__) && defined(__GLIBC__) && !defined(__FAST_MATH__)
    std::mt19937 rng(43);
    std::uniform_real_distribution<float> val(-40,40);
    float scores[384],sigma[384],bias[384],w[6];
    uint32_t ids[6],order[384];
    for (unsigned j=0;j<10000;j++) {
        std::iota(order,order+384,0);
        for (unsigned i=0;i<384;i++) {
            float z=val(rng);
            if (!(j%7)) z=float(int(i%5)-2)*20;
            if (!(j%11)) z=20.0f;
            if (!(j%13)) z=std::nextafter(20.0f,0.0f);
            scores[i]=z;
            sigma[i]=std::sqrt(z>20 ? z : std::log1pf(std::exp(z)));
            bias[i]=j%3 ? val(rng)*0.01f : -sigma[i];
            if (!(j%5)) bias[i]=0;
        }
        auto key=[&](unsigned i){return sigma[i]+bias[i];};
        std::partial_sort(order,order+6,order+384,[&](unsigned i,unsigned k){
            return key(i)!=key(k)?key(i)>key(k):i<k;
        });
        assert(screen_six(scores,j%5?bias:nullptr,ids,w,j%2,2.5f));
        assert(!std::memcmp(ids,order,sizeof(ids)));
        float sum=0;
        for (unsigned i=0;i<6;i++) sum+=sigma[order[i]];
        for (unsigned i=0;i<6;i++) {
            float x=sigma[order[i]];
            if (j%2) x/=sum+1e-20f;
            x*=2.5f;
            assert(!std::memcmp(&x,w+i,sizeof(x)));
        }
    }
    for (float v:{41.f,-41.f,INFINITY,-INFINITY,NAN}) {
        scores[383]=v;
        assert(!screen_six(scores,nullptr,ids,w,true,1));
        scores[383]=0; bias[383]=v;
        assert(!screen_six(scores,bias,ids,w,true,1));
    }
    std::puts("PASS exact ids + weights 10000 rows");
#endif
}
