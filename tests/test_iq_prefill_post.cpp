// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_iq1m_prefill_engine.hpp"
#include <cassert>
#include <cstdio>
#include <random>
using P=vegajet::ds41_iq1m::PrefillEngine;
int main() {
    constexpr unsigned H=P::H;
    P::Row row;
    std::vector<float> partial(3*H+1),ref(4*H);
    auto* a=partial.data()+1; auto* b=a+H; auto* c=b+H;
    std::mt19937 rng(31);
    auto value=[&] {return std::ldexp(float(int(rng()%2049)-1024),int(rng()%61)-35);};
    for (unsigned trial=0;trial<64;trial++) {
        for (auto& f:partial) f=value();
        for (auto& f:row.hc) f=value();
        for (auto& f:row.comb) f=value();
        for (auto& f:row.post) f=value();
        if (trial%2) for (unsigned j=0;j<H;j+=3) b[j]=-a[j];
        for (unsigned k=0;k<4;k++) for (unsigned j=0;j<H;j++) {
            float z=row.comb[k]*row.hc[j];
            for (unsigned i=1;i<4;i++) z+=row.comb[i*4+k]*row.hc[i*H+j];
            ref[k*H+j]=row.post[k]*(a[j]+b[j]+c[j])+z;
        }
        P::post(row,a,b,c);
        assert(!std::memcmp(ref.data(),row.hc.data(),4*H*sizeof(float)));
    }
    puts("PASS 64 HC post rows, unaligned partials, wide dynamic range and cancellation");
}
