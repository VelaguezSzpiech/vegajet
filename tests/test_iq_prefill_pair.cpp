// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_PREFILL_CPU 1
#include "ops/kernels/vj_ds41_iq1m_prefill_pair.hip"
#include <cassert>
#include <cstdio>
#include <random>
#include <cstring>
extern "C" void dequantize_row_iq1_s(const void*,float*,int64_t);
int main() {
    std::mt19937 rng(31);
    bool visited[2048]{};
    for (unsigned row=0;row<2048;row++) {
        uint16_t packed[20*25]; float decoded[5120];
        for (auto& x:packed) x=uint16_t(rng());
        for (unsigned b=0;b<20;b++) packed[25*b]=uint16_t(0x1400+rng()%0x2000);
        dequantize_row_iq1_s(packed,decoded,5120);
        for (unsigned t=0;t<32;t++) {
            PairDot dots{},single{};float ref[2]{};
            for (unsigned b=0;b<20;b++) {
                const auto* p=packed+b*25;
                auto w=decode(p,t,trits.code);
                auto high=p[17+t/4];
                unsigned idx=(reinterpret_cast<const unsigned char*>(p+1)[t])|(((high>>(3*(t%4)))&7)<<8);
                visited[idx]=true;
                Values a{},z{};float dot[2]{},sum[2]{};
                for (unsigned j=0;j<8;j++) {
                    float value=trit(w.code,j);
                    float product=w.scale*(w.delta+value);
                    assert(!std::memcmp(&product,&decoded[256*b+t*8+j],4));
                    for (unsigned k=0;k<2;k++) {
                        float x=float(int(rng()%2049)-1024)*.001f;
                        (k?z:a).v[j]=x;
                        dot[k]=std::fma(value,x,dot[k]); sum[k]+=x;
                    }
                }
                dots=consume(w,a,z,dots,true);single=consume(w,a,z,single,false);
                for (unsigned k=0;k<2;k++) ref[k]=std::fma(w.scale,std::fma(w.delta,sum[k],dot[k]),ref[k]);
                assert(dots.a==ref[0] && dots.b==ref[1] && single.a==dots.a && single.b==0);
            }
        }
    }
    for (bool hit:visited) assert(hit);
    puts("PASS all 2048 IQ1_S codes, 10485760 weights bit exact vs ggml, paired and single accumulators");
}
