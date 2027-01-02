from pathlib import Path
import subprocess as sp
source = Path('src/ops/kernels/vj_ds41_verify_flat_hc.hip').read_text()
project = source[source.index('template<bool Square, bool Pair>'):source.index('// Attention pre precedes')]
code = r'''
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#define __device__
#define __forceinline__ inline
template<class T> using VJGC = const T*;
using F4 = float __attribute__((ext_vector_type(4)));
constexpr unsigned H = 20480;
F4 load4(const float* p) { F4 v; std::memcpy(&v,p,sizeof v); return v; }
void batch_barrier() {}
''' + project + r'''
int main() {
    std::mt19937 rng(948);
    unsigned quads = 0;
    for (unsigned M : {2,3,4,5,6,12}) {
        std::vector<float> hc(M*H), weights(24*H);
        for (auto vec : {&hc,&weights}) for (auto& f : *vec) f = float(int(rng())) / 2147483648.f;
        for (unsigned m=0;m<M;m+=2) for (unsigned bx=0;bx<25;bx++) for(unsigned t=0;t<256;t++) {
            auto h = hc.data()+m*H+4*t;
            auto w = weights.data()+(bx<24?bx:0)*H+4*t;
            F4 d[2]{};
            if (m+1<M) {
                if (bx<24) project<false,true>(h,w,d[0],d[1]);
                else project<true,true>(h,w,d[0],d[1]);
            } else {
                if (bx<24) project<false,false>(h,w,d[0],d[1]);
                else project<true,false>(h,w,d[0],d[1]);
            }
            for (unsigned r=0;r<2 && m+r<M;r++) {
                F4 ref{};
                for (unsigned off=0;off<H;off+=1024) for (unsigned j=0;j<4;j++) {
                    float x=h[r*H+off+j];
                    ref[j]=fmaf(x,bx==24?x:w[off+j],ref[j]);
                }
                assert(!memcmp(&ref,&d[r],sizeof ref));
                reinterpret_cast<unsigned char*>(&ref)[0]^=1;
                assert(memcmp(&ref,&d[r],sizeof ref));
                ++quads;
            }
        }
    }
    printf("PASS: %u FP32 projection/square lane quads, M=2..6/12, corruption rejected\n",quads);
}
'''
sp.run(['clang++','-x','c++','-std=c++17','-O2','-ffp-contract=off','-','-o','project_cpu'],input=code,text=True,check=True)
sp.run(['./project_cpu'],check=True)
