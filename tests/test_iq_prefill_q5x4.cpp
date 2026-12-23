// SPDX-License-Identifier: AGPL-3.0-only
// CPU lane emulation: include tests/iq_dense_host and ggml-quants.o.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "ggml-quants.h"
#define VJ_DENSE_HOST_CHECK
#include "ops/kernels/vj_ds41_iq1m_prefill_q5x4.hip"

static std::mt19937 rng(1214);
static float original(const unsigned char* w,const float* x,unsigned cols) {
    float a[32]{};
    for (unsigned b=0;b<cols/256;b++,w+=176,x+=256) {
        Q5Header h;std::memcpy(&h,w,sizeof h);
        for (unsigned lane=0;lane<32;lane++) {
            unsigned g=lane/4;
            auto f=q5_factors(h,g);
            float sx=0,dot=0;
            for (unsigned j=0;j<8;j++) {
                unsigned i=lane*8+j,k=i%32;
                unsigned v=((w[48+(g/2)*32+k]>>(4*(g&1)))&15) | (((w[16+k]>>g)&1)<<4);
                dot=std::fma(float(v),x[i],dot); sx+=x[i];
            }
            a[lane]+=std::fma(f.scale,dot,-(f.minimum*sx));
        }
    }
    for (unsigned d=16;d;d/=2) for (unsigned i=0;i<d;i++) a[i]+=a[i+d];
    return a[0];
}
static void run(unsigned cols,unsigned groups,unsigned tokens) {
    const unsigned rows=16, xs=groups*cols+32, ys=groups*rows+16, stride=cols/256*176;
    std::vector<uint32_t> weights(groups*rows*stride/4);
    for (auto& v:weights) v=rng();
    auto* p=reinterpret_cast<unsigned char*>(weights.data());
    for (unsigned b=0;b<weights.size()*4;b+=176) {p[b+1]=32+rng()%24;p[b+3]=32+rng()%24;}
    std::vector<float> ref(rows*groups*cols),x(tokens*xs),y(tokens*ys);
    dequantize_row_q5_K(reinterpret_cast<const block_q5_K*>(p),ref.data(),ref.size());
    DenseF32Args a{uintptr_t(p),uintptr_t(x.data()),uintptr_t(y.data()),rows,cols,tokens,groups,xs,ys,0,kDenseAbiMagic};
    for (unsigned pass=0;pass<=cols;pass+=tokens) {
        for (unsigned i=0;i<x.size();i++) x[i]=pass==cols?(int(rng()%2049)-1024)/1024.f:
            float((i%xs)%cols==pass+i/xs);
        std::fill(y.begin(),y.end(),-919.f);
        for (unsigned z=0;z<groups*tokens/4;z++) for (unsigned b=0;b<rows/8;b++) {
            blockIdx={b,z};
            for (int tid=255;tid>=0;--tid) {
                threadIdx.x=tid; stage=0; vj_ds41_iq1m_prefill_q5x4(a);
                assert(stage==20);
            }
        }
        for (unsigned i=0;i<tokens;i++) {
            for (unsigned r=0;r<groups*rows;r++) {
                float want=pass==cols?original(p+r*stride,x.data()+i*xs+(r/rows)*cols,cols):ref[r*cols+pass+i];
                assert(!std::memcmp(&want,&y[i*ys+r],4));
            }
            for (unsigned j=groups*rows;j<ys;j++) assert(y[i*ys+j]==-919.f);
        }
    }
}
int main() {
    run(1280,1,8); run(4096,3,8); run(2048,1,4); run(3072,1,8);
    puts("PASS Q5x4 ggml bits, padded grouped strides, FP32 lane order and output guards");
}
