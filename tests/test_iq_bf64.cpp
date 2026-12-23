// SPDX-License-Identifier: AGPL-3.0-only
// CPU-only, compile with -Itests/iq_bf64_host and ggml include/src.
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include "ggml-quants.h"
#include "ggml-impl.h"
#define VJ_DENSE_HOST_CHECK
#include "ops/kernels/vj_ds41_iq1m_dense.hip"
int main() {
    constexpr unsigned cols=5120, rows=384;
    std::vector<uint32_t> w(rows*cols/2);
    std::vector<float> x(cols), y(rows);
    DenseBf16Args a{};
    a.w_ptr=uintptr_t(w.data()); a.x_f32=uintptr_t(x.data()); a.y_out=uintptr_t(y.data());
    a.rows=a.y_stride=rows; a.cols=a.x_stride=cols; a.m_tokens=1; a.pad0=64; a.abi=kDenseAbiMagic;
    std::mt19937 rng(641214);
    double error=0,norm=0;
    for (unsigned it=0;it<8;it++) {
        for (auto& t:w) t=(rng()&0x87ff87ffu)|0x38003800u;
        for (auto& t:x) t=(int(rng()%2049)-1024)/1024.f;
        for (unsigned group=0;group<rows/4;group++) {
            blockIdx={group,0};
            for (int tid=255;tid>=0;--tid) {
                stage=0; threadIdx.x=tid; vj_ds41_iq1m_dense_bf16(a); assert(stage==6);
            }
        }
        for (unsigned row=0;row<rows;row++) {
            float lane[64]{};
            double dot=0;
            for (unsigned i=0;i<cols;i++) {
                const unsigned k=row*cols+i;
                ggml_bf16_t v;
                std::memcpy(&v,(char*)w.data()+2*k,2);
                float f=GGML_BF16_TO_FP32(v);
                unsigned bits=(w[k/2]>>((i&1)*16))<<16;
                assert(!std::memcmp(&f,&bits,4));
                dot+=double(f)*x[i];
                float& sum=lane[(i/2)%64];
                sum=std::fma(f,x[i],sum);
            }
            for (unsigned d=16;d;d/=2) for (unsigned j=0;j<d;j++) {
                lane[j]+=lane[j+d]; lane[32+j]+=lane[32+j+d];
            }
            assert(y[row]==lane[0]+lane[32]);
            error+=(y[row]-dot)*(y[row]-dot); norm+=dot*dot;
        }
    }
    std::printf("MEASURED CPU BF16 router wave relL2 %.9g\n",std::sqrt(error/norm));
    assert(error<norm*1e-8);
}
