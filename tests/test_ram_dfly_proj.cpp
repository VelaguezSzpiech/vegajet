// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_B6_CPU
#include "ops/kernels/vj_dfly2_proj.hip"
#include <cassert>
#include <cstring>
#include <vector>
extern "C" void dequantize_row_q8_0(const void*,float*,int64_t);
namespace {
struct Block { _Float16 d; int8_t q[32]; };
static_assert(sizeof(Block)==34);
template<unsigned M> void check(unsigned rows,unsigned k,unsigned group) {
    unsigned stride=group?k*(rows/group):k;
    std::vector<uint32_t> w(rows*k/4),x(M*stride/4);
    std::vector<_Float16> s(rows*k/32);
    std::vector<float> xs(M*stride/32);
    for (unsigned i=0;i<xs.size();i++) xs[i]=float(i%7+1)*.03125f;
    for (unsigned i=0;i<x.size();i++) x[i]=i*0x63d849a7u;
    for (unsigned i=0;i<w.size();i++) w[i]=(i+31)*0x97e2b3c5u;
    for (unsigned i=0;i<s.size();i++) s[i]=_Float16(float(i%19+1)/128);
    Proj a{uintptr_t(w.data()),uintptr_t(s.data()),uintptr_t(x.data()),uintptr_t(xs.data()),
           0,16,32,k,stride,rows,group,0,0};
    assert(a.ready(rows));
    if (group) { a.xstride=k; assert(!a.ready(rows)); a.xstride=stride; }
    for (unsigned row=0;row<rows;row++) {
        std::vector<Block> b(k/32);
        for (unsigned j=0;j<b.size();j++) {
            unsigned tile=(row/64)*(k/32)+j;
            b[j].d=s[((tile/2)*64+row%64)*2+j%2];
            std::memcpy(b[j].q,w.data()+(tile*64+row%64)*8,32);
        }
        std::vector<float> weight(k);
        dequantize_row_q8_0(b.data(),weight.data(),k);
        for (unsigned col=0;col<k;col++) {
            float want=float(b[col/32].d)*b[col/32].q[col%32];
            assert(!std::memcmp(&want,&weight[col],4));
        }
        float accum[M]{};
        for (unsigned wave=0;wave<4;wave++) {
            float q[M]{};
            partial<M>(a,row/64,wave,row%64,q);
            for (unsigned m=0;m<M;m++) accum[m]+=q[m];
        }
        for (unsigned m=0;m<M;m++) {
            unsigned off=m*stride+(group?row/group*k:0);
            double sum=0;
            for (unsigned j=0;j<k;j++) {
                int8_t value=int8_t(x[(off+j)/4]>>(8*(j%4)));
                sum+=double(weight[j])*value*xs[(off+j)/32];
            }
            assert(std::fabs(accum[m]-sum)<.05);
        }
    }
}
}
int main() {
    check<6>(2048,4096,1024); check<1>(2048,4096,1024);
    for (unsigned k:{1280,1536,1792,2048,3072,5120,10240}) { check<1>(128,k,0); check<6>(128,k,0); }
}
