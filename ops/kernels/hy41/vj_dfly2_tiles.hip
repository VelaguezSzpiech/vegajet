// SPDX-License-Identifier: AGPL-3.0-only
// Adapted W11 engine_f3 GU/Down wave ownership. New 64-column tiles,
// Q2/half or E2M1/E8M0 expert, Q8/half shared (ram_dfly_dense.hpp).
#include <hip/hip_runtime.h>
#include "vj_dfly2_tiles.hpp"
using namespace vegajet::b6;
namespace {
#define DEV __device__ __forceinline__
constexpr unsigned D=5120;
template<class T> DEV auto ptr(uint64_t a) { return reinterpret_cast<T __attribute__((address_space(1)))*>(a); }
DEV unsigned uni(unsigned v) { return __builtin_amdgcn_readfirstlane(v); }
DEV int dot(unsigned a,unsigned b,int d) { return __builtin_amdgcn_sdot4(int(a),int(b),d,false); }
using Quad=uint32_t __attribute__((ext_vector_type(4)));
// One accumulator per lane, one tile of 64 output rows per WG.
// K is the row width. First/last refer to 64-element column groups.
template<int Bits> DEV float tile(uint64_t codes,uint64_t scales,uint64_t q,uint64_t s,
                                  unsigned k,unsigned first,unsigned last) {
    unsigned lane=threadIdx.x&63;
    unsigned offset=blockIdx.y*k+lane;
    auto x=ptr<const uint32_t>(q);
    auto xs=ptr<const float>(s);
    float a=0;
#pragma unroll 1
    for (unsigned g=first;g<last;g++) {
        unsigned at=offset+64*g;
        Quad packed{};
        if constexpr (Bits==2) packed=ptr<const Quad>(codes)[at];
#pragma unroll
        for (unsigned h=0;h<2;h++) {
            int d=0;
            float scale;
            if constexpr (Bits==8) {
                // Shared tiles have independent code rows for each half.
                unsigned row=blockIdx.y*k*2+128*g+64*h+lane;
                scale=float(ptr<const _Float16>(scales)[at*2+h]);
#pragma unroll
                for (unsigned i=0;i<8;i++) d=dot(ptr<const unsigned>(codes)[row*8+i],x[g*16+h*8+i],d);
            } else if constexpr (Bits==4) {
                unsigned e=ptr<const uint8_t>(scales)[at*2+h];
                scale=__uint_as_float(half_scale(e));
                Quad word=ptr<const Quad>(codes)[at*2+h];
#pragma unroll
                for (unsigned i=0;i<8;i++) d=dot(fp4(word[i/2],i%2),x[g*16+h*8+i],d);
            } else {
                scale=float(ptr<const _Float16>(scales)[at]);
#pragma unroll
                for (unsigned i=0;i<8;i++) d=dot(q2(packed[2*h+i/4],i%4),x[g*16+h*8+i],d);
            }
            a=fmaf(float(d)*scale,xs[g*2+h],a);
        }
    }
    return a;
}
template<int Bits> DEV float expert(uint64_t e,unsigned id,unsigned plane,unsigned n,uint64_t x,uint64_t s,
                                    unsigned first,unsigned last) {
    unsigned groups=n*(D/64),pitch=Bits*8;
    e+=size_t(id)*groups*(3*pitch+6);
    return tile<Bits>(e+plane*groups*pitch,e+(3*pitch+2*plane)*groups,x,s,plane==2?n:D,first,last);
}
DEV float sum(const float* a,unsigned l) { return a[l]+a[l+64]+a[l+128]+a[l+192]; }
template<int Bits> DEV void gu(Gu a) {
    __shared__ float gate[256],up[256];
    unsigned tid=threadIdx.x,w=uni(tid>>6),job=blockIdx.x;
    unsigned start=w*20,end=start+20;
    bool routed=job<3*a.rows;
    unsigned m=routed?job/3:job-3*a.rows;
    uint64_t x=a.xq+m*D,s=a.xs+m*(D/8);
    float g,u;
    if (routed) {
        unsigned id=uni(ptr<const unsigned>(a.ids)[job]);
        g=expert<Bits>(a.experts,id,0,a.inter,x,s,start,end);
        u=expert<Bits>(a.experts,id,1,a.inter,x,s,start,end);
    } else {
        g=tile<8>(a.shared1,a.scale1,x,s,D,start,end);
        u=tile<8>(a.shared3,a.scale3,x,s,D,start,end);
    }
    gate[tid]=g; up[tid]=u;
    __syncthreads();
    if (tid>=64) return;
    g=fminf(10.f,sum(gate,tid)); u=fmaxf(-10.f,fminf(10.f,sum(up,tid)));
    float v=g/(1.f+__expf(-g))*u;
    float peak=fabsf(v);
#pragma unroll
    for (int j=16;j;j>>=1) peak=fmaxf(peak,__shfl_xor(peak,j));
    float scale=peak*(1.f/127.f);
    unsigned i=job*a.inter+blockIdx.y*64+tid;
    ptr<int8_t>(a.eq)[i]=scale>0?int8_t(__float2int_rn(v/scale)):0;
    if (!(tid&31)) ptr<float>(a.es)[i/32]=scale;
}
template<int Bits> DEV void down(Down a) {
    __shared__ float partial[256];
    unsigned tid=threadIdx.x,w=uni(tid>>6),m=blockIdx.x;
    unsigned j=w<3?m*3+w:3*a.rows+m;
    uint64_t q=a.eq+j*a.inter,s=a.es+j*(a.inter/8);
    float v;
    if (w<3) {
        unsigned id=uni(ptr<const unsigned>(a.ids)[j]);
        v=ptr<const float>(a.weights)[j]*expert<Bits>(a.experts,id,2,a.inter,q,s,0,a.inter/64);
    } else v=tile<8>(a.shared2,a.scale2,q,s,a.inter,0,a.inter/64);
    partial[tid]=v;
    __syncthreads();
    if (tid<64) ptr<float>(a.output)[m*D+blockIdx.y*64+tid]=sum(partial,tid);
}
}
#define KERNEL extern "C" __global__ __launch_bounds__(256,5) void
KERNEL vj_dfly2_q2_gu(Gu a) { gu<2>(a); }
KERNEL vj_dfly2_q2_down(Down a) { down<2>(a); }
KERNEL vj_dfly2_fp4_gu(Gu a) { gu<4>(a); }
KERNEL vj_dfly2_fp4_down(Down a) { down<4>(a); }
