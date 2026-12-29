// SPDX-License-Identifier: AGPL-3.0-only
// TP3 adaptation of W11 engine_f3's four online folds. Unlike target
// attention, the backbone sees all block keys (including later masks).
#include <hip/hip_runtime.h>
#include "vj_dfly2_attn.hpp"
using namespace vegajet::b6;
namespace {
template<class T> __device__ __forceinline__ auto view(uint64_t a) {
    return reinterpret_cast<T __attribute__((address_space(1)))*>(a);
}
__device__ __forceinline__ void quant(Attention a,unsigned index,float v) {
    float peak=fabsf(v);
#pragma unroll
    for (unsigned i=16;i;i/=2) peak=fmaxf(peak,__shfl_xor(peak,i));
    float scale=peak*(1.f/127.f);
    view<int8_t>(a.oq)[index]=scale>0?int8_t(__float2int_rn(v/scale)):0;
    if (!(index&31)) view<float>(a.os)[index/32]=scale;
}
}
extern "C" __global__ __launch_bounds__(256,5) void vj_dfly2_attn(Attention a) {
    __shared__ float part[4][512];
    auto& query=part[0];
    auto phase=view<const float>(a.phase)+(a.slot+blockIdx.y)*64;
    // Reuse the first eight query words for the cross-wave softmax fold.
    // Keeping static LDS at 8 KiB avoids padding the SGPR allocation.
    auto& folds=part[0];
    unsigned h=blockIdx.x,m=blockIdx.y,t=threadIdx.x,l=t&63,w=__builtin_amdgcn_readfirstlane(t>>6);
    unsigned base=(m*a.heads+h)*512;
    auto q=view<const float>(a.q)+base;
    float s=0,c=1;
    if (t>=192) {
        c=phase[l&62]; s=phase[l|1];
    }
    query[t]=q[t];
    query[t+256]=t<192?q[t+256]:rotation(q[t+256],q[(t^1)+256],c,s,t&1);
    __syncthreads();
    float x[8];
#pragma unroll
    for (unsigned i=0;i<8;i++) x[i]=query[l*8+i]*.044194173824159216f;
    __syncthreads();
    float total[2]{};
#pragma unroll 1
    for (unsigned pass=0;pass<(a.slot?2u:1u);pass++) {
        Fold f{view<const float>(pass?a.block_sink:a.sink)[h],w?0.f:1.f};
        float accum[8]{};
        unsigned n=pass?a.slot+1:(a.slot?640:646);
#pragma unroll 1
        for (unsigned j=w;j<n;j+=4) {
            bool own=pass || j>=640;
            if (!own && !view<const unsigned>(a.valid)[j]) continue;
            unsigned row=(!pass && own)?j-640:j;
            using Four=float __attribute__((ext_vector_type(4)));
            auto k=view<const Four>(own?a.block:a.keys)+128*row+2*l;
            Four v[2]={k[0],k[1]};
            float score=0;
#pragma unroll
            for (unsigned i=0;i<8;i++) score=fmaf(x[i],v[i/4][i%4],score);
#pragma unroll
            for (unsigned i=32;i;i/=2) score+=__shfl_xor(score,i);
            if (pass) score+=view<const float>(a.relative)[16*h+a.slot-j];
            float old,next;
            f.push(score,old,next);
#pragma unroll
            for (unsigned i=0;i<8;i++) accum[i]=fmaf(accum[i],old,next*v[i/4][i%4]);
        }
        if (!l) { folds[2*w]=f.top; folds[2*w+1]=f.den; }
        __syncthreads();
        float weight[4];
        float inv=merge(folds,weight);
        __syncthreads();
#pragma unroll
        for (unsigned i=0;i<8;i++) part[w][l*8+i]=accum[i];
        __syncthreads();
        if (pass) inv*=tanhf(view<const float>(a.gate)[h]+view<const float>(a.gate_bias)[16*h+a.slot]);
#pragma unroll
        for (unsigned k=0;k<2;k++) {
            float sum=0;
#pragma unroll
            for (unsigned i=0;i<4;i++) sum=fmaf(weight[i],part[i][t+256*k],sum);
            total[k]=fmaf(sum,inv,total[k]);
        }
        __syncthreads();
    }
    float y=total[1];
    if (t>=192) y=rotation(y,__shfl_xor(y,1),phase[l&62],-phase[l|1],t&1);
    quant(a,base+t,total[0]);
    quant(a,base+t+256,y);
}
