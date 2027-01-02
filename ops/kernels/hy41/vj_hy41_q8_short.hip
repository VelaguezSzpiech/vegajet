// SPDX-License-Identifier: AGPL-3.0-only
// Native-layout short Q8 rows, one token. One Q8Args store segment. Only the
// pointers matter: require rows % (P*D) == 0, grid rows/(P*D), block P*B*16.
#include "ops/kernels/hy41/vj_hy41_simd.hiph"
#include "ops/kernels/hy41/vj_hy41_q8_abi.hpp"
using namespace vegajet::hy41;
namespace {
using namespace vegajet::hy41::simd;
struct Pair { uint32_t q[4]; uint16_t scale; };
__device__ __forceinline__ Pair fetch_short(G<const uint8_t> w,unsigned at,unsigned scale) {
    Pair r;
    __builtin_memcpy(r.q,w+at,16);
    __builtin_memcpy(&r.scale,w+scale,2);
    return r;
}
__device__ __forceinline__ void input_short(float* x,G<const float> src) {
    __builtin_memcpy(x,src,16*sizeof(float));
}
template<unsigned B,unsigned P,unsigned D>
__device__ __forceinline__ void short_rows(const Q8Args& a) {
    static_assert(B*P%4==0 && D<=B*16 && D%2==0);
    constexpr unsigned width=B*256, stride=B*272;
    __shared__ float part[B*P*D];
    const unsigned t=threadIdx.x, p=t/(B*16), lane=t%16, b=(t/16)%B;
    const unsigned first=blockIdx.x*(P*D);
    const auto w=gp<const uint8_t>(a.s[0].w)+(first+p)*stride;
    const unsigned at=b*256+lane*16;
    float x[16];
    input_short(x,gp<const float>(a.s[0].x)+at);
    const auto load=[&](unsigned j) {
        return fetch_short(w+j*P*stride,at,width+16*b+2*(lane/2));
    };
    Pair r=load(0);
#pragma unroll
    for(unsigned j=0;j<D;++j) {
        Pair next;
        if(j+1<D) next=load(j+1);
        __builtin_amdgcn_sched_barrier(0);
        float dot=0;
#pragma unroll
        for(unsigned i=0;i<4;++i) dot=dot4(r.q[i],x+4*i,dot);
        const float v=sum16(q8_scaled_dot(dot,r.scale));
        if(lane==15) part[(j*P+p)*B+b]=v;
        if(j+1<D) r=next;
    }
    __syncthreads();
    if(t<P*D) {
        float y=0;
#pragma unroll
        for(unsigned i=0;i<B;++i) y+=part[t*B+i];
        gp<float>(a.s[0].y)[first+t]=y;
    }
}
}
#define HY_SHORT(name,B,P,D) \
extern "C" __global__ __launch_bounds__(B*P*16,1) __attribute__((amdgpu_num_vgpr(48))) \
void vj_hy41_q8_short_##name(Q8Args a) { short_rows<B,P,D>(a); }
HY_SHORT(q4,4,4,4)
HY_SHORT(q8,4,4,8)
HY_SHORT(e4,6,2,4)
HY_SHORT(e8,6,2,8)
HY_SHORT(o4,8,2,4)
HY_SHORT(o8,8,2,8)
#undef HY_SHORT
