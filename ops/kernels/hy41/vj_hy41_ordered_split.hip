// SPDX-License-Identifier: AGPL-3.0-only
// M=1, score grid then ordered output grid. No cross-group waits. Same
// nine FMAs, wave XOR tree and denominator partitions as vj_hy41_attend.
#include "ops/kernels/hy41/vj_hy41_attn_common.hiph"
#include "core/hy41_slice.hpp"
using namespace vegajet::hy41;
using namespace vegajet::hy41::attn;
namespace {
DI float split_sum(float v) {
    using vjlane::xr;
    v+=xr<1>(v); v+=xr<2>(v); v+=xr<4>(v); v+=xr<8>(v); v+=xr<16>(v); return v+xr<32>(v);
}
using HalfPool = _Float16 __attribute__((ext_vector_type(4),aligned(2)));
DI HalfPool read_pool(SliceKA b, unsigned i, unsigned d) {
    auto cache=gp<const _Float16>(b.a.cache);
    if (b.a.sparse) {
        const unsigned p=b.a.sel ? gp<const unsigned>(b.a.sel)[i/4] : i/4;
        return *reinterpret_cast<G<const HalfPool>>(cache+(p*kKvRow+d)*4);
    }
    HalfPool v;
    UN for(unsigned j=0;j<4;++j) v[j]=cache[((b.first+(i+j<b.n?i+j:i))%kWindowRing)*kKvRow+d];
    return v;
}
#ifdef HY41_TEST_PIPE
// Full batches only. Window loads are deliberately scalar half; sparse loads
// span four consecutive positions for one dimension of a complete pool.
template<bool Sparse,int N>
DI void preload(SliceKA b,unsigned i,unsigned d,HalfPool (&v)[N]) {
    const auto cache=gp<const _Float16>(b.a.cache);
    UN for(unsigned r=0;r<N;r++) {
        if constexpr(Sparse) v[r]=*reinterpret_cast<G<const HalfPool>>(cache+((i/4+r)*kKvRow+d)*4);
        else {
            UN for(unsigned j=0;j<4;j++) v[r][j]=cache[((b.first+i+r*4+j)%kWindowRing)*kKvRow+d];
        }
    }
}
template<bool Sparse,int N>
DI float pipeline(SliceKA b,unsigned d,const float* sc) {
    constexpr unsigned batch=N*4;
    HalfPool current[N];
    unsigned i=0;
    float out=0;
    if (b.n>=batch) {
        preload<Sparse>(b,0,d,current);
        for(;i+2*batch<=b.n;i+=batch) {
            HalfPool next[N];
            preload<Sparse>(b,i+batch,d,next);
            __builtin_amdgcn_sched_barrier(0);
            UN for(unsigned j=0;j<batch;++j) out=fmaf(sc[i+j],float(current[j/4][j%4]),out);
            UN for(unsigned r=0;r<N;r++) current[r]=next[r];
        }
        UN for(unsigned j=0;j<batch;++j) out=fmaf(sc[i+j],float(current[j/4][j%4]),out);
        i+=batch;
    }
    for(;i<b.n;i+=4) {
        const HalfPool v=read_pool(b,i,d);
        UN for(unsigned j=0;j<4;++j) if(i+j<b.n) out=fmaf(sc[i+j],float(v[j]),out);
    }
    return out;
}
#endif
}
#ifndef HY41_PIPE_ONLY
extern "C" __global__ __launch_bounds__(256,1) void vj_hy41_ordered_scores(SliceKA b) {
    const unsigned id=__builtin_amdgcn_workgroup_id_x(), t=__builtin_amdgcn_workitem_id_x(), lane=t%64;
    const unsigned per=(b.n+15)/16,h=id/per,i=(id%per)*16+(t/64)*4;
    if(i>=b.n) return;
    const auto q=gp<const float>(b.a.qh)+h*kKvRow;
    float dot[4]={};
    UN for(unsigned k=0;k<9;++k) {
        const unsigned d=k*64+lane;
        const HalfPool v=read_pool(b,i,d);
        UN for(unsigned j=0;j<4;++j) dot[j]=fmaf(q[d],float(v[j]),dot[j]);
    }
    UN for(unsigned j=0;j<4;++j) {
        const float s=split_sum(dot[j])*.0625f;
        if(!lane && i+j<b.n) gp<float>(b.tmp)[h*b.n+i+j]=s;
    }
}
#endif
#ifdef HY41_TEST_PIPE
extern "C" __global__ __launch_bounds__(256,1) void vj_hy41_ordered_pipe(SliceKA b) {
#else
extern "C" __global__ __launch_bounds__(256,1) void vj_hy41_ordered_values(SliceKA b) {
#endif
    __shared__ float sc[kTopPositions],mx[4],z[4];
    const unsigned id=__builtin_amdgcn_workgroup_id_x(), t=__builtin_amdgcn_workitem_id_x(), wave=t/64, lane=t%64;
    const unsigned h=id/2,d=(id%2)*256+t;
    const auto score=gp<const float>(b.tmp)+h*b.n;
    const float sink=gp<const float>(b.a.sinks)[h];
    float m=sink;
    for(unsigned i=t;i<b.n;i+=256) { const float s=score[i]; sc[i]=s; m=fmaxf(m,s); }
    m=wave_max(m);
    if(!lane) mx[wave]=m;
    __syncthreads();
    const float top=fmaxf(fmaxf(mx[0],mx[1]),fmaxf(mx[2],mx[3]));
    float sum=0;
    for(unsigned i=t;i<b.n;i+=256) { const float e=expf(sc[i]-top); sc[i]=e; sum+=e; }
    sum=split_sum(sum);
    if(!lane) z[wave]=sum;
    __syncthreads();
    const float inv=1.f/(z[0]+z[1]+z[2]+z[3]+expf(sink-top));
#ifdef HY41_TEST_PIPE
    if (!b.a.sel) {
        const float out=b.a.sparse?pipeline<true,4>(b,d,sc):pipeline<false,2>(b,d,sc);
        gp<float>(b.a.lat)[h*512+d]=out*inv;
        return;
    }
#endif
    float out=0;
    unsigned i=0;
    for(;i+16<=b.n;i+=16) {
        HalfPool v[4];
        UN for(unsigned r=0;r<4;++r) v[r]=read_pool(b,i+4*r,d);
        __builtin_amdgcn_sched_barrier(0);
        UN for(unsigned j=0;j<16;++j) out=fmaf(sc[i+j],float(v[j/4][j%4]),out);
    }
    for(;i<b.n;i+=4) {
        const HalfPool v=read_pool(b,i,d);
        UN for(unsigned j=0;j<4;++j) if(i+j<b.n) out=fmaf(sc[i+j],float(v[j]),out);
    }
    gp<float>(b.a.lat)[h*512+d]=out*inv;
}
