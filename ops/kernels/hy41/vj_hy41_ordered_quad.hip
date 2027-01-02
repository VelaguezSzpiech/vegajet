// SPDX-License-Identifier: AGPL-3.0-only
// Full 512-position windows only. Same score tree, denominator partitions
// and chronological value FMAs as plain. No intergroup waits.
#include "ops/kernels/hy41/vj_hy41_attn_common.hiph"
#include "core/hy41_slice.hpp"
using namespace vegajet::hy41;
using namespace vegajet::hy41::attn;
namespace {
using QuadRow=_Float16 __attribute__((ext_vector_type(4)));
DI float quad_sum(float v) {
    using vjlane::xr;
    v+=xr<1>(v); v+=xr<2>(v); v+=xr<4>(v); v+=xr<8>(v); v+=xr<16>(v); return v+xr<32>(v);
}
DI uint64_t quad_base(SliceKA b) {return b.tmp+b.a.nh*512u*4u;}
}
extern "C" __global__ __launch_bounds__(256,1) void vj_hy41_quad_scores(SliceKA b) {
    const unsigned id=__builtin_amdgcn_workgroup_id_x(),t=__builtin_amdgcn_workitem_id_x();
    const unsigned h=id/32,pool=id%32*4+t/64,lane=t%64;
    const auto q=gp<const float>(b.a.qh)+h*576;
    const auto kv=gp<const _Float16>(b.a.cache);
    float dot[4]={};
    #pragma unroll 3
    for(unsigned k=0;k<9;++k) {
        const unsigned d=k*64+lane;
        QuadRow v;
        UN for(unsigned r=0;r<4;++r) {
            v[r]=kv[((b.first+pool*4+r)%kWindowRing)*576+d];
            dot[r]=fmaf(q[d],float(v[r]),dot[r]);
        }
        if(!h && k<8) gp<QuadRow>(quad_base(b))[pool*512+d]=v;
    }
    UN for(unsigned r=0;r<4;++r) {
        const float s=quad_sum(dot[r])*.0625f;
        if(!lane) gp<float>(b.tmp)[h*512+pool*4+r]=s;
    }
}
extern "C" __global__ __launch_bounds__(256,1) void vj_hy41_quad_values(SliceKA b) {
    __shared__ float sc[512],mx[4],z[4];
    const unsigned id=__builtin_amdgcn_workgroup_id_x(),t=__builtin_amdgcn_workitem_id_x();
    const unsigned h=id/2,d=id%2*256+t,lane=t%64,w=t/64;
    const auto score=gp<const float>(b.tmp)+h*512;
    const auto row=gp<const QuadRow>(quad_base(b))+d;
    const float sink=gp<const float>(b.a.sinks)[h];
    const float a=score[t],c=score[t+256];
    const float m=wave_max(fmaxf(fmaxf(sink,a),c));
    if(!lane) mx[w]=m;
    __syncthreads();
    const float top=fmaxf(fmaxf(mx[0],mx[1]),fmaxf(mx[2],mx[3]));
    const float e=expf(a-top),f=expf(c-top);
    sc[t]=e; sc[t+256]=f;
    const float s=quad_sum(e+f);
    if(!lane) z[w]=s;
    __syncthreads();
    const float inv=1.f/(z[0]+z[1]+z[2]+z[3]+expf(sink-top));
    float out=0;
    #pragma nounroll
    for(unsigned i=0;i<128;i+=4) {
        QuadRow v[4];
        UN for(unsigned j=0;j<4;j++) v[j]=row[(i+j)*512];
        __builtin_amdgcn_sched_barrier(0);
        UN for(unsigned j=0;j<16;j++) out=fmaf(sc[i*4+j],float(v[j/4][j%4]),out);
    }
    gp<float>(b.a.lat)[h*512+d]=out*inv;
}
