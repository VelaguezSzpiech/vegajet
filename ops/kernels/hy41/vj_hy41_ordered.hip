// SPDX-License-Identifier: AGPL-3.0-only
// One token. Issue independent scores and value reads together without changing
// the nine FMAs, XOR tree, denominator partitions or chronological value order.
#include "ops/kernels/hy41/vj_hy41_attn_common.hiph"
#include "core/hy41_step_abi.hpp"
using namespace vegajet::hy41;
using namespace vegajet::hy41::attn;
namespace {
DI float ordered_sum(float x) {
    using vjlane::xr;
    x+=xr<1>(x); x+=xr<2>(x); x+=xr<4>(x); x+=xr<8>(x); x+=xr<16>(x); return x+xr<32>(x);
}
}
extern "C" __global__ __launch_bounds__(1024,1) void vj_hy41_ordered(AttendKA a) {
    __shared__ float sc[kTopPositions], maxima[16], sums[4];
    const unsigned h=__builtin_amdgcn_workgroup_id_x(), t=__builtin_amdgcn_workitem_id_x(), lane=t%64, w=t/64;
    const auto c=gp<const _Float16>(a.cache);
    const auto q=gp<const float>(a.qh)+h*kKvRow;
    const unsigned first=!a.sparse && a.pos>=kWindow ? a.pos+1-kWindow : 0;
    const unsigned n=a.sel ? kTopPositions-kPool+1+a.pos%4 : a.pos+1-first;
    const auto offset=[&](unsigned i,unsigned d) {
        if (!a.sparse) return ((first+i)%kWindowRing)*kKvRow+d;
        const unsigned p=a.sel ? gp<const unsigned>(a.sel)[i/4] : i/4;
        return (p*kKvRow+d)*4+i%4;
    };
    const float sink=gp<const float>(a.sinks)[h];
    float best=sink;
    // A pair fits without scratch even when the window path issues all 18 loads together.
    for (unsigned i=w*2;i<n;i+=32) {
        float dot[2]={};
        UN for (unsigned d=0;d<9;++d) {
            const unsigned k=d*64+lane;
            UN for (unsigned r=0;r<2;++r) dot[r]=fmaf(q[k],float(c[offset(i+r<n?i+r:i,k)]),dot[r]);
        }
        UN for (unsigned r=0;r<2;++r) {
            const float s=ordered_sum(dot[r])*.0625f;
            if (i+r<n) { best=fmaxf(best,s); if (!lane) sc[i+r]=s; }
        }
    }
    if (!lane) maxima[w]=best;
    __syncthreads();
    float top=sink;
    UN for (unsigned i=0;i<16;++i) top=fmaxf(top,maxima[i]);
    if (t<256) {
        float z=0;
        for (unsigned i=t;i<n;i+=256) { const float e=expf(sc[i]-top); sc[i]=e; z+=e; }
        z=ordered_sum(z);
        if (!lane) sums[w]=z;
    }
    __syncthreads();
    if (t<512) {
        const float inv=1.f/(sums[0]+sums[1]+sums[2]+sums[3]+expf(sink-top));
        float s=0;
        unsigned i=0;
        for (;i+16<=n;i+=16) {
            _Float16 v[16];
            UN for (unsigned r=0;r<16;++r) v[r]=c[offset(i+r,t)];
            __builtin_amdgcn_sched_barrier(0);
            UN for (unsigned r=0;r<16;++r) s=fmaf(sc[i+r],float(v[r]),s);
        }
        for (;i<n;++i) s=fmaf(sc[i],float(c[offset(i,t)]),s);
        gp<float>(a.lat)[h*512+t]=s*inv;
    }
}
