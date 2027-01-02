// SPDX-License-Identifier: AGPL-3.0-only
// One experimental consumer row, independent of the Qwen server. CPU and HIP execute
// the same stages. HIP: one workgroup per local query head, one query, no atomics.
// This is an accuracy kernel, not an optimized throughput kernel.
#include "abi.hpp"
#include <cmath>
#include <cstdint>
#include <cstddef>
#if defined(__HIPCC__) || defined(VJL_ENGINE)
#ifndef VJL_ENGINE
#include <hip/hip_runtime.h>
#endif
#define VJL_FN __device__ __forceinline__
#define VJL_SYNC __syncthreads()
#else
#define VJL_FN inline
#define VJL_SYNC ((void)0)
#endif
// Keep dot-product reductions rolled in the native accuracy path. Exhaustive
// unrolling of the fixed 128/256 dimensions overfills gfx906 VGPRs.
#if defined(VJL_ENGINE) && defined(__AMDGCN__) && defined(__clang__)
#define VJL_REDUCE _Pragma("clang loop unroll(disable)")
#else
#define VJL_REDUCE
#endif
namespace {
using Args=LastKVConsumerArgs;
constexpr int DMAX=256, RMAX=128;
struct Work {
    float q2[2*DMAX], vv[3*DMAX], linear[DMAX], hidden[RMAX], normq, normb, normo, normv;
};
VJL_FN float scale_half(const unsigned char* b) {
#ifdef VJL_ENGINE
    // K8/V4 scales are IEEE binary16. Use the same native conversion as the packed
    // producer, rather than holding a scalar exponent reconstruction live per lane.
    return vegajet::q4::f16_bits_to_f32(uint16_t(b[0]) | uint16_t(uint16_t(b[1]) << 8));
#else
    unsigned h=b[0]|unsigned(b[1])<<8, e=(h>>10)&31, m=h&1023;
    float x=e?ldexpf(float(1024+m),int(e)-25):ldexpf(float(m),-24);
    return h&32768?-x:x;
#endif
}
VJL_FN float entry(const void* ptr,size_t row,int c,int d,bool k,bool pack) {
    if (!pack) return static_cast<const float*>(ptr)[row*d+c];
    const auto* a=static_cast<const unsigned char*>(ptr)+row*(k?260:144);
    if(k) return (a[c]<128?int(a[c]):int(a[c])-256)*scale_half(a+256);
    int v=(a[c/2]>>((c&1)*4))&15;
    return (v<8?v:v-16)*scale_half(a+128+2*(c/32));
}
VJL_FN float rms(const float* x,int n) {
    float s=0; VJL_REDUCE for(int i=0;i<n;++i) s+=x[i]*x[i]; return sqrtf(s/n+1e-6f);
}
VJL_FN float logistic(float x) { return 1.f/(1.f+expf(-x)); }
VJL_FN bool far(const Args& a,int k) { return k>=a.sink && a.position-k>=a.chunk; }
VJL_FN size_t ownrow(const Args& a,int k,int head) {
    int s=k<a.sink?k:a.sink+(k-a.sink)%a.ring;
    return size_t(s)*a.own_heads+(head-a.own_first);
}
VJL_FN void run(const Args& a,int lh,int lane,int lanes,Work& w) {
    const int H=lh+a.first_head, d=a.dim, g=H/(a.heads/2), n=d-a.rotary, r=a.rank, half=a.rotary/2;
    const float *q=a.q+lh*d,*gate=a.gate+lh*d;
    float *score=a.scores+size_t(lh)*a.selected_count;
    if(lane==0) w.normq=rms(q+a.rotary,n);
    for(int col=lane;col<2*d;col+=lanes) {
        int kv=col/d, c=col%d; float y=0;
        if(c<a.rotary) {
            int k=c%half; size_t t=(kv*2+g)*half+k;
            y=c<half?a.ra[t]*q[k]+a.rb[t]*q[half+k]:a.ra[t]*q[half+k]-a.rb[t]*q[k];
        } else {
            const float* m=a.nope+size_t(kv*n+c-a.rotary)*2*n+g*n;
            VJL_REDUCE for(int j=0;j<n;++j) y+=m[j]*q[a.rotary+j];
        }
        w.q2[col]=y;
    }
    VJL_SYNC;
    if(r) {
        if(lane==0) {
            float s=0;VJL_REDUCE for(int i=0;i<2*n;++i){float u=w.q2[(i/n)*d+a.rotary+i%n];s+=u*u;}
            w.normb=sqrtf(s/(2*n)+1e-6f);
        }
        for(int i=lane;i<r;i+=lanes) {
            float z=0,v=0;VJL_REDUCE for(int j=0;j<n;++j){
                size_t t=(size_t(H)*n+j)*r+i; float u=q[a.rotary+j]/w.normq;
                z+=u*a.qw1[t];v+=u*a.qw3[t];
            } w.hidden[i]=z*logistic(z)*v;
        }
        VJL_SYNC;
        for(int c=lane;c<2*n;c+=lanes) {
            float y=0;VJL_REDUCE for(int i=0;i<r;++i)y+=w.hidden[i]*a.qw2[(size_t(H)*r+i)*2*n+c];
            w.q2[(c/n)*d+a.rotary+c%n]+=tanhf(y)*w.normb;
        }
        VJL_SYNC;
    }
    for(int i=lane;i<a.selected_count;i+=lanes){
        int k=a.ids[i];float s=0;
        if(far(a,k)){
            for(int b=0;b<2;++b)VJL_REDUCE for(int j=0;j<d;++j)
                s+=w.q2[b*d+j]*entry(a.dk,size_t(k)*2+b,j,d,true,a.packed);
        } else {
            size_t row=ownrow(a,k,g);VJL_REDUCE for(int j=0;j<d;++j)s+=q[j]*entry(a.ok,row,j,d,true,a.packed);
        }
        score[i]=s/sqrtf(float(d));
    }
    VJL_SYNC;
    if(lane==0){
        float mx=score[0];for(int i=1;i<a.selected_count;++i)mx=fmaxf(mx,score[i]);
        float sum=0;VJL_REDUCE for(int i=0;i<a.selected_count;++i){score[i]=expf(score[i]-mx);sum+=score[i];}
        VJL_REDUCE for(int i=0;i<a.selected_count;++i)score[i]/=sum;
    }
    VJL_SYNC;
    for(int c=lane;c<3*d;c+=lanes) {
        int b=c/d,j=c%d;float s=0;
        VJL_REDUCE for(int i=0;i<a.selected_count;++i) {
            int k=a.ids[i];bool f=far(a,k);if(f!=(b!=0))continue;
            s+=score[i]*entry(f?a.dv:a.ov,f?size_t(k)*2+(b-1):ownrow(a,k,g),j,d,false,a.packed);
        } w.vv[c]=s;
    }
    VJL_SYNC;
    for(int j=lane;j<d;j+=lanes){
        float s=0;VJL_REDUCE for(int i=0;i<2*d;++i)s+=w.vv[d+i]*a.mv[size_t(i)*2*d+g*d+j]; w.linear[j]=s;
    }
    VJL_SYNC;
    if(r) {
        if(lane==0){w.normo=rms(w.linear,d);w.normv=rms(w.vv+d,2*d);}
        VJL_SYNC;
        for(int i=lane;i<r;i+=lanes){
            float z=0,v=0;VJL_REDUCE for(int j=0;j<2*d;++j)z+=w.vv[d+j]/w.normv*a.ow1[(size_t(H)*2*d+j)*r+i];
            VJL_REDUCE for(int j=0;j<n;++j)v+=q[a.rotary+j]/w.normq*a.owq[(size_t(H)*n+j)*r+i];
            w.hidden[i]=z*logistic(z)*v;
        }
        VJL_SYNC;
    }
    for(int j=lane;j<d;j+=lanes) {
        float s=w.vv[j]+w.linear[j];
        if(r){float z=0;VJL_REDUCE for(int i=0;i<r;++i)z+=w.hidden[i]*a.ow2[(size_t(H)*r+i)*d+j];s+=tanhf(z)*w.normo;}
        a.out[lh*d+j]=s*logistic(gate[j]);
    }
}
}
#if defined(VJL_ENGINE)
// The integrating kernel supplies its own HSA entrypoint.
#elif defined(__HIPCC__)
extern "C" __global__ void vj_lastkv_consumer(Args a){
    __shared__ Work w;
    if(blockIdx.x<unsigned(a.count_heads)) run(a,blockIdx.x,threadIdx.x,blockDim.x,w);
}
extern "C" int vj_lastkv_consumer_gpu(const Args* device_args){
    vj_lastkv_consumer<<<device_args->count_heads,128>>>(*device_args);
    auto e=hipGetLastError(); return int(e==hipSuccess?hipDeviceSynchronize():e);
}
#else
extern "C" int vj_lastkv_consumer_cpu(const Args* p){
    if(!p) return 1;
    const auto& a=*p;
    if(a.heads<2 || a.heads%2 || a.count_heads<=0 || a.first_head<0 ||
       a.first_head+a.count_heads>a.heads || a.dim>DMAX || a.rotary<=0 || a.rotary%2 ||
       a.rotary>=a.dim || a.rank<0 || a.rank>RMAX || (a.packed && a.dim!=256) ||
       a.chunk<=0 || a.sink<0 || a.ring<a.chunk || a.position<0 || a.selected_count<=0 ||
       a.own_first<0 || a.own_heads<=0 || a.own_first+a.own_heads>2 ||
       a.first_head/(a.heads/2)<a.own_first ||
       (a.first_head+a.count_heads-1)/(a.heads/2)>=a.own_first+a.own_heads) return 2;
    VJL_REDUCE for(int i=0;i<a.selected_count;++i)
        if(a.ids[i]<0 || a.ids[i]>a.position || (i && a.ids[i-1]>=a.ids[i])) return 3;
    Work w{};for(int h=0;h<a.count_heads;++h)run(a,h,0,1,w);return 0;
}
#endif
