// M=1, two-plane Q8. 60 producers; 16 parallel key tiles and one cmp writer.
#include "vj_ds41_kv_comp_fused.hpp"
#define VJ_DS41_ATTN_CHAIN_ONLY 1
#include "ops/kernels/vj_ds41_trunk_gemv_b.hip"
#include "ops/kernels/vj_ds41_csa_common.hpp"
namespace vjkvcomp {
using namespace vjds41trunk_b;
using namespace vj_csa;
#ifdef KV_CPU
#define KV inline
#else
#define KV __device__ __forceinline__
#endif
KV unsigned slot(unsigned pos, bool gated) { return gated ? (pos&1)*1024 : 0; }
KV float blend(float v, float g, float w, float h) {
    float m=h>g?h:g, a=expf(g-m), b=expf(h-m), den=a+b;
    float r=0; r+=(a/den)*v; r+=(b/den)*w; return r;
}
KV int8_t quantize(float v, float mx) {
    float scaled=v*(mx>0?127.f/mx:0.f);
#ifdef KV_CPU
    int code=int(lrintf(scaled));
#else
    int code=__float2int_rn(scaled);
#endif
    return code>127?127:(code< -127?-127:code);
}
KV void rotate(float* row, unsigned pair, float angle) {
    float s,c; sincosf_local(angle,&s,&c);
    float x=row[2*pair], y=row[2*pair+1];
    row[2*pair]=x*c-y*s; row[2*pair+1]=x*s+y*c;
}
#ifndef KV_CPU
KV float load(csa_gf32* p) { return __builtin_nontemporal_load(p); }
KV float sum64(float x) {
#pragma unroll
    for(int i=32;i;i>>=1) x+=__shfl_xor(x,i,64);
    return x;
}
// All waves drain before the leader publishes. Only 17 groups wait, and only
// for projection stores. Counter reuse requires ordered dispatches per rank.
KV bool arrive(csa_gu32* p, unsigned n, bool wait, uint64_t status, unsigned* result) {
    __threadfence(); __syncthreads();
    if(!threadIdx.x) {
        unsigned count=__atomic_add_fetch(p,1u,__ATOMIC_ACQ_REL);
        if(wait) {
#pragma nounroll
            for(unsigned i=0;count<n && i<262144;++i) {
                __builtin_amdgcn_s_sleep(1);
                count=__atomic_load_n(p,__ATOMIC_ACQUIRE);
            }
            if(count!=n) __atomic_fetch_or((csa_gu32*)status,2u,__ATOMIC_RELAXED);
        }
        *result=count;
    }
    __syncthreads();
    return *result==n;
}
KV void run(Args a) {
    __shared__ uint4 lo[160], hi[160];
    __shared__ float scales[160], row[512], red[4];
    __shared__ unsigned count;
    const unsigned t=threadIdx.x, wg=blockIdx.x, lane=t&31, hw=t>>5;
    const bool gated=a.gate!=0;
    auto pool=(csa_gf32*)a.pool;
    auto sync=(csa_gu32*)a.sync;
    if(t<160) {
        lo[t]=tb_ld128_cached(tb_make_srd(a.x),32*t);
        hi[t]=tb_ld128_cached(tb_make_srd(a.x),32*t+16);
        scales[t]=tb_u2f(tb_ld32_cached(tb_make_srd(a.xs),4*t));
    }
    __syncthreads();
    // Preserve split-K's five independently reduced chunks, then add in order.
#pragma nounroll
    for(unsigned tile=wg;tile<(gated?128u:64u);tile+=groups) {
        unsigned d=tile*8+hw, off=(d&511)*5120;
        uint64_t w=d<512?a.kv:a.gate;
        float value=0;
#pragma nounroll
        for(unsigned c=0;c<5;c++) {
            float x=tb_lane_chunk<kQ8>(tb_make_srd(w),tb_make_srd(w+512*5120),lo,hi,scales,nullptr,off,off>>4,lane,c,160);
            value+=tb_half_sum(x);
        }
        if(!lane) pool[slot(a.pos,gated)+d]=value;
    }
    if(gated && !(a.pos&1)) return; // no visible row until group completion
    bool ready=arrive(sync,groups,wg<17,a.status,&count);
    if(wg>=17 || !ready) return;
    // Replicate the cheap 512-wide reduction in LDS instead of serializing
    // the key GEMV or waiting on a second grid barrier for quantized cln.
    float ss=0;
#pragma nounroll
    for(unsigned d=t;d<512;d+=256) {
        float v=load(pool+d);
        if(gated) v=blend(v,load(pool+512+d),load(pool+1024+d),load(pool+1536+d));
        row[d]=v; ss+=v*v;
    }
    ss=sum64(ss);
    if(!(t&63)) red[t>>6]=ss;
    __syncthreads();
    float inv=rsqrtf_local((red[0]+red[1]+red[2]+red[3])/512.f+a.eps);
    for(unsigned d=t;d<512;d+=256) row[d]=row[d]*inv*((csa_gcf32*)a.norm)[d];
    __syncthreads();
    if(wg<16) {
        auto q=(int8_t*)(lo+32);
        for(unsigned d=t;d<512;d+=256) {
            float v=row[d], mx=tb_max32(absf(v));
            q[d]=quantize(v,mx);
            if(!lane) scales[d>>5]=mx/127.f;
        }
        __syncthreads();
        if(t<16) { lo[t]=lo[32+2*t]; hi[t]=lo[33+2*t]; }
        __syncthreads();
        unsigned d=wg*8+hw;
        float k=tb_lane_chunk<kQ8>(tb_make_srd(a.ak),tb_make_srd(a.ak+128*512),lo,hi,scales,nullptr,d*512,d*32,lane,0,16);
        k=tb_half_sum(k);
        if(!lane) ((csa_gf32*)(sync+16))[d]=k;
    }
    // 17th consumer only packs the compressed latent. The last consumer
    // owns key normalization. Separate code paths keep RoPE registers local.
    if(wg==16) {
        if(t<32) rotate(row+448,t,float(a.pos-unsigned(gated))*((csa_gcf32*)a.rope)[t]);
        __syncthreads();
#pragma nounroll
        for(unsigned d=t;d<512;d+=256) {
            float x=row[d], mx=absf(x);
#pragma unroll
            for(int m=8;m;m>>=1) mx=fmaxf(mx,__shfl_xor(mx,m,16));
            unsigned sc=e4m3_enc(fmaxf(mx,6.f*pow2i(-9))/6.f);
            unsigned code=e2m1_enc(fminf(6.f,fmaxf(-6.f,x/e4m3_dec(sc))));
            unsigned next=__shfl_xor(code,1,16);
            auto dst=(csa_gu8*)a.cmp;
            if(!(t&1)) dst[d>>1]=code|(next<<4);
            if(!(t&15)) dst[256+(d>>4)]=sc;
        }
    }
    if(arrive(sync+1,17,false,a.status,&count)) {
        if(!t) {
            __atomic_store_n(sync,0u,__ATOMIC_RELEASE);
            __atomic_store_n(sync+1,0u,__ATOMIC_RELEASE);
        }
        {
            unsigned i=t&63;
            auto k=(csa_gf32*)(sync+16);
            float x=load(k+i), y=load(k+i+64);
            float r=rsqrtf(sum64(fmaf(y,y,fmaf(x,x,0.f)))/128.f+a.eps);
            if(t<128) row[t]=load(k+t)*r*((csa_gcf32*)a.knorm)[t];
            __syncthreads();
        }
        if(t<32) rotate(row+64,t,float(a.pos-unsigned(gated))*((csa_gcf32*)a.rope)[t]);
        __syncthreads();
        {
            if(t<128) {
                float x=row[t], s;
                e8m0_ceil_byte(fmaxf(tb_max32(absf(x)),6.f*pow2i(-126))*(1.f/6.f),&s);
                ((csa_gf32*)a.ikey)[t]=e2m1_dec(e2m1_enc(fminf(6.f,fmaxf(-6.f,x/s))))*s;
            }
        }
    }
}
extern "C" __global__ __launch_bounds__(256,6) void vj_ds41_kv_comp_fused(Args a) {
    if(gridDim.x==groups && blockDim.x==threads) run(a);
    else if(!threadIdx.x) __atomic_fetch_or((csa_gu32*)a.status,2u,__ATOMIC_RELAXED);
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)" ::: "memory");
}
#endif
}
