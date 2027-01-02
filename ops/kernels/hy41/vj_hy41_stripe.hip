// SPDX-License-Identifier: AGPL-3.0-only
// Striped sparse decode. One 512-thread group per global head; one or more 256-thread groups per local V head.
#include "ops/kernels/hy41/vj_hy41_attn_common.hiph"
#include "core/hy41_stripe.hpp"
using namespace vegajet::hy41;
using namespace vegajet::hy41::attn;
namespace {
typedef _Float16 Half4 __attribute__((ext_vector_type(4),aligned(8)));
DI void post_one(uint64_t dst, u4 x) {
#ifdef HY41_EMU
    *gp<u4>(dst) = x;
#else
    asm volatile("global_store_dwordx4 %0, %1, off glc slc" : : "v"(dst), "v"(x) : "memory");
#endif
}
DI u4 take_one(uint64_t addr) {
#ifdef HY41_EMU
    return ld<u4>(addr);
#else
    u4 x;
    asm volatile("global_load_dwordx4 %0, %1, off glc slc\n\ts_waitcnt vmcnt(0)" : "=&v"(x) : "v"(addr) : "memory");
    return x;
#endif
}
}
extern "C" __global__ __launch_bounds__(512) void vj_hy41_stripe_score(stripe::Score a) {
    __shared__ float sc[kTopPositions], buf[516], m[8];
    __shared__ uint32_t tile[kTopPools], bad;
    const uint32_t h = __builtin_amdgcn_workgroup_id_x(), t = __builtin_amdgcn_workitem_id_x(), w = t/64, lane = t%64;
    auto sel = gp<const uint32_t>(a.sel);
    const uint32_t pools = sel[kTopPools], tail = sel[kTopPools+1];
    if (!t) bad = pools > kTopPools || tail > 1 || tail > pools || (a.scan_status && *gp<uint32_t>(a.scan_status));
    __syncthreads();
    if (t < pools) {
        uint32_t p = sel[t];
        if (p >= a.tiles || pool_at(p,a.card) > a.pos/kPool) __atomic_store_n(&bad,1u,__ATOMIC_RELAXED);
        tile[t] = p;
    }
    __syncthreads();
    // Always post, even on failure. Never follow a bad tile or leave peers waiting.
    if (bad && !t) __atomic_store_n(gp<uint32_t>(a.status),111u,__ATOMIC_RELAXED);
    const uint32_t n = bad ? 0 : pools, rows = bad ? 0 : 4*n-tail*(3-a.pos%4);
    float best = -__builtin_inff();
    for (uint32_t j=w; j<n; j+=8) {
        float dot[4] = {};
        #pragma unroll 1
        for (uint32_t b=0;b<9;b++) {
            uint32_t k = 64*b+lane;
            const float q = gp<const float>(a.qh)[h*kKvRow+k];
            Half4 row = gp<const Half4>(a.cache)[tile[j]*kKvRow+k];
            UN for (int i=0;i<4;i++) dot[i] = __builtin_fmaf(q,float(row[i]),dot[i]);
        }
        UN for (int i=0;i<4;i++) {
            float s = wave_sum(dot[i])*(1.f/16);
            if (4*j+i < rows) { if (!lane) sc[4*j+i]=s; best=fmaxf(best,s); }
        }
    }
    if (!lane) m[w]=best;
    __syncthreads();
    float top = -__builtin_inff();
    UN for (int i=0;i<8;i++) top=fmaxf(top,m[i]);
    __syncthreads();
    float z=0;
    UN for (uint32_t j=0;j<4;j++) {
        const uint32_t i=512*j+t;
        const float e=i<rows ? expf(sc[i]-top) : 0.f;
        sc[i]=e; z+=e;
    }
    z=wave_sum(z);
    if (!lane) m[w]=z;
    __syncthreads();
    float acc[4]={};
    #pragma unroll 1
    for (uint32_t j=0;j<n;j++) {
        Half4 row=gp<const Half4>(a.cache)[tile[j]*kKvRow+t];
        UN for (int i=0;i<4;i++) if (4*j+i<rows) acc[i]=__builtin_fmaf(sc[4*j+i],float(row[i]),acc[i]);
    }
    buf[t+2]=(acc[0]+acc[1])+(acc[2]+acc[3]);
    if (!t) {
        buf[0]=top; buf[1]=((m[0]+m[1])+(m[2]+m[3]))+((m[4]+m[5])+(m[6]+m[7]));
        buf[514]=buf[515]=0;
    }
    __syncthreads();
    if (t<stripe::kPerHead) {
        uint32_t x=__builtin_bit_cast(uint32_t,buf[3*t]), y=__builtin_bit_cast(uint32_t,buf[3*t+1]), z0=__builtin_bit_cast(uint32_t,buf[3*t+2]);
        const uint32_t d=h/stripe::kHeads;
        post_one(a.dst[d]+16ull*((h%stripe::kHeads)*stripe::kPerHead+t),u4{x,y,z0,cell_check(x,y,z0,a.tag)});
    }
}
extern "C" __global__ __launch_bounds__(256) void vj_hy41_stripe_values(stripe::Values a) {
    __shared__ float data[3][516], lat[512];
    __shared__ uint32_t late;
    const uint32_t id=__builtin_amdgcn_workgroup_id_x(), t=__builtin_amdgcn_workitem_id_x(), lane=t%64;
    const uint32_t h=id/a.groups, first=id%a.groups;
    if (!t) late=0;
    __syncthreads();
    if (t<stripe::kPerHead) {
        const uint64_t start=__builtin_readcyclecounter();
        UN for (int s=0;s<3;s++) {
            u4 x;
            for (;;) {
                x=take_one(a.src[s]+16ull*(h*stripe::kPerHead+t));
                if (x.w==cell_check(x.x,x.y,x.z,a.tag)) break;
                if (__builtin_readcyclecounter()-start>400000000ull) { __atomic_store_n(&late,1u,__ATOMIC_RELAXED); break; }
            }
            // Bit-cast the vector as a whole: a scalar bit_cast on a vector subscript
            // can read component zero three times on the CPU compiler.
            const f4 fields=__builtin_bit_cast(f4,x);
            data[s][3*t]=fields.x; data[s][3*t+1]=fields.y; data[s][3*t+2]=fields.z;
        }
    }
    __syncthreads();
    if (late) { if (!t) __atomic_store_n(gp<uint32_t>(a.status),112u,__ATOMIC_RELAXED); return; }
    const float sink=gp<const float>(a.sinks)[h];
    float top=sink;
    UN for (int s=0;s<3;s++) if (data[s][1]>0) top=fmaxf(top,data[s][0]);
    float z=0, x=0, y=0;
    UN for (int s=0;s<3;s++) {
        const float f=data[s][1]>0 ? expf(data[s][0]-top) : 0.f;
        z+=f*data[s][1]; x+=f*data[s][2+t]; y+=f*data[s][258+t];
    }
    const float inv=1.f/(z+expf(sink-top));
    lat[t]=x*inv; lat[256+t]=y*inv;
    __syncthreads();
    for (uint32_t r=4*first+t/64; r<256; r+=4*a.groups) {
        const uint32_t c=h*256+r;
        const uint64_t row=a.v_b+uint64_t(c)*544;
        float v=0;
        UN for (uint32_t k=0;k<2;k++) {
            const uint32_t i=k*256+lane*4, q=ld<uint32_t>(row+i);
            const float d=float(ld<_Float16>(row+512+i/32*2));
            v+=d*(float(int8_t(q))*lat[i]+float(int8_t(q>>8))*lat[i+1]+float(int8_t(q>>16))*lat[i+2]+float(int8_t(q>>24))*lat[i+3]);
        }
        v=wave_sum(v);
        if (!lane) gp<float>(a.o)[c]=v*(1.f/(1.f+expf(-gp<const float>(a.gate)[c])));
    }
}
