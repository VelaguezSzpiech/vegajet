// SPDX-License-Identifier: AGPL-3.0-only
// TP3 only. One uint4 per task: expert, count, eight (row << 3 | slot)
// bytes. The shared slot is implicit. Never mix with the four-row plan.
#include "ops/kernels/q4/q4_dev.hiph"
#include "ops/kernels/q4/q4_abi_moe.hpp"
using namespace vegajet::q4;

extern "C" __global__ __launch_bounds__(256) void vj_q4_plan8(MoePlanKA a) {
    __shared__ uint32_t mask[256], n;
    __shared__ uint8_t slot[256][36];
    const uint32_t i=threadIdx.x, row=i>>3;
    const bool live=row<a.M;
    const uint32_t e=live ? VJ_GLOBAL_PTR(const uint32_t,a.top_idx)[i] : 256;
    mask[i]=0;
    if (!i) n=0;
    __syncthreads();
    if (e<256) {
        slot[e][row]=i&7;
        atomicAdd(mask+e,1u<<row);
    }
    __syncthreads();
    auto dst=VJ_GLOBAL_PTR(uint4,a.tasks);
    const uint32_t lower=(1u<<row)-1;
    if (e<256 && !(__builtin_popcount(mask[e]&lower)&7)) {
        uint32_t rest=mask[e]&~lower;
        uint64_t pack=0;
        const uint32_t cnt=__builtin_popcount(rest);
#pragma unroll
        for (unsigned j=0;j<8;++j) if (rest) {
            unsigned m=__builtin_ctz(rest);
            pack|=uint64_t(m*8+slot[e][m])<<(8*j);
            rest&=rest-1;
        }
        dst[atomicAdd(&n,1u)]=uint4{e,cnt<8?cnt:8,uint32_t(pack),uint32_t(pack>>32)};
    }
    __syncthreads();
    if (i*8<a.M) {
        const unsigned left=a.M-i*8, base=i*0x40404040u;
        dst[atomicAdd(&n,1u)]=uint4{65535,left<8?left:8,base+0x18100800u,base+0x38302820u};
    }
    __syncthreads();
    if (!i) *VJ_GLOBAL_PTR(uint32_t,a.n_tasks)=n;
}

// The same for up to 64 rows. The sixth bit of a row does not fit in its byte: bits 8..15 of the count word hold it for the eight picks.
extern "C" __global__ __launch_bounds__(512) void vj_q4_plan64(MoePlanKA a) {
    __shared__ uint32_t mask[2][256], n;
    __shared__ uint8_t slot[256][64];
    const uint32_t i=threadIdx.x, row=i>>3, half=row>>5, bit=1u<<(row&31);
    const uint32_t e=row<a.M ? VJ_GLOBAL_PTR(const uint32_t,a.top_idx)[i] : 256;
    mask[i>>8][i&255]=0;
    if (!i) n=0;
    __syncthreads();
    if (e<256) {
        slot[e][row]=i&7;
        atomicAdd(&mask[half][e],bit);
    }
    __syncthreads();
    auto dst=VJ_GLOBAL_PTR(uint4,a.tasks);
    if (e<256) {
        const uint32_t below=__builtin_popcount(mask[half][e]&(bit-1))+(half?__builtin_popcount(mask[0][e]):0);
        if (!(below&7)) {
            uint32_t lo=half?0:mask[0][e]&~(bit-1), hi=half?mask[1][e]&~(bit-1):mask[1][e];
            uint64_t pack=0;
            uint32_t high=0;
            const uint32_t cnt=__builtin_popcount(lo)+__builtin_popcount(hi);
#pragma unroll 1
            for (unsigned j=0;j<8;++j) if (lo|hi) {
                const bool up=!lo;
                const unsigned m=__builtin_ctz(up?hi:lo)+(up?32u:0u);
                pack|=uint64_t((m&31)*8+slot[e][m])<<(8*j);
                high|=(up?1u:0u)<<(8+j);
                if (up) hi&=hi-1; else lo&=lo-1;
            }
            dst[atomicAdd(&n,1u)]=uint4{e,(cnt<8?cnt:8)|high,uint32_t(pack),uint32_t(pack>>32)};
        }
    }
    __syncthreads();
    if (i*8<a.M) {
        const unsigned left=a.M-i*8, base=(i&3)*0x40404040u;
        dst[atomicAdd(&n,1u)]=uint4{65535,(left<8?left:8)|(i>>2?0xff00u:0u),base+0x18100800u,base+0x38302820u};
    }
    __syncthreads();
    if (!i) *VJ_GLOBAL_PTR(uint32_t,a.n_tasks)=n;
}

// Put Q8 shared tasks first, then all chunks of each reused expert, then
// singletons. Only the first pick of an expert reserves descriptor space.
extern "C" __global__ __launch_bounds__(256) void vj_q4_six_plan(MoePlanKA a) {
    __shared__ uint32_t mask[256],base[256],bins[2];
    __shared__ uint8_t slot[256][36];
    unsigned i=threadIdx.x,m=i>>3,e=m<a.M?VJ_GLOBAL_PTR(const uint32_t,a.top_idx)[i]:256;
    unsigned shared=(a.M+7)/8;
    mask[i]=0; if (i<2) bins[i]=0;
    __syncthreads();
    if (e<256) { slot[e][m]=i&7; atomicAdd(mask+e,1u<<m); }
    __syncthreads();
    unsigned rows=e<256?mask[e]:0,low=(1u<<m)-1;
    unsigned count=__builtin_popcount(rows);
    if (rows && !(rows&low)) base[e]=atomicAdd(bins+(count==1),(count+7)/8);
    __syncthreads();
    auto dst=VJ_GLOBAL_PTR(uint4,a.tasks);
    if (rows) {
        unsigned rank=__builtin_popcount(rows&low);
        if (!(rank&7)) {
            unsigned rest=rows&~low,cnt=__builtin_popcount(rest);
            uint64_t pack=0;
#pragma unroll
            for (unsigned k=0;k<8;++k) if (rest) {
                unsigned row=__builtin_ctz(rest);
                pack|=uint64_t(row*8+slot[e][row])<<(8*k);
                rest&=rest-1;
            }
            unsigned at=shared+(count==1?bins[0]:0)+base[e]+rank/8;
            dst[at]=uint4{e,cnt<8?cnt:8,uint32_t(pack),uint32_t(pack>>32)};
        }
    }
    if (i<shared) {
        unsigned left=a.M-i*8,p=i*0x40404040u;
        dst[i]=uint4{65535,left<8?left:8,p+0x18100800u,p+0x38302820u};
    }
    if (!i) *VJ_GLOBAL_PTR(uint32_t,a.n_tasks)=shared+bins[0]+bins[1];
}

namespace {
struct Task8 {
    uint32_t e,n,high;  // high: sixth bit of the rows, see vj_q4_plan64
    uint64_t pack;
    __device__ explicit Task8(uint4 r):e(r.x),n(r.y&255),high(r.y>>8),pack(r.z|(uint64_t(r.w)<<32)) {}
    __device__ unsigned pick(unsigned t) const { return ((pack>>(8*t))&255)|(((high>>t)&1)<<8); }
    __device__ unsigned out(unsigned t) const { unsigned p=pick(t); return (p>>3)*9+(e==65535?8:p&7); }
};

template<unsigned F> struct Plane8 {
    Srd q,h,d;
    static constexpr bool shared=F==kWFmtQ8;
    static constexpr unsigned Q=shared?32:16,H=F==kWFmtQ5K?4:F==kWFmtQ6K?8:0,D=shared?2:4;
    template<class A> __device__ Plane8(const A& a, unsigned e, unsigned blocks) {
        unsigned b=shared?0:e*blocks;
        q=make_srd(VJ_GLOBAL_PTR(const uint8_t,shared?a.sh_wq:a.exp_wq)+b*Q,blocks*Q);
        d=make_srd(VJ_GLOBAL_PTR(const uint8_t,shared?a.sh_wd:a.exp_wd)+b*D,blocks*D);
        if constexpr (H) h=make_srd(VJ_GLOBAL_PTR(const uint8_t,a.exp_wh)+b*H,blocks*H);
    }
    struct Weight {
        uint4 w,v; uint32_t dm; uint2 hi;
        __device__ float dot(uint4 x,uint4 y,float scale,int32_t s) const {
            float lo=f16_bits_to_f32(uint16_t(dm))*scale;
            if constexpr (shared) return lo*float(dot16_q8_i32(w,x)+dot16_q8_i32(v,y));
            float high=f16_bits_to_f32(uint16_t(dm>>16))*scale;
            if constexpr (F==kWFmtQ6K)
                return fmaf(lo,float(dot16_q6_i32(w.x,w.y,hi.x,x,xs_lo16(s))),high*float(dot16_q6_i32(w.z,w.w,hi.y,y,xs_hi16(s))));
            int dot=F==kWFmtQ4K?dot32_u4_i32(w,x,y):dot32_u5_i32(w,hi.x,x,y);
            return fmaf(lo,float(dot),high*float(xs_sum32(s)));
        }
    };
    __device__ Weight load(unsigned g,unsigned base) const {
        Weight r{};
        r.w=buf_ld<uint4,3>(q,g*Q,base*Q);
        if constexpr (shared) r.v=buf_ld<uint4,3>(q,g*Q+16,base*Q);
        if constexpr (H==4) r.hi.x=buf_ld<uint32_t,3>(h,g*H,base*H);
        if constexpr (H==8) r.hi=buf_ld<uint2,3>(h,g*H,base*H);
        if constexpr (shared) r.dm=buf_ld<uint16_t,3>(d,g*D,base*D);
        else r.dm=buf_ld<uint32_t,3>(d,g*D,base*D);
        return r;
    }
};

// Only lane 63 consumes the result. After XOR 1,2 all four lanes
// carry the same sum, so mirroring 8 and 16 lanes selects the other
// quartet and octet. Row broadcasts then pair the same 16/32 subtrees
// as XOR 16,32 without either ds_bpermute. No reassociation.
__device__ __forceinline__ float sumLast8(float x) {
    x+=vjred::lane_xor<1>(x);
    x+=vjred::lane_xor<2>(x);
#ifdef Q4_EMU
    x+=vjred::lane_xor<7>(x);
    x+=vjred::lane_xor<15>(x);
    x+=vjred::lane_xor<16>(x);
    x+=vjred::lane_xor<32>(x);
#else
    x+=vjred::dpp<0x141>(x);
    x+=vjred::dpp<0x140>(x);
    x+=vjred::dpp<0x142>(x);
    x+=vjred::dpp<0x143>(x);
#endif
    return x;
}
// Full masks and zero fill let LLVM combine the move and the add into
// v_add_f32_dpp. Identical source lanes in the subtrees consumed by 0/63.
template<int C> __device__ __forceinline__ float addDpp8(float x) {
#ifdef Q4_EMU
    constexpr unsigned dist=C==0xb1?1:C==0x4e?2:C==0x141?7:C==0x140?15:C==0x142?16:32;
    return x+vjred::lane_xor<dist>(x);
#else
    return x+__builtin_bit_cast(float,__builtin_amdgcn_update_dpp(0,__builtin_bit_cast(int,x),C,15,15,true));
#endif
}
__device__ __forceinline__ float streamSum8(float x) {
    return addDpp8<0x141>(addDpp8<0x4e>(addDpp8<0xb1>(x)));
}
__device__ __forceinline__ float streamSum64(float x) {
    return addDpp8<0x143>(addDpp8<0x142>(addDpp8<0x140>(streamSum8(x))));
}
struct Stage8 { uint4 x[8][128]; float d[8][64]; int32_t s[8][64]; };
__device__ __forceinline__ Stage8& tile8() { __shared__ Stage8 tile; return tile; }
struct alignas(8) GatePair8 { float gate, val; };
__device__ __forceinline__ GatePair8* pairs8() { __shared__ GatePair8 tile[64]; return tile; }
template<unsigned F,bool Tiled=false,bool Stream=false> __device__ __forceinline__ void up8(const MoeGrpUpKA& a,Task8 task) {
    auto& [x,d,s]=tile8();
    unsigned lane=threadIdx.x&63,wave=Q4_UNIFORM(threadIdx.x>>6),r=blockIdx.x*8+wave;
    Plane8<F> p(a,task.e,a.ff*128);
    uint4 x0{},x1{}; float dx=0.f; int sx=0;
    if (wave<task.n) {
        unsigned m=task.pick(wave)>>3;
        auto src=make_srd(VJ_GLOBAL_PTR(const void,a.xq),2*kMaxBatch*kD);
        x0=buf_ld<uint4>(src,lane*16,m*kD);
        x1=buf_ld<uint4>(src,lane*16,m*kD+1024);
        dx=buf_ld<float>(make_srd(VJ_GLOBAL_PTR(const void,a.xd),2*kMaxBatch*256),lane*4,m*256);
        if constexpr (F!=kWFmtQ8) sx=buf_ld<int32_t>(make_srd(VJ_GLOBAL_PTR(const void,a.xs),2*kMaxBatch*256),lane*4,m*256);
        if constexpr (!Stream) {
            x[wave][lane]=x0; x[wave][lane+64]=x1; d[wave][lane]=dx;
            if constexpr (F!=kWFmtQ8) s[wave][lane]=sx;
        }
    }
    Q4_SCHED_BARRIER();
    auto g=p.load(lane,r*64),u=p.load(lane,(r+a.ff)*64);
    if constexpr (Stream) {
        // Issue both weight streams before waiting for x. Split even/odd
        // vectors on write, so all eight readers get contiguous LDS loads.
        Q4_SCHED_BARRIER();
        if (wave<task.n) {
            unsigned i=(lane>>1)+64*(lane&1);
            x[wave][i]=x0; x[wave][i+32]=x1; d[wave][lane]=dx;
            if constexpr (F!=kWFmtQ8) s[wave][lane]=sx;
        }
    }
    __syncthreads();
#pragma unroll 1
    for (unsigned t=0;t<task.n;++t) {
        auto l=x[t][Stream?lane:lane*2],h=x[t][Stream?lane+64:lane*2+1];
        int sum=F==kWFmtQ8?0:s[t][lane];
        float gate=Stream?streamSum64(g.dot(l,h,d[t][lane],sum)):sumLast8(g.dot(l,h,d[t][lane],sum));
        float val=Stream?streamSum64(u.dot(l,h,d[t][lane],sum)):sumLast8(u.dot(l,h,d[t][lane],sum));
        if constexpr (Tiled) {
            if (lane==63) pairs8()[t*8+wave]={gate,val};
        } else if (lane==63) VJ_GLOBAL_PTR(float,a.h_xq)[task.out(t)*a.ff+r]=silu_dev(gate)*val;
    }
    if constexpr (Tiled) {
        // Apply SiLU once per block with contiguous 8-lane stores instead
        // of once per row per token with only one active lane.
        __syncthreads();
        if (threadIdx.x<task.n*8) {
            const auto v=pairs8()[lane];
            VJ_GLOBAL_PTR(float,a.h_xq)[task.out(lane>>3)*a.ff+blockIdx.x*8+(lane&7)]=silu_dev(v.gate)*v.val;
        }
    }
}

template<unsigned F> __device__ __forceinline__ void tiledUp8(const MoeGrpUpKA& a,Task8 task) {
    up8<F,true>(a,task);
}

template<unsigned F> __device__ __forceinline__ void down8(const MoeGrpDownKA& a,Task8 task) {
    __shared__ uint4 x[8][16];
    __shared__ float d[8][8];
    __shared__ int32_t s[8][8];
    unsigned i=threadIdx.x,g=i&7,nb=a.ff>>5,r=blockIdx.x*128+(i>>3);
    Plane8<F> p(a,task.e,kD*nb);
    typename Plane8<F>::Weight w{},v{};
    if (g<nb) {
        w=p.load(r*nb+g,0); v=p.load(r*nb+g,64*nb);
    }
    Q4_SCHED_BARRIER();
    unsigned k=i&255;
#pragma unroll 1
    for (unsigned t=Q4_UNIFORM(i>>8);t<task.n;t+=2) {
        float a0=k<a.ff?VJ_GLOBAL_PTR(const float,a.h_xq)[task.out(t)*a.ff+k]:0.f;
        quant32_halfwave(a0,reinterpret_cast<int8_t*>(x[t])+k,(k&31)?nullptr:d[t]+(k>>5),(k&31)?nullptr:s[t]+(k>>5));
    }
    __syncthreads();
#pragma unroll 1
    for (unsigned t=0;t<task.n;++t) {
        auto l=x[t][2*g],h=x[t][2*g+1];
        float va=w.dot(l,h,d[t][g],s[t][g]),vb=v.dot(l,h,d[t][g],s[t][g]);
        float ya=vjred::sum8_dpp(g<nb?va:0.f),yb=vjred::sum8_dpp(g<nb?vb:0.f);
        if (!g) {
            auto out=VJ_GLOBAL_PTR(float,a.slot_out)+task.out(t)*kD+r;
            out[0]=ya;out[64]=yb;
        }
    }
}
}
#define MOE8(NAME,F,KA,FN) \
extern "C" __global__ __launch_bounds__(512) void NAME(KA a) { \
    if (blockIdx.y>=*VJ_GLOBAL_PTR(const uint32_t,a.n_tasks)) return; \
    Task8 task(VJ_GLOBAL_PTR(const uint4,a.tasks)[blockIdx.y]); \
    if (task.e==65535) FN<kWFmtQ8>(a,task); else FN<F>(a,task); \
}
MOE8(vj_q4_moe8_up4,kWFmtQ4K,MoeGrpUpKA,up8)
MOE8(vj_q4_moe8_up5,kWFmtQ5K,MoeGrpUpKA,up8)
MOE8(vj_q4_moe8_dn5,kWFmtQ5K,MoeGrpDownKA,down8)
MOE8(vj_q4_moe8_dn6,kWFmtQ6K,MoeGrpDownKA,down8)
MOE8(vj_q4_epi_lds4,kWFmtQ4K,MoeGrpUpKA,tiledUp8)
MOE8(vj_q4_epi_lds5,kWFmtQ5K,MoeGrpUpKA,tiledUp8)
#undef MOE8

// One group owns the entire slot. Once every input is in a register,
// reuse the front of its float row for 256 Q8 bytes, 8 scales and 8 sums.
// Zero padding keeps the same layout for 160- and 192-wide shards.
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe8_quant(MoeGrpDownKA a) {
    unsigned k=threadIdx.x;
    auto row=VJ_GLOBAL_PTR(float,a.h_xq)+blockIdx.x*a.ff;
    float val=k<a.ff?row[k]:0.f;
    __syncthreads();
    quant32_halfwave(val,reinterpret_cast<int8_t*>(row)+k,
        (k&31)?nullptr:row+64+(k>>5),
        (k&31)?nullptr:reinterpret_cast<int32_t*>(row)+72+(k>>5));
}

namespace {
// Lanes 0..39 own ten four-wide runs. Lanes 40..59 own their ten
// two-wide tails. Keep the XOR 1/2/4 tree including the missing zero pair.
__device__ __forceinline__ float splitSum6(float v,unsigned lane,unsigned row) {
    float p=addDpp8<0xb1>(v);
    float first=addDpp8<0x4e>(p);
    float tail=__shfl_xor(p,lane^(40+row*2),64);
    return first+(tail+0.f);
}
template<unsigned F,bool Stream=false,bool Six=false> __device__ __forceinline__ void packedDown8(const MoeGrpDownKA& a,Task8 task,unsigned rotate=0) {
    __shared__ uint4 cache[8][20];
    // Rotate rows to avoid keeping vector offsets live across tasks. The
    // low three bits are unchanged, preserving each eight-lane sum tree.
    unsigned i=threadIdx.x;
    if constexpr (Stream) {
#ifndef Q4_EMU
        // Keep vector address math local to the task. Hoisting it across
        // persistent Q6K tasks extends live ranges enough to spill.
        asm volatile("v_mov_b32 %0,%1" : "=v"(i) : "v"(i));
#endif
    } else i^=(rotate&31)<<3;
    unsigned pos=i&63,row=pos<40?pos/4:(pos-40)/2;
    unsigned g=Six?(pos<40?pos&3:4+(pos&1)):i&7,nb=a.ff>>5;
    unsigned r=Six?blockIdx.x*80+Q4_UNIFORM(i>>6)*10+row:blockIdx.x*64+(i>>3);
    Plane8<F> p(a,task.e,kD*nb);
    unsigned t0=i>>5, lane=i&31;
    if (t0<task.n && lane<20) {
        const auto src=VJ_GLOBAL_PTR(const uint4,a.h_xq)+task.out(t0)*(a.ff>>2);
        cache[t0][lane]=src[lane];
    }
    Q4_SCHED_BARRIER();
    typename Plane8<F>::Weight w{},v{};
    if ((!Six || pos<60) && g<nb) {
        w=p.load(r*nb+g,0);
        if (!Six || r+40<kD) v=p.load(r*nb+g,(Six?40:32)*nb);
    }
    __syncthreads();
#pragma unroll 1
    for (unsigned t=0;t<task.n;++t) {
        auto l=cache[t][2*g];
        float d=reinterpret_cast<float*>(cache[t]+16)[g];
        int s=reinterpret_cast<int32_t*>(cache[t]+18)[g];
        float va,vb;
        if constexpr (Stream && F==kWFmtQ6K) {
            // Consume both low halves before fetching high halves. This
            // bounds the lifetime of the activation vectors inside the loop.
            int a0=dot16_q6_i32(w.w.x,w.w.y,w.hi.x,l,xs_lo16(s));
            int b0=dot16_q6_i32(v.w.x,v.w.y,v.hi.x,l,xs_lo16(s));
            Q4_SCHED_BARRIER();
            auto h=cache[t][2*g+1];
            int a1=dot16_q6_i32(w.w.z,w.w.w,w.hi.y,h,xs_hi16(s));
            int b1=dot16_q6_i32(v.w.z,v.w.w,v.hi.y,h,xs_hi16(s));
            va=fmaf(f16_bits_to_f32(uint16_t(w.dm))*d,float(a0),f16_bits_to_f32(uint16_t(w.dm>>16))*d*float(a1));
            vb=fmaf(f16_bits_to_f32(uint16_t(v.dm))*d,float(b0),f16_bits_to_f32(uint16_t(v.dm>>16))*d*float(b1));
        } else {
            auto h=cache[t][2*g+1];
            va=w.dot(l,h,d,s); vb=v.dot(l,h,d,s);
        }
        float ya=Six?splitSum6(g<nb?va:0.f,pos,row):Stream?streamSum8(g<nb?va:0.f):vjred::sum8_dpp(g<nb?va:0.f);
        float yb=Six?splitSum6(g<nb?vb:0.f,pos,row):Stream?streamSum8(g<nb?vb:0.f):vjred::sum8_dpp(g<nb?vb:0.f);
        if (!g) {
            auto out=VJ_GLOBAL_PTR(float,a.slot_out)+task.out(t)*kD+r;
            out[0]=ya;
            if (!Six || r+40<kD) out[Six?40:32]=yb;
        }
    }
}
}
#define PACK8(NAME,F) \
extern "C" __global__ __launch_bounds__(256) void NAME(MoeGrpDownKA a) { \
    if (blockIdx.y>=*VJ_GLOBAL_PTR(const uint32_t,a.n_tasks)) return; \
    Task8 task(VJ_GLOBAL_PTR(const uint4,a.tasks)[blockIdx.y]); \
    if (task.e==65535) packedDown8<kWFmtQ8>(a,task); else packedDown8<F>(a,task); \
}
PACK8(vj_q4_pack8_256_dn5,kWFmtQ5K)
PACK8(vj_q4_pack8_256_dn6,kWFmtQ6K)
#undef PACK8

// Process the overflow in-place instead of launching every possible task.
// Stride is grid.y; these variants never interpret single_pass as a flag.
// Barrier before reusing the activation tile for another task in this block.
#ifdef Q4_EMU
#define STRIDE_OCC
#else
#define STRIDE_OCC __attribute__((amdgpu_waves_per_eu(6,6)))
#endif
template<unsigned F> __device__ __forceinline__ void strideUp8(MoeGrpUpKA a,Task8 task,unsigned) {
    tiledUp8<F>(a,task);
}
#define STRIDE8(NAME,F,KA,FN,W,S) \
extern "C" __global__ __launch_bounds__(W) STRIDE_OCC void NAME(KA a) { \
    unsigned n=*VJ_GLOBAL_PTR(const uint32_t,a.n_tasks); \
    for (unsigned j=blockIdx.y;j<n;j+=a.S) { \
        Task8 task(VJ_GLOBAL_PTR(const uint4,a.tasks)[j]); \
        if (task.e==65535) FN<kWFmtQ8>(a,task,j); else FN<F>(a,task,j); \
        if (j+a.S<n) __syncthreads(); \
    } \
}
STRIDE8(vj_q4_stride_up4,kWFmtQ4K,MoeGrpUpKA,strideUp8,512,single_pass)
STRIDE8(vj_q4_stride_up5,kWFmtQ5K,MoeGrpUpKA,strideUp8,512,single_pass)
STRIDE8(vj_q4_stride_dn5,kWFmtQ5K,MoeGrpDownKA,packedDown8,256,pad0)
template<unsigned F> __device__ __forceinline__ void streamUp8(MoeGrpUpKA a,Task8 task,unsigned) {
    up8<F,true,true>(a,task);
}
template<unsigned F> __device__ __forceinline__ void streamDown8(MoeGrpDownKA a,Task8 task,unsigned j) {
    packedDown8<F,true>(a,task,j);
}
STRIDE8(vj_q4_stream_up4,kWFmtQ4K,MoeGrpUpKA,streamUp8,512,single_pass)
STRIDE8(vj_q4_stream_up5,kWFmtQ5K,MoeGrpUpKA,streamUp8,512,single_pass)
STRIDE8(vj_q4_stream_dn6,kWFmtQ6K,MoeGrpDownKA,streamDown8,256,pad0)
template<unsigned F> __device__ __forceinline__ void sixDown8(MoeGrpDownKA a,Task8 task,unsigned j) {
    packedDown8<F,true,true>(a,task,j);
}
STRIDE8(vj_q4_six_dn5,kWFmtQ5K,MoeGrpDownKA,sixDown8,256,pad0)
STRIDE8(vj_q4_six_dn6,kWFmtQ6K,MoeGrpDownKA,sixDown8,256,pad0)
// Two adjacent gate/up pairs per wave. Keep the activation in LDS for
// both passes, then compute SiLU with two waves. No special tail is needed
// on the 160- and 192-wide shards. The quantizer stays a separate launch.
namespace {
__device__ __forceinline__ GatePair8* pairs16() { __shared__ GatePair8 tile[128]; return tile; }
template<unsigned F> __device__ __forceinline__ void pairUp16(MoeGrpUpKA a,Task8 task,unsigned) {
    auto& [x,d,s]=tile8();
    unsigned tid=threadIdx.x;
#ifndef Q4_EMU
    // Keep address VGPRs local to the current persistent task.
    asm volatile("v_mov_b32 %0,%1" : "=v"(tid) : "v"(tid));
#endif
    unsigned lane=tid&63,wave=Q4_UNIFORM(tid>>6);
    Plane8<F> p(a,task.e,a.ff*128);
    uint4 x0{},x1{}; float dx=0.f; int sx=0;
    if (wave<task.n) {
        unsigned m=task.pick(wave)>>3;
        auto src=make_srd(VJ_GLOBAL_PTR(const void,a.xq),2*kMaxBatch*kD);
        x0=buf_ld<uint4>(src,lane*16,m*kD);
        x1=buf_ld<uint4>(src,lane*16,m*kD+1024);
        dx=buf_ld<float>(make_srd(VJ_GLOBAL_PTR(const void,a.xd),2*kMaxBatch*256),lane*4,m*256);
        if constexpr (F!=kWFmtQ8) sx=buf_ld<int32_t>(make_srd(VJ_GLOBAL_PTR(const void,a.xs),2*kMaxBatch*256),lane*4,m*256);
    }
    Q4_SCHED_BARRIER();
#pragma unroll
    for (unsigned pass=0;pass<2;++pass) {
        unsigned j=wave*2+pass,r=blockIdx.x*16+j;
        auto g=p.load(lane,r*64),u=p.load(lane,(r+a.ff)*64);
        if (!pass) {
            Q4_SCHED_BARRIER();
            if (wave<task.n) {
                unsigned i=(lane>>1)+64*(lane&1);
                x[wave][i]=x0; x[wave][i+32]=x1; d[wave][lane]=dx;
                if constexpr (F!=kWFmtQ8) s[wave][lane]=sx;
            }
            __syncthreads();
        }
#pragma unroll 1
        for (unsigned t=0;t<task.n;++t) {
            auto l=x[t][lane],h=x[t][lane+64];
            int sum=F==kWFmtQ8?0:s[t][lane];
            float gate=streamSum64(g.dot(l,h,d[t][lane],sum));
            float val=streamSum64(u.dot(l,h,d[t][lane],sum));
            if (lane==63) pairs16()[t*16+j]={gate,val};
        }
    }
    __syncthreads();
    if (tid<16*task.n) {
        auto v=pairs16()[tid];
        VJ_GLOBAL_PTR(float,a.h_xq)[task.out(tid>>4)*a.ff+blockIdx.x*16+(tid&15)]=silu_dev(v.gate)*v.val;
    }
}
}
STRIDE8(vj_q4_pair16_up4,kWFmtQ4K,MoeGrpUpKA,pairUp16,512,single_pass)
STRIDE8(vj_q4_pair16_up5,kWFmtQ5K,MoeGrpUpKA,pairUp16,512,single_pass)
#undef STRIDE8
#undef STRIDE_OCC

// Lossy opt-in. Router logits are dead here: use that buffer for masked
// indices. All planners ignore 256. Leave unpruned rows unchanged.
// One group per 32 rows. The picks of a row are sorted by weight.
extern "C" __global__ __launch_bounds__(256) void vj_q4_moe_tail(MoeTailKA a) {
    unsigned i=blockIdx.x*256+threadIdx.x;
    bool active=i<a.M*8;
    float* weights=VJ_GLOBAL_PTR(float,a.top_w);
    float w=active?weights[i]:0.f;
    bool keep=!(i&7) || (w>=a.threshold && (i&7)<a.keep);
    float sum=vjred::sum8_dpp(keep?w:0.f);
    float dropped=vjred::sum8_dpp(keep?0.f:1.f);
    if (active) {
        VJ_GLOBAL_PTR(uint32_t,a.masked_idx)[i]=keep?VJ_GLOBAL_PTR(const uint32_t,a.top_idx)[i]:256u;
        if (dropped>0.f) weights[i]=keep?w/sum:0.f;
    }
}

extern "C" __global__ __launch_bounds__(64) void vj_q4_reduce_tail(MoeReduceKA a) {
    unsigned j=blockIdx.x*64+threadIdx.x,m=blockIdx.y;
    auto slots=VJ_GLOBAL_PTR(const float,a.slot_out)+m*9*kD+j;
    auto weights=VJ_GLOBAL_PTR(const float,a.top_w)+m*8;
    float sum=0.f;
#pragma unroll
    for (unsigned i=0;i<8;i++) {
        // Missing slots may contain NaNs from a prior launch; 0*x is unsafe.
        if (weights[i]!=0.f) sum=fmaf(weights[i],slots[i*kD],sum);
    }
    VJ_GLOBAL_PTR(float,a.out)[m*kD+j]=fmaf(VJ_GLOBAL_PTR(const float,a.sh_gate)[m],slots[8*kD],sum);
}
