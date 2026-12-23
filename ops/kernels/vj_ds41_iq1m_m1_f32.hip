// SPDX-License-Identifier: AGPL-3.0-only
// DS4.1 GSQ-RCO FP32 M1, both resident and RAM cuts. Each half-wave evaluates
// a row, lane t consuming eight adjacent values per 256-weight superblock.
#ifndef VJ_IQ_CPU_CHECK
#include <hip/hip_runtime.h>
#endif
#include <stdint.h>
#include "core/ggml_iq_tables.hpp"
#include "ops/kernels/vj_ds41_iq1m_abi.hpp"
#include "ops/kernels/vj_ds41_iq1m_typed.hpp"
#ifndef VJ_IQ_TYPE
#define VJ_IQ_TYPE 19
#endif
#ifndef VJ_IQ_OP
#define VJ_IQ_OP 0
#endif
using namespace vegajet::ds41_iq1m_abi;
namespace iqt = vegajet::ggml_tables;
namespace {
#if VJ_IQ_TYPE == 19
constexpr unsigned kBlkBytes = 50;
#define GU vj_ds41_iq1m_gu_m1_f32_iq1s
#define DOWN vj_ds41_iq1m_down_m1_f32_iq1s
#elif VJ_IQ_TYPE == 29
constexpr unsigned kBlkBytes = 56;
#define GU vj_ds41_iq1m_gu_m1_f32_iq1m
#define DOWN vj_ds41_iq1m_down_m1_f32_iq1m
#elif VJ_IQ_TYPE == 16
constexpr unsigned kBlkBytes = 66;
#define GU vj_ds41_iq1m_gu_m1_f32_iq2xxs
#define DOWN vj_ds41_iq1m_down_m1_f32_iq2xxs
#elif VJ_IQ_TYPE == 17
constexpr unsigned kBlkBytes = 74;
#define GU vj_ds41_iq1m_gu_m1_f32_iq2xs
#define DOWN vj_ds41_iq1m_down_m1_f32_iq2xs
#elif VJ_IQ_TYPE == 22
constexpr unsigned kBlkBytes = 82;
#define GU vj_ds41_iq1m_gu_m1_f32_iq2s
#define DOWN vj_ds41_iq1m_down_m1_f32_iq2s
#else
#error Unsupported IQ type
#endif
#ifdef VJ_IQ_CPU_CHECK
#define GLOBAL
#else
#define GLOBAL __attribute__((address_space(1)))
#endif
template<class T> __device__ __forceinline__ T GLOBAL* ptr(uint64_t a) {
    return reinterpret_cast<T GLOBAL*>(a);
}
using Bytes = const uint8_t GLOBAL*;
template<class T> __device__ __forceinline__ T read_bytes(Bytes p) {
    T v;
    __builtin_memcpy(&v,p,sizeof(v));
    return v;
}
struct alignas(16) X8 { float x[8]; };
__device__ __forceinline__ X8 load_x(const float GLOBAL* p) {
    // HC rows and backend scratch are aligned; all strides multiples of 256.
    X8 v;
    __builtin_memcpy(&v,reinterpret_cast<const X8 GLOBAL*>(p),sizeof(v));
    return v;
}
#if VJ_IQ_TYPE == 19 || VJ_IQ_TYPE == 29
struct Lut { uint16_t grid[2048]; };
#else
// Bits 7:2 index the first pair; each next pair is six bits higher.
struct Lut {
    uint32_t grid[VJ_IQ_TYPE == 16 ? 256 : VJ_IQ_TYPE == 17 ? 512 : 1024];
    uint32_t signs[256];
};
constexpr Lut selectors() {
    Lut s{};
#if VJ_IQ_TYPE == 16
    constexpr auto& grid=iqt::iq2xxs_grid;
#elif VJ_IQ_TYPE == 17
    constexpr auto& grid=iqt::iq2xs_grid;
#else
    constexpr auto& grid=iqt::iq2s_grid;
#endif
    for (unsigned j=0;j<8;++j) {
        const unsigned shift=2+3*j;
        for (unsigned i=0;i<sizeof(grid)/sizeof(grid[0]);++i) {
            const unsigned mag=uint8_t(grid[i]>>(8*j));
            s.grid[i]|=(mag==8 ? 0u : mag==25 ? 1u : 2u)<<shift;
        }
        for (unsigned i=0;i<256;++i) {
            unsigned code=i;
#if VJ_IQ_TYPE != 22
            code=(i&127u) | ((__builtin_popcount(i&127u)&1u)<<7);
#endif
            s.signs[i]|=((code>>j)&1u)<<(shift+2);
        }
    }
    return s;
}
alignas(16) inline constexpr Lut iq2_lut=selectors();
// Exact half encodings of 8, 25 and 43. Only weights are half operands.
__device__ __forceinline__ unsigned iq2_half(unsigned code) {
    const unsigned mag=(code&2) ? 0x5160u : (code&1) ? 0x4e40u : 0x4800u;
    return mag | ((code&4)<<13);
}
__device__ __forceinline__ unsigned iq2_dictionary(unsigned lane) {
    return iq2_half(lane) | (iq2_half(lane>>3)<<16);
}
struct Iq2Pair { _Float16 x,y; };
__device__ __forceinline__ Iq2Pair iq2_pair(unsigned address) {
#if defined(VJ_DENSE_HOST_CHECK) || defined(VJ_IQ_CPU_CHECK)
    const unsigned w=iq2_dictionary((address>>2)&63);
#else
    const unsigned w=__builtin_amdgcn_ds_bpermute(address,iq2_dictionary(threadIdx.x));
#endif
    return __builtin_bit_cast(Iq2Pair,w);
}
#endif
__device__ __forceinline__ void init(Lut& s,unsigned tid) {
#if VJ_IQ_TYPE != 19 && VJ_IQ_TYPE != 29
    // A stripe never crosses the grid/sign boundary (both multiples of 16).
    for (unsigned i=16*tid;i<sizeof(Lut);i+=4096)
        __builtin_memcpy(reinterpret_cast<uint8_t*>(&s)+i,
                         reinterpret_cast<const uint8_t*>(&iq2_lut)+i,16);
#else
    if (tid<128) {
        __builtin_memcpy(s.grid+8*tid,iqt::iq1s_grid_u16+8*tid,16);
        __builtin_memcpy(s.grid+1024+8*tid,iqt::iq1s_grid_u16+1024+8*tid,16);
    }
#endif
}
#if VJ_IQ_TYPE == 29
struct Iq1Fields { unsigned lo,hi; uint64_t scale; };
__device__ __forceinline__ Iq1Fields iq1_fields(Bytes p,unsigned t,unsigned offset) {
    return {p[offset+t],p[offset+32+(t>>1)],read_bytes<uint64_t>(p+offset+48)};
}
#else
struct Iq1Fields { unsigned h,lo; _Float16 d; };
__device__ __forceinline__ Iq1Fields iq1_fields(Bytes p,unsigned t,unsigned offset) {
    // Reserve DS for the dictionary. Both GU and Down span <=2000 bytes.
    return {read_bytes<uint16_t>(p+uint16_t(offset+34+2*(t>>2))),
            p[uint16_t(offset+2+t)],read_bytes<_Float16>(p+uint16_t(offset))};
}
#endif
// Keep the lane offsets invariant across all blocks. The SGPR byte
// displacement advances both halves of a wave together.
struct ScalarStream {
#if defined(VJ_IQ_CPU_CHECK) || defined(VJ_DENSE_HOST_CHECK)
    Bytes ptr;
    unsigned size;
    ScalarStream(uint64_t a,unsigned bytes):ptr(reinterpret_cast<Bytes>(a)),size(bytes) {}
    template<unsigned N> unsigned get(unsigned lane,unsigned block) const {
        if (lane+block+N>size) __builtin_trap();
        if constexpr (N==1) return ptr[lane+block];
        if constexpr (N==2) return read_bytes<uint16_t>(ptr+lane+block);
        return read_bytes<uint32_t>(ptr+lane+block);
    }
    Iq1Fields fields(unsigned t,unsigned row,unsigned b) const {
        const unsigned off=row+b*kBlkBytes;
        if (off+kBlkBytes>size) __builtin_trap();
        return iq1_fields(ptr,t,off);
    }
    X8 values(unsigned t,unsigned b) const {
        if ((b+1)*1024>size) __builtin_trap();
        return load_x(reinterpret_cast<const float*>(ptr)+256*b+8*t);
    }
#else
    __amdgpu_buffer_rsrc_t r;
    __device__ ScalarStream(uint64_t a,unsigned bytes)
        :r(__builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(a),0,bytes,kTritDescriptor)) {}
    template<unsigned N> __device__ __forceinline__ unsigned get(unsigned lane,unsigned block) const {
        if constexpr (N==1) return __builtin_amdgcn_raw_buffer_load_b8(r,lane,block,0);
        if constexpr (N==2) return __builtin_amdgcn_raw_buffer_load_b16(r,lane,block,0);
        return __builtin_amdgcn_raw_buffer_load_b32(r,lane,block,0);
    }
    __device__ __forceinline__ Iq1Fields fields(unsigned t,unsigned row,unsigned b) const {
        const unsigned block=b*kBlkBytes;
#if VJ_IQ_TYPE == 29
        return {get<1>(row+t,block),get<1>(row+32+(t>>1),block),
                __builtin_bit_cast(uint64_t,__builtin_amdgcn_raw_buffer_load_b64(r,row+48,block,0))};
#else
        const unsigned h=__builtin_amdgcn_raw_buffer_load_b16(r,row+34+2*(t>>2),block,0);
        const unsigned lo=__builtin_amdgcn_raw_buffer_load_b8(r,row+2+t,block,0);
        const uint16_t d=__builtin_amdgcn_raw_buffer_load_b16(r,row,block,0);
        return {h,lo,__builtin_bit_cast(_Float16,d)};
#endif
    }
    __device__ __forceinline__ X8 values(unsigned t,unsigned b) const {
        struct Both { uint4 first,second; };
        const Both x{__builtin_bit_cast(uint4,__builtin_amdgcn_raw_buffer_load_b128(r,t*32,b*1024,0)),
                     __builtin_bit_cast(uint4,__builtin_amdgcn_raw_buffer_load_b128(r,t*32+16,b*1024,0))};
        return __builtin_bit_cast(X8,x);
    }
#endif
};
#if VJ_IQ_TYPE == 19 || VJ_IQ_TYPE == 29
// Each 16 lanes replicate a dictionary. DS bpermute uses bits 7:2;
// bits 5:2 select two consecutive trits and 7:6 select a replica.
__device__ __forceinline__ unsigned half_trit(unsigned v) {
    // +1/8, +9/8, -7/8. Codes 1 and 3 coincide, so XOR 2
    // negates just the trit before adding the bias.
    return (v&1) ? 0x3000u : (v&2) ? 0x3c80u : 0xbb00u;
}
__device__ __forceinline__ unsigned dictionary(unsigned lane) {
    return half_trit(lane) | (half_trit(lane>>2)<<16);
}
struct Pair { _Float16 x,y; };
__device__ __forceinline__ Pair select_pair(unsigned address) {
#if defined(VJ_IQ_CPU_CHECK) || defined(VJ_DENSE_HOST_CHECK)
    const unsigned w=dictionary((address>>2)&63);
#else
    const unsigned w=__builtin_amdgcn_ds_bpermute(address,dictionary(threadIdx.x));
#endif
    return __builtin_bit_cast(Pair,w);
}
// Low half flips the trits for negative bias. High half compensates
// with a negative scale: -( -trit + 1/8 ) == trit - 1/8.
__device__ __forceinline__ unsigned scale_entry(unsigned lane) {
    const _Float16 odd=1+2*(lane&7);
    return (unsigned(__builtin_bit_cast(uint16_t,odd))<<16) ^ ((lane&8) ? 0x8000aaaau : 0u);
}
__device__ __forceinline__ unsigned scale_mask(unsigned h) {
#if defined(VJ_IQ_CPU_CHECK) || defined(VJ_DENSE_HOST_CHECK)
    return scale_entry(h>>12);
#else
    return __builtin_amdgcn_ds_bpermute(h>>10,scale_entry(threadIdx.x));
#endif
}
struct TritGrid { Pair p[4]; float dl; };
__device__ __forceinline__ TritGrid lookup(Iq1Fields f,unsigned t,const Lut& lut) {
#if VJ_IQ_TYPE == 29
    // Four disjoint high nibbles form d. The scale changes per two
    // octets, but each octet has its own bias bit in the high stream.
    const unsigned h=f.hi>>(4*(t&1)), idx=f.lo | ((h&7)<<8);
    const unsigned a=unsigned(f.scale), b=unsigned(f.scale>>32);
    const uint16_t bits=((a>>12)&15)|((a>>24)&240)|((b>>4)&3840)|((b>>16)&61440);
    const auto d=__builtin_bit_cast(_Float16,bits);
    const unsigned ib=t>>2;
    const unsigned sc=((ib&4)?b:a)>>((ib&2)*8+(ib&1)*6+((t>>1)&1)*3);
    const unsigned sm=scale_mask(((sc&7)|(h&8))<<12);
#else
    const unsigned idx=f.lo | (((f.h>>(3*(t&3)))&7)<<8);
    const unsigned sm=scale_mask(f.h);
    const auto d=f.d;
#endif
    // High bits leaking into the final address only select a replica.
    const unsigned g=lut.grid[idx]^sm;
    return {{select_pair(g<<2),select_pair(g>>2),select_pair(g>>6),select_pair(g>>10)},
            float(d)*float(__builtin_bit_cast(Pair,sm).y)};
}
__device__ __forceinline__ float eval(TritGrid fields,const X8& x,float acc) {
    float dot=0;
    #pragma unroll
    for (unsigned j=0;j<4;++j) {
        dot=fmaf(float(fields.p[j].x),x.x[2*j],dot);
        dot=fmaf(float(fields.p[j].y),x.x[2*j+1],dot);
    }
    return fmaf(fields.dl,dot,acc);
}
#else
struct Iq2Fields {
    unsigned bits,code,aux;
#if VJ_IQ_TYPE == 22
    unsigned high,signs;
#endif
};
__device__ __forceinline__ Iq2Fields fields(const ScalarStream& p,unsigned t,unsigned offset,unsigned block) {
    const unsigned ib=t>>2;
    return {p.get<2>(offset,block),
#if VJ_IQ_TYPE == 16
            p.get<1>(offset+2+8*ib+(t&3),block),p.get<4>(offset+6+8*ib,block)
#elif VJ_IQ_TYPE == 17
            p.get<2>(offset+2+2*t,block),p.get<1>(offset+66+ib,block)
#else
            p.get<1>(offset+2+t,block),p.get<1>(offset+74+ib,block),
            p.get<1>(offset+66+ib,block),p.get<1>(offset+34+t,block)
#endif
    };
}
__device__ __forceinline__ float eval(Iq2Fields f,const Lut& s,unsigned t,const X8& x,float acc) {
    const unsigned l=t&3;
    const auto d=__builtin_bit_cast(_Float16,uint16_t(f.bits));
#if VJ_IQ_TYPE == 16
    const unsigned idx=f.code, signs=(f.aux>>(7*l))&127, scale=f.aux>>28;
#else
    const unsigned scale=(f.aux>>((l&2)*2))&15;
#if VJ_IQ_TYPE == 17
    const unsigned idx=f.code&511, signs=f.code>>9;
#else
    const unsigned idx=f.code | (((f.high>>(2*l))&3)<<8), signs=f.signs;
#endif
#endif
    const float db=float(d)*fmaf(float(scale),0.25f,0.125f);
    const auto g=s.grid[idx];
    float dot=0;
    const unsigned sel=g|s.signs[signs];
    #pragma unroll
    for (unsigned k=0;k<4;++k) {
        const auto w=iq2_pair(sel>>(6*k));
        dot=fmaf(float(w.x),x.x[2*k],dot);
        dot=fmaf(float(w.y),x.x[2*k+1],dot);
    }
    return fmaf(db,dot,acc);
}
#endif
#if (VJ_IQ_TYPE == 19 || VJ_IQ_TYPE == 29) && (defined(VJ_IQ_CPU_CHECK) || defined(VJ_DENSE_HOST_CHECK))
inline float eval(Bytes p,const Lut& s,unsigned t,const X8& x,float acc,unsigned offset=0) {
    const auto v=lookup(iq1_fields(p,t,offset),t,s);
    return eval(v,x,acc);
}
#elif defined(VJ_IQ_CPU_CHECK) || defined(VJ_DENSE_HOST_CHECK)
inline float eval(Bytes p,const Lut& s,unsigned t,const X8& x,float acc,unsigned offset=0) {
    return eval(fields(ScalarStream(uintptr_t(p),offset+kBlkBytes),t,offset,0),s,t,x,acc);
}
#endif
#ifndef VJ_IQ_CPU_CHECK
__device__ __forceinline__ float sum32(float x) {
    #pragma unroll
    for (unsigned i=16;i;i>>=1) x+=__shfl_xor(x,i);
    return x;
}
__device__ __forceinline__ float swiglu(float g,float u,float c) {
    if (c>0) {
        g=fminf(c,g); // 1214: upper limit only
        u=fminf(c,fmaxf(-c,u));
    }
    return (g*(1.0f/(1.0f+__expf(-g))))*u;
}
#endif
} // namespace
#ifndef VJ_IQ_CPU_CHECK
#if VJ_IQ_OP == 0
extern "C" __global__ __launch_bounds__(256,6) void GU(IqGuM1F32Args a) {
    const unsigned slot=blockIdx.y;
    if (a.abi!=kAbiMagic || slot>=a.n_slots) return;
    const auto* sd=ptr<const IqSlotDesc>(a.slots_ptr)+slot;
    const unsigned inter=sd->inter;
    const unsigned base=blockIdx.x*8;
    if (base>=inter) return;
#else
extern "C" __global__ __launch_bounds__(256,6) void DOWN(IqDownM1F32Args a) {
    // Accept the existing ceil(hidden/8) launch as well as ceil(hidden/16).
    const bool paired=(a.hidden&15)==0;
    const unsigned base=blockIdx.x*(paired ? 16 : 8);
    if (a.abi!=kAbiMagic || base>=a.hidden) return;
#endif
    const unsigned tid=threadIdx.x, t=tid&31;
    __shared__ Lut lut;
    init(lut,tid);
    const unsigned even=base+2*__builtin_amdgcn_readfirstlane(tid>>6);
    const unsigned odd=(tid>>5)&1, row=even+odd;
    __syncthreads(); // only publication; no loop-carried shared state
#if VJ_IQ_OP == 0
    if (row>=inter) return;
    const unsigned n=a.hidden>>8, stride=n*kBlkBytes;
    const uint64_t off=uint64_t(even)*stride;
    float g=0,u=0;
    unsigned j=odd ? stride : 0;
    const ScalarStream gp(sd->gate_ptr+off,2*stride),up(sd->up_ptr+off,2*stride);
    const ScalarStream xp(a.x_f32,n*1024);
    // All supported inter widths are multiples of 256: every replica is live.
    #pragma nounroll
    for (unsigned b=0;b<n;++b) {
#if VJ_IQ_TYPE == 19 || VJ_IQ_TYPE == 29
        const auto g0=gp.fields(t,j,b), u0=up.fields(t,j,b);
        const X8 x=xp.values(t,b);
        __builtin_amdgcn_sched_barrier(0);
        const auto a0=lookup(g0,t,lut), a1=lookup(u0,t,lut);
        g=eval(a0,x,g);
        u=eval(a1,x,u);
#else
        const auto g0=fields(gp,t,j,b*kBlkBytes), u0=fields(up,t,j,b*kBlkBytes);
        const X8 x=xp.values(t,b);
        __builtin_amdgcn_sched_barrier(0);
        g=eval(g0,lut,t,x,g);
        u=eval(u0,lut,t,x,u);
#endif
    }
    g=sum32(g);
    u=sum32(u);
    if (!t) ptr<float>(a.ea_out)[uint64_t(slot)*a.ea_stride_elems+row]=swiglu(g,u,a.clamp);
#else
    // Keep all dictionary lanes live even for an odd last row.
    if (even>=a.hidden) return;
    const auto slots=ptr<const IqSlotDesc>(a.slots_ptr);
    float total=0, total2=0;
    #pragma nounroll
    for (unsigned i=0;i<a.n_slots;++i) {
        // One wave-uniform 16-byte request for pointer, width and weight.
        // The ABI only requires 8-byte alignment; do not cast to a vector*.
        using Dwords=unsigned __attribute__((vector_size(16)));
        struct SlotImage { Dwords gu,down; };
        static_assert(offsetof(IqSlotDesc,down_ptr)==offsetof(SlotImage,down));
        const auto tail=__builtin_bit_cast(SlotImage,slots[i]).down;
        const uint64_t address=uint64_t(tail[0])|(uint64_t(tail[1])<<32);
        // Copy the lane first: bit_cast of a vector element reads element 0
        // (the address) in this compiler, silently zeroing the output.
        const unsigned bits=tail[3];
        const float weight=__builtin_bit_cast(float,bits);
        const unsigned n=tail[2]>>8, stride=n*kBlkBytes;
        const unsigned delta=paired ? 8*stride : 0;
        const ScalarStream dp(address+uint64_t(even)*stride,delta+2*stride);
        const ScalarStream xp(a.ea_f32+uint64_t(i)*a.ea_stride_elems*4,n*1024);
        float acc=0, acc2=0;
        unsigned j=odd && row<a.hidden ? stride : 0;
#if VJ_IQ_TYPE == 19 || VJ_IQ_TYPE == 16
        // Keep the second row in the scalar displacement too, leaving
        // only three lane addresses live per slot.
        auto fetch=[&](unsigned rowOff,unsigned b) {
            const unsigned off=rowOff+b*kBlkBytes;
#if VJ_IQ_TYPE == 19
            const uint16_t bits=dp.get<2>(j,off);
            return Iq1Fields{dp.get<2>(j+34+2*(t>>2),off),dp.get<1>(j+2+t,off),
                             __builtin_bit_cast(_Float16,bits)};
#else
            return fields(dp,t,j,off);
#endif
        };
        auto dot=[&](auto f,const X8& x,float sum) {
#if VJ_IQ_TYPE == 19
            return eval(lookup(f,t,lut),x,sum);
#else
            return eval(f,lut,t,x,sum);
#endif
        };
        if (n==3) {
            // Stage the next two field packets during row two. Do not
            // retain a second X8 or speculate across a slot boundary.
            auto a0=fetch(0,0), a1=fetch(delta,0);
            #pragma unroll
            for (unsigned b=0;b<3;++b) {
                const X8 x=xp.values(t,b);
                __builtin_amdgcn_sched_barrier(0);
                const auto f0=a0, f1=a1;
                acc=dot(f0,x,acc);
                __builtin_amdgcn_sched_barrier(0);
                if (b<2) {
                    a0=fetch(0,b+1);
                    a1=fetch(delta,b+1);
                }
                acc2=dot(f1,x,acc2);
                __builtin_amdgcn_sched_barrier(0);
            }
        } else {
            #pragma nounroll
            for (unsigned b=0;b<n;++b) {
                const X8 x=xp.values(t,b);
                const auto f0=fetch(0,b), f1=fetch(delta,b);
                __builtin_amdgcn_sched_barrier(0);
                acc=dot(f0,x,acc);
                acc2=dot(f1,x,acc2);
            }
        }
#elif VJ_IQ_TYPE == 29
        #pragma nounroll
        for (unsigned b=0;b<n;++b) {
            const X8 x=xp.values(t,b);
            const auto first=dp.fields(t,j,b), second=dp.fields(t,j+delta,b);
            __builtin_amdgcn_sched_barrier(0);
            const auto v0=lookup(first,t,lut), v1=lookup(second,t,lut);
            acc=eval(v0,x,acc);
            acc2=eval(v1,x,acc2);
        }
#else
        #pragma nounroll
        for (unsigned b=0;b<n;++b) {
            const X8 x=xp.values(t,b);
            const auto v0=fields(dp,t,j,b*kBlkBytes), v1=fields(dp,t,j+delta,b*kBlkBytes);
            __builtin_amdgcn_sched_barrier(0);
            acc=eval(v0,lut,t,x,acc);
            acc2=eval(v1,lut,t,x,acc2);
        }
#endif
        total=fmaf(weight,acc,total);
        total2=fmaf(weight,acc2,total2);
    }
    total=sum32(total);
    total2=sum32(total2);
    if (row>=a.hidden) return;
    if (!t) {
        auto out=ptr<float>(a.y_out);
        out[row]=a.add_to_out ? out[row]+total : total;
        if (paired) out[row+8]=a.add_to_out ? out[row+8]+total2 : total2;
    }
#endif
}
#endif
