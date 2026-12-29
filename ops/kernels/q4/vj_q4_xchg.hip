// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/kernels/q4/q4_dev.hiph"
#include "ops/kernels/q4/q4_abi_xchg.hpp"
using namespace vegajet::q4;

// The IQ4_NL table in four little-endian words, not an indexed register array.
__device__ __forceinline__ float input_level(unsigned code) {
#ifndef Q4_EMU
    asm("" : "+v"(code)); // keep comparisons in 32 bits for the simulator
#endif
    unsigned word = code < 8 ? (code < 4 ? 0xbfad9881u : 0xf6eaddcfu)
                             : (code < 12 ? 0x26190d01u : 0x71594535u);
    return float(int8_t(word >> (8*(code&3))));
}

// Replaces mtp_add_streams only for plain trunk input. Each lane unpacks
// one IQ4_NL byte into channels j and j+16, and two Q8_0 bytes.
extern "C" __global__ __launch_bounds__(256) void vj_q4_raw_inputs(const RawInputsKA a) {
    const unsigned m=blockIdx.y, t=blockIdx.x*256+threadIdx.x;
    if (m>=a.M || t>=kD/2) return;
    const unsigned group=t>>4, lane=t&15, j=group*32+lane;
    const auto src=make_srd(VJ_GLOBAL_PTR(const uint8_t,a.raw)+m*kInputBytes,kInputBytes);
    const unsigned tok=group*18, ple=kInputTokenBytes+group*34;
    const float d=f16_bits_to_f32(buf_ld<uint16_t>(src,tok));
    const unsigned q=buf_ld<uint8_t>(src,tok+2+lane);
    const float p=f16_bits_to_f32(buf_ld<uint16_t>(src,ple));
    unsigned pair=buf_ld<uint16_t>(src,ple+2+2*lane);
#ifndef Q4_EMU
    asm("" : "+v"(pair));
#endif
    // Preserve the +0 from the old four-stream broadcast, including -0.
    const float lo=d*input_level(q&15)+0.f, hi=d*input_level(q>>4)+0.f;
    auto* out=VJ_GLOBAL_PTR(float,a.streams)+m*kHcDim+j;
#pragma unroll
    for (unsigned s=0;s<kHc;s++) { out[s*kD]=lo; out[s*kD+16]=hi; }
    auto* dst=VJ_GLOBAL_PTR(float,a.ple)+m*kD+2*t;
    dst[0]=p*float(int8_t(pair));
    dst[1]=p*float(int8_t(pair>>8));
}

// One PCIe read of each input block per rank. Stage before decoding because
// a direct gather of the scales and bytes would read the same lines twice.
extern "C" __global__ __launch_bounds__(256) void vj_q4_host_inputs(const HostInputKA a) {
    __shared__ uint4 buf[52]; // 16 blocks of IQ4_NL (288 B) and Q8_0 (544 B)
    const unsigned m=blockIdx.y,b=blockIdx.x,t=threadIdx.x;
    if (m>=a.M || b>=4) return;
    const auto* src=VJ_GLOBAL_PTR(const uint8_t,a.host);
    const auto row=make_srd(src+kHostHeader+m*kInputBytes,kInputBytes);
    if (t<52) {
        const unsigned off=t<18 ? 288*b+t*16 : kInputTokenBytes+544*b+(t-18)*16;
        buf[t]=buf_ld<uint4,3>(row,off);
    }
    if (!(b|m)) {
        if (t<a.M) {
            auto meta=make_srd(src,kHostHeader);
            VJ_GLOBAL_PTR(uint32_t,a.ids)[t]=buf_ld<uint32_t,3>(meta,t*4);
            VJ_GLOBAL_PTR(uint32_t,a.positions)[t]=buf_ld<uint32_t,3>(meta,t*4,kHostSlots*4);
        }
        if (!a.runs) {
            if (t<=a.M) VJ_GLOBAL_PTR(uint32_t,a.starts)[t]=t;
        } else if (t<=a.runs) {
            const auto offsets=make_srd(src+kHostHeader+a.M*kInputBytes,(a.runs+1)*4);
            VJ_GLOBAL_PTR(uint32_t,a.starts)[t]=buf_ld<uint32_t,3>(offsets,t*4);
        }
    }
    __syncthreads();
    const unsigned group=t>>4,lane=t&15,j=b*512+group*32+lane;
    auto* bytes=reinterpret_cast<const uint8_t*>(buf);
    auto word=[&](unsigned at){uint16_t w; __builtin_memcpy(&w,bytes+at,2); return w;};
    const unsigned tok=group*18,ple=288+group*34;
    float d=f16_bits_to_f32(word(tok)),p=f16_bits_to_f32(word(ple));
    unsigned q=bytes[tok+2+lane],pair=word(ple+2+lane*2);
#ifndef Q4_EMU
    asm("" : "+v"(pair));
#endif
    const float lo=d*input_level(q&15)+0.f, hi=d*input_level(q>>4)+0.f;
    auto* out=VJ_GLOBAL_PTR(float,a.streams)+m*kHcDim+j;
#pragma unroll
    for (unsigned s=0;s<kHc;s++) {out[s*kD]=lo;out[s*kD+16]=hi;}
    auto* dst=VJ_GLOBAL_PTR(float,a.ple)+m*kD+b*512+t*2;
    dst[0]=p*float(int8_t(pair));
    dst[1]=p*float(int8_t(pair>>8));
}

// Fold every rollback of a verification round into one dispatch. Pending
// counts have one writer per SID. All copies read immutable snapshots;
// neither they nor the count updates depend on any other group here.
#if defined(Q4_EMU) || !defined(__HIP_DEVICE_COMPILE__)
extern "C" __global__ __launch_bounds__(256) void vj_q4_back_batch(const BackBatchKA args) {
    const auto* a=&args;
#else
extern "C" __global__ __launch_bounds__(256) void vj_q4_back_batch(const BackBatchKA) {
    const auto* a=(const __attribute__((address_space(4))) BackBatchKA*)__builtin_amdgcn_kernarg_segment_ptr();
#endif
    const unsigned x=blockIdx.x,y=blockIdx.y,t=threadIdx.x;
    if (!(x|y) && t<a->count) {
        uint32_t* p=VJ_GLOBAL_PTR(uint32_t,a->pend)+a->sid[t];
        const unsigned keep=a->meta[t]&255u;
        *p=keep>1 ? (keep-1u)|((*p&256u)^256u) : 0u;
    }
    if (y>=a->cuts) return;
    const unsigned groups=a->dim/256, end=groups*a->layers;
    const bool ple=x>=end;
    const unsigned layer=ple ? a->layers : x/groups;
    const unsigned c=(ple ? x-end : x-layer*groups)*256+t;
    const unsigned dim=ple ? kHcDim : a->dim;
    const unsigned sid=a->sid[y], meta=a->meta[y];
    const unsigned len=ple ? kPleConvHist : 3u;
    const float* src=VJ_GLOBAL_PTR(const float,a->snap[layer])+(uint64_t(sid)*(len+kQ4MaxCheck)+(meta&255u))*dim+c;
    float* dst=VJ_GLOBAL_PTR(float,a->dst[layer])+uint64_t(sid)*(ple ? len : 4u)*dim+c;
    if (ple) {
#pragma unroll
        for (unsigned j=0;j<kPleConvHist;j++) dst[j*kHcDim]=src[j*kHcDim];
    } else {
#pragma unroll
        for (unsigned j=0;j<3;j++) dst[(((meta>>8)+1+j)&3u)*dim]=src[j*dim];
    }
}

namespace xchg {
// Four adjacent lanes x eight stripes = 32 values per scale. The wire
// image is also the ONLY local operand: don't add an unrounded local copy.
struct Part { uint64_t q; float d; };
__device__ __forceinline__ Part encode(const float* in, unsigned t) {
    float x[8], top = 0;
#pragma unroll
    for (unsigned i=0; i<8; ++i) {
        x[i] = in[t+i*256];
        top = fmaxf(top, fabsf(x[i]));
    }
    top = fmaxf(top, vjred::lane_xor<1>(top));
    top = fmaxf(top, vjred::lane_xor<2>(top));
    float d = top * (1.f/127.f), inv = d ? 1.f/d : 0.f;
    uint64_t q = 0;
#pragma unroll
    for (unsigned i=0; i<8; ++i) {
        int v = int(roundf(x[i]*inv));
        q |= uint64_t(uint8_t(v > 127 ? 127 : v < -127 ? -127 : v)) << (8*i);
    }
    return {q,d};
}
__device__ __forceinline__ uint32_t total(uint32_t v) {
    v += uint32_t(lane_xor_i32<1>(v)); v += uint32_t(lane_xor_i32<2>(v));
    v += uint32_t(lane_xor_i32<4>(v)); v += uint32_t(lane_xor_i32<8>(v));
    v += uint32_t(lane_xor_i32<16>(v)); return v + uint32_t(lane_xor_i32<32>(v));
}
// Same two-word check as packed, including the scale and the launch.
__device__ __forceinline__ uint64_t check(Part p, unsigned lane, unsigned salt) {
    unsigned k = (lane * 0x9e3779b1u + 0x165667b1u) | 1u;
#ifndef Q4_EMU
    asm("" : "+v"(k));
#endif
    uint64_t h = uint64_t(uint32_t(p.q))*k + (p.q>>32)*(k^0x5bd1e994u)
               + uint64_t(__builtin_bit_cast(unsigned,p.d))*(k^0xc2b2ae34u);
    uint32_t lo = total(uint32_t(h)), hi = total(h>>32);
    return (uint64_t(hi^salt)<<32) | (lo+salt);
}
// Row layout in 64-bit cells: 256 payload, 32 scales (two/cell), four checks.
__device__ __forceinline__ void send(uint64_t* out, unsigned t, Part p, uint64_t sum) {
#ifdef Q4_EMU
    out[t] = p.q;
    if (!(t&3)) memcpy(reinterpret_cast<char*>(out+256)+t, &p.d, 4);
    if (!(t&63)) out[288+(t>>6)] = sum;
#else
    __builtin_nontemporal_store(p.q, out+t);
    if (!(t&3)) __builtin_nontemporal_store(p.d, reinterpret_cast<float*>(out+256)+(t>>2));
    if (!(t&63)) __builtin_nontemporal_store(sum, out+288+(t>>6));
#endif
}
__device__ __forceinline__ Part read(Srd src, unsigned t) {
    return {buf_ld<uint64_t,3>(src,t*8,0), buf_ld<float,3>(src,t&~3u,2048)};
}
__device__ __forceinline__ float val(Part p, unsigned i) { return float(int8_t(p.q>>(8*i))) * p.d; }
} // namespace xchg

namespace split_ar {
// Each peer pair uses just one half per direction per hop. The first
// 256 cells and 4 checks carry operands, the second bank carries sums.
__device__ __forceinline__ uint64_t stamp(uint64_t data, unsigned lane, unsigned salt) {
    unsigned k=(lane*0x9e3779b1u+0x165667b1u)|1u;
#ifndef Q4_EMU
    asm("" : "+v"(k));
#endif
    const uint64_t h=uint64_t(uint32_t(data))*k+(data>>32)*(k^0x5bd1e994u);
    unsigned lo=xchg::total(uint32_t(h)), hi=xchg::total(h>>32);
    return (uint64_t(hi^salt)<<32)|(lo+salt);
}
__device__ __forceinline__ void put(uint64_t* base,unsigned j,uint64_t data,uint64_t check) {
#ifdef Q4_EMU
    base[j]=data;
    if (!(j&63)) base[256+(j>>6)]=check;
#else
    __builtin_nontemporal_store(data,base+j);
    if (!(j&63)) __builtin_nontemporal_store(check,base+256+(j>>6));
#endif
}
__device__ __forceinline__ uint64_t get(const uint64_t* base,unsigned j,unsigned salt,uint32_t* status,bool& ok) {
    uint64_t addr=uint64_t(base);
    // One descriptor per wave, even when the owner depends on the wave.
    addr=(uint64_t(uint32_t(Q4_UNIFORM(uint32_t(addr>>32))))<<32)|uint32_t(Q4_UNIFORM(uint32_t(addr)));
    const Srd src=make_srd(reinterpret_cast<const void*>(addr),260*8);
#ifndef Q4_EMU
    const uint64_t start=__builtin_amdgcn_s_memrealtime();
#endif
    for (;;) {
        asm volatile("" ::: "memory");
        uint64_t data=buf_ld<uint64_t,3>(src,8*j);
        uint64_t want=buf_ld<uint64_t,3>(src,(j&192)>>3,2048);
        uint64_t got=stamp(data,j&63,salt);
#ifdef Q4_EMU
        if (got!=want) ok=false;
        return data;
#else
        if (!__builtin_amdgcn_ballot_w64(want!=got)) return data;
        uint64_t waited=__builtin_amdgcn_s_memrealtime()-start;
        if (__builtin_amdgcn_ballot_w64(waited>50000000ull || (waited>1250ull && __atomic_load_n(status,__ATOMIC_RELAXED)))) {
            __atomic_store_n(status,1u,__ATOMIC_RELAXED);
            ok=false;
            return 0;
        }
#endif
    }
}
__device__ __forceinline__ float unpack(uint64_t data,unsigned i) {
    return f16_bits_to_f32(uint16_t(data>>(16*i)));
}
} // namespace split_ar

// One resident group contains all stages for a row. Waves 0..3 own
// stripes of half 0, waves 4..7 of half 2. Waves 8..15 do local work.
// A non-owner publishes BEFORE polling. An owner never polls a result.
extern "C" __global__ __launch_bounds__(1024) void vj_q4_ar_split(const ArHcCombineKA a) {
    using namespace split_ar;
    __shared__ float sum[kD], squares[16], residual[4*kD];
    const unsigned t=threadIdx.x, m=blockIdx.y, s=t>>8, j=t&255, lane=t&63;
    const unsigned owner=Q4_UNIFORM((t>>8)*2), me=a.ar.me, row=m*1024;
    const unsigned salt=a.ar.tag*0x9e3779b1u+0x7f4a7c15u;
    const bool skip=!a.ar.half; // no KV heads on rank 1 at this site
    uint64_t mine=0;
    if (t<512 && !(skip && me==1)) {
        const float* src=VJ_GLOBAL_PTR(const float,a.hc.block_out)+m*kD;
#pragma unroll
        for (unsigned i=0;i<4;i++) mine|=uint64_t(f32_to_f16_bits(src[t+512*i]))<<(16*i);
        if (me!=owner) {
            uint64_t ck=stamp(mine,lane,salt);
            put(a.ar.tx[owner]+row,j,mine,ck);
        }
    }
    Q4_SCHED_BARRIER();
    const unsigned at=m*4+s;
    float* res=VJ_GLOBAL_PTR(float,a.hc.res_hc)+at*kD;
#pragma unroll
    for (unsigned i=0;i<8;i++) residual[t+i*1024]=res[j+i*256];
    Q4_SCHED_BARRIER();
    bool ok=true;
    if (t<512) {
        uint64_t result;
        if (owner==me) {
            unsigned other=2-me;
            uint64_t peer=get(a.ar.rx[other]+row,j,salt,a.ar.status,ok);
            uint64_t middle=skip ? 0 : get(a.ar.rx[1]+row,j,salt,a.ar.status,ok);
            result=0;
#pragma unroll
            for (unsigned i=0;i<4;i++) {
                float x=unpack(mine,i), y=unpack(middle,i), z=unpack(peer,i);
                float v=me==0 ? 0.f+x+y+z : 0.f+z+y+x;
                result|=uint64_t(f32_to_f16_bits(v))<<(16*i);
            }
            uint64_t ck=stamp(result,lane,~salt);
            if (ok) {
                put(a.ar.tx[1]+row+512,j,result,ck);
                put(a.ar.tx[other]+row+512,j,result,ck);
            }
        } else result=get(a.ar.rx[owner]+row+512,j,~salt,a.ar.status,ok);
#pragma unroll
        for (unsigned i=0;i<4;i++) sum[t+512*i]=unpack(result,i);
    }
#ifdef Q4_EMU
    if (!ok) abort();
    __syncthreads();
#else
    if (__syncthreads_or(!ok)) return;
#endif
    float x[8],ss=0;
    const float inj=VJ_GLOBAL_PTR(const float,a.hc.inject)[at];
#pragma unroll
    for (unsigned i=0;i<8;i++) {
        x[i]=fmaf(sum[j+i*256],inj,residual[t+i*1024]);
        ss=fmaf(x[i],x[i],ss);
        res[j+i*256]=x[i];
    }
    if (!a.hc.next_norm) return;
    const float* norm=VJ_GLOBAL_PTR(const float,a.hc.next_norm)+s*kD;
    float gamma[8];
#pragma unroll
    for (unsigned i=0;i<8;i++) gamma[i]=norm[j+i*256];
    ss=vjred::sum64_dpp(ss);
    if (!lane) squares[t>>6]=ss;
    __syncthreads();
    float* sq=squares+s*4;
    float inv=rsqrtf((sq[0]+sq[1]+sq[2]+sq[3])*(1.f/kD)+a.hc.eps);
#pragma unroll
    for (unsigned i=0;i<8;i++) {
        unsigned idx=at*kD+i*256+j,g=idx>>5;
        float y=x[i]*inv*gamma[i];
        VJ_GLOBAL_PTR(float,a.hc.next_xn)[idx]=y;
        quant32_halfwave(y,VJ_GLOBAL_PTR(int8_t,a.hc.next_xq)+idx,
                         (j&31)?nullptr:VJ_GLOBAL_PTR(float,a.hc.next_xd)+g,
                         (j&31)?nullptr:VJ_GLOBAL_PTR(int32_t,a.hc.next_xs)+g);
        Q4_SCHED_BARRIER();
    }
}

// Same wire protocol and rounding as ar_split. One HC stream per group.
// A lane owns the same four positions of *each* half; its stream can do
// residual and squares immediately after its two stripes are complete.
namespace split_ar {
// Rank 1 waits for two final stripes, not one after the other.
__device__ __forceinline__ void get2(const uint64_t* u,const uint64_t* v,unsigned j,unsigned salt,uint32_t* status,bool& ok,uint64_t& lo,uint64_t& hi) {
    auto desc=[](const uint64_t* ptr) {
        uint64_t a=uint64_t(ptr);
        a=(uint64_t(uint32_t(Q4_UNIFORM(uint32_t(a>>32))))<<32)|uint32_t(Q4_UNIFORM(uint32_t(a)));
        return make_srd(reinterpret_cast<const void*>(a),260*8);
    };
    const Srd p=desc(u),q=desc(v);
#ifndef Q4_EMU
    const uint64_t start=__builtin_amdgcn_s_memrealtime();
#endif
    for (;;) {
        asm volatile("" ::: "memory");
        lo=buf_ld<uint64_t,3>(p,8*j);
        hi=buf_ld<uint64_t,3>(q,8*j);
        uint64_t a=buf_ld<uint64_t,3>(p,(j&192)>>3,2048);
        uint64_t b=buf_ld<uint64_t,3>(q,(j&192)>>3,2048);
        uint64_t h=stamp(lo,j&63,salt);
        Q4_SCHED_BARRIER();
        uint64_t k=stamp(hi,j&63,salt);
#ifdef Q4_EMU
        if (h!=a || k!=b) ok=false;
        return;
#else
        if (!__builtin_amdgcn_ballot_w64(h!=a || k!=b)) return;
        uint64_t waited=__builtin_amdgcn_s_memrealtime()-start;
        if (__builtin_amdgcn_ballot_w64(waited>50000000ull || (waited>1250ull && __atomic_load_n(status,__ATOMIC_RELAXED)))) {
            __atomic_store_n(status,1u,__ATOMIC_RELAXED);
            ok=false;
            return;
        }
#endif
    }
}
__device__ __forceinline__ uint64_t pack4(const float* p) {
    uint64_t bits=0;
#pragma unroll
    for (unsigned i=0;i<4;i++) bits|=uint64_t(f32_to_f16_bits(p[512*i]))<<(16*i);
    return bits;
}
__device__ __forceinline__ uint64_t reduce4(unsigned me,uint64_t mine,uint64_t peer,uint64_t mid) {
    uint64_t bits=0;
#pragma unroll
    for (unsigned i=0;i<4;i++) {
        float x=unpack(mine,i), y=unpack(mid,i), z=unpack(peer,i);
        float v=me==0 ? 0.f+x+y+z : 0.f+z+y+x;
        bits|=uint64_t(f32_to_f16_bits(v))<<(16*i);
    }
    return bits;
}
} // namespace split_ar

namespace split_ar {
// Match the out_rows scale multiplication without carrying expanded halves.
template<bool High> __device__ __forceinline__ float scaled(unsigned bits,float x) {
#ifdef Q4_EMU
    return f16_bits_to_f32(uint16_t(bits>>(High?16:0)))*x;
#else
    float v;
    if constexpr (High) asm("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel:[1,0,0] op_sel_hi:[1,0,0]" : "=v"(v) : "v"(bits), "v"(x));
    else asm("v_fma_mix_f32 %0, %1, %2, neg(0) op_sel_hi:[1,0,0]" : "=v"(v) : "v"(bits), "v"(x));
    return v;
#endif
}
} // namespace split_ar

// Rank 1's linear output. Same pairs and four-token reduction as out_rows,
// but each set of 13 groups writes the 256 channels of one split stripe.
// Wave 8 counts arrivals while waves 0..7 load the next tile. The last
// group sends the previous tile; none waits for an unscheduled group.
// The exchange kernel sends the final tile normally.
extern "C" __global__ __launch_bounds__(640) void vj_q4_early_out(const EarlyOutputKA a) {
    __shared__ uint4 q[8][128];
    __shared__ float d[8][64];
    __shared__ unsigned last;
    const auto& g=a.product;
    const unsigned stripe=blockIdx.x/13, wg=blockIdx.x%13;
    const unsigned tid=threadIdx.x, wave=Q4_UNIFORM(tid>>6);
    unsigned lane=tid&63;
    constexpr unsigned cols=1536, stride=cols/16;
    const unsigned pair=wg*20+wave*2;
    // Unused columns of the last group read a valid pair, but never store.
    auto index=[&](unsigned j){return stripe*64+(j&63)+((j&192)<<3);};
    const unsigned ra=index(pair),rb=index(pair+1);
    const auto sw=make_srd(VJ_GLOBAL_PTR(const void,g.wq),kD*cols);
    const auto sd=make_srd(VJ_GLOBAL_PTR(const void,g.wd),kD*stride);
    const auto sx=make_srd(VJ_GLOBAL_PTR(const void,g.xq),g.M*cols);
    const auto sc=make_srd(VJ_GLOBAL_PTR(const void,g.xd),g.M*cols/8);
    const bool high=lane<32;
    const uint4 a0=buf_ld<uint4,3>(sw,lane*16,ra*cols);
    const uint4 a1=high?buf_ld<uint4,3>(sw,lane*16,ra*cols+1024):uint4{};
    const uint4 b0=buf_ld<uint4,3>(sw,lane*16,rb*cols);
    const uint4 b1=high?buf_ld<uint4,3>(sw,lane*16,rb*cols+1024):uint4{};
    const unsigned sa=buf_ld<uint16_t,3>(sd,lane&~1u,ra*stride);
    const unsigned sb=buf_ld<uint16_t,3>(sd,lane&~1u,rb*stride);
    const unsigned ha=high?buf_ld<uint16_t,3>(sd,lane&~1u,ra*stride+64):0;
    const unsigned hb=high?buf_ld<uint16_t,3>(sd,lane&~1u,rb*stride+64):0;
    Q4_SCHED_BARRIER();
    const unsigned wa=sa|(ha<<16),wb=sb|(hb<<16);
    Q4_SCHED_BARRIER();
    float* out=VJ_GLOBAL_PTR(float,g.y);
#pragma unroll 1
    for (unsigned t=0;t<g.M;t+=8) {
#ifndef Q4_EMU
        asm("" : "+v"(lane));
#endif
        if (t) { __threadfence(); __syncthreads(); }
        if (wave<8) {
            unsigned m=t+wave<g.M?t+wave:t;
            uint4 x0=buf_ld<uint4>(sx,lane*16,m*cols);
            uint4 x1=high?buf_ld<uint4>(sx,lane*16,m*cols+1024):uint4{};
            float scale=lane<48?buf_ld<float>(sc,lane*4,m*(cols/8)):0.f;
            Q4_SCHED_BARRIER();
            q[wave][lane]=x0; q[wave][lane+64]=x1; d[wave][lane]=scale;
        } else if (t && tid==512) {
            unsigned* counter=a.done+(t-8)+stripe;
            last=__atomic_fetch_add(counter,1u,__ATOMIC_ACQ_REL)==12;
            if (last) __atomic_store_n(counter,0u,__ATOMIC_RELEASE);
        }
        __syncthreads();
        if (t && last && wave<8) {
            __threadfence();
            unsigned m=t-8+wave, j=64*(stripe&3)+lane;
            uint64_t bits=split_ar::pack4(out+m*kD+stripe*64+lane);
            uint64_t ck=split_ar::stamp(bits,lane,a.tag*0x9e3779b1u+0x7f4a7c15u);
            split_ar::put((stripe<4?a.to0:a.to2)+m*1024,j,bits,ck);
        }
#pragma unroll 1
        for (unsigned h=0;h<8 && t+h<g.M;h+=4) {
#ifndef Q4_EMU
            asm("" : "+v"(lane));
#endif
            float acc[8];
#pragma unroll
            for (unsigned i=0;i<4;i++) {
                const uint4 x=q[h+i][lane];
                float s=d[h+i][lane>>1];
                acc[i]=fmaf(split_ar::scaled<false>(wa,s),float(dot16_q8_i32(a0,x)),0.f);
                acc[i+4]=fmaf(split_ar::scaled<false>(wb,s),float(dot16_q8_i32(b0,x)),0.f);
                Q4_SCHED_BARRIER();
            }
            if (high) {
#pragma unroll
                for (unsigned i=0;i<4;i++) {
                    const uint4 x=q[h+i][lane+64];
                    float s=d[h+i][32+(lane>>1)];
                    acc[i]=fmaf(split_ar::scaled<true>(wa,s),float(dot16_q8_i32(a1,x)),acc[i]);
                    acc[i+4]=fmaf(split_ar::scaled<true>(wb,s),float(dot16_q8_i32(b1,x)),acc[i+4]);
                    Q4_SCHED_BARRIER();
                }
            }
#ifndef Q4_EMU
            asm("" : "+v"(lane));
#endif
            vjred::sum<8>(acc,64,lane);
            unsigned m=t+h+(lane&3),j=pair+(lane>>2);
            if (lane<8 && m<g.M && j<256) out[m*kD+index(j)]=acc[0];
        }
    }
}

extern "C" __global__ __launch_bounds__(256) void vj_q4_ar_stripe(const ArHcCombineKA a) {
    using namespace split_ar;
    __shared__ float gamma[kD],residual[kD],squares[4];
    const unsigned s=blockIdx.x, m=blockIdx.y, t=threadIdx.x, lane=t&63, wave=Q4_UNIFORM(t>>6);
    const unsigned me=a.ar.me, row=m*1024, at=m*4+s;
    const unsigned salt=a.ar.tag*0x9e3779b1u+0x7f4a7c15u;
    const float* src=VJ_GLOBAL_PTR(const float,a.hc.block_out)+m*kD+t;
    const bool sender=s==wave;
    // seq is the number of rows already published in this slice by early_out.
    if (sender && (me!=1 || (a.ar.half && m>=a.ar.seq))) {
        if (me!=0) {
            uint64_t lo=pack4(src);
            put(a.ar.tx[0]+row,t,lo,stamp(lo,lane,salt));
        }
        if (me!=2) {
            uint64_t hi=pack4(src+256);
            put(a.ar.tx[2]+row,t,hi,stamp(hi,lane,salt));
        }
    }
    Q4_SCHED_BARRIER();
    float* res=VJ_GLOBAL_PTR(float,a.hc.res_hc)+at*kD;
    const float* norm=a.hc.next_norm ? VJ_GLOBAL_PTR(const float,a.hc.next_norm)+s*kD : res;
    const float inj=VJ_GLOBAL_PTR(const float,a.hc.inject)[at];
    const Srd sr=make_srd(res,4*kD),sn=make_srd(norm,4*kD);
#pragma unroll
    for (unsigned i=0;i<8;i++) {
        residual[i*256+t]=buf_ld<float>(sr,t*4,i*1024);
        gamma[i*256+t]=buf_ld<float>(sn,t*4,i*1024);
    }
    Q4_SCHED_BARRIER();
    bool ok=true;
    uint64_t lo,hi;
    if (me==1) {
        get2(a.ar.rx[0]+row+512,a.ar.rx[2]+row+512,t,~salt,a.ar.status,ok,lo,hi);
    } else {
        const unsigned other=2-me;
        uint64_t mine=pack4(src+me*128);
        uint64_t peer=get(a.ar.rx[other]+row,t,salt,a.ar.status,ok);
        uint64_t middle=a.ar.half ? get(a.ar.rx[1]+row,t,salt,a.ar.status,ok) : 0;
        uint64_t own=reduce4(me,mine,peer,middle);
        if (sender && ok) {
            uint64_t ck=stamp(own,lane,~salt);
            put(a.ar.tx[1]+row+512,t,own,ck);
            put(a.ar.tx[other]+row+512,t,own,ck);
        }
        uint64_t remote=get(a.ar.rx[other]+row+512,t,~salt,a.ar.status,ok);
        lo=me==0 ? own : remote;
        hi=me==0 ? remote : own;
    }
    float x[8],ss=0;
#pragma unroll
    for (unsigned i=0;i<8;i++) {
        x[i]=fmaf(unpack(i&1 ? hi : lo,i/2),inj,residual[t+i*256]);
        ss=fmaf(x[i],x[i],ss);
        if (i&1) Q4_SCHED_BARRIER();
    }
    ss=vjred::sum64_dpp(ss);
    // get() fails wave-uniformly. A negative sum of squares is impossible;
    // use that sentinel to vote at the RMS barrier before any publication.
    if (!lane) squares[wave]=ok ? ss : -1.f;
    __syncthreads();
    if (squares[0]<0 || squares[1]<0 || squares[2]<0 || squares[3]<0) return;
#pragma unroll
    for (unsigned i=0;i<8;i++) res[t+i*256]=x[i];
    if (!a.hc.next_norm) return;
    float inv=rsqrtf((squares[0]+squares[1]+squares[2]+squares[3])*(1.f/kD)+a.hc.eps);
#pragma unroll
    for (unsigned i=0;i<8;i++) {
        unsigned j=i*256+t, idx=at*kD+j, g=idx>>5;
        float y=x[i]*inv*gamma[j];
        VJ_GLOBAL_PTR(float,a.hc.next_xn)[idx]=y;
        quant32_halfwave(y,VJ_GLOBAL_PTR(int8_t,a.hc.next_xq)+idx,
                         (t&31)?nullptr:VJ_GLOBAL_PTR(float,a.hc.next_xd)+g,
                         (t&31)?nullptr:VJ_GLOBAL_PTR(int32_t,a.hc.next_xs)+g);
        if (i&1) Q4_SCHED_BARRIER();
    }
}

extern "C" __global__ __launch_bounds__(256) void vj_q4_ar_int8(const ArHcCombineKA a) {
    using namespace xchg;
    __shared__ float gamma[2048], residual[2048];
    __shared__ float squares[4];
    const unsigned s=Q4_UNIFORM(blockIdx.x), m=Q4_UNIFORM(blockIdx.y), t=threadIdx.x, lane=t&63, wave=Q4_UNIFORM(t>>6);
    const unsigned me=a.ar.me, p=me==0?1:0, q=me==2?1:2, row=m*1024;
    const unsigned salt=a.ar.tag*0x9e3779b1u+0x7f4a7c15u;
    Part own=encode(VJ_GLOBAL_PTR(const float,a.hc.block_out)+m*kD,t);
    if (s==(t>>7)) {
        uint64_t sum=check(own,lane,salt);
        send(a.ar.tx[p]+row,t,own,sum);
        send(a.ar.tx[q]+row,t,own,sum);
    }
    Q4_SCHED_BARRIER();
    const unsigned at=m*kHc+s;
    float* res=VJ_GLOBAL_PTR(float,a.hc.res_hc)+at*kD;
    const float* norm=a.hc.next_norm ? VJ_GLOBAL_PTR(const float,a.hc.next_norm)+s*kD : res;
    const float inj=VJ_GLOBAL_PTR(const float,a.hc.inject)[at];
#pragma unroll
    for (unsigned i=0;i<8;i++) {
        unsigned j=i*256+t;
        residual[j]=res[j]; gamma[j]=norm[j];
    }
    Q4_SCHED_BARRIER();
    __syncthreads();
    Part b,c;
    auto src = [&](unsigned r) {
        uint64_t x=uint64_t(a.ar.rx[r]+row);
        uint64_t base=uint64_t(uint32_t(Q4_UNIFORM(uint32_t(x>>32))))<<32 | uint32_t(Q4_UNIFORM(uint32_t(x)));
        return make_srd(reinterpret_cast<const void*>(base),2336);
    };
    const Srd u=src(p), v=src(q);
#ifndef Q4_EMU
    const uint64_t start=__builtin_amdgcn_s_memrealtime();
    bool ok=true;
#endif
    for (;;) {
        asm volatile("" ::: "memory");
        b=xchg::read(u,t); c=xchg::read(v,t);
        uint64_t bu=buf_ld<uint64_t,3>(u,(t&192)>>3,2304), cv=buf_ld<uint64_t,3>(v,(t&192)>>3,2304);
        uint64_t h=check(b,lane,salt);
        Q4_SCHED_BARRIER();
        uint64_t j=check(c,lane,salt);
#ifdef Q4_EMU
        if (h!=bu || j!=cv) abort();
        break;
#else
        if (!__builtin_amdgcn_ballot_w64(h!=bu || j!=cv)) break;
        uint64_t waited=__builtin_amdgcn_s_memrealtime()-start;
        if (__builtin_amdgcn_ballot_w64(waited>50000000ull || (waited>1250ull && __atomic_load_n(a.ar.status,__ATOMIC_RELAXED)))) {
            __atomic_store_n(a.ar.status,1u,__ATOMIC_RELAXED); ok=false; break;
        }
#endif
    }
#ifndef Q4_EMU
    asm volatile("" : "+v"(own.q)); // keep local bytes packed across the poll
#endif
    // As soon as this wave has both parts it can finish its part of the norm.
    // Don't publish anything until all four waves have succeeded.
    float y[8], ss=0;
#pragma unroll
    for (unsigned i=0;i<8;i++) {
        float x=val(own,i), z=val(b,i), w=val(c,i);
        float sum=me==0 ? 0.f+x+z+w : me==1 ? 0.f+z+x+w : 0.f+z+w+x;
        y[i]=fmaf(sum,inj,residual[i*256+t]);
        ss=fmaf(y[i],y[i],ss);
        Q4_SCHED_BARRIER();
    }
    ss=vjred::sum64_dpp(ss);
    if (!lane) squares[wave]=ss;
#ifdef Q4_EMU
    __syncthreads();
#else
    if (__syncthreads_or(!ok)) return;
#endif
#pragma unroll
    for (unsigned i=0;i<8;i++) res[i*256+t]=y[i];
    if (!a.hc.next_norm) return;
    float inv=rsqrtf((squares[0]+squares[1]+squares[2]+squares[3])*(1.f/kD)+a.hc.eps);
#pragma unroll
    for (unsigned i=0;i<8;i++) {
        unsigned j=i*256+t, g=at*64+i*8+(t>>5);
        float f=y[i]*inv*gamma[j];
        VJ_GLOBAL_PTR(float,a.hc.next_xn)[at*kD+j]=f;
        quant32_halfwave(f,VJ_GLOBAL_PTR(int8_t,a.hc.next_xq)+at*kD+j,
                         (t&31)?nullptr:VJ_GLOBAL_PTR(float,a.hc.next_xd)+g,
                         (t&31)?nullptr:VJ_GLOBAL_PTR(int32_t,a.hc.next_xs)+g);
        Q4_SCHED_BARRIER();
    }
}
