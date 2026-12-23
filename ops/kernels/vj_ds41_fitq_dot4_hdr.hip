// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
// FITQ 1.0: audited SyAv dot4 window decode, W9B-3 global Q8 frame.
// Ordered dispatches on one stream: bridge -> GEMV(s) -> inverse -> ...
// GEMV: 256 workitems/WG, grid = rows*64 workitems (routed: rows*16 x 6).
// Inverse: 64 per WG, grid = rows/2. No host reads or grid barriers.
#include <stdint.h>
#include <stddef.h>
#ifdef __HIPCC__
#include <hip/hip_runtime.h>
#define HD __host__ __device__ __forceinline__
#define DEV __device__ __forceinline__
#else
#define HD inline
#endif

namespace fitq_hdr {
using U = uint32_t;
constexpr U abi_v1 = 0x46510100; // distinct from the by-value step/suma ABI
struct Header { float act_scale; int32_t sum_q; };
struct alignas(8) GemvArgs {
    uint64_t codes, s_row, act_buf, out; // [rows/16][k/16][2*B] u32, f16, frame, f32
    uint64_t signs_out; // optional LE negation bits for sign-only output; zero for H128
    U rows, k;
    float unit; // per weight record, NOT the activation scale
    U abi;
};
struct alignas(8) RoutedArgs {
    GemvArgs gemv;
    uint64_t ids;
    U stride, experts;
};
static_assert(sizeof(RoutedArgs)==72 && offsetof(RoutedArgs, ids)==56);
// Raw only: gemv.act_buf is the unoffset FP32 gate plane, not a Q8 frame.
struct RawDownArgs {
    RoutedArgs down;
    uint64_t up, signs_gu, signs_in;
};
static_assert(sizeof(RawDownArgs)==96 && offsetof(RawDownArgs,up)==72);
struct GuArgs {
    RoutedArgs gate;
    uint64_t up_codes, up_out;
};
static_assert(sizeof(GuArgs)==88 && offsetof(GuArgs,up_codes)==72);
struct alignas(8) InverseArgs {
    uint64_t y, signs_out, up, signs_up, out; // rotated f32 inputs; up=0 for down
    U rows, abi;
};
static_assert(sizeof(Header)==8 && offsetof(Header,sum_q)==4);
static_assert(sizeof(GemvArgs)==56 && offsetof(GemvArgs,act_buf)==16 && offsetof(GemvArgs,unit)==48);
static_assert(sizeof(InverseArgs)==48 && offsetof(InverseArgs,rows)==40);

#ifdef __HIPCC__
template<typename T> using Global = T __attribute__((address_space(1)))*;
#else
template<typename T> using Global = T*;
#endif
template<typename T> HD Global<T> ptr(uint64_t a) { return reinterpret_cast<Global<T>>(a); }
HD bool valid(GemvArgs a) {
    return a.abi==abi_v1 && a.codes && a.s_row && a.act_buf && a.out && a.unit>0.f &&
           (a.k==5120 || a.k==768) && a.rows && !(a.rows&15) && a.rows<=5120;
}
// Y indexes the six router slots. Negative nucleus-tail ids use record
// zero for a finite intermediate; combine masks them before any contribution.
HD GemvArgs select_slot(RoutedArgs a, U slot, int id) {
    GemvArgs g = a.gemv;
    U offset = (U(id) < a.experts ? U(id) : 0u) * a.stride;
    g.codes += offset;
    g.s_row += offset;
    g.out += slot * g.rows * 4;
    if (g.k == 768) g.act_buf += slot * 784;
    return g;
}
HD Header header(GemvArgs a) {
    auto h=ptr<const Header>(a.act_buf);
    return {h->act_scale,h->sum_q};
}
HD uint64_t payload(GemvArgs a) { return a.act_buf+sizeof(Header); }
HD float sign(float x,uint64_t signs,U i) {
    // Immutable sign plane. In GEMV the word index is wave-uniform, so
    // this is a scalar read, not a lane-zero VMEM load and full VM drain.
#ifdef __HIP_DEVICE_COMPILE__
    auto words=reinterpret_cast<const U __attribute__((address_space(4)))*>(signs);
#else
    auto words=ptr<const U>(signs);
#endif
    return signs && ((words[i>>5]>>(i&31))&1) ? -x : x;
}
HD float swiglu(float gate,float up) {
    float g=__builtin_fminf(gate,10.f);
    float u=__builtin_fmaxf(-10.f,__builtin_fminf(up,10.f));
#ifdef __HIP_DEVICE_COMPILE__
    return (g/(1.f+__expf(-g)))*u;
#else
    return (g/(1.f+__builtin_expf(-g)))*u;
#endif
}

HD U mul24(U a,U b) {
#ifdef __HIP_DEVICE_COMPILE__
    U z;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(z) : "v"(a), "s"(b));
    return z;
#else
    return a*b;
#endif
}
// Low 32 bits of x*K. Split at bit 24: only the low byte of each
// cross term survives. A single packed dot computes both in parallel;
// the u24 product supplies *all* carries from the low limbs.
template<U K> HD U mul24_cross(U x) {
    constexpr U ends=(K<<24)|(K>>24);
#ifdef __HIP_DEVICE_COMPILE__
    U cross;
    asm("v_dot4_u32_u8 %0, %1, %2, 0" : "=v"(cross) : "v"(x), "s"(ends));
    return mul24(x,K&0xffffffu)+(cross<<24);
#else
    U cross=(x&255)*(ends&255)+(x>>24)*(ends>>24);
    return (x&0xffffffu)*(K&0xffffffu)+(cross<<24);
#endif
}
// Mode: 0=default u24 limbs, 1=Packed v_dot2_u32_u16 (verify), 2=M1 mul24_cross (decode)
template<int P, int Mode=0> HD U swar(U x) {
    constexpr U K=P==0 ? 0x229C08B7u : P==1 ? 0x1721C301u : P==2 ? 0x1CBE79B1u : 0xEF93FDEDu;
    U r1;
    if constexpr (Mode==2) {
        r1=mul24_cross<K>(x);
    } else {
        U lo=x&65535, kl=K&65535;
#ifdef __HIP_DEVICE_COMPILE__
        if constexpr (Mode==1) {
            // Two unclamped dots: kl has a zero high half; swapping K's
            // halves gives both cross products. Only their low 16 bits matter.
            using Pair=uint16_t __attribute__((ext_vector_type(2)));
            Pair v=__builtin_bit_cast(Pair,x);
            U low=__builtin_amdgcn_udot2(v,__builtin_bit_cast(Pair,kl),0,false);
            U cross=__builtin_amdgcn_udot2(v,__builtin_bit_cast(Pair,(K>>16)|(K<<16)),0,false);
            r1=low+(cross<<16);
        } else
#endif
        r1=mul24(lo,kl)+((mul24(x>>16,kl)+mul24(lo,K>>16))<<16);
    }
    U y=r1&0x87878787u, z;
#ifdef __HIP_DEVICE_COMPILE__
    asm("v_lshl_add_u32 %0, %1, 4, %1" : "=v"(z) : "v"(y));
#else
    z=y+(y<<4);
#endif
    return (z+r1)^0x80808080u;
}
HD int dot(U w, U a, int acc) {
#ifdef __HIP_DEVICE_COMPILE__
    return __builtin_amdgcn_sdot4(int(w),int(a),acc,false);
#else
    for (U j=0; j<32; j+=8) acc+=int(int8_t(w>>j))*int(int8_t(a>>j));
    return acc;
#endif
}
struct Row { U q0,q1,q2,q3; };
// e in 1..64 counts bits from start of current word. prev ends at
// the ring boundary for row zero; the final tile word is never overread.
HD U state(U prev,U cur,U next,U e) {
    uint64_t pair=e<=32 ? (uint64_t(prev)<<32)|cur : (uint64_t(cur)<<32)|next;
    return U(pair>>((-e)&31));
}
template<int B, bool Packed=false> HD Row decode(U prev,U cur,U next,U offset) {
    static_assert(B==8 || B==10 || B==12);
#ifdef __HIP_DEVICE_COMPILE__
    if constexpr (Packed && B==12) {
        // T3 offsets are 0 and 16. Only window 1 changes source pair.
        return {swar<0,1>(__builtin_amdgcn_alignbit(prev,cur,20-offset)),
                swar<1,1>(__builtin_amdgcn_alignbit(offset ? cur : prev,offset ? next : cur,8+offset)),
                swar<2,1>(__builtin_amdgcn_alignbit(cur,next,28-offset)),
                swar<3,1>(__builtin_amdgcn_alignbit(cur,next,16-offset))};
    }
#endif
    return {swar<0,0>(state(prev,cur,next,offset+B)),swar<1,0>(state(prev,cur,next,offset+2*B)),
            swar<2,0>(state(prev,cur,next,offset+3*B)),swar<3,0>(state(prev,cur,next,offset+4*B))};
}
template<int B> HD Row decode_m1(U prev,U cur,U next,U offset) {
    static_assert(B==8 || B==10 || B==12);
    return {swar<0,2>(state(prev,cur,next,offset+B)),swar<1,2>(state(prev,cur,next,offset+2*B)),
            swar<2,2>(state(prev,cur,next,offset+3*B)),swar<3,2>(state(prev,cur,next,offset+4*B))};
}
// A cooperatively staged T3 ring is exactly 24 words; row 15 ends at bit 768.
template<class Words> HD Row ring_decode_t3(Words ring, U r) {
    U bit=r*48, word=bit>>5;
    return decode<12>(ring[word ? word-1 : 23],ring[word],ring[word+1],bit&31);
}
template<int B> HD U window_start(U j) {
    return !j ? 0 : j>=2*B-3 ? 2*B-4 : j-1;
}
template<int B, class V> HD Row window_decode(V v,U wrap,U start) {
    constexpr U W=2*B;
    U j=start>>5;
    U prev=!j ? wrap : j==W-1 ? v.z : j==W-2 ? v.y : v.x;
    U cur=!j ? v.x : j==W-1 ? v.w : j==W-2 ? v.z : v.y;
    U next=!j ? v.y : j==W-2 ? v.w : v.z;
    return decode<B>(prev,cur,next,start&31);
}
HD int block(Row r,U a,U b,U c,U d,int acc=0) {
    return dot(r.q3,d,dot(r.q2,c,dot(r.q1,b,dot(r.q0,a,acc))));
}
HD float epilogue(int acc, Header h, float unit, float scale) {
    // All three code types: (128*256 - centre256) = 421.
    return (float(acc)+(421.f/256.f)*float(h.sum_q))*h.act_scale*unit*scale;
}

// Two adjacent t3 rows consume exactly three words. The odd row starts
// 16 bits into the second word; its last state ends at bit 96.
HD Row even_row(U prev,U a,U b) { return decode<12>(prev,a,b,0); }
HD Row odd_row(U a,U b,U c) { return decode<12>(a,b,c,16); }

// A wave stages 48 real uint4s and 16 padding vectors. Rotate the last
// 40 stores by one vector: tile 4 starts at word 100 instead of 96.
// This separates the four pairs of aliased tile bases modulo 32 banks;
// lane 63 fills the gap. No address adjustment inside a 24-word ring.
HD U m1_store_word(U lane) {
    return 4*(lane<24 ? lane : lane==63 ? 24 : lane+1);
}
template<class Words,class Q>
HD void m1_pair(Words words,U lane,Q q,int& even,int& odd) {
    U pair=lane>>3, base=(lane&7)*24+(lane&4), j=base+pair*3;
    U p=words[pair ? j-1 : base+23], a=words[j], b=words[j+1], c=words[j+2];
#ifdef __HIP_DEVICE_COMPILE__
    __builtin_amdgcn_wave_barrier();
#endif
    // At most 5120 * 128 * 128 in magnitude, including partial sums.
    even=block(decode_m1<12>(p,a,b,0),q.x,q.y,q.z,q.w,even);
    odd=block(decode_m1<12>(a,b,c,16),q.x,q.y,q.z,q.w,odd);
#ifdef __HIP_DEVICE_COMPILE__
    asm volatile("" : "+v"(even), "+v"(odd));
    __builtin_amdgcn_sched_barrier(0);
#endif
}

#ifdef __HIPCC__
DEV __amdgpu_buffer_rsrc_t image(uint64_t va, U bytes) {
    return __builtin_amdgcn_make_buffer_rsrc(reinterpret_cast<void*>(va),short(0),bytes,0x27000);
}
template<int Mask> DEV float partner(float v) {
    int x=__float_as_int(v);
    if constexpr (Mask==1 || Mask==2)
        return __int_as_float(__builtin_amdgcn_mov_dpp(x, Mask==1 ? 0xb1 : 0x4e,15,15,true));
    else if constexpr (Mask<32)
        return __int_as_float(__builtin_amdgcn_ds_swizzle(x, (Mask<<10)|31));
    else
        return __int_as_float(__builtin_amdgcn_ds_bpermute(((threadIdx.x&63)^32)<<2,x));
}
DEV int sum64(int x) {
    x+=__builtin_amdgcn_mov_dpp(x,0xb1,15,15,true);
    x+=__builtin_amdgcn_mov_dpp(x,0x4e,15,15,true);
    x+=__builtin_amdgcn_mov_dpp(x,0x141,15,15,true);
    x+=__builtin_amdgcn_mov_dpp(x,0x140,15,15,true);
    x+=__builtin_amdgcn_ds_swizzle(x,(16<<10)|31);
    return x+__builtin_amdgcn_ds_bpermute(((threadIdx.x&63)^32)<<2,x);
}
DEV U wave() { return blockIdx.x*4u+__builtin_amdgcn_readfirstlane(threadIdx.x>>6); }

template<int B> DEV void gemv(GemvArgs a) {
    U row=wave(), lane=threadIdx.x&63;
    if (!valid(a) || row>=a.rows) return;
    constexpr U W=2*B;
    U band=(a.k>>4)*W*4;
    auto aq=image(payload(a),a.k);
    auto w=image(a.codes+uint64_t(row>>4)*band,band);
    Header h=header(a);
    float scale=float(ptr<const _Float16>(a.s_row)[row]);
    U start=(row&15)*4*B, j=start>>5, first=window_start<B>(j);
    int acc=0;
    // 48 or 320 tiles. Pad only with bounded, zero-returning raw loads.
#pragma unroll
    for (U group=0; group<3; ++group) {
        if (group && a.k==768) break;
        constexpr U count=2;
        uint4 q[count], x[count]; U wrap[count];
        U index=lane+128*group;
        // Keep later batches from hoisting across the preceding dots.
        asm volatile("" : "+v"(index) : "v"(acc));
#pragma unroll
        for (U t=0;t<count;++t) {
            U k=index+64*t, base;
            if constexpr(B==8) base=k<<6;
            else {
                // 80*k or 96*k; retain all 32 offset bits.
                asm("v_lshl_add_u32 %0, %1, 6, %2" : "=v"(base) : "v"(k), "v"(k<<(B==10?4:5)));
            }
            q[t]=__builtin_bit_cast(uint4,__builtin_amdgcn_raw_buffer_load_b128(w,base+first*4,0,3));
            x[t]=__builtin_bit_cast(uint4,__builtin_amdgcn_raw_buffer_load_b128(aq,k*16,0,0));
            wrap[t]=j ? 0 : __builtin_amdgcn_raw_buffer_load_b32(w,base+(W-1)*4,0,3);
        }
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (U t=0;t<count;++t) {
            uint4 z=x[t];
            acc+=block(window_decode<B>(q[t],wrap[t],start),z.x,z.y,z.z,z.w);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
    float y=epilogue(sum64(acc),h,a.unit,scale);
    if (!lane) ptr<float>(a.out)[row]=sign(y,a.signs_out,row);
    __builtin_amdgcn_s_waitcnt(0);
}

struct Batch { uint4 w, x; };
// Keep the full wave active for VMEM so waitcnt can distinguish future
// lookaheads from the current payload. Lanes 48..63 are descriptor-OOB
// (at least 32 KiB vs 30,720/4,608 B), zero-filled into unused LDS.
DEV uint4 m1_weights(__amdgpu_buffer_rsrc_t w,U lane,U tile) {
    U pos=(lane<48 ? lane*16 : 32768u)+tile*96;
    return __builtin_bit_cast(uint4,__builtin_amdgcn_raw_buffer_load_b128(w,pos,0,0));
}
DEV Batch m1_fetch(__amdgpu_buffer_rsrc_t w,__amdgpu_buffer_rsrc_t x,U lane,U tile) {
    return {m1_weights(w,lane,tile),
            __builtin_bit_cast(uint4,__builtin_amdgcn_raw_buffer_load_b128(x,(tile+(lane&7))*16,0,0))};
}
template<bool Verify=false>
DEV Batch fetch(__amdgpu_buffer_rsrc_t weights,__amdgpu_buffer_rsrc_t acts,U lane,U tile) {
    // 48 consecutive vectors for eight tiles. Raw bounds zero-fill down's
    // two absent waves on the last iteration. The Q8 span is shared by
    // eight lane groups, each reading the same contiguous 128 bytes.
    Batch b{};
    // Verify keeps EXEC full through both loads and the LDS write. Its
    // last 16 lanes zero-fill an unused tail outside the eight rings.
    if (Verify || lane<48) {
        U vec=Verify && lane>=48 ? 4096 : lane;
        b.w=__builtin_bit_cast(uint4,__builtin_amdgcn_raw_buffer_load_b128(weights,tile*96+vec*16,0,0));
    }
    b.x=__builtin_bit_cast(uint4,__builtin_amdgcn_raw_buffer_load_b128(acts,(tile+(lane&7))*16,0,0));
    return b;
}
DEV int sum8(int x) {
    x+=__builtin_amdgcn_mov_dpp(x,0xb1,15,15,true);
    x+=__builtin_amdgcn_mov_dpp(x,0x4e,15,15,true);
    return x+__builtin_amdgcn_mov_dpp(x,0x141,15,15,true);
}
using LocalWord=U __attribute__((address_space(3)));
using LocalVec=U __attribute__((ext_vector_type(4),address_space(3)));
DEV void m1_stage(LocalWord* words,U lane,uint4 w) {
    *reinterpret_cast<LocalVec*>(words+m1_store_word(lane))=__builtin_bit_cast(LocalVec,w);
    __builtin_amdgcn_wave_barrier();
}
template<U I, bool Verify=false, U Last=9> DEV void pipeline(__amdgpu_buffer_rsrc_t w,__amdgpu_buffer_rsrc_t x,
    U lane,U first,U k,LocalWord *words,Batch cur,int& even,int& odd) {
    // Prefetch before consuming cur. At I=1 the lookahead for down is
    // entirely out of bounds (raw descriptor returns zero) and discarded.
    Batch next{};
    if constexpr (I<Last) {
        next=fetch<Verify>(w,x,lane,first+(I+1)*32);
    }
    __builtin_amdgcn_sched_barrier(0);
    // Verify pads after four rings: tiles t and t+4 no longer alias
    // the same bank. The gap is between complete 8-lane b128 writes.
    U dst=lane+(Verify && lane>=24);
    if (Verify || lane<48) *reinterpret_cast<LocalVec*>(words+dst*4)=__builtin_bit_cast(LocalVec,cur.w);
    __builtin_amdgcn_wave_barrier();
    U pair=lane>>3, base=(lane&7)*24+(Verify ? lane&4 : 0), j=base+pair*3;
    U p=words[pair ? j-1 : base+23], a=words[j], b=words[j+1], c=words[j+2];
    __builtin_amdgcn_wave_barrier();
    uint4 q=cur.x;
    if constexpr (Verify) {
        Row e=decode<12,true>(p,a,b,0), o=decode<12,true>(a,b,c,16);
        even=dot(e.q0,q.x,even); odd=dot(o.q0,q.x,odd);
        even=dot(e.q1,q.y,even); odd=dot(o.q1,q.y,odd);
        even=dot(e.q2,q.z,even); odd=dot(o.q2,q.z,odd);
        even=dot(e.q3,q.w,even); odd=dot(o.q3,q.w,odd);
    } else {
        even+=block(even_row(p,a,b),q.x,q.y,q.z,q.w);
        odd+=block(odd_row(a,b,c),q.x,q.y,q.z,q.w);
    }
    // Pin both dot chains here rather than carrying decoded rows to the tail.
    asm volatile("" : "+v"(even), "+v"(odd));
    __builtin_amdgcn_sched_barrier(0);
    if constexpr (I<Last) {
        if (I!=1 || k!=768) pipeline<I+1,Verify,Last>(w,x,lane,first,k,words,next,even,odd);
    }
}
// Routed grid: rows/16 groups of 256 x 6 slots. Legacy rows/4 launches
// are also valid: excess groups return before accessing the record.
template<bool FullDown=false> DEV void routed(GemvArgs g) {
    if constexpr (FullDown) {
        if (g.k!=2304 || g.rows!=5120 || g.abi!=abi_v1 || !g.codes || !g.s_row ||
            !g.act_buf || !g.out || !(g.unit>0.f)) return;
    } else if (!valid(g)) return;
    if (blockIdx.x>=g.rows/16) return;
    U tid=threadIdx.x, lane=tid&63, wave_id=tid>>6;
    U band=g.k*6;
    auto w=image(g.codes+blockIdx.x*band,band);
    auto x=image(payload(g),g.k);
    // Each wave owns a disjoint 768-byte transpose buffer. Only the
    // final cross-wave reduction requires a workgroup barrier.
    __shared__ __align__(16) U tiles[4][192];
    __shared__ int sums[4][16];
    LocalWord *words=(LocalWord*)tiles[wave_id];
    U pair=lane>>3;
    int even=0, odd=0;
    Batch cur=fetch(w,x,lane,wave_id*8);
    // 512 columns/iteration. The last two waves of K=2304 are
    // zero-filled by the exact band and payload descriptor bounds.
    pipeline<0,false,FullDown ? 4 : 9>(w,x,lane,wave_id*8,g.k,words,cur,even,odd);
    even=sum8(even); odd=sum8(odd);
    if (!(lane&7)) {
        sums[wave_id][2*pair]=even;
        sums[wave_id][2*pair+1]=odd;
    }
    __syncthreads();
    if (tid<16) {
        U row=blockIdx.x*16+tid;
        int acc=sums[0][tid]+sums[1][tid]+sums[2][tid]+sums[3][tid];
        float scale=float(ptr<const _Float16>(g.s_row)[row]);
        float y=epilogue(acc,header(g),g.unit,scale);
        ptr<float>(g.out)[row]=sign(y,g.signs_out,row);
    }
    __builtin_amdgcn_s_waitcnt(0);
}

template<int M> DEV float butterfly(float v,U lane) {
    float p=partner<M>(v);
    return p+((lane&M) ? -v : v);
}
template<int M> DEV void stage(float& a,float& b,U lane) {
    a=butterfly<M>(a,lane); b=butterfly<M>(b,lane);
}
// W4 uses R=H*diag(signs), so invert in the opposite order. The two GU
// records may have distinct output sign planes even with a shared Q8 frame.
DEV float2 inverse(uint64_t y,uint64_t signs,U j,U lane) {
    float l=ptr<const float>(y)[j], h=ptr<const float>(y)[j+64];
    stage<1>(l,h,lane); stage<2>(l,h,lane); stage<4>(l,h,lane);
    stage<8>(l,h,lane); stage<16>(l,h,lane); stage<32>(l,h,lane);
    constexpr float norm=0.08838834764831844f;
    return {sign((l+h)*norm,signs,j),sign((l-h)*norm,signs,j+64)};
}
#endif
} // fitq_hdr
#undef HD
#if defined(__HIPCC__) && !defined(VJ_FITQ_HELPERS_ONLY)
#undef DEV
#ifndef VJ_FITQ_GU_ONLY
#define ENTRY extern "C" __global__ __launch_bounds__(256)
ENTRY void vj_ds41_fitq_t2_gemv_hdr(fitq_hdr::GemvArgs a) { fitq_hdr::gemv<8>(a); }
ENTRY void vj_ds41_fitq_t2p5_gemv_hdr(fitq_hdr::GemvArgs a) { fitq_hdr::gemv<10>(a); }
ENTRY void vj_ds41_fitq_t3_gemv_hdr(fitq_hdr::GemvArgs a) { fitq_hdr::gemv<12>(a); }
ENTRY void vj_ds41_fitq_t3_routed_hdr(fitq_hdr::RoutedArgs a) {
    const unsigned slot = blockIdx.y;
    if (slot >= 6 || !a.ids) return;
    const int id = fitq_hdr::ptr<const int>(a.ids)[slot];
    fitq_hdr::routed(fitq_hdr::select_slot(a, slot, id));
}
#undef ENTRY
extern "C" __global__ __launch_bounds__(64)
void vj_ds41_fitq_inverse_hdr(fitq_hdr::InverseArgs a) {
    using namespace fitq_hdr;
    if (a.abi!=abi_v1 || !a.y || !a.out || a.rows>5120 || blockIdx.x>=(a.rows>>7) || (a.rows&127)) return;
    const U offset = blockIdx.y * a.rows * 4;
    a.y += offset;
    if (a.up) a.up += offset;
    a.out += offset;
    U lane=threadIdx.x, j=blockIdx.x*128+lane;
    float2 y=inverse(a.y,a.signs_out,j,lane);
    if (a.up) {
        float2 up=inverse(a.up,a.signs_up,j,lane);
        y.x=swiglu(y.x,up.x); y.y=swiglu(y.y,up.y);
    }
    ptr<float>(a.out)[j]=y.x;
    ptr<float>(a.out)[j+64]=y.y;
    __builtin_amdgcn_s_waitcnt(0);
}
#endif
#endif
