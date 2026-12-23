// SPDX-License-Identifier: AGPL-3.0-only
// Grouped FITQ t3/32 Down. One WG owns all 128 rows of an inverse;
// only the first occurrence of an expert projects its owner list.
#define VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_dot4_hdr.hip"
#include "vj_ds41_fitq_verify.hpp"
#undef VJ_FITQ_HELPERS_ONLY

namespace fitq_down_m {
using namespace fitq_hdr;
using namespace fitq_verify;
// Three owners keep both the six sums and the next burst resident.
constexpr U owners=3;
static_assert(max_m==4*owners);
#ifndef __HIPCC__
#define DEV inline
#endif
// Eight 24-word rings. Swap adjacent vectors in the upper four rings:
// tile bank bases 0,24,16,8,4,28,20,12. Within a half-wave the four
// pair offsets (3*p + constant, modulo 24) are distinct modulo four.
DEV U index(U tile,U word) { return (tile*24+word)^(tile&4); }
DEV U publish_index(U lane) { return (lane<<2)^(U(lane>=24)*4); }
struct Pair { Row even,odd; };
template<class Words> DEV Pair unpack(Words w,U lane) {
    U t=lane&7, j=(lane>>3)*3;
    U p=w[index(t,j ? j-1 : 23)], a=w[index(t,j)];
    U b=w[index(t,j+1)], c=w[index(t,j+2)];
#ifdef __HIPCC__
    __builtin_amdgcn_wave_barrier();
#endif
    return {even_row(p,a,b),odd_row(a,b,c)};
}
struct Sums { int even,odd; };
template<class Q> DEV void accumulate(Sums& s,Pair d,Q x) {
    s.even+=block(d.even,x.x,x.y,x.z,x.w);
    s.odd+=block(d.odd,x.x,x.y,x.z,x.w);
#ifdef __HIPCC__
    asm volatile("" : "+v"(s.even), "+v"(s.odd));
    __builtin_amdgcn_sched_barrier(0);
#endif
}
#ifdef __HIPCC__
using Groups=const Group __attribute__((address_space(4)))*;
struct Arena {
    uint4 frames[owners][48];
    float rotated[owners][128];
};
DEV Pair transpose(LocalWord* words,U lane,uint4 v) {
    // The XOR boundary is between b128 octets 2 and 3, never inside one.
    if (lane<48) *reinterpret_cast<LocalVec*>(words+publish_index(lane))=
        __builtin_bit_cast(LocalVec,v);
    __builtin_amdgcn_wave_barrier();
    return unpack(words,lane);
}
DEV uint4 weights(__amdgpu_buffer_rsrc_t w,U lane,U i) {
    // A masked VMEM issue makes the compiler drain the next prefetch
    // before each alternating transpose. Bound inactive lanes by the SRD.
    U off=lane<48 ? lane*16 : 8192;
    return __builtin_bit_cast(uint4,__builtin_amdgcn_raw_buffer_load_b128(w,i*768+off,0,0));
}
DEV void last_scales(GemvArgs g,U band,U lane,int dep,float& se,float& so) {
    // Use the final lookahead slot for the pair rather than increasing
    // register pressure across all six stripes.
    uint64_t va=g.s_row+band*32;
    asm volatile("" : "+s"(va) : "v"(dep));
    auto scales=ptr<const _Float16>(va)+(lane>>3)*2;
    se=float(scales[0]); so=float(scales[1]);
}
DEV void store(GemvArgs g,U slot,U lane,float l,float r) {
    U j=blockIdx.x*128+lane;
    // All four sign words are uniform over the inverse wave.
    auto bits=reinterpret_cast<const uint4 __attribute__((address_space(4)))*>(g.signs_out)[blockIdx.x];
    U bit=1u<<(lane&31);
    auto dst=ptr<float>(g.out)+slot*5120;
    dst[j]=((lane<32 ? bits.x : bits.y)&bit) ? -l : l;
    dst[j+64]=((lane<32 ? bits.z : bits.w)&bit) ? -r : r;
}

template<bool Single> DEV void project(GemvArgs g,Groups group,U first,U n,LocalWord* words,Arena& s) {
    U lane=threadIdx.x&63, wave_id=__builtin_amdgcn_readfirstlane(threadIdx.x>>6);
    U band=blockIdx.x*8+wave_id;
    auto w=image(g.codes+band*4608,4608);
    constexpr U limit=Single ? 1 : owners;
    Sums sums[limit]={};
    float se=0, so=0;
    if constexpr (Single) {
        // No cross-wave activation publication or retirement for singletons.
        auto x=image(payload(g)+frame_offset(group->owner[first],true),768);
        Batch cur=fetch(w,x,lane,0);
#pragma unroll
        for (U i=0;i<6;++i) {
            Batch prev=cur;
            if (i<5) cur=fetch(w,x,lane,(i+1)*8);
            else last_scales(g,band,lane,sums[0].even,se,so);
            __builtin_amdgcn_sched_barrier(0);
            accumulate(sums[0],transpose(words,lane,prev.w),prev.x);
        }
    } else {
        // Each live owner wave stages its whole aligned Q8 payload once.
        // Overlap this gather with the first 48 weight vectors of each band.
        // Rematerialize lane-local addresses inside the owner loop instead
        // of carrying both gather and inverse offsets over the dot chains.
        asm volatile("" : "+v"(lane));
        lane&=63;
        uint4 cur=weights(w,lane,0);
        if (wave_id<n && lane<48) {
            U owner=group->owner[first+wave_id];
            s.frames[wave_id][lane]=ptr<const uint4>(payload(g)+frame_offset(owner,true))[lane];
        }
        __syncthreads();
#pragma unroll
        for (U i=0;i<6;++i) {
            uint4 prev=cur;
            if (i<5) cur=weights(w,lane,i+1);
            else last_scales(g,band,lane,sums[0].even,se,so);
            __builtin_amdgcn_sched_barrier(0);
            Pair d=transpose(words,lane,prev);
#pragma unroll
            for (U t=0;t<limit;++t) if (t<n)
                accumulate(sums[t],d,s.frames[t][i*8+(lane&7)]);
        }
        // Disjoint frames and rotated permit immediate publication.
        asm volatile("" : "+v"(lane));
        lane&=63;
    }
    asm volatile("" : "+v"(se), "+v"(so));
    U pair=lane>>3, j=wave_id*16+pair*2;
#pragma unroll
    for (U t=0;t<limit;++t) if (t<n) {
        int e=sum8(sums[t].even), o=sum8(sums[t].odd);
        U owner=group->owner[first+t];
        Header h=*reinterpret_cast<const Header __attribute__((address_space(4)))*>(
            g.act_buf+frame_offset(owner,true));
        if (!(lane&7)) {
            s.rotated[t][j]=epilogue(e,h,g.unit,se);
            s.rotated[t][j+1]=epilogue(o,h,g.unit,so);
        }
        __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();
    if (wave_id<n) {
        float l=s.rotated[wave_id][lane], r=s.rotated[wave_id][lane+64];
        stage<1>(l,r,lane); stage<2>(l,r,lane); stage<4>(l,r,lane);
        stage<8>(l,r,lane); stage<16>(l,r,lane); stage<32>(l,r,lane);
        constexpr float norm=0.08838834764831844f;
        U owner=group->owner[first+wave_id];
        for (U mask=owner&63;mask;mask&=mask-1)
            store(g,(owner>>8)*slots+__builtin_ctz(mask),lane,(l+r)*norm,(l-r)*norm);
    }
}
extern "C" __global__ __launch_bounds__(512)
void vj_ds41_fitq_down_h128_m(RoutedArgs a) {
    auto g=a.gemv;
    U p=blockIdx.y;
    if (!valid(g) || !a.ids || !g.signs_out || g.k!=768 || g.rows!=5120 ||
        blockIdx.x>=40 || p>=max_m*slots) return;
    auto group=reinterpret_cast<Groups>(a.ids)+p;
    U id=group->id, n=group->count;
    if (id>=a.experts) {
        // Unfused Down publishes +0 before inverse; retain the signed zeros.
        if (threadIdx.x<64) store(g,p,threadIdx.x,0.f,0.f);
    } else if (n && n<=max_m) {
        __shared__ __align__(16) U tiles[8][192];
        __shared__ Arena arena;
        auto words=(LocalWord*)tiles[threadIdx.x>>6];
        U offset=id*a.stride;
        g.codes+=offset; g.s_row+=offset;
        if (n==1) project<true>(g,group,0,1,words,arena);
        else {
#pragma nounroll
            for (U first=0;first<n;first+=owners) {
                if (first) __syncthreads(); // previous inverse is done reading
                U count=n-first;
                project<false>(g,group,first,count<owners ? count : owners,words,arena);
            }
        }
    }
    __builtin_amdgcn_s_waitcnt(0);
}
#endif
} // namespace fitq_down_m
#undef DEV
