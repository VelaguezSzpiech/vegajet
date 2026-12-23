// SPDX-License-Identifier: AGPL-3.0-only
// Signed T3 verify. One 512-thread WG produces both 16-row bands for
// every token of an expert. One 384-thread WG consumes a complete slot.
#define VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_dot4_hdr.hip"
#include "vj_ds41_fitq_verify.hpp"
#include "vj_ds41_fitq_act_bridge.hip"
#undef VJ_FITQ_HELPERS_ONLY

namespace fitq_gu_m {
using namespace fitq_hdr;
using namespace fitq_verify;
constexpr U rows=768, k=5120, band_bytes=k*6;
#ifdef VJ_FITQ_BUILD_G37
constexpr bool paired=true;
#else
constexpr bool paired=false;
#endif
using Groups=const Group __attribute__((address_space(4)))*;
using Headers=const Header __attribute__((address_space(4)))*;

struct Rings { uint2 plane[2][98]; };
union Scratch {
    struct { U tiles[8][256]; int sums[8][32]; } one;
    struct { Rings weights[2][2]; uint4 frames[16][16]; } many;
};
static_assert(sizeof(Scratch)==10368);

// Keep single/multi lane arithmetic local to the job, not live across both
// paths and the outer loop. The inner stripe loop still reuses its indices.
DEV U job_tid() {
    U tid=threadIdx.x;
    if constexpr (paired) asm volatile("" : "+v"(tid));
    return tid;
}

DEV void store(uint64_t out,U owner,U row,float y) {
    for (U mask=owner&63;mask;mask&=mask-1) {
        U slot=((owner>>8)&15)*slots+__builtin_ctz(mask);
        ptr<float>(out)[slot*rows+row]=y;
    }
}

// Single owner: each wave advances by 64 tiles through the two records.
// Keep Q8 live through both wave-local transposes. No inter-wave traffic
// until the eight partial sums for each of the 32 outputs are ready.
DEV void single(GuArgs a,U owner,Scratch& s) {
    auto g=a.gate.gemv;
    U tid=job_tid(), lane=tid&63, wave_id=__builtin_amdgcn_readfirstlane(tid>>6);
    U band=blockIdx.x*band_bytes;
    auto gate=image(g.codes+band,band_bytes), up=image(a.up_codes+band,band_bytes);
    g.act_buf+=frame_offset(owner,false);
    auto x=image(payload(g),k);
    auto words=(LocalWord*)s.one.tiles[wave_id];
    int ge=0,go=0,ue=0,uo=0;
    Batch cur=m1_fetch(gate,x,lane,wave_id*8);
    uint4 u;
    if constexpr (paired) u=m1_weights(up,lane,wave_id*8);
#pragma unroll
    for (U i=0;i<5;++i) {
        U tile=wave_id*8+i*64;
        if constexpr (!paired) u=m1_weights(up,lane,tile);
        Batch prev=cur;
        if (i<4) cur=m1_fetch(gate,x,lane,tile+64);
        __builtin_amdgcn_sched_barrier(0);
        m1_stage(words,lane,prev.w);
        m1_pair(words,lane,prev.x,ge,go);
        m1_stage(words,lane,u);
        // Current up is in LDS. Reuse its dead registers during the dot pair.
        if constexpr (paired) if (i<4) u=m1_weights(up,lane,tile+64);
        m1_pair(words,lane,prev.x,ue,uo);
    }
    ge=sum8(ge); go=sum8(go); ue=sum8(ue); uo=sum8(uo);
    if (!(lane&7)) {
        U j=(lane>>3)*2;
        s.one.sums[wave_id][j]=ge; s.one.sums[wave_id][j+1]=go;
        s.one.sums[wave_id][j+16]=ue; s.one.sums[wave_id][j+17]=uo;
    }
    __syncthreads();
    if (tid<32) {
        U row=blockIdx.x*16+(tid&15);
        uint64_t scales=(tid<16 ? g.codes : a.up_codes)+(g.s_row-g.codes);
        float scale=float(ptr<const _Float16>(scales)[row]);
        Header h=*reinterpret_cast<Headers>(g.act_buf);
        int v=0;
#pragma unroll
        for (U i=0;i<8;++i) v+=s.one.sums[i][tid];
        store(tid<16 ? g.out : a.up_out,owner,row,epilogue(v,h,g.unit,scale));
    }
}

// Same two-plane layout as verify_m. Each subgroup publishes 96 weight
// vectors, but just the first subgroup publishes the shared Q8 stripe.
DEV void multi(GuArgs a,Groups group,U p,U n,Scratch& s) {
    U tid=job_tid(), side=__builtin_amdgcn_readfirstlane(tid>>8);
    U local=tid&255, lane=tid&15, r=local>>4;
    auto g=a.gate.gemv;
    if (side) {
        g.s_row=a.up_codes+(g.s_row-g.codes);
        g.codes=a.up_codes; g.out=a.up_out;
    }
    auto w=image(g.codes+blockIdx.x*band_bytes,band_bytes);
    auto x=image(payload(g),(max_m-1)*5136+k);
    U src=65536, dst=65536;
    if ((tid>>4)<n) src=frame_offset(ptr<const Group>(a.gate.ids)[p].owner[r],false)+lane*16;
    if (local<128 && (local&63)<48) dst=((local>>6)*48+(local&63))*16;
    // Overlap the first stripe with independent ring-index arithmetic.
    const auto fetch_stripe=[&](U b) {
        // Bounded raw loads zero-fill inactive lanes (also the odd tail).
        return Batch{__builtin_bit_cast(uint4,__builtin_amdgcn_raw_buffer_load_b128(w,b*6+dst,0,0)),
                     __builtin_bit_cast(uint4,__builtin_amdgcn_raw_buffer_load_b128(x,b+src,0,0))};
    };
    Batch stripe;
    if constexpr (paired) stripe=fetch_stripe(0);
    U j=(r*3)>>1;
    U ip=ring_index(lane,j ? j-1 : 23), ic=ring_index(lane,j), in=ring_index(lane,j+1);
    const bool pingpong=n<=8;
    int acc[max_m]={};
#pragma nounroll
    for (U b=0;b<k;b+=256) {
        if constexpr (!paired) stripe=fetch_stripe(b);
        uint4 v=stripe.w, q=stripe.x;
        __builtin_amdgcn_sched_barrier(0);
        // Up to eight owners: the publish barrier also retires readers
        // of the other half. Wider fanout needs all twelve frame rows
        // at once, so reuse bank zero after an explicit reader barrier.
        // Both raw vectors are consumed together. Drain before divergent
        // LDS stores rather than once per path through each EXEC mask.
        __builtin_amdgcn_s_waitcnt(0);
        if (!pingpong) __syncthreads();
        U bank=__builtin_amdgcn_readfirstlane(pingpong ? ((b>>8)&1) : 0);
        auto& rings=s.many.weights[bank][side];
        auto frames=s.many.frames+bank*8;
        if (dst<1536) {
            U t=(dst>>4)+(local>>6);
            rings.plane[0][t]={v.x,v.y}; rings.plane[1][t]={v.z,v.w};
        }
        if ((tid>>4)<n+(n&1)) frames[r][lane]=q;
        __syncthreads();
        auto words=reinterpret_cast<const U*>(rings.plane);
        U prev=words[ip], cur=words[ic], next=words[in];
        uint4 x0=frames[0][lane], x1=frames[1][lane];
        __builtin_amdgcn_sched_barrier(0);
        Row d=decode<12,true>(prev,cur,next,(r&1)*16);
        acc[0]=block(d,x0.x,x0.y,x0.z,x0.w,acc[0]);
        acc[1]=block(d,x1.x,x1.y,x1.z,x1.w,acc[1]);
        __builtin_amdgcn_sched_barrier(0);
        U active=n;
        // Keep five fanout predicates out of the loop-carried SGPR set.
        if constexpr (paired) asm volatile("" : "+s"(active));
#pragma unroll
        for (U t=2;t<max_m;t+=2) if (t<active) {
            uint4 lo=frames[t][lane], hi=frames[t+1][lane];
            acc[t]=block(d,lo.x,lo.y,lo.z,lo.w,acc[t]);
            acc[t+1]=block(d,hi.x,hi.y,hi.z,hi.w,acc[t+1]);
            __builtin_amdgcn_sched_barrier(0);
        }
        if constexpr (paired) if (b+256<k) stripe=fetch_stripe(b+256);
    }
    U row=blockIdx.x*16+r;
    U first=__builtin_amdgcn_readfirstlane(row&~3u);
    auto scales=reinterpret_cast<const uint64_t __attribute__((address_space(4)))*>(g.s_row);
    uint64_t packed=scales[first/4];
    U bits=(row&2) ? U(packed>>32) : U(packed);
    float scale=float(__builtin_bit_cast(_Float16,uint16_t(bits>>((row&1)*16))));
    // Pair owner/header reads before the two independent DPP reductions.
    if constexpr (paired) {
#pragma nounroll
        for (U t=0;t<n;t+=2) {
            U lo=group->owner[t], hi=t+1<n ? group->owner[t+1] : lo;
            Header h0=*reinterpret_cast<Headers>(g.act_buf+frame_offset(lo,false));
            Header h1=*reinterpret_cast<Headers>(g.act_buf+frame_offset(hi,false));
            int a0=sum8(acc[0]), a1=sum8(acc[1]);
            // Shift in registers rather than dynamically indexing acc or
            // replicating the entire scatter loop six times in I-cache.
#pragma unroll
            for (U i=0;i<max_m-2;++i) acc[i]=acc[i+2];
            a0+=__builtin_amdgcn_mov_dpp(a0,0x140,15,15,true);
            a1+=__builtin_amdgcn_mov_dpp(a1,0x140,15,15,true);
            if (!lane) {
                store(g.out,lo,row,epilogue(a0,h0,g.unit,scale));
                if (t+1<n) store(g.out,hi,row,epilogue(a1,h1,g.unit,scale));
            }
        }
        return;
    }
#pragma unroll
    for (U t=0;t<max_m;++t) if (t<n) {
        int v=sum8(acc[t]);
        v+=__builtin_amdgcn_mov_dpp(v,0x140,15,15,true);
        U owner=group->owner[t];
        Header h=*reinterpret_cast<Headers>(g.act_buf+frame_offset(owner,false));
        float y=epilogue(v,h,g.unit,scale);
        if (!lane) store(g.out,owner,row,y);
    }
}

#ifdef VJ_FITQ_BUILD_G37
// By value: offsets must be relative to the original banks on BOTH jobs.
DEV void job(GuArgs a,U p) {
    auto& g=a.gate.gemv;
#else
extern "C" __global__ __launch_bounds__(512,3)
void vj_ds41_fitq_t3_gu_m(GuArgs a) {
    U p=blockIdx.y;
    auto& g=a.gate.gemv;
    if (!valid(g) || !a.gate.ids || !a.up_codes || !a.up_out || g.k!=k || g.rows!=rows ||
        p>=max_m*slots || blockIdx.x>=rows/16 || blockDim.x!=512) return;
#endif
    auto group=reinterpret_cast<Groups>(a.gate.ids)+p;
    U id=group->id, n=group->count;
    if (id>=a.gate.experts) {
        if (threadIdx.x<16) {
            U i=p*rows+blockIdx.x*16+threadIdx.x;
            ptr<float>(g.out)[i]=0; ptr<float>(a.up_out)[i]=0;
        }
    } else if (n && n<=max_m) {
        __shared__ Scratch s;
        U offset=id*a.gate.stride;
        g.codes+=offset; g.s_row+=offset; a.up_codes+=offset;
        if (n==1) single(a,group->owner[0],s);
        else multi(a,group,p,n,s);
    }
    __builtin_amdgcn_s_waitcnt(0);
}

#ifdef VJ_FITQ_BUILD_G37
extern "C" __global__ __launch_bounds__(512,3)
void vj_ds41_fitq_t3_gu_m_g37(GuArgs a) {
    if (gridDim.y!=gu_g37) return;
    U p=blockIdx.y;
    auto& g=a.gate.gemv;
    if (!valid(g) || !a.gate.ids || !a.up_codes || !a.up_out || g.k!=k || g.rows!=rows ||
        p>=max_m*slots || blockIdx.x>=rows/16 || blockDim.x!=512) return;
#pragma nounroll
    for (;;) {
        job(a,p);
        p=gu_next_job(p);
        if (p>=max_m*slots) break;
        // WG-uniform, even if the first group was a duplicate or invalid.
        __syncthreads();
    }
}
#else
extern "C" __global__ __launch_bounds__(384)
void vj_ds41_fitq_gu_bridge_m(GuBridge a) {
    U slot=blockIdx.y;
    if (!a.gate || !a.up || !a.frames || !a.signs_out || !a.signs_in || blockIdx.x ||
        slot>=max_m*slots || blockDim.x!=384) return;
    U lane=threadIdx.x&63, j=(threadIdx.x>>6)*128+lane;
    U off=slot*rows*4;
    // The signed T3 bank supplies one shared GU output sign plane.
    float2 g=inverse(a.gate+off,a.signs_out,j,lane);
    float2 u=inverse(a.up+off,a.signs_out,j,lane);
    float v[2]={swiglu(g.x,u.x),swiglu(g.y,u.y)};
    // Preserve the removed FP32 store's rounding boundary before FWHT.
    asm("" : "+v"(v[0]), "+v"(v[1]));
    __shared__ fitq_act::Scratch s;
    fitq_act::bridge<6,1,true>({0,a.signs_in,a.frames+slot*784,rows,0},s,v[0],v[1]);
    __builtin_amdgcn_s_waitcnt(0);
}
#endif
} // namespace fitq_gu_m
#undef DEV
