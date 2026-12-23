// SPDX-License-Identifier: AGPL-3.0-only
#define VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_dot4_hdr.hip"
#include "vj_ds41_fitq_verify.hpp"
using namespace fitq_hdr;
using namespace fitq_verify;

extern "C" __global__ __launch_bounds__(128)
void vj_ds41_fitq_groups(Prep a) {
    U p=threadIdx.x;
    __shared__ U ids[72];
    bool active=p<a.m*slots && a.m<=max_m && a.ids && a.groups;
    if (active) ids[p]=ptr<const U>(a.ids)[p];
    __syncthreads();
    if (active) classify(ids,p,a.m,a.experts,ptr<Group>(a.groups)+p);
    __builtin_amdgcn_s_waitcnt(0);
}

// Only grouped speculative verification binds this entry. Router IDs remain
// immutable; combine masks dropped slots via its existing zero-weight path.
extern "C" __global__ __launch_bounds__(128)
void vj_ds41_fitq_groups_prune(PrunePrep a) {
    const Prep b=a.base;
    if (!b.ids || !b.groups || !a.weights || b.m<2 || b.m>max_m ||
        b.experts>max_experts || !a.kmin || a.kmin>slots || blockDim.x!=128) return;
    U p=threadIdx.x;
    __shared__ U ids[72], seen[max_experts], standard[max_m];
    __shared__ float w[72];
    for (U i=p;i<max_experts;i+=128) seen[i]=0;
    if (p<b.m*slots) {
        ids[p]=ptr<const U>(b.ids)[p];
        w[p]=ptr<const float>(a.weights)[p];
    }
    __syncthreads();
    if (p<b.m) standard[p]=standard_row(ids+p*slots,w+p*slots,b.experts);
    __syncthreads();
#pragma nounroll
    for (U t=1;t<b.m;++t) {
        U base=t*slots;
        // Single publisher also handles duplicate IDs without write races.
        if (!p) for (U j=0;j<slots;++j) {
            U id=ids[base-slots+j];
            if (id<b.experts) seen[id]=1;
        }
        __syncthreads();
        bool drop=p<slots && standard[t] && !admit(ids+base,w+base,seen,p,b.experts,a.kmin);
        __syncthreads();
        if (drop) ids[base+p]=b.experts;
        __syncthreads();
    }
    if (p<b.m*slots) {
        U t=p/slots;
        if (t && standard[t]) ptr<float>(a.weights)[p]=reweight(ids+t*slots,w+t*slots,p%slots,b.experts);
        classify(ids,p,b.m,b.experts,ptr<Group>(b.groups)+p);
    }
    __builtin_amdgcn_s_waitcnt(0);
}

// Split each x4 into two b64 planes. A two-word gap after tile 7
// staggers the second set of eight rings by two banks. Pad the end
// too, keeping the frames and both stripe buffers 16-byte aligned.
struct Stripe { uint2 rings[2][98]; uint4 frames[max_m][16]; };
union Scratch {
    Stripe stripe[2];
    struct { U tiles[4][65*4]; int sums[4][16]; } single;
};

DEV void scatter(GemvArgs g,U owner,U row,float y) {
    for (U mask=owner&63;mask;mask&=mask-1) {
        U slot=(owner>>8)*6+__builtin_ctz(mask);
        ptr<float>(g.out)[slot*g.rows+row]=y;
    }
}

// A single owner can use the routed wave-local transpose directly, but
// must still scatter repeated slots and must not apply the output signs.
DEV void single_owner(GemvArgs g,U owner,__amdgpu_buffer_rsrc_t w,Scratch& s) {
    U tid=threadIdx.x, lane=tid&63, wave_id=tid>>6;
    g.act_buf+=frame_offset(owner,g.k==768);
    auto x=image(payload(g),g.k);
    int even=0, odd=0;
    Batch cur=fetch<true>(w,x,lane,wave_id*8);
    pipeline<0,true>(w,x,lane,wave_id*8,g.k,(LocalWord*)s.single.tiles[wave_id],cur,even,odd);
    even=sum8(even); odd=sum8(odd);
    if (!(lane&7)) {
        s.single.sums[wave_id][2*(lane>>3)]=even;
        s.single.sums[wave_id][2*(lane>>3)+1]=odd;
    }
    __syncthreads();
    if (tid<16) {
        U row=blockIdx.x*16+tid;
        int v=0;
#pragma unroll
        for (U i=0;i<4;++i) v+=s.single.sums[i][tid];
        float scale=float(ptr<const _Float16>(g.s_row)[row]);
        Header h=*reinterpret_cast<const Header __attribute__((address_space(4)))*>(g.act_buf);
        scatter(g,owner,row,epilogue(v,h,g.unit,scale));
    }
}

// Multi-owner bands share each ring across all tokens. Two waves load
// 48 contiguous vectors each; each 16-lane group loads one Q8 stripe.
DEV Batch stripe_load(__amdgpu_buffer_rsrc_t w,__amdgpu_buffer_rsrc_t x,U dst,U src,U k) {
    // Inactive lanes have offsets outside the bounded raw descriptors.
    Batch b;
    b.w=__builtin_bit_cast(uint4,__builtin_amdgcn_raw_buffer_load_b128(w,k*6+dst,0,0));
    b.x=__builtin_bit_cast(uint4,__builtin_amdgcn_raw_buffer_load_b128(x,src+k,0,0));
    return b;
}
DEV void publish(Stripe& bank,Batch b,U dst,U n) {
    U tid=threadIdx.x;
    if (dst<1536) {
        U j=(dst>>4)+(tid>>6);
        bank.rings[0][j]={b.w.x,b.w.y};
        bank.rings[1][j]={b.w.z,b.w.w};
    }
    // Odd n: publish one extra raw zero-fill so the final pair is defined.
    if ((tid>>4)<n+(n&1)) bank.frames[tid>>4][tid&15]=b.x;
}

DEV int accumulate(Row q,uint4 v,int acc) {
    return dot(q.q3,v.w,dot(q.q2,v.z,dot(q.q1,v.y,dot(q.q0,v.x,acc))));
}

DEV void project(RoutedArgs a) {
    __shared__ Scratch s;
    U p=blockIdx.y, tid=threadIdx.x, lane=tid&15, r=tid>>4;
    U row=blockIdx.x*16+r;
    auto g=a.gemv;
    if (!valid(g) || !a.ids || p>=72 || row>=g.rows) return;
    auto group=reinterpret_cast<const Group __attribute__((address_space(4)))*>(a.ids)+p;
    U id=group->id, n=group->count;
    if (id>=a.experts) {
        if (!lane) ptr<float>(g.out)[p*g.rows+row]=0;
        return;
    }
    if (!n || n>max_m) return;
    U offset=id*a.stride, band=(g.k>>4)*96;
    auto w=image(g.codes+offset+blockIdx.x*band,band);
    g.s_row+=offset;
    if (n==1) return single_owner(g,group->owner[0],w,s);
    auto x=image(payload(g),g.k==768 ? 72*784-16 : 12*5136-16);
    U src=65536, dst=65536;
    if (r<n) src=frame_offset(ptr<const Group>(a.ids)[p].owner[r],g.k==768)+lane*16;
    if (tid<128 && (tid&63)<48) dst=((tid>>6)*48+(tid&63))*16;
    U j=(r*3)>>1;
    U ip=ring_index(lane,j ? j-1 : 23), ic=ring_index(lane,j), in=ring_index(lane,j+1);
    int acc[max_m]={};
#pragma nounroll
    for (U k=0;k<g.k;k+=256) {
        // The publish barrier also retires readers of the opposite bank.
        // Issue both vectors before consuming either; carrying both over
        // all twelve dot chains instead would exceed the register budget.
        Stripe& bank=s.stripe[(k>>8)&1];
        Batch cur=stripe_load(w,x,dst,src,k);
        __builtin_amdgcn_sched_barrier(0);
        publish(bank,cur,dst,n);
        __syncthreads();
        auto words=reinterpret_cast<const U*>(bank.rings);
        U prev=words[ip], cur_word=words[ic], next=words[in];
        // n >= 2. Issue both guaranteed Q8 reads under the ring decode.
        uint4 v0=bank.frames[0][lane], v1=bank.frames[1][lane];
        __builtin_amdgcn_sched_barrier(0);
        Row q=decode<12,true>(prev,cur_word,next,(r&1)*16);
        acc[0]=accumulate(q,v0,acc[0]);
        acc[1]=accumulate(q,v1,acc[1]);
        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
        for (U t=2;t<max_m;t+=2) if (t<n) {
            uint4 a0=bank.frames[t][lane], a1=bank.frames[t+1][lane];
            acc[t]=accumulate(q,a0,acc[t]);
            acc[t+1]=accumulate(q,a1,acc[t+1]);
            __builtin_amdgcn_sched_barrier(0);
        }
    }
    // A wave covers only four consecutive row scales. Fetch the two
    // immutable packed pairs once via SMEM, not 64 halfword VMEM loads.
    U first=__builtin_amdgcn_readfirstlane(row&~3u);
    auto scales=reinterpret_cast<const uint64_t __attribute__((address_space(4)))*>(g.s_row);
    uint64_t packed=scales[first/4];
    U bits=(row&2) ? U(packed>>32) : U(packed);
    float scale=float(__builtin_bit_cast(_Float16,uint16_t(bits>>((row&1)*16))));
#pragma unroll
    for (U t=0;t<max_m;++t) if (t<n) {
        int v=acc[t];
        v+=__builtin_amdgcn_mov_dpp(v,0xb1,15,15,true);
        v+=__builtin_amdgcn_mov_dpp(v,0x4e,15,15,true);
        v+=__builtin_amdgcn_mov_dpp(v,0x141,15,15,true);
        v+=__builtin_amdgcn_mov_dpp(v,0x140,15,15,true);
        U owner=group->owner[t];
        // Immutable, wave-uniform header from the completed bridge packet.
        Header h=*reinterpret_cast<const Header __attribute__((address_space(4)))*>(
            g.act_buf+frame_offset(owner,g.k==768));
        float y=epilogue(v,h,g.unit,scale);
        if (!lane) scatter(g,owner,row,y);
    }
}
extern "C" __global__ __launch_bounds__(256,6)
void vj_ds41_fitq_t3_verify_m(RoutedArgs a) {
    project(a);
    __builtin_amdgcn_s_waitcnt(0);
}
