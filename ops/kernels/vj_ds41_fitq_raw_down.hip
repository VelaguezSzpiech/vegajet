// SPDX-License-Identifier: AGPL-3.0-only
// Reuse a slot-local bridge across two H128 output bands per WG.
#define VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_dot4_hdr.hip"
#include "vj_ds41_fitq_act_bridge.hip"
#undef VJ_FITQ_HELPERS_ONLY

extern "C" __global__ __launch_bounds__(512,3)
void vj_ds41_fitq_raw_down(fitq_hdr::RawDownArgs raw) {
    using namespace fitq_hdr;
    auto a=raw.down;
    U slot=blockIdx.y;
    if (slot>=6 || !a.ids || !valid(a.gemv) || !a.gemv.signs_out || !raw.up ||
        !raw.signs_gu || !raw.signs_in || blockDim.x!=512 || a.gemv.k!=768 ||
        a.gemv.rows!=5120 || blockIdx.x>=20) return;
    auto g=select_slot(a,slot,ptr<const int>(a.ids)[slot]);
    U lane=threadIdx.x&63, wave=__builtin_amdgcn_readfirstlane(threadIdx.x>>6);
    // Six full H128 waves; pad the other two with zeros through BOTH
    // reductions. No divergent barriers, sign loads or out-of-slot reads.
    __shared__ fitq_act::Scratch s;
    __shared__ uint4 q[64];
    float lo=0, hi=0;
    if (wave<6) {
        U j=wave*128+lane, off=slot*768*4;
        U l=ptr<const U>(raw.signs_in)[j>>5], r=ptr<const U>(raw.signs_in)[(j>>5)+2];
        // Use the unoffset gate VA, NOT select_slot's Q8 stride.
        auto gate=inverse(a.gemv.act_buf+off,raw.signs_gu,j,lane);
        auto up=inverse(raw.up+off,raw.signs_gu,j,lane);
        lo=swiglu(gate.x,up.x); hi=swiglu(gate.y,up.y);
        asm("" : "+v"(lo), "+v"(hi));
        lo=fitq_act::apply_sign(lo,l,lane); hi=fitq_act::apply_sign(hi,r,lane);
    }
    auto hdr=fitq_act::bridge<8,1,true>({0,0,0,768,0},s,lo,hi,reinterpret_cast<int8_t*>(q));
    Header h{hdr.act_scale,hdr.sum_q};
    __shared__ __align__(16) U tiles[8][256];
    __shared__ float rotated[256];
    LocalWord *words=(LocalWord*)tiles[wave];
    U band=blockIdx.x*16+wave, pair=lane>>3;
    auto w0=image(g.codes+band*4608u,4608);
    auto w1=image(g.codes+(band+8)*4608u,4608);
    int e0=0,o0=0,e1=0,o1=0;
    uint4 next=m1_weights(w0,lane,0);
#pragma unroll
    for (U i=0;i<6;++i) {
        uint4 w=next, u=m1_weights(w1,lane,i*8);
        if (i<5) next=m1_weights(w0,lane,(i+1)*8);
        uint4 x=q[i*8+(lane&7)];
        __builtin_amdgcn_sched_barrier(0);
        m1_stage(words,lane,w);
        m1_pair(words,lane,x,e0,o0);
        m1_stage(words,lane,u);
        m1_pair(words,lane,x,e1,o1);
    }
    auto scales=ptr<const _Float16>(g.s_row)+band*16+pair*2;
    float a0=scales[0], b0=scales[1], a1=scales[128], b1=scales[129];
    e0=sum8(e0); o0=sum8(o0); e1=sum8(e1); o1=sum8(o1);
    if (!(lane&7)) {
        U j=wave*16+pair*2;
        rotated[j]=epilogue(e0,h,g.unit,a0);
        rotated[j+1]=epilogue(o0,h,g.unit,b0);
        rotated[j+128]=epilogue(e1,h,g.unit,a1);
        rotated[j+129]=epilogue(o1,h,g.unit,b1);
    }
    __syncthreads();
    if (wave<2) {
        U i=wave*128+lane, j=blockIdx.x*256+i;
        float l=rotated[i], r=rotated[i+64];
        stage<1>(l,r,lane); stage<2>(l,r,lane); stage<4>(l,r,lane);
        stage<8>(l,r,lane); stage<16>(l,r,lane); stage<32>(l,r,lane);
        constexpr float norm=0.08838834764831844f;
        ptr<float>(g.out)[j]=sign((l+r)*norm,g.signs_out,j);
        ptr<float>(g.out)[j+64]=sign((l-r)*norm,g.signs_out,j+64);
    }
    __builtin_amdgcn_s_waitcnt(0);
}
