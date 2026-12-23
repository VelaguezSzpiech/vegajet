// SPDX-License-Identifier: AGPL-3.0-only
// Scalar signed T3 only. act_buf = fr; signs_out = input signs.
#define VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_dot4_hdr.hip"
#include "vj_ds41_fitq_act_bridge.hip"
#undef VJ_FITQ_HELPERS_ONLY

extern "C" __global__ __launch_bounds__(512, 3)
void vj_ds41_fitq_raw_gu(fitq_hdr::GuArgs a) {
    using namespace fitq_hdr;
    U slot=blockIdx.y;
    if (slot>=6 || !a.gate.ids || !a.up_codes || !a.up_out || !valid(a.gate.gemv) ||
        !a.gate.gemv.signs_out || a.gate.gemv.k!=5120 || a.gate.gemv.rows!=768 ||
        blockIdx.x>=48 || blockDim.x!=512) return;
    auto g=select_slot(a.gate,slot,ptr<const int>(a.gate.ids)[slot]);
    uint64_t up=a.up_codes+(g.codes-a.gate.gemv.codes);
    constexpr U band=5120*6;
    auto gw=image(g.codes+blockIdx.x*band,band);
    auto uw=image(up+blockIdx.x*band,band);
    U tid=threadIdx.x, lane=tid&63, wave_id=__builtin_amdgcn_readfirstlane(tid>>6);
    __shared__ fitq_act::Scratch s;
    __shared__ uint4 x[320];
    __shared__ __align__(16) U tiles[8][256];
    __shared__ int sums[8][32];
    auto hdr=fitq_act::bridge<8,5>({g.act_buf,g.signs_out,0,5120,0},s,0,0,
                                   reinterpret_cast<int8_t*>(x));
    LocalWord *words=(LocalWord*)tiles[wave_id];
    int ge=0,go=0,ue=0,uo=0;
    uint4 next=m1_weights(gw,lane,wave_id*8);
#pragma unroll
    for (U i=0;i<5;++i) {
        U tile=wave_id*8+i*64;
        uint4 gate=next, u=m1_weights(uw,lane,tile);
        // Keep the lookahead behind up so consuming up needn't drain it.
        __builtin_amdgcn_sched_barrier(0);
        if (i<4) next=m1_weights(gw,lane,tile+64);
        uint4 q=x[tile+(lane&7)];
        __builtin_amdgcn_sched_barrier(0);
        m1_stage(words,lane,gate);
        m1_pair(words,lane,q,ge,go);
        m1_stage(words,lane,u);
        m1_pair(words,lane,q,ue,uo);
    }
    ge=sum8(ge); go=sum8(go); ue=sum8(ue); uo=sum8(uo);
    if (!(lane&7)) {
        U r=2*(lane>>3);
        sums[wave_id][r]=ge; sums[wave_id][r+1]=go;
        sums[wave_id][16+r]=ue; sums[wave_id][17+r]=uo;
    }
    __syncthreads();
    if (tid<32) {
        U row=blockIdx.x*16+(tid&15);
        uint64_t scales=(tid<16 ? g.codes : up)+(g.s_row-g.codes);
        float scale=float(ptr<const _Float16>(scales)[row]);
        int v=0;
#pragma unroll
        for (U i=0;i<8;++i) v+=sums[i][tid];
        uint64_t out=tid<16 ? g.out : a.up_out+slot*768*4;
        ptr<float>(out)[row]=epilogue(v,{hdr.act_scale,hdr.sum_q},g.unit,scale);
    }
    __builtin_amdgcn_s_waitcnt(0);
}
