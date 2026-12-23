// SPDX-License-Identifier: AGPL-3.0-only
// M=1: stage 12 (vj_ds41_fitq_gu_bridge_m) publishes six Q8 frames.
// Each of 40 x 6 groups owns a complete inverse; four waves each stream
// two 16-row bands, sharing a single activation burst between them.
#define VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_dot4_hdr.hip"
#undef VJ_FITQ_HELPERS_ONLY

namespace fitq_raw_h128 {
using namespace fitq_hdr;
#ifdef __HIPCC__
__host__ __device__
#endif
constexpr U band(U group,U wave_id,U half) { return group*8+wave_id+4*half; }
#ifdef __HIPCC__
extern "C" __global__ __launch_bounds__(256,6)
void vj_ds41_fitq_raw_down_h128(RoutedArgs a) {
    U slot=blockIdx.y, group=blockIdx.x;
    if (slot>=6 || group>=40 || blockDim.x!=256 || !a.ids || !valid(a.gemv) ||
        !a.gemv.signs_out || a.gemv.k!=768 || a.gemv.rows!=5120) return;
    auto g=select_slot(a,slot,ptr<const int>(a.ids)[slot]);
    U lane=threadIdx.x&63, wave_id=__builtin_amdgcn_readfirstlane(threadIdx.x>>6);
    U b=band(group,wave_id,0);
    auto w0=image(g.codes+b*4608u,4608);
    auto w1=image(g.codes+band(group,wave_id,1)*4608u,4608);
    auto x=image(payload(g),768);
    __shared__ __align__(16) U tiles[4][256];
    __shared__ float rotated[128];
    auto words=(LocalWord*)tiles[wave_id];
    int e0=0,o0=0,e1=0,o1=0;
    Batch next=m1_fetch(w0,x,lane,0);
#pragma unroll
    for (U i=0;i<6;++i) {
        Batch cur=next;
        uint4 other=m1_weights(w1,lane,i*8);
        if (i<5) next=m1_fetch(w0,x,lane,(i+1)*8);
        __builtin_amdgcn_sched_barrier(0);
        m1_stage(words,lane,cur.w);
        m1_pair(words,lane,cur.x,e0,o0);
        m1_stage(words,lane,other);
        m1_pair(words,lane,cur.x,e1,o1);
    }
    U pair=lane>>3;
    auto scale=ptr<const _Float16>(g.s_row)+b*16+pair*2;
    float a0=scale[0], b0=scale[1], a1=scale[64], b1=scale[65];
    Header h=header(g);
    e0=sum8(e0); o0=sum8(o0); e1=sum8(e1); o1=sum8(o1);
    if (!(lane&7)) {
        U j=wave_id*16+pair*2;
        rotated[j]=epilogue(e0,h,g.unit,a0);
        rotated[j+1]=epilogue(o0,h,g.unit,b0);
        rotated[j+64]=epilogue(e1,h,g.unit,a1);
        rotated[j+65]=epilogue(o1,h,g.unit,b1);
    }
    __syncthreads();
    if (!wave_id) {
        float l=rotated[lane], r=rotated[lane+64];
        stage<1>(l,r,lane); stage<2>(l,r,lane); stage<4>(l,r,lane);
        stage<8>(l,r,lane); stage<16>(l,r,lane); stage<32>(l,r,lane);
        constexpr float norm=0.08838834764831844f;
        U j=group*128+lane;
        ptr<float>(g.out)[j]=sign((l+r)*norm,g.signs_out,j);
        ptr<float>(g.out)[j+64]=sign((l-r)*norm,g.signs_out,j+64);
    }
    __builtin_amdgcn_s_waitcnt(0);
}
#endif
} // namespace fitq_raw_h128
#undef DEV
