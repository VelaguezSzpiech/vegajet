// SPDX-License-Identifier: AGPL-3.0-only
// One H128 per group, one 16-row band per wave. Keep the W18 transpose,
// but cover K=768 in six full 8-tile iterations, without split-K padding.
#define VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_dot4_hdr.hip"
#undef VJ_FITQ_HELPERS_ONLY

#undef DEV

#ifdef __HIPCC__
extern "C" __global__ __launch_bounds__(512)
void vj_ds41_fitq_down_h128(fitq_hdr::RoutedArgs a) {
    using namespace fitq_hdr;
    U slot=blockIdx.y;
    if (slot>=6 || !a.ids || !valid(a.gemv) || !a.gemv.signs_out ||
        a.gemv.k!=768 || a.gemv.rows!=5120 || blockIdx.x>=40) return;
    auto g=select_slot(a,slot,ptr<const int>(a.ids)[slot]);
    U lane=threadIdx.x&63, wave_id=__builtin_amdgcn_readfirstlane(threadIdx.x>>6);
    U band=blockIdx.x*8+wave_id;
    auto w=image(g.codes+band*4608u,4608);
    auto x=image(payload(g),768);
    __shared__ __align__(16) U tiles[8][256];
    __shared__ float rotated[128];
    LocalWord *words=(LocalWord*)tiles[wave_id];
    U pair=lane>>3;
    float se=0, so=0;
    Header h=header(g);
    int even=0, odd=0;
    Batch cur=m1_fetch(w,x,lane,0);
#pragma unroll
    for (U i=0;i<6;++i) {
        Batch prev=cur;
        if (i<5) cur=m1_fetch(w,x,lane,(i+1)*8);
        else {
            // Use the last lookahead slot for scales, not an OOB tile. Don't
            // carry their packed pair across the unrolled decode (32 VGPR cliff).
            uint64_t va=g.s_row+band*32u;
            asm volatile("" : "+s"(va) : "v"(even));
            auto scales=ptr<const _Float16>(va)+pair*2;
            se=float(scales[0]); so=float(scales[1]);
        }
        __builtin_amdgcn_sched_barrier(0);
        m1_stage(words,lane,prev.w);
        m1_pair(words,lane,prev.x,even,odd);
    }
    even=sum8(even); odd=sum8(odd);
    if (!(lane&7)) {
        U j=wave_id*16+pair*2;
        rotated[j]=epilogue(even,h,g.unit,se);
        rotated[j+1]=epilogue(odd,h,g.unit,so);
    }
    // LDS is the original FP32 rounding boundary. Run the exact inverse
    // butterfly order before applying the shared output sign plane.
    __syncthreads();
    if (!wave_id) {
        float l=rotated[lane], r=rotated[lane+64];
        stage<1>(l,r,lane); stage<2>(l,r,lane); stage<4>(l,r,lane);
        stage<8>(l,r,lane); stage<16>(l,r,lane); stage<32>(l,r,lane);
        U j=blockIdx.x*128+lane;
        constexpr float norm=0.08838834764831844f;
        ptr<float>(g.out)[j]=sign((l+r)*norm,g.signs_out,j);
        ptr<float>(g.out)[j+64]=sign((l-r)*norm,g.signs_out,j+64);
    }
    __builtin_amdgcn_s_waitcnt(0);
}
#endif
