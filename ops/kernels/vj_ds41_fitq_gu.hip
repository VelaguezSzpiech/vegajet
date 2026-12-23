// SPDX-License-Identifier: AGPL-3.0-only
// One 256-thread group per 16 rows per slot. The H128 inverse still
// spans eight independent groups and runs as the next dispatch.
#define VJ_FITQ_GU_ONLY
#include "vj_ds41_fitq_dot4_hdr.hip"
#undef VJ_FITQ_GU_ONLY

namespace fitq_hdr {
#ifdef __HIPCC__
#define GU_INLINE __device__ __forceinline__
#else
#define GU_INLINE inline
#endif
GU_INLINE GemvArgs gu_up(GuArgs a,U slot,int id) {
    RoutedArgs u=a.gate;
    u.gemv.s_row=a.up_codes+(u.gemv.s_row-u.gemv.codes);
    u.gemv.codes=a.up_codes;
    u.gemv.out=a.up_out;
    return select_slot(u,slot,id);
}
#undef GU_INLINE
}
#ifdef __HIPCC__
namespace fitq_hdr {
struct alignas(16) GuLds {
    U tiles[4][256];
    int sums[4][32];
};
template<bool LookaheadUp=false>
__device__ __forceinline__ void gu_band(GuArgs a, U slot, U band_id, GuLds& sm) {
    if (slot>=6 || !a.gate.ids || !a.up_codes || !a.up_out || !valid(a.gate.gemv) ||
        a.gate.gemv.k!=5120 || a.gate.gemv.rows!=768 || band_id>=48) return;
    int id=ptr<const int>(a.gate.ids)[slot];
    GemvArgs g=select_slot(a.gate,slot,id), u=gu_up(a,slot,id);
    constexpr U band=5120*6;
    auto gw=image(g.codes+band_id*band,band);
    auto uw=image(u.codes+band_id*band,band);
    auto x=image(payload(g),5120);
    U tid=threadIdx.x, lane=tid&63, wave_id=__builtin_amdgcn_readfirstlane(tid>>6);
    auto& sums=sm.sums;
    LocalWord *words=(LocalWord*)sm.tiles[wave_id];
    int ge=0,go=0,ue=0,uo=0;
    auto gate_q8=[&](U i) -> Batch {
        U tile=wave_id*8+i*32;
        if constexpr (!LookaheadUp) return m1_fetch(gw,x,lane,tile);
        // Split (tile + lane%8)*16: keep the wave's 128-byte offset
        // in soffset and fold the iteration stride into the buffer load.
        U pos=(lane&7)*16+i*512;
        return {m1_weights(gw,lane,tile),
                __builtin_bit_cast(uint4,__builtin_amdgcn_raw_buffer_load_b128(x,pos,wave_id*128,0))};
    };
    Batch cur=gate_q8(0);
    // Only the standalone kernel pipelines up. Keep the shared GU schedule.
    uint4 up;
    if constexpr (LookaheadUp) up=m1_weights(uw,lane,wave_id*8);
#pragma unroll
    for (U i=0;i<10;++i) {
        U tile=wave_id*8+i*32;
        if constexpr (!LookaheadUp) up=m1_weights(uw,lane,tile);
        Batch prev=cur;
        if (i<9) cur=gate_q8(i+1);
        __builtin_amdgcn_sched_barrier(0);
        m1_stage(words,lane,prev.w);
        m1_pair(words,lane,prev.x,ge,go);
        m1_stage(words,lane,up);
        // Current up now lives in LDS. Refill its dead registers before
        // the up dots, but never issue a speculative eleventh load.
        if constexpr (LookaheadUp) {
            if (i<9) {
                __builtin_amdgcn_sched_barrier(0);
                up=m1_weights(uw,lane,tile+32);
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        m1_pair(words,lane,prev.x,ue,uo);
    }
    ge=sum8(ge); go=sum8(go); ue=sum8(ue); uo=sum8(uo);
    if (!(lane&7)) {
        U r=2*(lane>>3);
        sums[wave_id][r]=ge; sums[wave_id][r+1]=go;
        sums[wave_id][16+r]=ue; sums[wave_id][17+r]=uo;
    }
    __syncthreads();
    if (tid<16) {
        U row=band_id*16+tid, j=16+tid;
        // Both outputs share one immutable header; issue all loads before stores.
        Header h=header(g);
        float gs=float(ptr<const _Float16>(g.s_row)[row]);
        float us=float(ptr<const _Float16>(u.s_row)[row]);
        int ga=sums[0][tid]+sums[1][tid]+sums[2][tid]+sums[3][tid];
        int ua=sums[0][j]+sums[1][j]+sums[2][j]+sums[3][j];
        ptr<float>(g.out)[row]=epilogue(ga,h,g.unit,gs);
        ptr<float>(u.out)[row]=epilogue(ua,h,u.unit,us);
    }
    __builtin_amdgcn_s_waitcnt(0);
}
} // namespace fitq_hdr
#ifndef VJ_FITQ_HELPERS_ONLY
extern "C" __global__ __launch_bounds__(256)
#ifdef VJ_FITQ_BUILD_R
__attribute__((amdgpu_num_vgpr(36)))
#endif
void vj_ds41_fitq_t3_gu_hdr(fitq_hdr::GuArgs a) {
    __shared__ fitq_hdr::GuLds sm;
#ifdef VJ_FITQ_BUILD_R
    fitq_hdr::gu_band<true>(a, blockIdx.y, blockIdx.x, sm);
#else
    fitq_hdr::gu_band(a, blockIdx.y, blockIdx.x, sm);
#endif
}
#endif
#endif
