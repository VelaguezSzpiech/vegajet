// SPDX-License-Identifier: AGPL-3.0-only
#ifndef VJ_DS41_FITQ_EP3_HIP
#define VJ_DS41_FITQ_EP3_HIP
#define VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_dot4_hdr.hip"
#include "vj_ds41_fitq_act_bridge.hip"
#undef VJ_FITQ_HELPERS_ONLY

namespace fitq_ep3 {
struct Project {
    fitq_hdr::RoutedArgs local;
    uint32_t first, total;
};
static_assert(sizeof(Project)==80);
#ifdef __HIPCC__
__host__ __device__
#endif
inline uint32_t local_id(uint32_t id, uint32_t first, uint32_t count, uint32_t total) {
    return id<total && id>=first && id-first<count ? id-first : count;
}
#ifdef __HIPCC__
__host__ __device__
#endif
inline uint32_t frame_offset(uint32_t slot, bool down) {
    return down ? slot*2320 : (slot/6)*5136;
}
} // namespace fitq_ep3

#ifdef __HIPCC__
// Replicated TP input: one vector per token for GU, one per slot for down.
// Direct slot ownership avoids a group table and preserves duplicate IDs.
extern "C" __global__ __launch_bounds__(256)
void vj_ds41_fitq_ep3_project(fitq_ep3::Project a) {
    using namespace fitq_hdr;
    const U slot=blockIdx.y;
    auto g=a.local.gemv;
    if (slot>=72 || !a.local.ids || blockIdx.x>=g.rows/16) return;
    const U id=fitq_ep3::local_id(ptr<const U>(a.local.ids)[slot],a.first,a.local.experts,a.total);
    g.out+=slot*g.rows*4;
    if (id==a.local.experts) {
        if (threadIdx.x<16) ptr<float>(g.out)[blockIdx.x*16+threadIdx.x]=0.f;
    } else {
        g.codes+=id*a.local.stride;
        g.s_row+=id*a.local.stride;
        g.act_buf+=fitq_ep3::frame_offset(slot,g.k==2304);
        if (g.k==2304) routed<true>(g);
        else if (g.k==5120 && g.rows==2304) routed(g);
    }
    __builtin_amdgcn_s_waitcnt(0);
}

extern "C" __global__ __launch_bounds__(384)
void vj_ds41_fitq_ep3_bridge(fitq_act::Args a) {
    __shared__ fitq_act::Scratch s;
    if (a.dim!=2304 || a.fp16 || blockDim.x!=384 || blockIdx.y>=72) return;
    a.x+=blockIdx.y*2304*4;
    a.out+=fitq_ep3::frame_offset(blockIdx.y,true);
    fitq_act::bridge<6,3>(a,s);
    __builtin_amdgcn_s_waitcnt(0);
}
#endif
#endif
