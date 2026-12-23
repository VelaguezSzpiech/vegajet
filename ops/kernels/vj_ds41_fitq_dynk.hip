// SPDX-License-Identifier: AGPL-3.0-only
// Rung 2a: Raw M=1 dynamic-k routed experts (VJ_DS41_RAW_DYNK_MIN / VJ_DS41_RAW_DYNK_THRESH).
// BOUNDED-QUALITY opt-in. One source, four objects (VJ_DYNK_PART=1..4), each
// with exactly one entry. Every stock kernel and object stays byte-identical:
// kept slots run the stock arithmetic (GU calls the stock gu_band<false>;
// bridge/down bodies are line-for-line copies, enforced by
// tests/test_ds41_fitq_dynk_lockstep.py), dropped slots never touch HBM tiles.
// See vj_ds41_fitq_dynk.hpp for the policy and the identity cases.
#define VJ_FITQ_HELPERS_ONLY
#if VJ_DYNK_PART == 1
#include "vj_ds41_fitq_gu.hip"
#else
#include "vj_ds41_fitq_dot4_hdr.hip"
#include "vj_ds41_fitq_verify.hpp"
#if VJ_DYNK_PART == 2
#include "vj_ds41_fitq_act_bridge.hip"
#endif
#endif
#undef VJ_FITQ_HELPERS_ONLY
#include "vj_ds41_fitq_verify.hpp"
#include "vj_ds41_fitq_dynk_abi.hpp"

#ifdef __HIPCC__
namespace fitq_dynk {
template<class T> using Const = const T __attribute__((address_space(4)))*;
// Uniform 48-byte read of the immutable router outputs (scalar cache).
__device__ __forceinline__ Decision route(uint64_t ids, uint64_t weights, U experts, Policy p) {
    return decide(reinterpret_cast<Const<int>>(ids), reinterpret_cast<Const<float>>(weights), experts, p);
}
__device__ __forceinline__ bool live(const Decision& d, U slot) {
    return __builtin_amdgcn_readfirstlane(d.keep) >> slot & 1u;
}
} // namespace fitq_dynk

#if VJ_DYNK_PART == 1
// Stage 7 (scalar fused GU). Grid 48 x 6, 256 threads: identical to stock.
extern "C" __global__ __launch_bounds__(256)
void vj_ds41_fitq_t3_gu_dynk(fitq_dynk::GuArgs a) {
    using namespace fitq_dynk;
    __shared__ fitq_hdr::GuLds sm;
    const U slot = blockIdx.y;
    if (slot >= slots || !a.base.gate.ids || !a.weights) return;
    const Decision d = route(a.base.gate.ids, a.weights, a.base.gate.experts, a.policy);
    // Single exit: a dropped slot reads no gate/up tile, scale or activation.
    if (live(d, slot)) fitq_hdr::gu_band(a.base, slot, blockIdx.x, sm);
    __builtin_amdgcn_s_waitcnt(0);
}
#elif VJ_DYNK_PART == 2
// Stage 12 (scalar SwiGLU + inverse + down Q8 frame). Grid 1 x 6, 384 threads.
extern "C" __global__ __launch_bounds__(384)
void vj_ds41_fitq_gu_bridge_dynk(fitq_dynk::BridgeArgs args) {
    using namespace fitq_hdr;
    using namespace fitq_verify;
    constexpr U rows = 768;
    const fitq_verify::GuBridge a = args.base;
    U slot=blockIdx.y;
    if (!a.gate || !a.up || !a.frames || !a.signs_out || !a.signs_in || blockIdx.x ||
        slot>=fitq_dynk::slots || blockDim.x!=384 || !args.ids || !args.weights) return;
    const auto d = fitq_dynk::route(args.ids, args.weights, args.experts, args.policy);
    if (!fitq_dynk::live(d, slot)) { // the dropped slot's frame is never read
        __builtin_amdgcn_s_waitcnt(0);
        return;
    }
    // --- lockstep: vj_ds41_fitq_t3_gu_m.hip vj_ds41_fitq_gu_bridge_m ---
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
    // --- end lockstep ---
}
#elif VJ_DYNK_PART == 3
// Stage 13 (scalar down H128, VJ_DS41_FITQ_RAW_DOWN_H128=0). Grid 40 x 6, 512 threads.
extern "C" __global__ __launch_bounds__(512)
void vj_ds41_fitq_down_h128_dynk(fitq_dynk::DownArgs args) {
    using namespace fitq_hdr;
    const RoutedArgs a = args.base;
    U slot=blockIdx.y;
    if (slot>=6 || !a.ids || !valid(a.gemv) || !a.gemv.signs_out ||
        a.gemv.k!=768 || a.gemv.rows!=5120 || blockIdx.x>=40 || !args.weights) return;
    const auto d = fitq_dynk::route(a.ids, args.weights, a.experts, args.policy);
    if (!fitq_dynk::live(d, slot)) {
        // Exact +0 rows: the stock combine adds +0 * w == +0 for this slot.
        if (threadIdx.x < 128) ptr<float>(a.gemv.out + slot*a.gemv.rows*4)[blockIdx.x*128+threadIdx.x] = 0.f;
        __builtin_amdgcn_s_waitcnt(0);
        return;
    }
    const float renorm = d.scale;
    // --- lockstep: vj_ds41_fitq_down_h128.hip vj_ds41_fitq_down_h128 ---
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
        ptr<float>(g.out)[j]=sign((l+r)*norm,g.signs_out,j)*renorm;
        ptr<float>(g.out)[j+64]=sign((l-r)*norm,g.signs_out,j+64)*renorm;
    }
    __builtin_amdgcn_s_waitcnt(0);
    // --- end lockstep ---
}
#elif VJ_DYNK_PART == 4
namespace fitq_dynk_raw {
using namespace fitq_hdr;
__host__ __device__ constexpr U band(U group,U wave_id,U half) { return group*8+wave_id+4*half; }
}
// Stage 15 (VJ_DS41_FITQ_RAW_DOWN_H128=1). Grid 40 x 6, 256 threads.
extern "C" __global__ __launch_bounds__(256,6)
void vj_ds41_fitq_raw_down_h128_dynk(fitq_dynk::DownArgs args) {
    using namespace fitq_hdr;
    using fitq_dynk_raw::band;
    const RoutedArgs a = args.base;
    U slot=blockIdx.y, group=blockIdx.x;
    if (slot>=6 || group>=40 || blockDim.x!=256 || !a.ids || !valid(a.gemv) ||
        !a.gemv.signs_out || a.gemv.k!=768 || a.gemv.rows!=5120 || !args.weights) return;
    const auto d = fitq_dynk::route(a.ids, args.weights, a.experts, args.policy);
    if (!fitq_dynk::live(d, slot)) {
        if (threadIdx.x < 128) ptr<float>(a.gemv.out + slot*a.gemv.rows*4)[group*128+threadIdx.x] = 0.f;
        __builtin_amdgcn_s_waitcnt(0);
        return;
    }
    const float renorm = d.scale;
    // --- lockstep: vj_ds41_fitq_raw_down_h128.hip vj_ds41_fitq_raw_down_h128 ---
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
        ptr<float>(g.out)[j]=sign((l+r)*norm,g.signs_out,j)*renorm;
        ptr<float>(g.out)[j+64]=sign((l-r)*norm,g.signs_out,j+64)*renorm;
    }
    __builtin_amdgcn_s_waitcnt(0);
    // --- end lockstep ---
}
#else
#error "VJ_DYNK_PART must be 1..4"
#endif
#endif // __HIPCC__
