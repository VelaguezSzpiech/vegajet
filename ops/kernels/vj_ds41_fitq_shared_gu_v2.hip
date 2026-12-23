// SPDX-License-Identifier: AGPL-3.0-only
// Latency-first shared FFN gate+up kernel (opt-in via VJ_DS41_SHARED_GU_V2=1).
// Grid = 24 WGs (one per 32-row output block) x 1024 threads (16 waves).
// Waves 0-7 read gate, 8-15 up: an SRD is one scalar per wave, so gate and up may never share a wave.
// Weights and x are requested in one batch before any wait. The whole output block lives in one WG:
// no scratch, no cross-WG atomic. Arithmetic order is that of vj_ds41_fitq_shared_gu.
#define VJ_DS41_K7_NO_ENTRIES
#include "vj_ds41_k7_moe.hip"

namespace vjds41spec {
struct alignas(16) SharedGuV2Args {
    K7GuFusedArgs base;
    uint64_t scratch;   // [inter] f32 act scratch + 256 B aligned [inter/32] u32 counters
    uint64_t reserved;  // must be 0
};
static_assert(sizeof(SharedGuV2Args) == 128 && offsetof(SharedGuV2Args, scratch) == 112, "SharedGuV2Args");
}  // namespace vjds41spec

#ifdef __HIPCC__
namespace {
struct alignas(16) SharedGuV2Lds {
    uint32_t pack[160 * 12];
    float gu[64];
    float act[32];
};
using SguV4 = uint32_t __attribute__((ext_vector_type(4)));
struct SguRow { uint4 w[5]; uint32_t m[5]; };

__device__ __forceinline__ void sgu_issue(SguRow& r, __amdgpu_buffer_rsrc_t rs, uint32_t roff, uint32_t lane) {
    using namespace vegajet::ds41k7::dev;
#pragma unroll
    for (uint32_t k = 0; k < 5u; ++k) {
        r.w[k] = ld_b128<3u>(rs, roff + lane * 16u + k * 512u);
        r.m[k] = ld_b16<3u>(rs, roff + 2560u + lane * 2u + k * 64u);
    }
}
__device__ __forceinline__ void sgu_hold(const SguRow& r) {
#pragma unroll
    for (uint32_t k = 0; k < 5u; ++k)
        asm volatile("" :: "v"(__builtin_bit_cast(SguV4, r.w[k])), "v"(r.m[k]));
}
__device__ __forceinline__ float sgu_dot(const SguRow& r, const uint32_t* s_pack, uint32_t lane) {
    using namespace vegajet::ds41k7::dev;
    const uint4* sb4 = reinterpret_cast<const uint4*>(s_pack);
    float acc = 0.0f;
#pragma unroll
    for (uint32_t k = 0; k < 5u; ++k) {
        const uint32_t b = lane + k * 32u;
        const uint4 lo = sb4[3u * b], hi = sb4[3u * b + 1u];
        const uint2 xm = *reinterpret_cast<const uint2*>(&s_pack[b * 12u + 8u]);
        int32_t dg = dot_q4_bias_hi(r.w[k], hi, dot_q4_bias_lo(r.w[k], lo));
        dg -= 8 * static_cast<int32_t>(xm.y);
        acc = fmaf(h2f(r.m[k]) * __uint_as_float(xm.x), static_cast<float>(dg), acc);
    }
    return sum32(acc);
}
}  // namespace

extern "C" __global__ __launch_bounds__(1024, 1) __attribute__((amdgpu_num_vgpr(64)))
void vj_ds41_fitq_shared_gu_v2(const vjds41spec::SharedGuV2Args args) {
    using namespace vegajet::ds41k7;
    using namespace vegajet::ds41k7::dev;
    const auto& a = args.base;
    const uint32_t tid = threadIdx.x;
    if (a.dim != 5120u || a.inter != 768u || !(a.swiglu_limit > 0.0f) ||
        !a.x || !a.sh_gate_img || !a.sh_up_img || !a.eaq || !a.eas || !a.easum ||
        args.reserved != 0ull || gridDim.x != 24u) {
        if (tid == 0u) mark_status(a.status);
        vegajet::bar0::drain_own_stores();
        return;
    }
    __shared__ SharedGuV2Lds sm;
    uint32_t* s_pack = sm.pack;
    const uint32_t lane32 = tid & 31u, hw = tid >> 5, oblk = blockIdx.x;
    const uint32_t up = __builtin_amdgcn_readfirstlane(tid >> 9);
    const uint32_t r0 = (hw & 15u) * 2u;
    uint32_t roff;
    asm("v_mul_u32_u24 %0, %1, %2" : "=v"(roff) : "v"(oblk * 32u + r0), "s"(a.w4_stride));
    const __amdgpu_buffer_rsrc_t rs = make_srd(up ? a.sh_up_img : a.sh_gate_img);

    GPtr<const float> xp = gptr<const float>(a.x);
    float v[5];
#pragma unroll
    for (uint32_t k = 0; k < 5u; ++k) v[k] = xp[tid + k * 1024u];
    SguRow row0;
    sgu_issue(row0, rs, roff, lane32);
    asm volatile("" :: "v"(v[0]), "v"(v[1]), "v"(v[2]), "v"(v[3]), "v"(v[4]));
    uint8_t* spb = reinterpret_cast<uint8_t*>(s_pack);
    const uint32_t perm = k7_perm_nibble(lane32);
#pragma unroll
    for (uint32_t k = 0; k < 5u; ++k) {
        const float mx = max32(fabsf(v[k]));
        const int32_t code = k7_q8_round(v[k], k7_q8_inv(mx));
        const int32_t isum = sum32_i32(code);
        const uint32_t off = (hw + k * 32u) * 48u;
        spb[off + perm] = static_cast<uint8_t>(code);
        if (lane32 == 0u) {
            s_pack[(off >> 2) + 8u] = __float_as_uint(k7_q8_scale(mx));
            s_pack[(off >> 2) + 9u] = static_cast<uint32_t>(isum);
        }
    }
    sgu_hold(row0);
    __syncthreads();
    const float g0 = sgu_dot(row0, s_pack, lane32);
    SguRow row1;
    sgu_issue(row1, rs, roff + a.w4_stride, lane32);
    sgu_hold(row1);
    const float g1 = sgu_dot(row1, s_pack, lane32);
    if (lane32 == 0u) {
        sm.gu[up * 32u + r0] = g0;
        sm.gu[up * 32u + r0 + 1u] = g1;
    }
    __syncthreads();
    if (tid < 32u) {
        const float y = k7_swiglu(sm.gu[tid], sm.gu[32u + tid], a.swiglu_limit);
        const float mx = max32(fabsf(y));
        const float scale = k7_q8_scale(mx);
        const int32_t code = k7_q8_round(y, k7_q8_inv(mx));
        const int32_t isum = sum32_i32(code);
        gptr<int8_t>(a.eaq)[6ull * 768ull + oblk * 32u + k7_perm_nibble(tid)] = static_cast<int8_t>(code);
        if (tid == 0u) {
            const uint64_t oi = 6ull * 24ull + oblk;
            gptr<float>(a.eas)[oi] = scale;
            gptr<int32_t>(a.easum)[oi] = isum;
        }
    }
    vegajet::bar0::drain_own_stores();
}
#endif
