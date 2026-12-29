// The three kernels of a hyper connection site as they were until 2026-12-25 (commit a4884478, module 6ca4e520): the last group reads its 48 partial sums one at a time.
// Same sums in the same order as vj_hy41_prefill_attn.hip, so the same bits. Under names of their own, as the old arm beside the new sites in one load.
#define VJ_ATTN_LIB
#include "vj_hy41_prefill_attn.hip"
#ifndef VJ_EMU
VJ_FI void vj_spar_part_join_v1(const VjHy41PreSiteParArgs& a) {
    if (threadIdx.x >= 32) return;
    const uint32_t G = blockIdx.y, t = threadIdx.x;
    const uint64_t base = vj_spar_grp(a, G);
    float s = 0.f;
    for (uint32_t c = 0; c < a.chunks; ++c) s += vj_ld<float>(base + ((uint64_t)c * 32 + t) * 4);
    vj_st<float>(base + ((uint64_t)a.chunks * 32 + t) * 4, vj_rinv(s / 3072.f + 1e-5f));
}
VJ_FI void vj_spar_mix_join_v1(const VjHy41PreSiteParArgs& a) {
    if (!a.mixes || threadIdx.x >= 32) return;
    const uint32_t G = blockIdx.y, t = threadIdx.x;
    const uint64_t gbase = vj_spar_grp(a, G);
    const uint64_t mbase = gbase + (uint64_t)(a.chunks + 1u) * 128ull;
    const uint64_t pbase = gbase + (uint64_t)(10u * a.chunks + 1u) * 128ull;
    float ss = 0.f;
    for (uint32_t c = 0; c < a.chunks; ++c) ss += vj_ld<float>(mbase + (((uint64_t)8 * a.chunks + c) * 32 + t) * 4);
    const float inv = vj_rinv(ss / 12288.f + 1e-5f);
    const float sc0 = vj_ld<float>(a.scale);
    for (uint32_t k = 0; k < 4; ++k) {
        float mk = 0.f;
        for (uint32_t c = 0; c < a.chunks; ++c) mk += vj_ld<float>(mbase + (((uint64_t)k * a.chunks + c) * 32 + t) * 4);
        vj_st<float>(pbase + ((uint64_t)k * 32 + t) * 4, vj_sigm(mk * inv * sc0 + vj_ld<float>(a.base + 4 * k)) + 1e-6f);
    }
    if (a.mixes == 8) {
        const float sc1 = vj_ld<float>(a.scale + 4);
        for (uint32_t k = 0; k < 4; ++k) {
            float mk = 0.f;
            for (uint32_t c = 0; c < a.chunks; ++c) mk += vj_ld<float>(mbase + (((uint64_t)(4 + k) * a.chunks + c) * 32 + t) * 4);
            vj_st<float>(a.post + ((uint64_t)G * 128 + k * 32 + t) * 4, vj_sigm(mk * inv * sc1 + vj_ld<float>(a.base + 16 + 4 * k)) * 2.f + 1e-6f);
        }
    }
}
VJ_FI void vj_spar_out_join_v1(const VjHy41PreSiteParArgs& a) {
    if (threadIdx.x >= 32) return;
    const uint32_t G = blockIdx.y, t = threadIdx.x;
    const uint64_t obase = vj_spar_grp(a, G) + (uint64_t)(10u * a.chunks + 5u) * 128ull;
    float s = 0.f;
    for (uint32_t c = 0; c < a.chunks; ++c) s += vj_ld<float>(obase + ((uint64_t)c * 32 + t) * 4);
    vj_st<float>(obase + ((uint64_t)a.chunks * 32 + t) * 4, vj_rinv(s / 3072.f + 1e-5f));
}
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_site_part_v1(VjHy41PreSiteParArgs a) {
    vj_spar_part_body(a); __syncthreads(); vj_spar_part_store(a);
    if (threadIdx.x >= 64) return;
    auto* cnt = (__attribute__((address_space(1))) uint32_t*)a.count + blockIdx.y * 3u;
    uint32_t n = 0;
    if (threadIdx.x == 0) n = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    n = __builtin_amdgcn_readfirstlane(n); if (n != a.chunks) return;
    vj_spar_part_join_v1(a);
    if (threadIdx.x == 0) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_site_mix_v1(VjHy41PreSiteParArgs a) {
    vj_spar_mix_body(a);
    if (!a.mixes) return;
    __syncthreads(); vj_spar_mix_store(a);
    if (threadIdx.x >= 64) return;
    auto* cnt = (__attribute__((address_space(1))) uint32_t*)a.count + blockIdx.y * 3u + 1u;
    uint32_t n = 0;
    if (threadIdx.x == 0) n = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    n = __builtin_amdgcn_readfirstlane(n); if (n != a.chunks) return;
    vj_spar_mix_join_v1(a);
    if (threadIdx.x == 0) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
extern "C" __global__ VJ_WG(256) void vj_hy41_pre_site_out_v1(VjHy41PreSiteParArgs a) {
    vj_spar_out_body(a); __syncthreads(); vj_spar_out_store(a);
    if (threadIdx.x >= 64) return;
    auto* cnt = (__attribute__((address_space(1))) uint32_t*)a.count + blockIdx.y * 3u + 2u;
    uint32_t n = 0;
    if (threadIdx.x == 0) n = __hip_atomic_fetch_add(cnt, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
    n = __builtin_amdgcn_readfirstlane(n); if (n != a.chunks) return;
    vj_spar_out_join_v1(a);
    if (threadIdx.x == 0) __hip_atomic_store(cnt, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
}
#endif
