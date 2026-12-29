// Expert tiles of 16 tokens for the batched prefill (switch --tiles16, off by default). Own module: the audited expert and moe modules keep their bytes.
// plan v3 puts the tiles of 8 of an expert in pairs in front, count word 4 = number of pairs; _v8_t16 reads a pair, _v8_t8 the tiles behind the pairs.
#define VJ_EXPERT_LIB
#define VJ_MOE_LIB
#include "vj_hy41_prefill_expert.hip"
#undef VJ_FI
#undef VJ_WG
#include "vj_hy41_prefill_moe.hip"
// sums over the experts: pairs, tiles of 4, 2, 1, single tiles of 8. upto: with this expert, all: over every expert
VJ_FI void vj_plan_v3_own(const uint32_t* pc, uint32_t* own) { own[0] = pc[0] >> 1; own[1] = pc[1]; own[2] = pc[2]; own[3] = pc[3]; own[4] = pc[0] & 1u; }
VJ_FI uint32_t vj_plan_v3_first(const uint32_t* own, const uint32_t* upto, uint32_t pairs, uint32_t* first) {
    first[0] = 2u * (upto[0] - own[0]);
#pragma unroll
    for (int c = 1; c < 4; ++c) first[c] = upto[c] - own[c];
    return 2u * pairs + upto[4] - own[4];
}
VJ_FI void vj_plan_v3_counts(const VjHy41MoeArgs& a, const uint32_t* all) {      // more tiles than room cannot happen: class4_cap counts all 16 experts of every token
    const uint32_t tiles = 2u * all[0] + all[4];
    vj_st<uint32_t>(a.count, tiles < a.cap[0] ? tiles : a.cap[0]);
#pragma unroll
    for (int c = 1; c < 4; ++c) vj_st<uint32_t>(a.count + (uint64_t)c * 4u, all[c] < a.cap[c] ? all[c] : a.cap[c]);
    vj_st<uint32_t>(a.count + 16u, 2u * all[0] < a.cap[0] ? all[0] : a.cap[0] / 2u);
}
#ifndef VJ_EMU
#define VJ_UP16(N, F) extern "C" __global__ VJ_WG256 void vj_hy41_pre_up_##N##_v8_t16(VjHy41ExpertArgs a) { vj_up_t16<F>(a); }
#define VJ_DN16(N, F) extern "C" __global__ VJ_WG256 void vj_hy41_pre_down_##N##_v8_t16(VjHy41ExpertArgs a) { vj_dn_t16<F>(a); }
#define VJ_UP8R(N, F) extern "C" __global__ VJ_WG256 void vj_hy41_pre_up_##N##_v8_t8(VjHy41ExpertArgs a) { vj_up_persist_v7<F, 8, true>(a); }
#define VJ_DN8R(N, F) extern "C" __global__ VJ_WG256 void vj_hy41_pre_down_##N##_v8_t8(VjHy41ExpertArgs a) { vj_dn_persist_v7<F, 8, true>(a); }
extern "C" __global__ VJ_WG256 void vj_hy41_pre_up_iq4xs_v8_t8(VjHy41ExpertArgs a) { vj_up_iq4_v7_body<8, true>(a); }
extern "C" __global__ VJ_WG256 void vj_hy41_pre_down_iq4xs_v8_t8(VjHy41ExpertArgs a) { vj_dn_iq4_v7_body<8, true>(a); }
VJ_UP16(iq4xs, kF_IQ4XS) VJ_UP16(iq3s, kF_IQ3S) VJ_UP16(iq3xxs, kF_IQ3XXS) VJ_UP16(iq2s, kF_IQ2S) VJ_UP16(iq2xxs, kF_IQ2XXS)
VJ_DN16(iq4xs, kF_IQ4XS) VJ_DN16(iq3s, kF_IQ3S) VJ_DN16(iq3xxs, kF_IQ3XXS)
VJ_UP8R(iq3s, kF_IQ3S) VJ_UP8R(iq3xxs, kF_IQ3XXS) VJ_UP8R(iq2s, kF_IQ2S) VJ_UP8R(iq2xxs, kF_IQ2XXS)
VJ_DN8R(iq3s, kF_IQ3S) VJ_DN8R(iq3xxs, kF_IQ3XXS)
extern "C" __global__ VJ_WG(512) void vj_hy41_pre_plan_v3(VjHy41MoeArgs a) {
    __shared__ uint32_t s[2][kPreE][5];           // pairs, tiles of 4, 2, 1, single tiles of 8
    const uint32_t e = threadIdx.x;
    uint32_t n = 0, pc[4];
    vj_plan_v2_count(a, e, n, pc);
    uint32_t own[5]; vj_plan_v3_own(pc, own);
#pragma unroll
    for (int c = 0; c < 5; ++c) s[0][e][c] = own[c];
    __syncthreads();
    uint32_t cur = 0;
    for (uint32_t h = 1; h < kPreE; h *= 2, cur ^= 1) {
#pragma unroll
        for (int c = 0; c < 5; ++c) s[cur ^ 1][e][c] = s[cur][e][c] + (e >= h ? s[cur][e - h][c] : 0u);
        __syncthreads();
    }
    uint32_t first[4], upto[5], all[5];
#pragma unroll
    for (int c = 0; c < 5; ++c) { upto[c] = s[cur][e][c]; all[c] = s[cur][kPreE - 1][c]; }
    const uint32_t single = vj_plan_v3_first(own, upto, all[0], first);
    if (e == 0) vj_plan_v3_counts(a, all);
    vj_plan_v2_write<true>(a, e, n, pc, first, single);
}
#endif
