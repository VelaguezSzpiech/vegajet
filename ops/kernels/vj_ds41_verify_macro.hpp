// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vj_ds41_verify_router_onepass.hpp"
#include "vj_ds41_verify_attn_abi.hpp"
#include "vj_ds41_verify_m12.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"

namespace vjmacro {
inline constexpr const char* select = "vj_verify_macro_select";
inline constexpr const char* chain = "vj_verify_macro_chain";
inline constexpr const char *ar = "vj_verify_macro_ar", *router = "vj_verify_macro_router",
                            *attn = "vj_verify_macro_attn", *reduce = "vj_verify_macro_reduce";
inline constexpr const char* router_pipe = "vj_verify_macro_router_pipe";
inline constexpr const char* router_m1 = "vj_verify_macro_router_m1";
inline constexpr const char* router_v2 = "vj_verify_macro_router_v2";
inline constexpr const char *moe_prep = "vj_ds41_verify_moe_prep_fused", *moe_pre6 = "vj_ds41_verify_moe_prep_pre6";
inline constexpr const char *moe_prep12 = "vj_ds41_verify_moe_prep_fused12", *moe_pre12 = "vj_ds41_verify_moe_prep_pre12";
inline constexpr const char* hc_router = "vj_verify_macro_hc_router6";
// VJ_DS41_MLA_DECODE_FUSED=1: fused flash-latent MLA decode (attention + split
// merge + WoA Q8 emission) replacing the stock short attn or splitkv+reduce pair.
inline constexpr const char *mla_fused_short = "vj_ds41_verify_mla_fused_short",
                            *mla_fused_long = "vj_ds41_verify_mla_fused_long";
inline constexpr const char* mla_fused_objects[] = {"vj_ds41_verify_mla_fused_short.hsaco",
                                                     "vj_ds41_verify_mla_fused_long.hsaco"};
// Arrival counters live at os + partial_bytes(M); host allocates/zeroes this tail.
inline constexpr uint64_t mla_fused_counter_bytes = 3072;
// Benchmark-only negative control; never load the redundant-quant GEMVs in the engine.
inline constexpr const char* dense[] = {"vj_verify_macro_w4a4", "vj_verify_macro_q8", "vj_verify_macro_w4a8"};
inline constexpr const char* objects[] = {"vj_ds41_verify_macro_ar.hsaco",    "vj_ds41_verify_macro_router.hsaco",
                                          "vj_ds41_verify_macro_attn.hsaco",  "vj_ds41_verify_macro_reduce.hsaco",
                                          "vj_ds41_verify_macro_chain.hsaco", "vj_ds41_verify_macro_select.hsaco"};
// Task zero is the projection, the rest are independent KV/index tasks.
struct Chain {
    vjds41spec::RopeMultiArgs rope;
    uint64_t ring, undo;
    uint32_t pos, kv, stride[5], M;
    uint64_t w, ws, x, xs;
    uint32_t cols, x_stride, scale_stride, reserved;
};
static_assert(sizeof(Chain) == 272 && offsetof(Chain, pos) == offsetof(vjds41spec::RopeRingFusedArgs, start_pos));
struct Router {
    vjds41verifyonepass::Args route;
    uint64_t scratch, reserved;
};
struct WoA {
    uint64_t scratch;
    uint32_t first_head, heads_per_group, groups, reserved;
};
template <class Base> struct Attention {
    Base base; // preserve the position patch offset
    WoA woa;
};
using Short = Attention<vjds41verifyattn::CsaAttnMArgs>;
using Long = Attention<vjds41verifyattn::CsaSplitKvMArgs>;
static_assert(sizeof(Router) == 112 && sizeof(Short) == 192 && sizeof(Long) == 208);
// VJ_DS41_VERIFY_MACRO_FUSED=1: fused Attn->FFN HC boundary (pmc_hc6) + router Top-6 +
// GU activation prep. hc is the exact 152 B CombinedArgs image of the consumed PMC HC packet.
struct alignas(16) HcRouter {
    Router route;
    vjds41split::CombinedArgs hc;
};
static_assert(sizeof(HcRouter) == 272 && offsetof(HcRouter, hc) == 112);
// One router CTA is 256 threads (4 waves): each wave owns one expert row over all tokens.
// The fused kernel adds the 24-row x 3-token HC dot blocks (+1 x2 block per token group).
inline constexpr uint32_t router_v2_wgs(uint32_t n_experts, uint32_t M) {
    return n_experts && M ? (n_experts * M + 3u) / 4u : 0u;
}
inline constexpr uint32_t hc_router_blocks(uint32_t n_experts, uint32_t M) {
    return (n_experts + 3u) / 4u + 25u * ((M + 2u) / 3u);
}
#if defined(__HIPCC__)
__host__ __device__
#endif
constexpr unsigned woa_offset(WoA w, unsigned head, unsigned M, unsigned token, unsigned b) {
    const unsigned h = head - w.first_head;
    return ((h / w.heads_per_group * M + token) * w.heads_per_group + h % w.heads_per_group) * 16 + b;
}
} // namespace vjmacro
