// SPDX-License-Identifier: AGPL-3.0-only
#include "ops/op_desc.hpp"

namespace vegajet::ops {

namespace {
struct OpNames { const char* name; const char* symbol; };
constexpr OpNames kOps[static_cast<size_t>(OpKind::Count)] = {
    {"embed", "vj_embed_gather"},
    {"rms_norm", "vj_rms_norm_residual"},
    {"gemv_q8_dp4a", "vj_gemv_q8_dp4a"},
    {"gemv_q4_dot8", "vj_gemv_q4_dot8"},
    {"gemv_iq_packed", "vj_gemv_iq_packed"},
    {"gemm_prefill", "vj_gemm_prefill"},
    {"rope_yarn", "vj_rope_yarn"},
    {"kv_append", "vj_kv_append_paged"},
    {"flash_decode_w64", "vj_flash_decode_wave64"},
    {"flash_prefill", "vj_flash_prefill"},
    {"gdn_conv1d", "vj_gdn_conv1d"},
    {"gdn_chunk_wy", "vj_gdn_chunk_wy"},
    {"gdn_recurrent_step", "vj_gdn_recurrent_step"},
    {"ssm_checkpoint", "vj_ssm_checkpoint"},
    {"moe_router_topk", "vj_moe_router_topk"},
    {"moe_fused_experts", "vj_moe_fused_experts"},
    {"swiglu", "vj_swiglu"},
    {"all_reduce", "vj_all_reduce"},
    {"lm_head", "vj_lm_head"},
    {"draft_verify", "vj_draft_verify"},
    {"gemv_q2_dot8", "vj_sub4_q2_gemv"},
    {"gemv_q3_dot8", "vj_sub4_q3_gemv"},
    {"hca_compress", "vj_hca_compress"},
    {"flash_latent", "vj_flash_latent"},
    {"hc_mix", "vj_hc_mix"},
    {"multimax_head", "vj_multimax_head"},
};
// A row missing from kOps would value-initialise to {nullptr, nullptr} and hand a null name to callers.
constexpr bool all_rows_named() {
    for (const auto& o : kOps)
        if (o.name == nullptr || o.symbol == nullptr) return false;
    return true;
}
static_assert(all_rows_named(), "every OpKind needs a kOps row (name and kernel symbol)");
} // namespace

const char* op_name(OpKind k) {
    const auto i = static_cast<size_t>(k);
    return i < static_cast<size_t>(OpKind::Count) ? kOps[i].name : "invalid";
}

const char* kernel_symbol(OpKind k) {
    const auto i = static_cast<size_t>(k);
    return i < static_cast<size_t>(OpKind::Count) ? kOps[i].symbol : "";
}

} // namespace vegajet::ops
