// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_layer_program.hpp"
#include "core/vm_lower_bailingmoe3.hpp"
#include "core/vm_lower_hy4.hpp"
#include "core/vm_lower_qwen4exp.hpp"

#include <algorithm>
#include <cstring>
#include <map>

namespace vegajet::vmplan {

using vm::Opcode;

const char* kernel_name(Kernel k) {
    switch (k) {
        case Kernel::Attn: return "vj_vm_attn_block";
        case Kernel::Ffn: return "vj_vm_ffn_block";
        case Kernel::Aux: return "vj_vm_aux_block";
        case Kernel::Gdn: return "vj_vm_gdn_block";
        case Kernel::Mla: return "vj_vm_mla_block";
        case Kernel::Qsa: return "vj_vm_qsa_block";
        case Kernel::Index: return "vj_vm_index_block";
        case Kernel::FfnIq: return "vj_vm_ffn_iq_block";
        case Kernel::Engram: return "vj_vm_engram_block";
        case Kernel::MoeIq: return "vj_vm_moe_iq";
        case Kernel::MlaLat: return "vj_vm_lat_block";
        case Kernel::Kda: return "vj_kda_recur_chunk_kernel";
        case Kernel::LingRouter: return "vj_ling_group_router_top8_kernel";
        case Kernel::LingKq: return "vj_ling_kq";
        case Kernel::LingKdaPre: return "vj_ling_kda_pre_q8";
        case Kernel::LingKdaPost: return "vj_ling_kda_post_q8";
        case Kernel::LingKdaRecurPost: return "vj_ling_kda_recur_post_q8";
        case Kernel::LingKdaFull: return "vj_ling_kda_full_q8";
        case Kernel::LingFfnPre: return "vj_ling_ffn_pre_q8";
        case Kernel::LingFfnPost: return "vj_ling_ffn_post_q8";
        case Kernel::LingMlaProj: return "vj_ling_mla_proj_w4";
        case Kernel::LingMlaPost: return "vj_ling_mla_post_w4";
        case Kernel::LingMlaLatent: return "vj_ling_mla_latent_w4";
        case Kernel::LingMlaOut: return "vj_ling_mla_out_w4";
        case Kernel::Ds41Aux: return "vj_ds41_hc";
        case Kernel::Ds41Router: return "vj_router_sqrtsf_topp";
        case Kernel::Ds41OLora: return "vj_mla_olora_wo_a";
        case Kernel::Ds41KvRing: return "vj_mla_kv_ring";
        case Kernel::Ds41Cand: return "vj_ds41_cand";
        case Kernel::Ds41Csa: return "vj_ds41_csa";
        case Kernel::Ds41CsaAttn: return "vj_ds41_csa_attn";
        case Kernel::Ds41Engram: return "vj_ds41_engram";
        case Kernel::Ds41K7: return "vj_ds41_k7_moe";
        case Kernel::Ds41Rms: return "vj_ds41_rms_quant";
        case Kernel::Ds41Head: return "vj_ds41_head";
    }
    return "?";
}

const std::vector<Opcode>& kernel_opcodes(Kernel k) {
    // Every block kernel built on VJ_VM_LOOP_BEGIN runs GridBarrier, ArResRmsQ8, the shared hc_op group (HcNorm,
    // HcActScale, HcReduce, HcPost, QuantizeF32, and RmsF32 = hc_norm with rows x cols, gamma per row offset) and ArTile;
    // the rest is the kernel's own switch.
    static const std::vector<Opcode> common = {vm::GridBarrier, vm::ArResRmsQ8, vm::HcNorm, vm::HcActScale,
                                               vm::HcReduce, vm::HcPost, vm::QuantizeF32, vm::ArTile, vm::RmsF32};
    const auto with = [](std::initializer_list<Opcode> own) {
        std::vector<Opcode> v = common;
        v.insert(v.end(), own.begin(), own.end());
        return v;
    };
    static const std::vector<Opcode> attn = with({vm::GemvQ8Dp4a, vm::GemvF32, vm::ReduceArgmax, vm::QkNormRopeKv,
                                                  vm::FlashDecodeGqa, vm::PagedKvStore, vm::GatedNorm});
    static const std::vector<Opcode> qsa = with({vm::GemvQ8Dp4a, vm::GemvF32, vm::ReduceArgmax, vm::QkNormRopeKv,
                                                 vm::FlashDecodeGqa, vm::PagedKvStore,
                                                 vm::GatedNorm, vm::IndexerScore, vm::IndexerTopK, vm::KPool});
    static const std::vector<Opcode> gdn = with({vm::GemvQ8Dp4a, vm::GdnConv, vm::GdnDelta, vm::GatedDelta, vm::GatedNorm,
                                                 vm::PleGate, vm::PleConv});
    static const std::vector<Opcode> mla = with({vm::GemvQ8Dp4a, vm::GemvQ4Dot8, vm::GemvQ4A8, vm::GemvF32, vm::QkNormRopeKv, vm::MlaAbsorb,
                                                 vm::LatentAttention, vm::PagedKvStore, vm::GatedNorm});
    static const std::vector<Opcode> index = with({vm::GemvQ8Dp4a, vm::GemvQ4Dot8, vm::QkNormRopeKv, vm::IndexerScore, vm::IndexerTopK, vm::KPool,
                                                   vm::KPoolGate});
    static const std::vector<Opcode> engram = with({vm::GemvQ8Dp4a, vm::GemvQ4A8, vm::EngramRows, vm::EngramGate, vm::EngramDelta});
    static const std::vector<Opcode> ffn = with({vm::GemvQ4A8, vm::GemvQ4Dot8, vm::GemvQ8Dp4a, vm::GemvQ3Dot8, vm::GemvQ2Dot8,
                                                 vm::GemvF32, vm::ResidualAddF32, vm::ActMulF32,
                                                 vm::MoeRouterTopK, vm::ActMulQ8, vm::MoeExpertCombine});
    static const std::vector<Opcode> ffn_iq = with({vm::GemvQ8Dp4a, vm::GemvF32, vm::GemvIqPacked, vm::ResidualAddF32,
                                                    vm::ActMulF32, vm::MoeRouterTopK, vm::ActMulQ8, vm::MoeExpertCombine});
    static const std::vector<Opcode> aux = {vm::RmsF32,      vm::ResidualAddF32,  vm::ActMulF32,    vm::ConvertF32ToF16,
                                            vm::QuantizeF32, vm::GemvF32,         vm::PagedKvStore, vm::MoeGateUpF32,
                                            vm::MoeDownF32,  vm::LatentAttention, vm::GatedDelta,   vm::MoeExpertCombine,
                                            vm::ReduceArgmax, vm::GridBarrier};
    static const std::vector<Opcode> moe_iq = {vm::GemvIqPacked, vm::ActMulF32, vm::GridBarrier};
    static const std::vector<Opcode> mla_lat = {vm::LatentAttention, vm::GridBarrier};
    // Standalone bailingmoe3 kernels (ops/kernels/vj_vm_kda.hip, vj_vm_group_router.hip, vj_ling_kq_moe.hip). Each
    // launch is exactly one dispatch, so the barrier between its phases is the kernel's own ordering:
    //   Kda       : the three causal convs (SiLU) + the KDA recurrence + the RMS * ssm_norm * sigmoid(g) output gate
    //   LingRouter: the group-limited sigmoid top-k router
    //   LingKq    : gate+up+SwiGLU (vj_ling_kq_gu_*), gate+up+SwiGLU+int8 requant (vj_ling_kq_gu_q8_*, declared as
    //               ActMulQ8), the int8 requant (vj_ling_kq_requant) or the down projection (vj_ling_kq_down_*) of the
    //               routed experts, kept in their in-place GGUF blocks
    static const std::vector<Opcode> kda = {vm::GdnConv, vm::KdaDelta, vm::GatedNorm, vm::GridBarrier};
    static const std::vector<Opcode> ling_router = {vm::MoeRouterTopK};
    static const std::vector<Opcode> ling_kq = {vm::GemvIqPacked, vm::ActMulF32, vm::ActMulQ8, vm::QuantizeF32,
                                                vm::GridBarrier};
    // Straight-line bailingmoe3 phases (ops/kernels/vj_ling_straight.hip). The ops below are the ones the rewritten
    // launch still *declares*: the engine binds them and the packer turns the bindings into the kernel's by-value
    // struct (core/vm_ling_dispatch.cpp). Everything a launch declares here runs inside its one dispatch, so the
    // GridBarrier that used to separate the phases is gone (a launch-level barrier orders the whole kernel).
    //   LingKdaPre : ArResRmsQ8 (fold + RMSNorm + Q8_1 in LDS) then the six KDA input projections
    //   LingKdaPost: the attn_output Q8_1 quant + GEMV, the inline BAR0 AllReduce and the residual add (declared as
    //                an ArTile on the partial plus a ResidualAddF32 onto the running residual)
    //   LingFfnPre : the fold (declared as a ResidualAddF32 onto the other residual row when it still has to happen),
    //                the FP32/BF16 router logits, the shared-expert gate / up and the Q8_1 pair (`fn, fs`) those
    //                routed-expert GEMVs read -- all from one LDS staging of the normalized vector
    //   LingFfnPost: the shared SwiGLU + Q8_1 (declared as ActMulQ8), the shared down projection, the routed combine
    //                and the inline BAR0 AllReduce (declared as an ArTile on the block output)
    static const std::vector<Opcode> ling_kda_pre = {vm::ArResRmsQ8, vm::GemvQ8Dp4a};
    static const std::vector<Opcode> ling_kda_post = {vm::QuantizeF32, vm::GemvQ8Dp4a, vm::ArTile, vm::ResidualAddF32};
    // LingKdaRecurPost: the recurrence (vj_kda_recur_chunk_kernel) + the post-projection phase in ONE dispatch with
    // an internal grid barrier, so its launch declares both op sets.
    static const std::vector<Opcode> ling_kda_recur_post = {vm::GdnConv, vm::KdaDelta, vm::GatedNorm, vm::GridBarrier,
                                                             vm::QuantizeF32, vm::GemvQ8Dp4a, vm::ArTile, vm::ResidualAddF32};
    // LingKdaFull: LingKdaPre + LingKdaRecurPost in ONE dispatch.
    static const std::vector<Opcode> ling_kda_full = {vm::ArResRmsQ8, vm::GemvQ8Dp4a, vm::GridBarrier, vm::GdnConv,
                                                      vm::KdaDelta, vm::GatedNorm, vm::QuantizeF32, vm::ArTile,
                                                      vm::ResidualAddF32};
    //                (+ VJ_LING_FUSE_ROUTER: the group-limited top-8 MoeRouterTopK, run by the last router work-group)
    //                (+ VJ_LING_FUSE_FFN_PRE_GU: the routed gate / up GemvIqPacked pair and its ActMulQ8, released by it)
    static const std::vector<Opcode> ling_ffn_pre = {vm::ArResRmsQ8, vm::GemvF32, vm::GemvQ8Dp4a, vm::QuantizeF32,
                                                     vm::ResidualAddF32, vm::MoeRouterTopK, vm::GemvIqPacked,
                                                     vm::ActMulQ8};
    //                (+ the folded routed down projection: GemvIqPacked, no standalone vj_ling_kq_down launch)
    static const std::vector<Opcode> ling_ffn_post = {vm::ActMulQ8, vm::GemvQ8Dp4a, vm::GemvIqPacked,
                                                      vm::MoeExpertCombine, vm::ArTile};
    // Opt-in W4 straight MLA phases (ops/kernels/vj_ling_mla_w4.hip, VJ_LING_W4_MLA_STRAIGHT=1): one standalone
    // dispatch per phase, declared ops are the original annotated ones (the packer reads the weight records).
    static const std::vector<Opcode> ling_mla_proj = with({vm::GemvQ8Dp4a, vm::ResidualAddF32});
    static const std::vector<Opcode> ling_mla_post = with({vm::QkNormRopeKv, vm::MlaAbsorb, vm::PagedKvStore});
    static const std::vector<Opcode> ling_mla_latent = with({vm::LatentAttention});
    static const std::vector<Opcode> ling_mla_out = with({vm::GemvQ8Dp4a, vm::GatedNorm});
    // DS41 standalone kernels: one dispatch per launch; the nominal opcode is the one the dispatch replaces.
    // The fused mHC launches carry the multi-phase pre chain (HcNorm | GemvF32 | HcActScale | HcReduce | RmsF32)
    // and the AR + hc_post pair (ArTile | HcPost) as nominal ops; their tags select the fused code objects.
    static const std::vector<Opcode> ds41_aux = {vm::DsparkLookup, vm::ReduceArgmax, vm::HcActScale, vm::HcReduce, vm::HcPost, vm::ConvertF32ToF16,
                                                 vm::HcNorm, vm::GemvF32, vm::RmsF32, vm::ArTile, vm::GridBarrier,
                                                 vm::QuantizeF32};
    // Standalone selection, raw logits, or a two-phase logits -> R3/K6 chain. The phase marker is not a GPU dispatch.
    static const std::vector<Opcode> ds41_router = {vm::MoeRouterTopK, vm::GemvF32, vm::GridBarrier};
    static const std::vector<Opcode> ds41_olora = {vm::GemvQ8Dp4a, vm::GemvQ4Dot8, vm::GemvQ4A8};
    static const std::vector<Opcode> ds41_kvring = {vm::PagedKvStore, vm::IndexerTopK};
    static const std::vector<Opcode> ds41_cand = {vm::IndexerTopK, vm::IndexerScore};
    // CSA / Engram standalone dispatches: the nominal opcode is a neutral carrier (never a legacy HY4 attention / Engram op);
    // Launch::tag picks the dispatch.
    static const std::vector<Opcode> ds41_csa = {vm::ConvertF32ToF16, vm::PagedKvStore, vm::GridBarrier};
    static const std::vector<Opcode> ds41_engram = {vm::HcPost};
    // k7 MoE: nominal carriers, one per tag -- k7_quant = QuantizeF32, k7_gu = ActMulQ8 (the SwiGLU producer), k7_down = ArTile (it owns the AllReduce)
    // plus the optional fused HcPost phase (VJ_DS41_K7_HC_POST=1, separated by a GridBarrier phase marker),
    // router_gemv = GemvF32 (the fused ffn_norm RMS + router GEMV, VJ_DS41_ROUTER_GEMV=1), router_fused =
    // [GemvF32 | MoeRouterTopK] (the single-pass norm + GEMV + Top-K, VJ_DS41_ROUTER_FUSED=1)
    static const std::vector<Opcode> ds41_k7 = {vm::QuantizeF32, vm::ActMulQ8, vm::ArTile, vm::HcPost, vm::GemvF32,
                                                 vm::MoeRouterTopK, vm::GridBarrier};
    // tiny standalone RmsF32 (+ optional QuantizeF32 of its fp32 output): nominal ops are the replaced VM ops.
    static const std::vector<Opcode> ds41_rms = {vm::RmsF32, vm::QuantizeF32, vm::GridBarrier};
    // fast straight LM head: nominal RmsF32 -> GemvQ8Dp4a output.weight -> ReduceArgmax in one standalone dispatch.
    static const std::vector<Opcode> ds41_head = {vm::RmsF32, vm::GemvQ8Dp4a, vm::ReduceArgmax, vm::GridBarrier};
    switch (k) {
        case Kernel::Attn: return attn;
        case Kernel::Ffn: return ffn;
        case Kernel::Aux: return aux;
        case Kernel::Gdn: return gdn;
        case Kernel::Mla: return mla;
        case Kernel::Qsa: return qsa;
        case Kernel::Index: return index;
        case Kernel::FfnIq: return ffn_iq;
        case Kernel::Engram: return engram;
        case Kernel::MoeIq: return moe_iq;
        case Kernel::MlaLat: return mla_lat;
        case Kernel::Kda: return kda;
        case Kernel::LingRouter: return ling_router;
        case Kernel::LingKq: return ling_kq;
        case Kernel::LingKdaPre: return ling_kda_pre;
        case Kernel::LingKdaPost: return ling_kda_post;
        case Kernel::LingKdaRecurPost: return ling_kda_recur_post;
        case Kernel::LingKdaFull: return ling_kda_full;
        case Kernel::LingFfnPre: return ling_ffn_pre;
        case Kernel::LingFfnPost: return ling_ffn_post;
        case Kernel::LingMlaProj: return ling_mla_proj;
        case Kernel::LingMlaPost: return ling_mla_post;
        case Kernel::LingMlaLatent: return ling_mla_latent;
        case Kernel::LingMlaOut: return ling_mla_out;
        case Kernel::Ds41Aux: return ds41_aux;
        case Kernel::Ds41Router: return ds41_router;
        case Kernel::Ds41OLora: return ds41_olora;
        case Kernel::Ds41KvRing: return ds41_kvring;
        case Kernel::Ds41Cand: return ds41_cand;
        case Kernel::Ds41Csa: return ds41_csa;
        case Kernel::Ds41CsaAttn: return ds41_csa;
        case Kernel::Ds41Engram: return ds41_engram;
        case Kernel::Ds41K7: return ds41_k7;
        case Kernel::Ds41Rms: return ds41_rms;
        case Kernel::Ds41Head: return ds41_head;
    }
    return aux;
}

bool kernel_runs(Kernel k, Opcode op, bool fused_attn_chain, bool fused_dual_qkv_rms, const char* tag) {
    // Only these opt-in fused launches carry projections in the CSA / RMS dispatches.
    if (fused_attn_chain && k == Kernel::Ds41Csa && op == vm::GemvQ4Dot8) return true;
    if (fused_dual_qkv_rms && k == Kernel::Ds41Rms && (op == vm::GemvQ8Dp4a || op == vm::GemvQ4A8)) return true;
    if (tag && std::strcmp(tag, "csa_index_tail") == 0 && k == Kernel::Ds41Csa) {
        return op == vm::ConvertF32ToF16 || op == vm::QuantizeF32 || op == vm::GemvQ8Dp4a ||
               op == vm::RmsF32 || op == vm::GridBarrier;
    }
    if (tag && std::strcmp(tag, "csa_index_front") == 0 && k == Kernel::Ds41OLora) {
        return op == vm::GemvQ8Dp4a || op == vm::GemvQ4Dot8 || op == vm::GridBarrier;
    }
    const auto& v = kernel_opcodes(k);
    return std::find(v.begin(), v.end(), op) != v.end();
}

bool flag_implemented(Kernel k, vm::Flag f) {
    switch (f) {
        // vj_ling_group_router_top8_kernel, or its fused copy in vj_ling_ffn_pre_q8 (VJ_LING_FUSE_ROUTER)
        case vm::GroupLimitedRouter: return k == Kernel::LingRouter || k == Kernel::LingFfnPre;
        case vm::GateRowBroadcast: return k == Kernel::Mla || k == Kernel::LingMlaOut;  // gated_norm<true>
        case vm::SiluClampPost:  // act_mul_q8 (vj_vm_ffn_block / vj_vm_ffn_iq_block), vj_ling_kq_gu_*, vj_ling_ffn_post_q8,
                                  // vj_ling_ffn_pre_gu_* (the routed experts' ActMulQ8)
            return k == Kernel::Ffn || k == Kernel::FfnIq || k == Kernel::LingKq || k == Kernel::LingFfnPost ||
                   k == Kernel::LingFfnPre;
        default: return true;
    }
}

const char* flag_label(vm::Flag f) {
    switch (f) {
        case vm::GroupLimitedRouter: return "GroupLimitedRouter";
        case vm::GateRowBroadcast: return "GateRowBroadcast";
        case vm::SiluClampPost: return "SiluClampPost";
        case vm::SigmoidRouter: return "SigmoidRouter";
        case vm::RouterNorm: return "RouterNorm";
        case vm::GateOnly: return "GateOnly";
        case vm::SwigluClamp: return "SwigluClamp";
        default: return "flag";
    }
}

uint32_t Launch::barriers() const {
    return static_cast<uint32_t>(std::count(ops.begin(), ops.end(), vm::GridBarrier));
}

std::string TokenPlan::summary() const {
    std::string s = std::to_string(dispatches()) + " launches for " + std::to_string(n_layers) + " layers (" +
                    (within_budget() ? "within" : "over") + " the 2.5 x n_layers budget)";
    if (missing.empty()) return s + "; every op has an opcode";
    s += "; missing:";
    for (const auto& m : missing)
        s += " [" + m.capability + (m.layers.empty() ? "" : " on " + std::to_string(m.layers.size()) + " layer(s)") + "]";
    return s;
}

namespace {

// Phases of one launch: ops within a phase are independent; a GridBarrier separates phases.
struct Builder {
    Launch l;
    explicit Builder(Kernel k, int32_t layer) { l.kernel = k; l.layer = layer; }
    void phase(std::initializer_list<Opcode> ops, std::initializer_list<std::string> roles = {},
               std::initializer_list<std::string> io = {}, std::initializer_list<ActivationLayout> layouts = {}) {
        if (!l.ops.empty()) {
            l.ops.push_back(vm::GridBarrier);
            l.roles.emplace_back();
            l.io.emplace_back();
            l.activation_layout.push_back(ActivationLayout::Unknown);
        }
        auto r = roles.begin();
        auto f = io.begin();
        auto x = layouts.begin();
        for (Opcode op : ops) {
            l.ops.push_back(op);
            l.roles.emplace_back(r != roles.end() ? *r++ : "");
            l.io.emplace_back(f != io.end() ? *f++ : "");
            l.activation_layout.push_back(x != layouts.end() ? *x++ : ActivationLayout::Unknown);
        }
    }
};

const char* opcode_label(Opcode op) {
    switch (op) {
        case vm::GemvQ3Dot8: return "GemvQ3Dot8";
        case vm::GemvQ2Dot8: return "GemvQ2Dot8";
        case vm::GemvQ4Dot8: return "GemvQ4Dot8";
        case vm::GemvQ4A8: return "GemvQ4A8";
        case vm::GemvQ8Dp4a: return "GemvQ8Dp4a";
        case vm::GemvIqPacked: return "GemvIqPacked";
        case vm::ArTile: return "ArTile";
        case vm::KPoolGate: return "KPoolGate";
        case vm::DsparkLookup: return "DsparkLookup";
        case vm::EngramRows: return "EngramRows";
        case vm::EngramGate: return "EngramGate";
        case vm::EngramDelta: return "EngramDelta";
        default: return "opcode";
    }
}

Opcode expert_gemv(quant::NativeFormat f) {
    switch (f) {
        case quant::NativeFormat::VJ_Q4_DOT8: return vm::GemvQ4Dot8;
        case quant::NativeFormat::VJ_Q4_A8: return vm::GemvQ4A8;
        case quant::NativeFormat::VJ_Q8_DP4A: return vm::GemvQ8Dp4a;
        case quant::NativeFormat::VJ_Q3_DOT8: return vm::GemvQ3Dot8;
        case quant::NativeFormat::VJ_Q2_DOT8: return vm::GemvQ2Dot8;
        case quant::NativeFormat::VJ_IQ_PACKED: return vm::GemvIqPacked;
    }
    return Opcode(0);
}

bool has_tensor(const blueprint::Description& d, const std::string& needle) {
    return std::any_of(d.tensors.begin(), d.tensors.end(),
                       [&](const blueprint::TensorSpec& t) { return t.name.find(needle) != std::string::npos; });
}

// Hyper-connection pre-mix: gated (a low-rank gate, hc_rank > 0; reference qwen4exp build_hc_mix) or independent
// (iHC, no low rank; reference hy_v4 build_hc_pre).
void hc_pre(Builder& b, const blueprint::Description& d, const std::string& site) {
    // site "attn" / "ffn": blk.L.hc_<site>_*; "output": the global output_hc_*
    const std::string h = site == "output" ? "/output_hc_" : "hc_" + site + "_";
    if (d.dims.hc_streams <= 1) return;
    if (d.dims.hc_rank) {
        b.phase({vm::HcNorm});
        b.phase({vm::QuantizeF32});
        b.phase({vm::GemvQ8Dp4a, vm::GemvQ8Dp4a}, {h + "down.weight|" + h + "down_inject.weight", h + "inject.weight?"});  // W_down -> low rank; W_inject -> hc
        b.phase({vm::HcActScale});
        b.phase({vm::QuantizeF32});
        b.phase({vm::GemvQ8Dp4a}, {h + "up.weight"});  // W_up -> gate
        b.phase({vm::HcReduce});
    } else {
        b.phase({vm::HcNorm});  // HcFlat
        b.phase({vm::QuantizeF32});
        b.phase({vm::GemvQ8Dp4a}, {h + "fn.weight"});  // W_fn -> 2 hc mixes
        b.phase({vm::HcReduce});
    }
}
void hc_post(Builder& b, const blueprint::Description& d) {
    if (d.dims.hc_streams > 1) b.phase({vm::HcPost});
}

}  // namespace

TokenPlan build_token_plan(const blueprint::Description& d, quant::NativeFormat expert_fmt, uint32_t tp_ranks) {
    // the gated hyper-connection family (qwen4exp: Qwen4-35B-A3B, Qwen3.8-Flash-Next) has its own annotated lowering
    if (is_qwen4exp_family(d)) return lower_qwen4exp(d, expert_fmt, tp_ranks);
    // the independent hyper-connection MLA family (hy_v4_flash) likewise (core/vm_lower_hy4.hpp)
    if (is_ihc_mla_family(d)) return lower_hy4(d, expert_fmt, tp_ranks);
    // the KDA + MLA hybrid (bailingmoe3: Ling-3.2) likewise (core/vm_lower_bailingmoe3.hpp)
    if (is_kda_mla_family(d)) return lower_bailingmoe3(d, expert_fmt, tp_ranks);
    TokenPlan p;
    p.n_layers = d.dims.n_layers;
    std::map<std::string, std::vector<uint32_t>> gaps;
    std::vector<std::string> gap_order;
    const auto need = [&](const std::string& cap, int32_t layer) {
        if (!gaps.count(cap)) gap_order.push_back(cap);
        auto& v = gaps[cap];
        if (layer >= 0 && (v.empty() || v.back() != static_cast<uint32_t>(layer))) v.push_back(static_cast<uint32_t>(layer));
    };
    const auto check_ops = [&](const Launch& l) {
        for (size_t i = 0; i < l.ops.size(); ++i) {
            const Opcode op = l.ops[i];
            if (!kernel_runs(l.kernel, op))
                need(std::string(kernel_name(l.kernel)) + " has no " + opcode_label(op) + " (VM opcode " +
                         std::to_string(op) + ")",
                     l.layer);
            if (is_gemv_op(op) && (i >= l.roles.size() || l.roles[i].empty()))
                need("a projection without a canonical tensor role (never bound by file order)", l.layer);
        }
    };
    // Table injection: the qwen4exp PLE form (ple_key / ple_value / ple_conv1d; reference build_ple) is implemented.
    // An Engram table without that structure has no reference graph on disk, so it is reported, not guessed.
    const bool ple_form = has_tensor(d, ".ple_key.") && has_tensor(d, ".ple_conv1d.");

    // embedding: the host writes the token's embedding row into $x and zeros into $res before the first launch
    // (core/vm_dataflow.hpp host_writes); no device op.
    // per layer: qwen4exp carries attn_gate on its GDN layers only (its GQA layers pack the gate into attn_q)
    const auto layer_gate = [&d](uint32_t L) { return has_tensor(d, "blk." + std::to_string(L) + ".attn_gate."); };
    const bool shexp = has_tensor(d, ".ffn_up_shexp.");
    // the annotated dataflow is the plain pre-norm block: hyper-connection streams and sandwich (post-) norms
    // change the residual path, so those families stay unannotated until modelled
    const bool plain = d.dims.hc_streams <= 1 && !has_tensor(d, ".post_ffw_norm.") && !has_tensor(d, ".post_attention_norm.");
    const auto P = [plain](const char* s) { return plain ? std::string(s) : std::string(); };
    const Opcode eg = expert_gemv(expert_fmt);
    for (uint32_t L = 0; L < d.dims.n_layers; ++L) {
        const int32_t li = static_cast<int32_t>(L);
        const bool table = std::find(d.table_layers.begin(), d.table_layers.end(), L) != d.table_layers.end();
        const bool sparse = !d.sparse_indexer.empty() && d.sparse_indexer[L];
        // ---- Block A: token mixer, one kernel per mixer family
        const blueprint::Mixer mx = d.mixer[L];
        const bool mla_sparse = mx == blueprint::Mixer::Mla && sparse && !d.dims.idx_kpool;
        if (mla_sparse) {  // the indexer selection runs as its own launch ahead of the MLA launch
            Builder ix(Kernel::Index, li);
            ix.phase({vm::GemvQ8Dp4a}, {"indexer.attn_k.weight|indexer.k_proj.weight"});
            ix.phase({vm::IndexerScore});
            ix.phase({vm::IndexerTopK});
            check_ops(ix.l);
            p.launches.push_back(ix.l);
        }
        // HY4 Engram (hy-v4-flash.cpp build_engram): written into the streams before the attention pre-mix reads
        // them, as its own launch; the rows are gathered on the host from the engram hash.
        if (table && !ple_form) {
            if (!d.engram.present()) {
                need("Engram n-gram injection needs the hash metadata (engram.token_map, ple.layer_multipliers)", li);
            } else {
                Builder eg(Kernel::Engram, li);
                eg.phase({vm::EngramRows});   // rms(row) * lookup_norm * valid
                eg.phase({vm::QuantizeF32});
                eg.phase({vm::GemvQ8Dp4a}, {"engram_kv.weight"});   // engram_kv (+ engram_kv_b inside the gate / delta)
                eg.phase({vm::EngramGate});   // per-stream copysign gate, any
                eg.phase({vm::EngramDelta});  // streams += any * rms(value) * pre_gamma * (gate + hc_scale)
                check_ops(eg.l);
                p.launches.push_back(eg.l);
            }
        }
        // HY4 gated-softmax kpool indexer (hy-v4-flash.cpp build_pool_select) as its own launch ahead of the MLA one.
        if (mx == blueprint::Mixer::Mla && sparse && d.dims.idx_kpool) {
            Builder ix(Kernel::Index, li);
            hc_pre(ix, d, "attn");                     // the indexer reads the pre-mixed stream
            ix.phase({vm::ArResRmsQ8});        // attn_norm
            ix.phase({vm::GemvQ8Dp4a, vm::GemvQ8Dp4a, vm::GemvQ8Dp4a},
                     {"attn_q_a.weight", "indexer.attn_k.weight", "indexer.proj.weight"});
            ix.phase({vm::HcNorm});            // q_a_norm (q lora residual), indexer.k_norm
            ix.phase({vm::QuantizeF32});
            ix.phase({vm::GemvQ8Dp4a, vm::GemvQ8Dp4a, vm::GemvQ8Dp4a},
                     {"indexer.attn_q_b.weight", "indexer_compressor_value.weight", "indexer_compressor_gate.weight"});
            ix.phase({vm::QkNormRopeKv});      // SkipRms: indexer q partial RoPE
            ix.phase({vm::KPoolGate});         // the pool this token completes (softmax(gate + ape) . value)
            ix.phase({vm::QkNormRopeKv});      // compressor norm + partial RoPE at the pool's first position
            ix.phase({vm::IndexerScore});
            ix.phase({vm::IndexerTopK});       // keep = min(n_pool, top_k / kpool - select_tail), own pool = tail
            check_ops(ix.l);
            p.launches.push_back(ix.l);
        }
        const Kernel ak = mx == blueprint::Mixer::Gdn ? Kernel::Gdn
                        : mx == blueprint::Mixer::Mla ? Kernel::Mla
                        : (sparse && !d.dims.idx_kpool) ? Kernel::Qsa : Kernel::Attn;
        Builder a(ak, li);
        if (table) {
            if (ple_form) {
                a.phase({vm::QuantizeF32});
                a.phase({vm::GemvQ8Dp4a, vm::GemvQ8Dp4a}, {"ple_key.weight", "ple_value.weight"});
                a.phase({vm::PleGate});
                a.phase({vm::HcNorm});  // ple_norm_conv
                a.phase({vm::PleConv});
            } else {
                // Engram form: its own launch (or its named gap) above
            }
        }
        hc_pre(a, d, "attn");
        switch (mx) {
            case blueprint::Mixer::Gqa:
            case blueprint::Mixer::Swa: {
                // a sparse (QSA) layer's indexer dataflow is not annotated yet: the whole layer stays unannotated
                const auto gio = [sparse, plain](const char* s) { return sparse || !plain ? std::string() : std::string(s); };
                a.phase({vm::ArResRmsQ8}, {"attn_norm.weight"}, {gio("nq,ns,$res<$x,$res")});
                if (layer_gate(L))
                    a.phase({vm::GemvQ8Dp4a, vm::GemvQ8Dp4a, vm::GemvQ8Dp4a, vm::GemvQ8Dp4a},
                            {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_gate.weight"},
                            {gio("q<nq,ns"), gio("k<nq,ns"), gio("v<nq,ns"), gio("g<nq,ns")});
                else
                    a.phase({vm::GemvQ8Dp4a, vm::GemvQ8Dp4a, vm::GemvQ8Dp4a}, {"attn_q.weight", "attn_k.weight", "attn_v.weight"},
                            {gio("q<nq,ns"), gio("k<nq,ns"), gio("v<nq,ns")});
                a.phase({vm::QkNormRopeKv, vm::QkNormRopeKv}, {"attn_q_norm.weight?", "attn_k_norm.weight?"},
                        {gio("q<q"), gio("k<k")});  // per-head RMS (own gamma each) + RoPE, in place
                a.phase({vm::PagedKvStore}, {}, {gio("<k,v")});
                if (sparse) {
                    if (d.dims.idx_kpool) {
                        need("kpool indexer key pooling (no reference graph on disk)", li);
                    } else {
                        a.phase({vm::GemvQ8Dp4a, vm::GemvQ8Dp4a}, {"indexer.q_proj.weight", "indexer.k_proj.weight"});
                        a.phase({vm::QkNormRopeKv});                // indexer q norm + rope
                        a.phase({vm::KPool});                       // mean of the block the new key completes
                        a.phase({vm::QkNormRopeKv});                // its RMS norm + partial RoPE
                        a.phase({vm::IndexerScore});
                        a.phase({vm::IndexerTopK});
                    }
                }
                a.phase({vm::FlashDecodeGqa}, {}, {gio("o<q")});  // window / sinks / block selection via AttnMaskDesc
                if (layer_gate(L)) a.phase({vm::GatedNorm}, {}, {gio("o<o,g")});    // GateOnly: sigmoid output gate
                a.phase({vm::QuantizeF32}, {}, {gio("oq,os<o")});
                a.phase({vm::GemvQ8Dp4a}, {"attn_output.weight"}, {gio("$x<oq,os")});  // output projection
                break;
            }
            case blueprint::Mixer::Gdn:
                a.phase({vm::ArResRmsQ8});
                a.phase({vm::GemvQ8Dp4a, vm::GemvQ8Dp4a, vm::GemvQ8Dp4a, vm::GemvQ8Dp4a},
                        {"attn_qkv.weight|attn_qkv_gate.weight", "attn_gate.weight?", "ssm_alpha.weight|ssm_beta_alpha.weight?", "ssm_beta.weight?"});
                a.phase({vm::GdnConv});
                a.phase({vm::GdnDelta});
                a.phase({vm::GatedNorm});
                a.phase({vm::QuantizeF32});
                a.phase({vm::GemvQ8Dp4a}, {"ssm_out.weight"});
                break;
            case blueprint::Mixer::Mla:
                a.phase({vm::ArResRmsQ8});
                a.phase({vm::GemvQ8Dp4a, vm::GemvQ8Dp4a, vm::GemvQ8Dp4a},
                        {"attn_q_a.weight", "attn_kv_a_mqa.weight", "attn_gate.weight?"});
                a.phase({vm::HcNorm});                                     // q_a / kv_a RMS norms (1-row gamma)
                a.phase({vm::QuantizeF32});
                a.phase({vm::GemvQ8Dp4a}, {"attn_q_b.weight"});    // q_b
                a.phase({vm::QkNormRopeKv});  // SkipRms: RoPE on q_pe / k_pe
                a.phase({vm::MlaAbsorb, vm::PagedKvStore});
                // a kpool-indexed MLA layer reads the selection its Index launch wrote (AttnMaskDesc.sel)
                a.phase({vm::LatentAttention});  // per-head v_b; window / sinks via AttnMaskDesc
                a.phase({vm::GatedNorm});        // GateOnly
                a.phase({vm::QuantizeF32});
                a.phase({vm::GemvQ8Dp4a}, {"attn_output.weight"});
                break;
            case blueprint::Mixer::Kda:  // lowered only by core/vm_lower_bailingmoe3 (its own family test above)
                need("a KDA token mixer outside the KDA + MLA family lowering (core/vm_lower_bailingmoe3)", li);
                break;
        }
        if (tp_ranks > 1) a.phase({vm::ArTile}, {}, {P("$x<$x")});  // reduce the row-split output projection across the TP ranks
        hc_post(a, d);
        check_ops(a.l);
        p.launches.push_back(a.l);

        // ---- Block B: FFN
        Builder f(eg == vm::GemvIqPacked && d.ffn[L] != blueprint::Ffn::Dense ? Kernel::FfnIq : Kernel::Ffn, li);
        hc_pre(f, d, "ffn");
        if (d.ffn[L] == blueprint::Ffn::Dense) {
            f.phase({vm::ArResRmsQ8}, {"ffn_norm.weight"}, {P("fn,fs,$res<$x,$res")});
            f.phase({vm::GemvQ8Dp4a, vm::GemvQ8Dp4a}, {"ffn_gate.weight", "ffn_up.weight"}, {P("fg<fn,fs"), P("fu<fn,fs")});
            f.phase({vm::ActMulQ8}, {}, {P("aq,as<fg,fu")});
            f.phase({vm::GemvQ8Dp4a}, {"ffn_down.weight"}, {P("$x<aq,as")});
        } else {
            if (d.dims.expert_groups > 1)  // MoeRouterTopK selects over every expert here
                need("group-limited routing (" + std::to_string(d.dims.expert_groups_used) + " of " +
                         std::to_string(d.dims.expert_groups) + " expert groups; vm::GroupLimitedRouter)", li);
            const bool latent = d.ffn[L] == blueprint::Ffn::LatentMoe;  // dataflow not annotated yet (reported)
            const auto io = [latent, plain](const char* s) { return latent || !plain ? std::string() : std::string(s); };
            // Generic latent/non-plain and IQ input layout are unproven; leave Unknown.
            const auto shared = !latent && plain && eg != vm::GemvIqPacked ? ActivationLayout::Shared : ActivationLayout::Unknown;
            const auto slots = !latent && plain && eg != vm::GemvIqPacked ? ActivationLayout::SelectedSlot : ActivationLayout::Unknown;
            f.phase({vm::ArResRmsQ8}, {"ffn_norm.weight"}, {io("fn,fs,$res<$x,$res")});
            if (latent) f.phase({vm::GemvQ8Dp4a}, {"ffn_routed_down.weight"});  // d -> latent
            if (!latent && plain && kernel_runs(f.l.kernel, vm::GemvF32)) {
                // Fused lossless FP32 router inside the FFN super-kernel (collapses 4 launches -> 1 launch/FFN).
                f.phase({vm::RmsF32}, {"ffn_norm.weight"}, {"fr<$res"});
                f.phase({vm::GemvF32}, {"ffn_gate_inp.weight"}, {"lg<fr"});
            } else if (!latent && plain) {
                check_ops(f.l);
                p.launches.push_back(f.l);
                Builder rn(Kernel::Aux, li), rg(Kernel::Aux, li);
                rn.phase({vm::RmsF32}, {"ffn_norm.weight"}, {"fr<$res"});
                rg.phase({vm::GemvF32}, {"ffn_gate_inp.weight"}, {"lg<fr"});
                check_ops(rn.l);
                check_ops(rg.l);
                p.launches.push_back(rn.l);
                p.launches.push_back(rg.l);
                f = Builder(f.l.kernel, li);
            } else {
                f.phase({vm::GemvQ8Dp4a}, {"ffn_gate_inp.weight"}, {io("lg<fn,fs")});  // router logits
            }
            f.phase({vm::MoeRouterTopK}, {}, {io("ids,wt<lg")});
            // routed experts (top-k ids) + the shared expert in the same phases; each has its own activation
            if (shexp) {
                f.phase({eg, eg, vm::GemvQ8Dp4a, vm::GemvQ8Dp4a},
                        {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight"},
                        {io("eg<fn,fs,ids"), io("eu<fn,fs,ids"), io("sg<fn,fs"), io("su<fn,fs")}, {shared, shared});
                f.phase({vm::ActMulQ8, vm::ActMulQ8}, {}, {io("eq,es<eg,eu"), io("sq,ss<sg,su")});
                f.phase({eg, vm::GemvQ8Dp4a}, {"ffn_down_exps.weight", "ffn_down_shexp.weight"},
                        {io("ed<eq,es,ids"), io("sd<sq,ss")}, {slots});
                f.phase({vm::MoeExpertCombine}, {}, {io("$x<ed,wt,sd")});  // sum_k w_k ed_k + the shared expert
            } else {
                f.phase({eg, eg}, {"ffn_gate_exps.weight", "ffn_up_exps.weight"}, {io("eg<fn,fs,ids"), io("eu<fn,fs,ids")}, {shared, shared});
                f.phase({vm::ActMulQ8}, {}, {io("eq,es<eg,eu")});
                f.phase({eg}, {"ffn_down_exps.weight"}, {io("ed<eq,es,ids")}, {slots});
                f.phase({vm::MoeExpertCombine}, {}, {io("$x<ed,wt")});
            }
            if (latent) f.phase({vm::GemvQ8Dp4a}, {"ffn_routed_up.weight"});  // latent -> d
        }
        if (tp_ranks > 1) f.phase({vm::ArTile}, {}, {P("$x<$x")});
        hc_post(f, d);
        check_ops(f.l);
        p.launches.push_back(f.l);
    }
    {  // final stream collapse + norm + LM head
        Builder h(Kernel::Attn, -1);
        hc_pre(h, d, "output");
        h.phase({vm::ArResRmsQ8}, {"/output_norm.weight"}, {P("hn,hs,$res<$x,$res")});
        h.phase({vm::GemvQ8Dp4a}, {"/output.weight|/token_embd.weight"}, {P("!logits<hn,hs")});  // tied embeddings when no output.weight
        if (plain) h.phase({vm::ReduceArgmax}, {}, {"<!logits"});
        check_ops(h.l);
        p.launches.push_back(h.l);
    }
    for (const auto& c : gap_order) p.missing.push_back({c, gaps[c]});
    return p;
}

}  // namespace vegajet::vmplan
