// SPDX-License-Identifier: AGPL-3.0-only
// Annotated hy_v4_flash token-plan lowering; contract in core/vm_lower_hy4.hpp. Reference: llama.cpp
// src/models/hy-v4-flash.cpp (build_engram, build_hc_pre / hc_post / hc_head, build_attention, build_latent_moe).
#include "core/vm_lower_hy4.hpp"

#include <algorithm>
#include <map>
#include <string>
#include <vector>

namespace vegajet::vmplan {
namespace {

using vm::Opcode;

struct B {  // phases of one launch: ops of a phase are independent, a GridBarrier separates phases
    Launch l;
    B(Kernel k, int32_t layer) {
        l.kernel = k;
        l.layer = layer;
    }
    struct Op {
        Opcode op;
        std::string role, io;
        ActivationLayout layout = ActivationLayout::Unknown;
    };
    void phase(std::initializer_list<Op> ops) {
        if (!l.ops.empty()) {
            l.ops.push_back(vm::GridBarrier);
            l.roles.emplace_back();
            l.io.emplace_back();
            l.activation_layout.push_back(ActivationLayout::Unknown);
        }
        for (const Op& o : ops) {
            l.ops.push_back(o.op);
            l.roles.push_back(o.role);
            l.io.push_back(o.io);
            l.activation_layout.push_back(o.layout);
        }
    }
};

bool has_tensor(const blueprint::Description& d, const std::string& needle) {
    return std::any_of(d.tensors.begin(), d.tensors.end(),
                       [&](const blueprint::TensorSpec& t) { return t.name.find(needle) != std::string::npos; });
}

std::string rows(const std::string& role, uint64_t a, uint64_t b) {
    return role + "@" + std::to_string(a) + ":" + std::to_string(b);
}

// iHC pre-mix (build_hc_pre): flat RMS of the hc x d streams, the 2 hc mixes (pre | post), mixed = sum_c x_c pre_c.
// Fused inside the owning block launch (Mla / Ffn / Attn) since GemvF32 runs directly in those kernels.
void hc_pre(B& b, const std::string& p, const std::string& t) {
    b.phase({{vm::HcNorm, "", p + "n<$hc"}});
    b.phase({{vm::GemvF32, t + "fn.weight", p + "mx<" + p + "n"}});
    b.phase({{vm::HcReduce, t, p + "c<$hc," + p + "mx"}});
}

}  // namespace

bool is_ihc_mla_family(const blueprint::Description& d) {
    return d.dims.hc_streams > 1 && d.dims.hc_rank == 0 && d.dims.n_layers > 0 && d.mixer.size() == d.dims.n_layers &&
           std::all_of(d.mixer.begin(), d.mixer.end(), [](blueprint::Mixer m) { return m == blueprint::Mixer::Mla; });
}

bool role_rows(const std::string& role, std::string* name, uint64_t* begin, uint64_t* end) {
    const size_t at = role.rfind('@');
    if (at == std::string::npos) return false;
    const size_t colon = role.find(':', at);
    if (colon == std::string::npos) return false;
    try {
        *begin = std::stoull(role.substr(at + 1, colon - at - 1));
        *end = std::stoull(role.substr(colon + 1));
    } catch (...) {
        return false;
    }
    *name = role.substr(0, at);
    return *end > *begin;
}

TokenPlan lower_hy4(const blueprint::Description& d, quant::NativeFormat expert_fmt, uint32_t tp) {
    TokenPlan p;
    const blueprint::Dims& D = d.dims;
    p.n_layers = D.n_layers;
    const char* rep_env = std::getenv("VEGAJET_REPLICATE_MIXER");
    const bool force_rep = rep_env && rep_env[0] != '\0' && std::string(rep_env) != "0";
    p.replicate_mixer = (tp <= 1 || force_rep);
    std::map<std::string, std::vector<uint32_t>> gaps;
    std::vector<std::string> order;
    const auto need = [&](const std::string& cap, int32_t L) {
        if (!gaps.count(cap)) order.push_back(cap);
        if (L >= 0) gaps[cap].push_back(static_cast<uint32_t>(L));
    };
    const auto push = [&](const B& b) {
        for (size_t i = 0; i < b.l.ops.size(); ++i) {
            if (!kernel_runs(b.l.kernel, b.l.ops[i]))
                need(std::string(kernel_name(b.l.kernel)) + " has no VM opcode " + std::to_string(b.l.ops[i]), b.l.layer);
            if (is_gemv_op(b.l.ops[i]) && b.l.roles[i].empty())
                need("a projection without a canonical tensor role (never bound by file order)", b.l.layer);
        }
        p.launches.push_back(b.l);
    };
    const bool iq = expert_fmt == quant::NativeFormat::VJ_IQ_PACKED;
    Opcode eg = vm::GemvQ8Dp4a;  // the other formats: expert-indexed GEMVs over the Q8 latent input (Ffn kernel)
    switch (expert_fmt) {
        case quant::NativeFormat::VJ_Q4_DOT8: eg = vm::GemvQ4Dot8; break;
        case quant::NativeFormat::VJ_Q4_A8: eg = vm::GemvQ4A8; break;
        case quant::NativeFormat::VJ_Q3_DOT8: eg = vm::GemvQ3Dot8; break;
        case quant::NativeFormat::VJ_Q2_DOT8: eg = vm::GemvQ2Dot8; break;
        default: break;
    }

    const bool shexp = has_tensor(d, ".ffn_up_shexp.");
    const uint32_t rope = D.qk_rope, nope = D.qk_nope, lora = D.kv_lora;

    p.host_writes = {"$hc"};
    for (uint32_t L = 0; L < D.n_layers; ++L) {
        const int32_t li = static_cast<int32_t>(L);
        const uint64_t H = d.q_heads.empty() ? D.n_q_heads : d.q_heads[L];
        const bool table = std::find(d.table_layers.begin(), d.table_layers.end(), L) != d.table_layers.end();

        // ---- Engram (build_engram): streams += any * rms(value) * pre_gamma * (gate + hc_scale), before the pre-mix
        if (table) {
            if (!d.engram.present()) {
                need("Engram n-gram injection needs the hash metadata (engram.token_map, ple.layer_multipliers)", li);
            } else {
                B e(Kernel::Engram, li);
                e.phase({{vm::EngramRows, "engram_lookup_norm.weight", "en<"}});
                e.phase({{vm::QuantizeF32, "", "enq,ens<en"}});
                e.phase({{vm::GemvQ8Dp4a, "engram_kv.weight", "ekv<enq,ens"}});
                e.phase({{vm::EngramGate, "engram_gate.weight", "egt<$hc,ekv"}});
                e.phase({{vm::EngramDelta, "engram_pre_gamma.weight", "$hc<$hc,ekv,egt"}});
                push(e);
            }
        }

        // ---- Super-Kernel A: attention block (build_attention, absorbed MLA) + HC pre/post in ONE launch
        B a(Kernel::Mla, li);
        hc_pre(a, "a", "hc_attn_");
        a.phase({{vm::RmsF32, "attn_norm.weight", "arq,ars<ac"}});
        a.phase({{vm::GemvQ8Dp4a, "attn_q_a.weight", "qr<arq,ars"},
                 {vm::GemvQ8Dp4a, rows("attn_kv_a_mqa.weight", 0, lora), "kvl<arq,ars"},
                 {vm::GemvQ8Dp4a, rows("attn_kv_a_mqa.weight", lora, lora + rope), "kpe<arq,ars"},
                 {vm::GemvQ8Dp4a, "attn_gate.weight", "gt<arq,ars"}});
        a.phase({{vm::RmsF32, "attn_q_a_norm.weight", "qq,qs<qr"},
                 {vm::RmsF32, "attn_kv_a_norm.weight", "kvn<kvl"},
                 {vm::QkNormRopeKv, "", "kpe<kpe"}});  // SkipRms: the shared rotary key
        a.phase({{vm::GemvQ8Dp4a, rows("attn_q_b.weight", 0, H * nope), "qn<qq,qs"},
                 {vm::GemvQ8Dp4a, rows("attn_q_b.weight", H * nope, H * (nope + rope)), "qp<qq,qs"}});
        a.phase({{vm::QkNormRopeKv, "", "qp<qp"}, {vm::MlaAbsorb, "attn_k_b.weight", "qa<qn"}});
        a.phase({{vm::PagedKvStore, "", "<kvn,kpe"}});
        a.phase({{vm::LatentAttention, "attn_v_b.weight", "o<qa,qp"}});  // sinks; window on sliding layers
        a.phase({{vm::GatedNorm, "", "oq,os<o,gt"}});                    // GateOnly + fused Q8
        a.phase({{vm::GemvQ8Dp4a, "attn_output.weight", "mo<oq,os"}});
        if (tp > 1 && !p.replicate_mixer) a.phase({{vm::ArTile, "", "mo<mo"}});
        a.phase({{vm::RmsF32, "post_attention_norm.weight", "mon<mo"}});
        a.phase({{vm::HcPost, "hc_attn_", "$hc<mon,amx,$hc"}});
        push(a);

        // ---- Super-Kernel B: FFN (dense or latent MoE) + HC pre/post + router + shexp
        const char* imq = std::getenv("VEGAJET_INLINE_MOE_IQ");
        const bool inline_iq = iq && d.ffn[L] != blueprint::Ffn::Dense && imq && imq[0] != '\0' && std::string(imq) != "0";
        B f(inline_iq ? Kernel::FfnIq : Kernel::Ffn, li);
        hc_pre(f, "f", "hc_ffn_");
        if (d.ffn[L] == blueprint::Ffn::Dense) {
            f.phase({{vm::RmsF32, "ffn_norm.weight", "frq,frs<fc"}});
            f.phase({{vm::GemvQ8Dp4a, "ffn_gate.weight", "dg<frq,frs"}, {vm::GemvQ8Dp4a, "ffn_up.weight", "du<frq,frs"}});
            f.phase({{vm::ActMulQ8, "", "dq,ds<dg,du"}});
            f.phase({{vm::GemvQ8Dp4a, "ffn_down.weight", "fo<dq,ds"}});
            if (tp > 1) f.phase({{vm::ArTile, "", "fo<fo"}});
            f.phase({{vm::RmsF32, "post_ffw_norm.weight", "fon<fo"}});
            f.phase({{vm::HcPost, "hc_ffn_", "$hc<fon,fmx,$hc"}});
            push(f);
            continue;
        }
        f.phase({{vm::RmsF32, "ffn_norm.weight", "fr,frq,frs<fc"}});
        if (d.ffn[L] != blueprint::Ffn::LatentMoe) {
            need("a plain MoE FFN in the iHC MLA family", li);
            continue;
        }
        if (shexp) {
            f.phase({{vm::GemvF32, "ffn_gate_inp.weight", "lg<fr"},
                     {vm::GemvQ8Dp4a, "ffn_routed_down.weight", "u<frq,frs"},
                     {vm::GemvQ8Dp4a, "ffn_gate_shexp.weight", "xg<frq,frs"},
                     {vm::GemvQ8Dp4a, "ffn_up_shexp.weight", "xu<frq,frs"}});
            f.phase({{vm::MoeRouterTopK, "", "ids,wt<lg"}, {vm::ActMulQ8, "", "xq,xs<xg,xu"}});
            f.phase({{vm::GemvQ8Dp4a, "ffn_down_shexp.weight", "sd<xq,xs"}});
        } else {
            f.phase({{vm::GemvF32, "ffn_gate_inp.weight", "lg<fr"}, {vm::GemvQ8Dp4a, "ffn_routed_down.weight", "u<frq,frs"}});
            f.phase({{vm::MoeRouterTopK, "", "ids,wt<lg"}});
        }
        if (inline_iq) {
            f.phase({{vm::GemvIqPacked, "ffn_gate_exps.weight", "eg<u,ids", ActivationLayout::Shared},
                     {vm::GemvIqPacked, "ffn_up_exps.weight", "eu<u,ids", ActivationLayout::Shared}});
            f.phase({{vm::ActMulF32, "expert_swiglu_limit", "ea<eg,eu"}});
            f.phase({{vm::GemvIqPacked, "ffn_down_exps.weight", "ed<ea,ids", ActivationLayout::SelectedSlot}});
        } else if (iq) {
            push(f);
            const char* fgu = std::getenv("VEGAJET_FUSE_MOE_IQ_GU");
            const bool fuse_gu = fgu && fgu[0] != '\0' && std::string(fgu) != "0";
            // VEGAJET_FUSE_MOE_IQ_GUDI (default ON on top of the gate/up fusion; "0" turns it off): gate + up + SwiGLU and
            // down in ONE launch. Down of selected slot j reads only ea[j], so vj_vm_moe_iq_16_22 hands each slot over
            // through a per-slot counter (the two GridBarrier scratch slots) instead of a kernel exit / relaunch.
            const char* fgd = std::getenv("VEGAJET_FUSE_MOE_IQ_GUDI");
            const bool fuse_gudi = fuse_gu && !(fgd && std::string(fgd) == "0");
            if (fuse_gudi) {
                B gd(Kernel::MoeIq, li);
                gd.phase({{vm::GemvIqPacked, "ffn_gate_exps.weight", "eg<u,ids", ActivationLayout::Shared},
                          {vm::GemvIqPacked, "ffn_up_exps.weight", "eu<u,ids", ActivationLayout::Shared}});
                gd.phase({{vm::ActMulF32, "expert_swiglu_limit", "ea<eg,eu"}});
                gd.phase({{vm::GemvIqPacked, "ffn_down_exps.weight", "ed<ea,ids", ActivationLayout::SelectedSlot}});
                push(gd);
            } else if (fuse_gu) {
                B gu(Kernel::MoeIq, li), di(Kernel::MoeIq, li);
                gu.phase({{vm::GemvIqPacked, "ffn_gate_exps.weight", "eg<u,ids", ActivationLayout::Shared},
                          {vm::GemvIqPacked, "ffn_up_exps.weight", "eu<u,ids", ActivationLayout::Shared}});
                gu.phase({{vm::ActMulF32, "expert_swiglu_limit", "ea<eg,eu"}});
                di.phase({{vm::GemvIqPacked, "ffn_down_exps.weight", "ed<ea,ids", ActivationLayout::SelectedSlot}});
                push(gu);
                push(di);
            } else {
                B gi(Kernel::MoeIq, li), ui(Kernel::MoeIq, li), am(Kernel::Aux, li), di(Kernel::MoeIq, li);
                gi.phase({{vm::GemvIqPacked, "ffn_gate_exps.weight", "eg<u,ids", ActivationLayout::Shared}});
                ui.phase({{vm::GemvIqPacked, "ffn_up_exps.weight", "eu<u,ids", ActivationLayout::Shared}});
                am.phase({{vm::ActMulF32, "expert_swiglu_limit", "ea<eg,eu"}});  // ggml_swiglu_clamp
                di.phase({{vm::GemvIqPacked, "ffn_down_exps.weight", "ed<ea,ids", ActivationLayout::SelectedSlot}});
                push(gi);
                push(ui);
                push(am);
                push(di);
            }
            f = B(Kernel::Ffn, li);
        } else {
            f.phase({{vm::QuantizeF32, "", "uq,us<u"}});
            f.phase({{eg, "ffn_gate_exps.weight", "eg<uq,us,ids", ActivationLayout::Shared}, {eg, "ffn_up_exps.weight", "eu<uq,us,ids", ActivationLayout::Shared}});
            f.phase({{vm::ActMulQ8, "expert_swiglu_limit", "eaq,eas<eg,eu"}});  // fused ggml_swiglu_clamp + quantize
            f.phase({{eg, "ffn_down_exps.weight", "ed<eaq,eas,ids", ActivationLayout::SelectedSlot}});
        }
        f.phase({{vm::MoeExpertCombine, "", "lm<ed,wt"}});  // sum_j w_j d_j, latent wide
        if (tp > 1) {
            // One in-place collective. Keep both logical values visible to dataflow.
            if (shexp && D.latent && D.d_model && !(D.latent % 256) && !(D.d_model % 256) &&
                uint64_t(D.latent) + D.d_model <= 64u * 256u) {
                f.phase({{vm::ArTile, "", "lm,sd<lm,sd"}});
            } else {
                f.phase({{vm::ArTile, "", "lm<lm"}});
                if (shexp) f.phase({{vm::ArTile, "", "sd<sd"}});
            }
        }
        f.phase({{vm::QuantizeF32, "", "lmq,lms<lm"}});
        f.phase({{vm::GemvQ8Dp4a, "ffn_routed_up.weight", shexp ? "mu<lmq,lms" : "fo<lmq,lms"}});
        if (shexp) f.phase({{vm::ResidualAddF32, "", "fo<mu,sd"}});
        f.phase({{vm::RmsF32, "post_ffw_norm.weight", "fon<fo"}});
        f.phase({{vm::HcPost, "hc_ffn_", "$hc<fon,fmx,$hc"}});
        push(f);
    }
    {  // head: the hc collapse (pre only), output_norm + Q8, LM head + ReduceArgmax in ONE launch
        B h(Kernel::Attn, -1);
        hc_pre(h, "o", "/output_hc_");
        // DFly2 drafter tap (VJ_DFLY2=<dir> / VJ_DFLY2_PATH=<dir>, the same pair core/dfly2_drafter.env_dir() reads):
        // also keep the FP32 h_nextn = output_norm(hc_head(.)) as the sink "!hnx". The latent caches of the paired
        // layers (target_layer_ids 32/36/40 -> inputs of blk.33/37/41) are read in place, so this is the only plan
        // change; unset = byte-identical plan.
        const char* dfly2 = std::getenv("VJ_DFLY2");
        if (!dfly2 || !*dfly2) dfly2 = std::getenv("VJ_DFLY2_PATH");
        h.phase({{vm::RmsF32, "/output_norm.weight", dfly2 && *dfly2 ? "!hnx,hq,hs<oc" : "hq,hs<oc"}});
        h.phase({{vm::GemvQ8Dp4a, "/output.weight|/token_embd.weight", "!logits<hq,hs"}});
        h.phase({{vm::ReduceArgmax, "", "<!logits"}});
        push(h);
    }
    const bool sparse = std::any_of(d.sparse_indexer.begin(), d.sparse_indexer.end(), [](bool b) { return b; });
    if (sparse && D.idx_top_k && D.idx_kpool) {  // kpool: every pool kept up to this many tokens
        const uint32_t pools = D.idx_top_k / D.idx_kpool - D.idx_kpool_tail;
        p.max_ctx = (pools + 1) * D.idx_kpool - 1;
    } else if (sparse) {  // per-token top-k (DSA): every cell kept up to top_k tokens
        if (D.idx_top_k) p.max_ctx = D.idx_top_k;
        else need("a sparse indexer without attention.indexer.top_k", -1);
    }
    // whole on every rank: the token mixer, the hyper-connection vectors, the router, the latent projections
    for (const char* site : {"attn", "ffn"})
        for (const char* t : {"fn.weight", "base.weight", "scale.weight"})
            p.replicated_roles.push_back(std::string("hc_") + site + "_" + t);
    for (const char* t :
         {"attn_norm.weight", "attn_q_a.weight", "attn_q_a_norm.weight", "attn_kv_a_mqa.weight",
          "attn_kv_a_norm.weight", "attn_sinks.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight",
          "ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_routed_down.weight", "ffn_routed_up.weight",
          "engram_kv.weight", "engram_kv_b.weight", "engram_gate.weight", "engram_hc_scale.weight",
          "engram_lookup_norm.weight", "engram_pre_gamma.weight", "output_hc_fn.weight", "output_hc_base.weight",
          "output_hc_scale.weight"})
        p.replicated_roles.push_back(t);
    if (p.replicate_mixer) {
        for (const char* t : {"attn_q_b.weight", "attn_k_b.weight", "attn_v_b.weight", "attn_gate.weight",
                              "attn_output.weight"})
            p.replicated_roles.push_back(t);
    }
    for (const auto& c : order) p.missing.push_back({c, gaps[c]});
    return p;
}

}  // namespace vegajet::vmplan
