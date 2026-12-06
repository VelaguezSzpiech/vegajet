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
    };
    void phase(std::initializer_list<Op> ops) {
        if (!l.ops.empty()) {
            l.ops.push_back(vm::GridBarrier);
            l.roles.emplace_back();
            l.io.emplace_back();
        }
        for (const Op& o : ops) {
            l.ops.push_back(o.op);
            l.roles.push_back(o.role);
            l.io.push_back(o.io);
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
// hc_pre in three steps (p = value prefix, t = tensor prefix "hc_attn_" / "hc_ffn_" / "/output_hc_"; the HcReduce role
// names the prefix whose base / scale vectors it reads). hc_*_fn are FP32 on disk and llama.cpp multiplies them in
// FP32: an 8-bit image (weights and activations) perturbs every layer's mixing weights, so the GEMV is GemvF32, which
// only the one-op Aux kernel runs. HcNorm ends a block launch, the GemvF32 is its own Aux launch, HcReduce starts the
// next block launch.
void hc_norm(B& b, const std::string& p) { b.phase({{vm::HcNorm, "", p + "n<$hc"}}); }
B hc_fn(int32_t li, const std::string& p, const std::string& t) {
    B g(Kernel::Aux, li);
    g.phase({{vm::GemvF32, t + "fn.weight", p + "mx<" + p + "n"}});
    return g;
}
void hc_reduce(B& b, const std::string& p, const std::string& t) { b.phase({{vm::HcReduce, t, p + "c<$hc," + p + "mx"}}); }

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
    p.replicate_mixer = true;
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

        // ---- attention block (build_attention, absorbed MLA, MQA over one latent row) + HC post + FFN-site pre
        {
            B an(Kernel::Mla, li);
            hc_norm(an, "a");
            push(an);
            push(hc_fn(li, "a", "hc_attn_"));
        }
        B a(Kernel::Mla, li);
        hc_reduce(a, "a", "hc_attn_");
        a.phase({{vm::RmsF32, "attn_norm.weight", "ar<ac"}});
        a.phase({{vm::QuantizeF32, "", "arq,ars<ar"}});
        a.phase({{vm::GemvQ8Dp4a, "attn_q_a.weight", "qr<arq,ars"},
                 {vm::GemvQ8Dp4a, rows("attn_kv_a_mqa.weight", 0, lora), "kvl<arq,ars"},
                 {vm::GemvQ8Dp4a, rows("attn_kv_a_mqa.weight", lora, lora + rope), "kpe<arq,ars"},
                 {vm::GemvQ8Dp4a, "attn_gate.weight", "gt<arq,ars"}});
        a.phase({{vm::RmsF32, "attn_q_a_norm.weight", "qrn<qr"},
                 {vm::RmsF32, "attn_kv_a_norm.weight", "kvn<kvl"},
                 {vm::QkNormRopeKv, "", "kpe<kpe"}});  // SkipRms: the shared rotary key
        a.phase({{vm::QuantizeF32, "", "qq,qs<qrn"}});
        a.phase({{vm::GemvQ8Dp4a, rows("attn_q_b.weight", 0, H * nope), "qn<qq,qs"},
                 {vm::GemvQ8Dp4a, rows("attn_q_b.weight", H * nope, H * (nope + rope)), "qp<qq,qs"}});
        a.phase({{vm::QkNormRopeKv, "", "qp<qp"}, {vm::MlaAbsorb, "attn_k_b.weight", "qa<qn"}});
        a.phase({{vm::PagedKvStore, "", "<kvn,kpe"}});
        a.phase({{vm::LatentAttention, "attn_v_b.weight", "o<qa,qp"}});  // sinks; window on sliding layers
        a.phase({{vm::GatedNorm, "", "og<o,gt"}});                       // GateOnly: o * sigmoid(gate)
        a.phase({{vm::QuantizeF32, "", "oq,os<og"}});
        a.phase({{vm::GemvQ8Dp4a, "attn_output.weight", "mo<oq,os"}});
        a.phase({{vm::RmsF32, "post_attention_norm.weight", "mon<mo"}});
        a.phase({{vm::HcPost, "hc_attn_", "$hc<mon,amx,$hc"}});
        hc_norm(a, "f");
        push(a);
        push(hc_fn(li, "f", "hc_ffn_"));
        {
            B fpre(Kernel::Ffn, li);
            hc_reduce(fpre, "f", "hc_ffn_");
            fpre.phase({{vm::RmsF32, "ffn_norm.weight", "fr<fc"}});
            fpre.phase({{vm::QuantizeF32, "", "frq,frs<fr"}});
            push(fpre);
        }

        // ---- FFN: dense (leading layers) or latent MoE (build_latent_moe), sandwich norm, HC post
        if (d.ffn[L] == blueprint::Ffn::Dense) {
            B f(Kernel::Ffn, li);
            f.phase({{vm::GemvQ8Dp4a, "ffn_gate.weight", "dg<frq,frs"}, {vm::GemvQ8Dp4a, "ffn_up.weight", "du<frq,frs"}});
            f.phase({{vm::ActMulQ8, "", "dq,ds<dg,du"}});
            f.phase({{vm::GemvQ8Dp4a, "ffn_down.weight", "fo<dq,ds"}});
            if (tp > 1) f.phase({{vm::ArTile, "", "fo<fo"}});
            f.phase({{vm::RmsF32, "post_ffw_norm.weight", "fon<fo"}});
            f.phase({{vm::HcPost, "hc_ffn_", "$hc<fon,fmx,$hc"}});
            push(f);
            continue;
        }
        if (d.ffn[L] != blueprint::Ffn::LatentMoe) {
            need("a plain MoE FFN in the iHC MLA family", li);
            continue;
        }
        B rg(Kernel::Aux, li);  // the lossless FP32 router reads the full-width normed input
        rg.phase({{vm::GemvF32, "ffn_gate_inp.weight", "lg<fr"}});
        push(rg);
        B f2(Kernel::Ffn, li);
        f2.phase({{vm::MoeRouterTopK, "", "ids,wt<lg"}, {vm::GemvQ8Dp4a, "ffn_routed_down.weight", "u<frq,frs"}});
        if (shexp) {
            f2.phase({{vm::GemvQ8Dp4a, "ffn_gate_shexp.weight", "xg<frq,frs"}, {vm::GemvQ8Dp4a, "ffn_up_shexp.weight", "xu<frq,frs"}});
            f2.phase({{vm::ActMulQ8, "", "xq,xs<xg,xu"}});
            f2.phase({{vm::GemvQ8Dp4a, "ffn_down_shexp.weight", "sd<xq,xs"}});
        }
        push(f2);
        if (iq) {
            B gi(Kernel::MoeIq, li), ui(Kernel::MoeIq, li), am(Kernel::Aux, li), di(Kernel::MoeIq, li);
            gi.phase({{vm::GemvIqPacked, "ffn_gate_exps.weight", "eg<u,ids"}});
            ui.phase({{vm::GemvIqPacked, "ffn_up_exps.weight", "eu<u,ids"}});
            am.phase({{vm::ActMulF32, "expert_swiglu_limit", "ea<eg,eu"}});  // ggml_swiglu_clamp
            di.phase({{vm::GemvIqPacked, "ffn_down_exps.weight", "ed<ea,ids"}});
            push(gi);
            push(ui);
            push(am);
            push(di);
        } else {
            B ge(Kernel::Ffn, li), am(Kernel::Aux, li);
            ge.phase({{vm::QuantizeF32, "", "uq,us<u"}});
            ge.phase({{eg, "ffn_gate_exps.weight", "eg<uq,us,ids"}, {eg, "ffn_up_exps.weight", "eu<uq,us,ids"}});
            push(ge);
            am.phase({{vm::ActMulF32, "expert_swiglu_limit", "ea<eg,eu"}});  // ggml_swiglu_clamp
            push(am);
        }
        B fc(Kernel::Ffn, li);
        if (!iq) {
            fc.phase({{vm::QuantizeF32, "", "eaq,eas<ea"}});
            fc.phase({{eg, "ffn_down_exps.weight", "ed<eaq,eas,ids"}});
        }
        fc.phase({{vm::MoeExpertCombine, "", "lm<ed,wt"}});  // sum_j w_j d_j, latent wide
        // TP > 1: each rank's combine is a partial sum over its expert-FF slice. Reduce it before the Q8 rounding of
        // the replicated latent up-projection's input (round(a) + round(b) != round(a + b)), and reduce the shared
        // expert's K-split partial separately, so every rounding sees the full vector, as TP=1 and llama.cpp do.
        if (tp > 1) {
            fc.phase({{vm::ArTile, "", "lm<lm"}});
            if (shexp) fc.phase({{vm::ArTile, "", "sd<sd"}});
        }
        fc.phase({{vm::QuantizeF32, "", "lmq,lms<lm"}});
        fc.phase({{vm::GemvQ8Dp4a, "ffn_routed_up.weight", shexp ? "mu<lmq,lms" : "fo<lmq,lms"}});
        push(fc);
        if (shexp) {  // the shared expert joins after the latent up-projection, d wide
            B ad(Kernel::Aux, li);
            ad.phase({{vm::ResidualAddF32, "", "fo<mu,sd"}});
            push(ad);
        }
        B fp(Kernel::Ffn, li);  // fo is complete on every rank (reduced above)
        fp.phase({{vm::RmsF32, "post_ffw_norm.weight", "fon<fo"}});
        fp.phase({{vm::HcPost, "hc_ffn_", "$hc<fon,fmx,$hc"}});
        push(fp);
    }
    {  // head: the hc collapse (pre only), output_norm, LM head
        // prefix "o": "hc" would alias the "$hc" streams (core/vm_dataflow.cpp strips the '$' when resolving names)
        {
            B hn(Kernel::Attn, -1);
            hc_norm(hn, "o");
            push(hn);
            push(hc_fn(-1, "o", "/output_hc_"));
        }
        B h(Kernel::Attn, -1);
        hc_reduce(h, "o", "/output_hc_");
        h.phase({{vm::RmsF32, "/output_norm.weight", "hr<oc"}});
        h.phase({{vm::QuantizeF32, "", "hq,hs<hr"}});
        h.phase({{vm::GemvQ8Dp4a, "/output.weight|/token_embd.weight", "!logits<hq,hs"}});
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
         {"attn_norm.weight", "attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight",
          "attn_kv_a_norm.weight", "attn_k_b.weight", "attn_v_b.weight", "attn_gate.weight", "attn_output.weight",
          "attn_sinks.weight", "post_attention_norm.weight", "ffn_norm.weight", "post_ffw_norm.weight",
          "ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_routed_down.weight", "ffn_routed_up.weight",
          "engram_kv.weight", "engram_kv_b.weight", "engram_gate.weight", "engram_hc_scale.weight",
          "engram_lookup_norm.weight", "engram_pre_gamma.weight", "output_hc_fn.weight", "output_hc_base.weight",
          "output_hc_scale.weight"})
        p.replicated_roles.push_back(t);
    for (const auto& c : order) p.missing.push_back({c, gaps[c]});
    return p;
}

}  // namespace vegajet::vmplan
