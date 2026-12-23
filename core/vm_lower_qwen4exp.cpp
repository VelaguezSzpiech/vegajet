// SPDX-License-Identifier: AGPL-3.0-only
// qwen4exp token-plan lowering; the contract (value names, op io, TP policy, context bound) is
// core/vm_lower_qwen4exp.hpp. Reference graph: models/qwen4exp/qwen4exp_ref.cpp (block / hc_mix / hc_combine /
// ple / gdn / attn / ffn / head).
#include "core/vm_lower_qwen4exp.hpp"

#include <algorithm>
#include <cstdlib>
#include <cstring>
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
bool layer_has(const blueprint::Description& d, uint32_t L, const std::string& name) {
    const std::string full = "blk." + std::to_string(L) + "." + name;
    return std::any_of(d.tensors.begin(), d.tensors.end(), [&](const blueprint::TensorSpec& t) { return t.name == full; });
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

// HC pre-mix for one site (E2 producer-fused: HcNorm+Q8, HcActScale+Q8, HcReduce+Q8 — 3 fewer GridBarriers/site!).
void hc_pre(B& b, const std::string& p, const std::string& t, bool fused, bool inject, bool need_f32 = false) {
    b.phase({{vm::HcNorm, t + "norm.weight", p + "n," + p + "q," + p + "s<$hc"}});
    if (!inject)
        b.phase({{vm::GemvQ8Dp4a, t + "down.weight", p + "li<" + p + "q," + p + "s"}});
    else if (fused)
        b.phase({{vm::GemvQ8Dp4a, t + "down_inject.weight", p + "li<" + p + "q," + p + "s"}});
    else
        b.phase({{vm::GemvQ8Dp4a, t + "down.weight", p + "li<" + p + "q," + p + "s"},
                 {vm::GemvQ8Dp4a, t + "inject.weight", p + "inj<" + p + "q," + p + "s"}});
    b.phase({{vm::HcActScale, "", p + "lq," + p + "ls<" + p + "li"}});
    b.phase({{vm::GemvQ8Dp4a, t + "up.weight", p + "g<" + p + "lq," + p + "ls"}});
    const std::string red_out = need_f32 ? (p + "cur," + p + "cq," + p + "cs") : (p + "cq," + p + "cs");
    b.phase({{vm::HcReduce, "", red_out + "<" + p + "n," + p + "g"}});
}
void hc_post(B& b, const std::string& p, const std::string& out, bool fused) {
    b.phase({{vm::HcPost, "", "$hc<" + out + "," + p + (fused ? "li" : "inj") + ",$hc"}});
}

}  // namespace

bool is_qwen4exp_family(const blueprint::Description& d) { return d.dims.hc_streams > 1 && d.dims.hc_rank > 0; }

TokenPlan lower_qwen4exp(const blueprint::Description& d, quant::NativeFormat expert_fmt, uint32_t tp) {
    TokenPlan p;
    const blueprint::Dims& D = d.dims;
    p.n_layers = D.n_layers;
    const bool has_gdn = std::any_of(d.mixer.begin(), d.mixer.end(), [](blueprint::Mixer m) { return m == blueprint::Mixer::Gdn; });
    const bool gdn_shardable = !has_gdn || (D.gdn_k_groups >= tp && D.gdn_v_heads > 0 && D.gdn_v_heads % D.gdn_k_groups == 0);
    const bool gqa_shardable = D.n_q_heads >= tp;
    const char* rep_env = std::getenv("VEGAJET_REPLICATE_MIXER");
    const bool force_rep = rep_env && std::strcmp(rep_env, "1") == 0;
    p.replicate_mixer = !(tp > 1 && gdn_shardable && gqa_shardable && !force_rep);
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

    // fused (Qwen4-35B-A3B): hc_<site>_down_inject; split (Qwen3.8-Flash-Next) otherwise -- a file carrying neither
    // fails at bind time, naming the tensor the plan reads
    const bool fused_hc = has_tensor(d, ".hc_attn_down_inject.");
    const bool ple = has_tensor(d, ".ple_key.") && has_tensor(d, ".ple_conv1d.");
    const bool shexp = has_tensor(d, ".ffn_up_shexp.");
    const bool shgate = has_tensor(d, ".ffn_gate_inp_shexp.");
    const Opcode eg = expert_gemv(expert_fmt);
    bool dense_attn_bound = false;

    p.host_writes = {"$hc"};
    if (ple && !d.table_layers.empty()) p.host_writes.push_back("$pe");

    for (uint32_t L = 0; L < D.n_layers; ++L) {
        const int32_t li = static_cast<int32_t>(L);
        const blueprint::Mixer mx = d.mixer[L];
        const bool table = std::find(d.table_layers.begin(), d.table_layers.end(), L) != d.table_layers.end();
        if (!d.sparse_indexer.empty() && d.sparse_indexer[L]) dense_attn_bound = true;

        // ---- Block A: PLE, attention-site HC pre, token mixer, HC post
        const Kernel ak = mx == blueprint::Mixer::Gdn ? Kernel::Gdn : Kernel::Attn;
        B a(ak, li);
        if (table) {
            if (!ple) {
                need("an n-gram table layer without the PLE tensors (ple_key / ple_conv1d)", li);
            } else if (mx != blueprint::Mixer::Gdn) {
                need("PLE on a non-GDN layer (PleGate / PleConv run only in vj_vm_gdn_block)", li);
            } else {
                a.phase({{vm::QuantizeF32, "", "pq,ps<$pe"}});
                a.phase({{vm::GemvQ8Dp4a, "ple_key.weight", "pk<pq,ps"}, {vm::GemvQ8Dp4a, "ple_value.weight", "pv<pq,ps"}});
                a.phase({{vm::PleGate, "ple_norm_key.weight", "pg<pk,$hc,pv"}});
                a.phase({{vm::HcNorm, "ple_norm_conv.weight", "pn<pg"}});
                a.phase({{vm::PleConv, "ple_conv1d.weight", "$hc<pn,pg,$hc"}});
            }
        }
        hc_pre(a, "a", "hc_attn_", fused_hc, true);
        switch (mx) {
            case blueprint::Mixer::Gdn: {
                const bool fused_gdn = layer_has(d, L, "attn_qkv_gate.weight");
                if (fused_gdn) {
                    a.phase({{vm::GemvQ8Dp4a, "attn_qkv_gate.weight", "qkvz<acq,acs"},
                             {vm::GemvQ8Dp4a, "ssm_beta_alpha.weight", "ba<acq,acs"}});
                } else {
                    a.phase({{vm::GemvQ8Dp4a, "attn_qkv.weight", "qkvz<acq,acs"},
                             {vm::GemvQ8Dp4a, "attn_gate.weight", "z<acq,acs"},
                             {vm::GemvQ8Dp4a, "ssm_alpha.weight", "al<acq,acs"},
                             {vm::GemvQ8Dp4a, "ssm_beta.weight", "be<acq,acs"}});
                }
                a.phase({{vm::GdnConv, "ssm_conv1d.weight", "cv<qkvz"}});
                a.phase({{vm::GdnDelta, "", fused_gdn ? "go<cv,ba" : "go<cv,al,be"}});
                a.phase({{vm::GatedNorm, "ssm_norm.weight", fused_gdn ? "oq,os<go,qkvz" : "oq,os<go,z"}});
                a.phase({{vm::GemvQ8Dp4a, "ssm_out.weight", "mo<oq,os"}});
                if (tp > 1 && !p.replicate_mixer) a.phase({{vm::ArTile, "", "mo<mo"}});
                break;
            }
            case blueprint::Mixer::Gqa:
            case blueprint::Mixer::Swa: {
                if (layer_has(d, L, "attn_gate.weight")) need("a GQA layer with a separate attn_gate (qwen4exp packs it into attn_q)", li);
                a.phase({{vm::GemvQ8Dp4a, kGatedQRole, "qg<acq,acs"},
                         {vm::GemvQ8Dp4a, "attn_k.weight", "k<acq,acs"},
                         {vm::GemvQ8Dp4a, "attn_v.weight", "v<acq,acs"}});
                a.phase({{vm::QkNormRopeKv, "attn_q_norm.weight", "qg<qg"}, {vm::QkNormRopeKv, "attn_k_norm.weight", "k<k"}});
                a.phase({{vm::PagedKvStore, "", "<k,v"}});
                a.phase({{vm::FlashDecodeGqa, "", "o<qg"}});
                a.phase({{vm::GatedNorm, "", "oq,os<o,qg"}});
                a.phase({{vm::GemvQ8Dp4a, "attn_output.weight", "mo<oq,os"}});
                if (tp > 1 && !p.replicate_mixer) a.phase({{vm::ArTile, "", "mo<mo"}});
                break;
            }
            case blueprint::Mixer::Mla:
                need("an MLA mixer in the gated hyper-connection family", li);
                break;
            case blueprint::Mixer::Kda:
                need("a KDA mixer in the gated hyper-connection family", li);
                break;
        }
        hc_post(a, "a", "mo", fused_hc);
        // the FFN-site HC pre rides in the same launch (every block kernel runs the HC ops): one launch fewer
        hc_pre(a, "f", "hc_ffn_", fused_hc, true, true);
        push(a);

        // ---- Block B: the lossless FP32 routers (Aux), routed + shared experts, HC post
        if (d.ffn[L] != blueprint::Ffn::Moe) {
            need("a non-MoE FFN in the gated hyper-connection family", li);
            continue;
        }
        // Routed experts kept lossless at their disk bits (VJ_IQ_PACKED): FP32 activations through per-type MoeIq
        // launches (gate, up, Aux silu-mul, down) between the router / shared-expert launch and the combine launch.
        const bool iq = eg == vm::GemvIqPacked;
        const Kernel fk = Kernel::Ffn;
        B f2(fk, li);
        // Fuse lossless FP32 routers directly into the FFN super-kernel (collapses 4L+1 -> 2L+1 dispatches/tok).
        const bool sub4_eg = (eg == vm::GemvQ4Dot8 || eg == vm::GemvQ3Dot8 || eg == vm::GemvQ2Dot8);
        if (shexp && shgate)
            f2.phase({{vm::GemvF32, "ffn_gate_inp.weight", "lg<fcur"},
                      {vm::GemvF32, "ffn_gate_inp_shexp.weight", "sgl<fcur"}});
        else
            f2.phase({{vm::GemvF32, "ffn_gate_inp.weight", "lg<fcur"}});
        if (shexp && shgate) {
            if (sub4_eg)
                f2.phase({{vm::MoeRouterTopK, "", "ids,wt<lg"},
                          {vm::MoeRouterTopK, kSharedGateRole, "!sid,sw<sgl"},
                          {vm::QuantizeF32, "", "efq,efs<fcur"}});
            else
                f2.phase({{vm::MoeRouterTopK, "", "ids,wt<lg"}, {vm::MoeRouterTopK, kSharedGateRole, "!sid,sw<sgl"}});
        } else {
            if (sub4_eg)
                f2.phase({{vm::MoeRouterTopK, "", "ids,wt<lg"}, {vm::QuantizeF32, "", "efq,efs<fcur"}});
            else
                f2.phase({{vm::MoeRouterTopK, "", "ids,wt<lg"}});
        }
        if (iq) {
            if (shexp) {
                f2.phase({{vm::GemvQ8Dp4a, "ffn_gate_shexp.weight", "xg<fcq,fcs"},
                          {vm::GemvQ8Dp4a, "ffn_up_shexp.weight", "xu<fcq,fcs"}});
                f2.phase({{vm::ActMulQ8, "", "xq,xs<xg,xu"}});
                f2.phase({{vm::GemvQ8Dp4a, "ffn_down_shexp.weight", "sd<xq,xs"}});
            }
            push(f2);
            B gi(Kernel::MoeIq, li), ui(Kernel::MoeIq, li), am(Kernel::Aux, li), di(Kernel::MoeIq, li);
            gi.phase({{vm::GemvIqPacked, "ffn_gate_exps.weight", "eg<fcur,ids", ActivationLayout::Shared}});
            ui.phase({{vm::GemvIqPacked, "ffn_up_exps.weight", "eu<fcur,ids", ActivationLayout::Shared}});
            am.phase({{vm::ActMulF32, "", "ea<eg,eu"}});
            di.phase({{vm::GemvIqPacked, "ffn_down_exps.weight", "ed<ea,ids", ActivationLayout::SelectedSlot}});
            push(gi);
            push(ui);
            push(am);
            push(di);
            B fc(Kernel::Ffn, li);
            if (shexp && shgate) {
                fc.phase({{vm::MoeExpertCombine, "", "fr<ed,wt"}});
                fc.phase({{vm::MoeExpertCombine, "", "fo<sd,sw,fr"}});
            } else if (shexp) {
                fc.phase({{vm::MoeExpertCombine, "", "fo<ed,wt,sd"}});
            } else {
                fc.phase({{vm::MoeExpertCombine, "", "fo<ed,wt"}});
            }
            if (tp > 1) fc.phase({{vm::ArTile, "", "fo<fo"}});
            hc_post(fc, "f", "fo", fused_hc);
            push(fc);
            continue;
        }
        const std::string exp_in = sub4_eg ? "efq,efs,ids" : "fcq,fcs,ids";
        if (shexp) {
            f2.phase({{eg, "ffn_gate_exps.weight", "eg<" + exp_in, ActivationLayout::Shared},
                      {eg, "ffn_up_exps.weight", "eu<" + exp_in, ActivationLayout::Shared},
                      {vm::GemvQ8Dp4a, "ffn_gate_shexp.weight", "xg<fcq,fcs"},
                      {vm::GemvQ8Dp4a, "ffn_up_shexp.weight", "xu<fcq,fcs"}});
            f2.phase({{vm::ActMulQ8, "", "eq,es<eg,eu"}, {vm::ActMulQ8, "", "xq,xs<xg,xu"}});
            f2.phase({{eg, "ffn_down_exps.weight", "ed<eq,es,ids", ActivationLayout::SelectedSlot}, {vm::GemvQ8Dp4a, "ffn_down_shexp.weight", "sd<xq,xs"}});
            if (shgate) {
                f2.phase({{vm::MoeExpertCombine, "", "fr<ed,wt"}});
                f2.phase({{vm::MoeExpertCombine, "", "fo<sd,sw,fr"}});  // k = 1: fr + sigmoid(gate) * sd
            } else {
                f2.phase({{vm::MoeExpertCombine, "", "fo<ed,wt,sd"}});
            }
        } else {
            f2.phase({{eg, "ffn_gate_exps.weight", "eg<" + exp_in, ActivationLayout::Shared}, {eg, "ffn_up_exps.weight", "eu<" + exp_in, ActivationLayout::Shared}});
            f2.phase({{vm::ActMulQ8, "", "eq,es<eg,eu"}});
            f2.phase({{eg, "ffn_down_exps.weight", "ed<eq,es,ids", ActivationLayout::SelectedSlot}});
            f2.phase({{vm::MoeExpertCombine, "", "fo<ed,wt"}});
        }
        if (tp > 1) f2.phase({{vm::ArTile, "", "fo<fo"}});
        hc_post(f2, "f", "fo", fused_hc);
        push(f2);
    }
    {  // head: stream collapse (no inject) + LM head + device-side ReduceArgmax
        B h(Kernel::Attn, -1);
        hc_pre(h, "h", "/output_hc_", fused_hc, false);
        h.phase({{vm::GemvQ8Dp4a, "/output.weight|/token_embd.weight", "!logits<hcq,hcs"}});
        h.phase({{vm::ReduceArgmax, "", "<!logits"}});
        push(h);
    }
    if (dense_attn_bound) p.max_ctx = D.idx_top_k;

    // whole on every rank: HC streams, PLE, per-channel norms, shared gate router, and (when replicate_mixer) mixer weights
    for (const char* site : {"attn", "ffn"})
        for (const char* t : {"norm.weight", "up.weight", "down.weight", "inject.weight", "down_inject.weight"})
            p.replicated_roles.push_back(std::string("hc_") + site + "_" + t);
    for (const char* t : {"attn_q_norm.weight", "attn_k_norm.weight", "ssm_norm.weight",
                          "ple_key.weight", "ple_value.weight", "ple_norm_key.weight", "ple_norm_query.weight",
                          "ple_norm_conv.weight", "ple_conv1d.weight",
                          "ffn_gate_inp_shexp.weight", "output_hc_norm.weight", "output_hc_down.weight", "output_hc_up.weight"})
        p.replicated_roles.push_back(t);
    if (p.replicate_mixer) {
        for (const char* t : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
                              "attn_qkv_gate.weight", "attn_qkv.weight", "attn_gate.weight",
                              "ssm_beta_alpha.weight", "ssm_alpha.weight", "ssm_beta.weight", "ssm_conv1d.weight",
                              "ssm_dt.bias", "ssm_a", "ssm_out.weight"})
            p.replicated_roles.push_back(t);
    }

    for (const auto& c : order) p.missing.push_back({c, gaps[c]});
    return p;
}

bool PleHash::valid() const {
    const size_t cols = n_gram >= 2 ? size_t(n_gram - 1) * heads_per_gram : 0;
    return n_gram >= 2 && heads_per_gram && mult.size() >= n_gram && offsets.size() == cols && vocab.size() == cols &&
           std::all_of(vocab.begin(), vocab.end(), [](uint32_t v) { return v > 0; });
}

bool ple_rows(const PleHash& h, const int32_t* toks, int64_t pos, std::vector<int32_t>* rows) {
    if (!h.valid() || !toks || pos < 0 || !rows) return false;
    // refops::ple_context: an EOS (or a missing predecessor) in the window resets everything at or before it; the
    // token's own EOS does not cut its context
    std::vector<int64_t> ctx(h.n_gram);
    ctx[0] = toks[pos];
    bool cut = false;
    for (uint32_t s = 1; s < h.n_gram; ++s) {
        const int64_t j = pos - int64_t(s);
        const int64_t t = (cut || j < 0) ? -1 : toks[j];
        cut = cut || t < 0 || t == h.eos;
        ctx[s] = cut ? h.eos : t;
    }
    // refops::ple_rows
    rows->assign(size_t(h.n_gram - 1) * h.heads_per_gram, 0);
    for (uint32_t n = 2; n <= h.n_gram; ++n) {
        uint64_t mixed = static_cast<uint64_t>(ctx[0]) * h.mult[0];
        for (uint32_t j = 1; j < n; ++j) mixed ^= static_cast<uint64_t>(ctx[j]) * h.mult[j];
        const uint32_t base = (n - 2) * h.heads_per_gram;
        for (uint32_t g = 0; g < h.heads_per_gram; ++g) {
            const uint32_t c = base + g;
            (*rows)[c] = static_cast<int32_t>(mixed % h.vocab[c] + h.offsets[c]);
        }
    }
    return true;
}

}  // namespace vegajet::vmplan
