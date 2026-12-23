// SPDX-License-Identifier: AGPL-3.0-only
// Annotated bailingmoe3 (KDA + MLA hybrid) token-plan lowering; contract in core/vm_lower_bailingmoe3.hpp.
// Reference: llama.cpp src/models/bailingmoe3.cpp (graph / graph_mtp), delta-net-base.cpp, llama-graph.cpp.
#include "core/vm_lower_bailingmoe3.hpp"

#include "core/vm_ling_dispatch.hpp"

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
        uint32_t flags = 0;
        ActivationLayout layout = ActivationLayout::Unknown;
    };
    void phase(std::initializer_list<Op> ops) {
        if (!l.ops.empty()) {
            l.ops.push_back(vm::GridBarrier);
            l.roles.emplace_back();
            l.io.emplace_back();
            l.activation_layout.push_back(ActivationLayout::Unknown);
            l.flags.push_back(0);
        }
        for (const Op& o : ops) {
            l.ops.push_back(o.op);
            l.roles.push_back(o.role);
            l.io.push_back(o.io);
            l.activation_layout.push_back(o.layout);
            l.flags.push_back(o.flags);
        }
    }
};

std::string rows(const std::string& role, uint64_t a, uint64_t b) {
    return role + "@" + std::to_string(a) + ":" + std::to_string(b);
}

const char* op_label(Opcode op) {
    switch (op) {
        case vm::KdaDelta: return "KdaDelta";
        case vm::GdnConv: return "GdnConv";
        case vm::GatedNorm: return "GatedNorm";
        case vm::MoeRouterTopK: return "MoeRouterTopK";
        case vm::ActMulQ8: return "ActMulQ8";
        case vm::LatentAttention: return "LatentAttention";
        case vm::MlaAbsorb: return "MlaAbsorb";
        case vm::GemvF32: return "GemvF32";
        case vm::RmsF32: return "RmsF32";
        default: return "opcode";
    }
}

// What a missing flag costs, for the gap text.
const char* flag_meaning(vm::Flag f) {
    switch (f) {
        case vm::GroupLimitedRouter: return "group-limited expert selection";
        case vm::GateRowBroadcast: return "one sigmoid gate per MLA head";
        case vm::SiluClampPost: return "post-SiLU SwiGLU clamp";
        default: return "";
    }
}

Opcode expert_op(quant::NativeFormat f) {
    switch (f) {
        case quant::NativeFormat::VJ_Q4_DOT8: return vm::GemvQ4Dot8;
        case quant::NativeFormat::VJ_Q4_A8: return vm::GemvQ4A8;
        case quant::NativeFormat::VJ_Q8_DP4A: return vm::GemvQ8Dp4a;
        case quant::NativeFormat::VJ_Q3_DOT8: return vm::GemvQ3Dot8;
        case quant::NativeFormat::VJ_Q2_DOT8: return vm::GemvQ2Dot8;
        case quant::NativeFormat::VJ_IQ_PACKED: return vm::GemvIqPacked;
    }
    return vm::GemvQ8Dp4a;
}

float at(const std::vector<float>& v, uint32_t L) { return L < v.size() ? v[L] : 0.0f; }
bool clamped(float limit) { return limit > 1e-6f; }  // llama.cpp: limit > eps (1e-6)

// Shared by the main plan and the nextn draft plan.
struct Lowering {
    const blueprint::Description& d;
    const blueprint::Dims& D;
    quant::NativeFormat efmt;
    uint32_t tp;
    TokenPlan p;
    std::map<std::string, std::vector<uint32_t>> gaps;
    std::vector<std::string> order;

    Lowering(const blueprint::Description& desc, quant::NativeFormat f, uint32_t ranks)
        : d(desc), D(desc.dims), efmt(f), tp(ranks) {}

    void need(const std::string& cap, int32_t L) {
        if (!gaps.count(cap)) order.push_back(cap);
        auto& v = gaps[cap];
        if (L >= 0 && (v.empty() || v.back() != static_cast<uint32_t>(L))) v.push_back(static_cast<uint32_t>(L));
    }
    void push(const B& b) {
        static const vm::Flag pending[] = {vm::GroupLimitedRouter, vm::GateRowBroadcast, vm::SiluClampPost};
        for (size_t i = 0; i < b.l.ops.size(); ++i) {
            const Opcode op = b.l.ops[i];
            if (!kernel_runs(b.l.kernel, op))
                need(std::string(kernel_name(b.l.kernel)) + " has no " + op_label(op) + " (VM opcode " +
                         std::to_string(op) + ")",
                     b.l.layer);
            if (is_gemv_op(op) && b.l.roles[i].empty())
                need("a projection without a canonical tensor role (never bound by file order)", b.l.layer);
            const uint32_t fl = i < b.l.flags.size() ? b.l.flags[i] : 0u;
            for (const vm::Flag f : pending)
                if ((fl & f) && !flag_implemented(b.l.kernel, f))
                    need(std::string(kernel_name(b.l.kernel)) + " " + op_label(op) + " does not honour " + flag_label(f) +
                             " (" + flag_meaning(f) + ")",
                         b.l.layer);
        }
        p.launches.push_back(b.l);
    }
    void finish() {
        for (const auto& c : order) p.missing.push_back({c, gaps[c]});
    }

    // Absorbed MLA (bailingmoe3.cpp graph, the non-recurrent branch); the block input is nq,ns.
    void mla(B& a, uint32_t L) {
        const uint64_t H = D.n_q_heads, nope = D.qk_nope, rope = D.qk_rope, lora = D.kv_lora;
        const std::string q = D.q_lora ? "attn_q_b.weight" : "attn_q.weight";
        if (D.q_lora) {
            a.phase({{vm::GemvQ8Dp4a, "attn_q_a.weight", "qr<nq,ns"},
                     {vm::GemvQ8Dp4a, rows("attn_kv_a_mqa.weight", 0, lora), "kvl<nq,ns"},
                     {vm::GemvQ8Dp4a, rows("attn_kv_a_mqa.weight", lora, lora + rope), "kpe<nq,ns"},
                     {vm::GemvQ8Dp4a, "attn_gate.weight", "gt<nq,ns"}});
            a.phase({{vm::RmsF32, "attn_q_a_norm.weight", "qq,qs<qr"},
                     {vm::RmsF32, "attn_kv_a_norm.weight", "kvn<kvl"},
                     {vm::QkNormRopeKv, "", "kpe<kpe"}});  // SkipRms: the shared rotary key
            a.phase({{vm::GemvQ8Dp4a, rows(q, 0, H * nope), "qn<qq,qs"},
                     {vm::GemvQ8Dp4a, rows(q, H * nope, H * (nope + rope)), "qp<qq,qs"}});
        } else {
            a.phase({{vm::GemvQ8Dp4a, rows(q, 0, H * nope), "qn<nq,ns"},
                     {vm::GemvQ8Dp4a, rows(q, H * nope, H * (nope + rope)), "qp<nq,ns"},
                     {vm::GemvQ8Dp4a, rows("attn_kv_a_mqa.weight", 0, lora), "kvl<nq,ns"},
                     {vm::GemvQ8Dp4a, rows("attn_kv_a_mqa.weight", lora, lora + rope), "kpe<nq,ns"},
                     {vm::GemvQ8Dp4a, "attn_gate.weight", "gt<nq,ns"}});
            a.phase({{vm::RmsF32, "attn_kv_a_norm.weight", "kvn<kvl"}, {vm::QkNormRopeKv, "", "kpe<kpe"}});
        }
        // PagedKvStore only depends on kvn/kpe from the previous phase; run it beside the q rope / k_b absorb
        // instead of paying a separate GridBarrier before LatentAttention.
        a.phase({{vm::QkNormRopeKv, "", "qp<qp"}, {vm::MlaAbsorb, "attn_k_b.weight", "qa<qn"},
                 {vm::PagedKvStore, "", "<kvn,kpe"}});
        a.phase({{vm::LatentAttention, "attn_v_b.weight", "o<qa,qp"}});
        // + fused Q8. kEpilogueMlaGateFlag marks this phase as the PW-22 O * sigmoid(gt) -> Q8_1 fold owned by
        // vj_epilogue_mla_gate_q8 (core/vm_ling_dispatch.hpp); the flag bit is plan metadata and leaves the
        // vj_vm_mla_block math unchanged.
        a.phase({{vm::GatedNorm, "", "oq,os<o,gt",
                  uint32_t(vm::GateOnly) | uint32_t(vm::GateRowBroadcast) | vmling::kEpilogueMlaGateFlag}});
        a.phase({{vm::GemvQ8Dp4a, "attn_output.weight", "$x<oq,os"}});
        (void)L;
    }

    // Kimi delta attention (bailingmoe3.cpp graph, the recurrent branch); the block input is nq,ns. Three launches:
    // the six input projections (vj_vm_gdn_block, `a`), the recurrence as ONE standalone dispatch of
    // vj_kda_recur_chunk_kernel (convs + SiLU, l2 norm, safe gate, delta rule, rms * ssm_norm * sigmoid(ga); cq / ck /
    // cv / ko stay inside the kernel), then the output projection (vj_vm_gdn_block).
    void kda(B& a, int32_t li) {
        a.phase({{vm::GemvQ8Dp4a, "attn_q.weight", "q<nq,ns"},
                 {vm::GemvQ8Dp4a, "attn_k.weight", "k<nq,ns"},
                 {vm::GemvQ8Dp4a, "attn_v.weight", "v<nq,ns"},
                 {vm::GemvQ8Dp4a, "ssm_f_a.weight", "fa<nq,ns"},
                 {vm::GemvQ8Dp4a, "ssm_g_a.weight", "ga<nq,ns"},
                 {vm::GemvQ8Dp4a, "ssm_beta.weight", "be<nq,ns"}});
        push(a);
        B r(Kernel::Kda, li);
        r.phase({{vm::GdnConv, "ssm_conv1d_q.weight", "cq<q"},
                 {vm::GdnConv, "ssm_conv1d_k.weight", "ck<k"},
                 {vm::GdnConv, "ssm_conv1d_v.weight", "cv<v"}});
        r.phase({{vm::KdaDelta, "ssm_dt.bias", "ko<cq,ck,cv,fa,be"}});
        r.phase({{vm::GatedNorm, "ssm_norm.weight", "gn<ko,ga"}});  // sigmoid gate (no SiluGate)
        push(r);
        B o(Kernel::Gdn, li);
        o.phase({{vm::QuantizeF32, "", "oq,os<gn"}});
        o.phase({{vm::GemvQ8Dp4a, "attn_output.weight", "$x<oq,os"}});
        // head-sharded KDA: attn_output holds this rank's head columns, so $x is a partial sum
        if (!p.layer_replicated(li)) o.phase({{vm::ArTile, "", "$x<$x"}});
        push(o);
    }

    // FFN block for layer index L (clamps indexed by L; the nextn block passes its own index).
    void ffn(int32_t li, uint32_t L, bool dense) {
        const Opcode eg = expert_op(efmt);
        const bool iq = eg == vm::GemvIqPacked;
        const float lim_e = at(d.swiglu_clamp_exp, L), lim_s = at(d.swiglu_clamp_shexp, L);
        const uint32_t fl_e = clamped(lim_e) ? uint32_t(vm::SiluClampPost) : 0u;
        const uint32_t fl_s = clamped(lim_s) ? uint32_t(vm::SiluClampPost) : 0u;
        const std::string role_e = fl_e ? kExpertClampRole : "", role_s = fl_s ? kSharedClampRole : "";
        B f(iq && !dense ? Kernel::FfnIq : Kernel::Ffn, li);
        f.phase({{vm::ArResRmsQ8, "ffn_norm.weight", "fn,fs,$res<$x,$res"}});
        if (dense) {
            f.phase({{vm::GemvQ8Dp4a, "ffn_gate.weight", "fg<fn,fs"}, {vm::GemvQ8Dp4a, "ffn_up.weight", "fu<fn,fs"}});
            f.phase({{vm::ActMulQ8, role_s, "aq,as<fg,fu", fl_s | vmling::kEpilogueSwiGluFlag}});
            f.phase({{vm::GemvQ8Dp4a, "ffn_down.weight", "$x<aq,as"}});
            if (tp > 1) f.phase({{vm::ArTile, "", "$x<$x"}});
            push(f);
            return;
        }
        uint32_t router = vm::SigmoidRouter;
        if (D.expert_norm) router |= vm::RouterNorm;
        if (D.expert_groups > 1) router |= vm::GroupLimitedRouter;
        if (D.expert_gating != 2) need("a non-sigmoid expert router with exp_probs_b", li);
        // Launch 1 (vj_vm_ffn[_iq]_block): the lossless FP32 router logits and the whole shared expert.
        f.phase({{vm::RmsF32, "ffn_norm.weight", "fr<$res"},  // lossless FP32 router input
                 {vm::GemvQ8Dp4a, "ffn_gate_shexp.weight", "sg<fn,fs"},
                 {vm::GemvQ8Dp4a, "ffn_up_shexp.weight", "su<fn,fs"}});
        // A 4 / 3 / 2-bit DOT8 expert GEMV reads packed int4 + float2{scale, sum} activations (Sub4Activation, set by
        // the binder on QuantizeF32 "efq"), not the plain int8 + one-scale-per-32 nq/fn blocks ArResRmsQ8 writes: feed
        // it its own quantisation of the FP32 FFN input, exactly as core/vm_lower_qwen4exp.cpp does. (Reading fn,fs
        // there decoded garbage and ran past the scale buffer into neighbouring values: wrong AND history-dependent.)
        // QuantizeF32 is not a linear GEMV, so rmsnorm_absorb keeps ffn_norm unfolded for fr on this path.
        const bool sub4_eg = eg == vm::GemvQ4Dot8 || eg == vm::GemvQ3Dot8 || eg == vm::GemvQ2Dot8;
        // kEpilogueSwiGluFlag: the shared-expert SwiGLU + Q8_1 fold vj_epilogue_swiglu_q8 owns (all 40 MoE blocks).
        const uint32_t fl_ep = fl_s | vmling::kEpilogueSwiGluFlag;
        if (sub4_eg && !iq)
            f.phase({{vm::GemvF32, "ffn_gate_inp.weight", "lg<fr"},
                     {vm::ActMulQ8, role_s, "sq,ss<sg,su", fl_ep},
                     {vm::QuantizeF32, "", "efq,efs<fr"}});
        else
            f.phase({{vm::GemvF32, "ffn_gate_inp.weight", "lg<fr"}, {vm::ActMulQ8, role_s, "sq,ss<sg,su", fl_ep}});
        f.phase({{vm::GemvQ8Dp4a, "ffn_down_shexp.weight", "sd<sq,ss"}});
        const bool grouped = (router & vm::GroupLimitedRouter) != 0u;
        if (!grouped) f.phase({{vm::MoeRouterTopK, "exp_probs_b.bias", "ids,wt<lg", router}});
        push(f);
        // Launch 2 (vj_ling_group_router_top8_kernel): group-limited top-k, one 512-thread WG per token.
        if (grouped) {
            B r(Kernel::LingRouter, li);
            r.phase({{vm::MoeRouterTopK, "exp_probs_b.bias", "ids,wt<lg", router}});
            push(r);
        }
        B c(iq ? Kernel::FfnIq : Kernel::Ffn, li);
        // VJ_LING_KQ_FUSED (literal name: tests/test_cli_reference.py scans getenv names): "0" keeps the three-launch
        // gu / requant / down chain, anything else (or unset) fuses the requant into gu.
        const char* kq_env = std::getenv("VJ_LING_KQ_FUSED");
        const bool kq_fused = !(kq_env && std::strcmp(kq_env, "0") == 0);
        if (iq) {
            // Routed experts in their in-place GGUF blocks (VJ_IQ_PACKED streams K-quants / Q8_0 / Q4_0 as stored),
            // as standalone vj_ling_kq launches:
            //   fused (default, VJ_LING_KQ_FUSED unset or != "0"): two launches. gu: gate + up + SwiGLU
            //     (+ SiluClampPost) + the int8 requant in one dispatch -> eq,es (vj_ling_kq_gu_q8_*, the ActMulQ8 form
            //     the bytecode FfnIq path already declares); dn: this rank's K slice of down -> ed.
            //   VJ_LING_KQ_FUSED=0 (A/B reference): three launches. gu -> em (FP32, top_k rows); rq: em -> int8 +
            //     per-32 scales (vj_ling_kq_requant); dn as above. Bit-identical eq,es by construction.
            B gu(Kernel::LingKq, li), rq(Kernel::LingKq, li), dn(Kernel::LingKq, li);
            gu.phase({{eg, "ffn_gate_exps.weight", "eg<fn,fs,ids"}, {eg, "ffn_up_exps.weight", "eu<fn,fs,ids"}});
            if (kq_fused) {
                gu.phase({{vm::ActMulQ8, role_e, "eq,es<eg,eu", fl_e}});
                push(gu);
            } else {
                gu.phase({{vm::ActMulF32, role_e, "em<eg,eu", fl_e}});
                push(gu);
                rq.phase({{vm::QuantizeF32, "", "eq,es<em"}});
                push(rq);
            }
            dn.phase({{eg, "ffn_down_exps.weight", "ed<eq,es,ids"}});
            push(dn);
        } else {
            const std::string exp_in = sub4_eg ? "efq,efs,ids" : "fn,fs,ids";
            c.phase({{eg, "ffn_gate_exps.weight", "eg<" + exp_in, 0, ActivationLayout::Shared},
                     {eg, "ffn_up_exps.weight", "eu<" + exp_in, 0, ActivationLayout::Shared}});
            c.phase({{vm::ActMulQ8, role_e, "eq,es<eg,eu", fl_e}});
            c.phase({{eg, "ffn_down_exps.weight", "ed<eq,es,ids", 0, ActivationLayout::SelectedSlot}});
        }
        c.phase({{vm::MoeExpertCombine, "", "$x<ed,wt,sd"}});  // sum_k w_k ed_k + the shared expert
        if (tp > 1) c.phase({{vm::ArTile, "", "$x<$x"}});
        push(c);
    }

    // TP layout. The KDA layers are head-sharded when the KDA heads cover the ranks (Ling-3.2-Air: 32 heads -> 11 /
    // 11 / 10 at TP=3, vmsplit::gdn_heads): q / k / v / f_a / g_a / beta rows, conv taps, dt_bias and ssm_a of this
    // rank's heads, attn_output K columns of those heads + ArTile; the KDA state and conv ring are this rank's heads
    // only (vj_kda_recur_chunk_kernel takes d_inner = gridDim.x * 128). The MLA layers (32 query heads sharing one
    // latent, a per-head scalar gate) stay whole on every rank (TokenPlan::replicated_layers). Without a shardable
    // KDA geometry (or VEGAJET_REPLICATE_MIXER=1, or a stack without KDA layers: the r0.mtp clone) the whole mixer is
    // replicated as before.
    void replicated() {
        const bool any_kda = std::any_of(d.mixer.begin(), d.mixer.end(), [](blueprint::Mixer m) { return m == blueprint::Mixer::Kda; });
        const char* rep_env = std::getenv("VEGAJET_REPLICATE_MIXER");
        const bool force_rep = rep_env && std::strcmp(rep_env, "1") == 0;
        const bool kda_shardable = any_kda && D.gdn_k_groups >= tp && D.gdn_k_groups == D.gdn_v_heads &&
                                   D.gdn_k_dim == D.gdn_v_dim && D.gdn_k_dim == 128u;
        p.replicate_mixer = !(tp > 1 && kda_shardable && !force_rep);
        for (const char* t :
             {"attn_norm.weight", "ffn_norm.weight", "ffn_gate_inp.weight", "exp_probs_b.bias", "ssm_norm.weight",
              // MLA
              "attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight", "attn_kv_a_mqa.weight",
              "attn_kv_a_norm.weight", "attn_k_b.weight", "attn_v_b.weight", "attn_gate.weight",
              // nextn
              "nextn.eh_proj.weight", "nextn.enorm.weight", "nextn.hnorm.weight", "layer_output_norm.weight"})
            p.replicated_roles.push_back(t);
        if (p.replicate_mixer) {
            for (const char* t :
                 {"attn_q.weight", "attn_k.weight", "attn_v.weight", "ssm_f_a.weight", "ssm_g_a.weight",
                  "ssm_beta.weight", "ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight", "ssm_a",
                  "ssm_dt.bias", "attn_output.weight"})
                p.replicated_roles.push_back(t);
        } else {
            for (uint32_t L = 0; L < d.mixer.size(); ++L)
                if (d.mixer[L] == blueprint::Mixer::Mla) p.replicated_layers.push_back(L);
            for (uint32_t k = 0; k < D.nextn_layers; ++k) p.replicated_layers.push_back(D.n_layers + k);  // MLA nextn
        }
    }

    // VEGAJET_DENSE_W4=1 uploads dense Q8_0 projections as VJ_Q4_DOT8 (4.5 bpw XOR-8). vj_vm_gdn_block (the KDA
    // bytecode mixer) has no GemvQ4A8 path, so a KDA layer only decodes a VJ_Q4_DOT8 image through the straight-line
    // vj_ling_kda_pre_w4 / vj_ling_kda_post_w4 dispatches. Fail closed when those are disabled rather than run a
    // bytecode plan that would read the 4-bit plane as Q8: the lossless A/B reference is VEGAJET_DENSE_W4=0.
    static bool dense_w4_on() {
        const char* e = std::getenv("VEGAJET_DENSE_W4");
        return e && std::strcmp(e, "1") == 0;
    }
    static bool kda_straight_on() {
        const char* s = std::getenv("VJ_LING_STRAIGHT");
        const char* k = std::getenv("VJ_LING_STRAIGHT_KDA");
        return !(s && std::strcmp(s, "0") == 0) && !(k && std::strcmp(k, "0") == 0);
    }

    // Structural preconditions shared by both plans; false = nothing to lower.
    bool supported() {
        if (D.hc_streams > 1) need("hyper-connection streams in the KDA + MLA family", -1);
        if (D.gdn_k_dim != D.gdn_v_dim || D.gdn_k_groups != D.gdn_v_heads || !D.gdn_k_dim)
            need("a KDA state that is not square per head (kda.head_dim for keys and values)", -1);
        if (!D.kv_lora || !D.qk_rope || !D.qk_nope || !D.v_head_dim)
            need("MLA dims (kv_lora_rank, rope / nope widths, value_length_mla)", -1);
        if (dense_w4_on() && !kda_straight_on() &&
            std::any_of(d.mixer.begin(), d.mixer.end(), [](blueprint::Mixer m) { return m == blueprint::Mixer::Kda; }))
            need("VEGAJET_DENSE_W4=1 on a KDA layer needs the Ling straight-line KDA kernels (VJ_LING_STRAIGHT and "
                 "VJ_LING_STRAIGHT_KDA unset or != 0; vj_vm_gdn_block has no GemvQ4A8 path)", -1);
        // W4 MLA layers run through the dedicated straight-line W4 MLA kernels (ops/kernels/vj_ling_mla_w4.hip).
        // With VEGAJET_DENSE_W4=1 the uploader stores every dense Q8 projecting as VJ_Q4_DOT8, so a bytecode
        // vj_vm_mla_block launch is refused up front instead of silently misreading the dense planes.
        const bool any_mla = std::any_of(d.mixer.begin(), d.mixer.end(), [](blueprint::Mixer m) { return m == blueprint::Mixer::Mla; });
        if (dense_w4_on() && any_mla) {
            if (!vmling::mla_w4_straight_on())
                need("VEGAJET_DENSE_W4=1 on an MLA layer needs the straight-line W4 MLA kernels "
                     "(VJ_LING_W4_MLA_STRAIGHT unset or != 0)", -1);
            if (D.q_lora)
                need("VEGAJET_DENSE_W4=1 MLA straight kernels implement q_lora_rank = 0 only", -1);
            if (!D.d_model || (D.d_model & 31u) || D.d_model > 2560u || !D.kv_lora || (D.kv_lora & 31u) ||
                D.kv_lora > 512u || !D.qk_nope || (D.qk_nope & 31u) || !D.qk_rope || (D.qk_rope & 1u) ||
                D.qk_rope > 64u || !D.n_q_heads || D.n_q_heads > 240u || !D.v_head_dim ||
                uint64_t(D.n_q_heads) * D.v_head_dim > 4096u)
                need("VEGAJET_DENSE_W4=1 MLA straight kernels: unsupported MLA geometry "
                     "(d%32, kv_lora%32<=512, nope%32, rope even<=64, heads<=240, heads*v<=4096)", -1);
        }
        return d.mixer.size() == D.n_layers && d.ffn.size() == D.n_layers;
    }
};

}  // namespace

bool is_kda_mla_family(const blueprint::Description& d) {
    const auto kda = [](blueprint::Mixer m) { return m == blueprint::Mixer::Kda; };
    const auto kda_or_mla = [](blueprint::Mixer m) { return m == blueprint::Mixer::Kda || m == blueprint::Mixer::Mla; };
    // A stack without a KDA layer still belongs to the family when it carries the KDA geometry (kda.head_dim and the
    // safe gate's lower bound): that is the one-layer MLA clone of the nextn block r0.mtp lowers (vm_engine.cpp).
    const bool kda_dims = d.dims.kda_gate_lower_bound != 0.0f && d.dims.gdn_k_dim != 0u;
    return d.dims.hc_streams <= 1 && d.dims.n_layers > 0 && d.mixer.size() == d.dims.n_layers &&
           (std::any_of(d.mixer.begin(), d.mixer.end(), kda) || kda_dims) &&
           std::all_of(d.mixer.begin(), d.mixer.end(), kda_or_mla);
}

TokenPlan lower_bailingmoe3(const blueprint::Description& d, quant::NativeFormat expert_fmt, uint32_t tp) {
    Lowering w(d, expert_fmt, tp);
    w.p.n_layers = d.dims.n_layers;
    w.replicated();
    if (!w.supported()) {
        w.need("a description whose per-layer mixer / FFN lists do not cover the stack", -1);
        w.finish();
        return w.p;
    }
    for (uint32_t L = 0; L < d.dims.n_layers; ++L) {
        const int32_t li = static_cast<int32_t>(L);
        const bool kda = d.mixer[L] == blueprint::Mixer::Kda;
        B a(kda ? Kernel::Gdn : Kernel::Mla, li);
        a.phase({{vm::ArResRmsQ8, "attn_norm.weight", "nq,ns,$res<$x,$res"}});
        if (kda) {
            w.kda(a, li);  // pushes its three launches
        } else {
            w.mla(a, L);
            w.push(a);  // replicated mixer: no ArTile after the output projection
        }
        if (d.ffn[L] == blueprint::Ffn::LatentMoe) {
            w.need("a latent MoE FFN in the KDA + MLA family", li);
            continue;
        }
        w.ffn(li, L, d.ffn[L] == blueprint::Ffn::Dense);
    }
    {  // final norm + LM head (tied embeddings when output.weight is absent)
        // r0.mtp's one-layer clone of the nextn block (blk.<n_layers>.* renamed blk.0.*) carries that block's own
        // pre-head norm (layer_output_norm, llama.cpp shared_head_norm): its head reads it, layer-relative.
        const std::string last = "blk." + std::to_string(d.dims.n_layers - 1) + ".layer_output_norm.weight";
        const bool own_head_norm = std::any_of(d.tensors.begin(), d.tensors.end(),
                                               [&](const blueprint::TensorSpec& t) { return t.name == last; });
        B h(Kernel::Attn, own_head_norm ? static_cast<int32_t>(d.dims.n_layers - 1) : -1);
        h.phase({{vm::ArResRmsQ8, own_head_norm ? "layer_output_norm.weight" : "/output_norm.weight",
                  "hn,hs,$res<$x,$res"}});
        h.phase({{vm::GemvQ8Dp4a, "/output.weight|/token_embd.weight", "!logits<hn,hs"}});
        h.phase({{vm::ReduceArgmax, "", "<!logits"}});
        w.push(h);
    }
    w.finish();
    return w.p;
}

TokenPlan lower_bailingmoe3_mtp(const blueprint::Description& d, quant::NativeFormat expert_fmt, uint32_t tp) {
    Lowering w(d, expert_fmt, tp);
    w.p.n_layers = d.dims.nextn_layers ? 1u : 0u;
    w.replicated();
    if (!d.dims.nextn_layers || !w.supported()) {
        w.need("no nextn block to lower (nextn_predict_layers = 0)", -1);
        w.finish();
        return w.p;
    }
    const uint32_t L = d.dims.n_layers;  // the first nextn block
    const int32_t li = static_cast<int32_t>(L);
    // $x = eh_proj(concat(enorm(e), hnorm(h))) is written by r0.mtp ahead of this plan (vm_engine.cpp: the mtp_fuse
    // kernel + one eh_proj GEMV), exactly as for every other embedded-MTP family; the block starts at attn_norm.
    B a(Kernel::Mla, li);
    a.phase({{vm::ArResRmsQ8, "attn_norm.weight", "nq,ns,$res<$x,$res"}});
    w.mla(a, L);
    w.push(a);
    w.ffn(li, L, false);
    B h(Kernel::Attn, li);
    h.phase({{vm::ArResRmsQ8, "layer_output_norm.weight", "hn,hs,$res<$x,$res"}});
    h.phase({{vm::GemvQ8Dp4a, "/output.weight|/token_embd.weight", "!logits<hn,hs"}});
    h.phase({{vm::ReduceArgmax, "", "<!logits"}});
    w.push(h);
    w.finish();
    return w.p;
}

}  // namespace vegajet::vmplan
