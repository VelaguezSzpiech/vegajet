// CPU-only activation-layout contract tests.
#include "core/vm_activation_layout.hpp"
#include "core/vm_dataflow.hpp"
#include "tests/test_common.hpp"
#include <cstdio>
#include <string>
#include <utility>
#include <vector>

using namespace vegajet::vmplan;
namespace bp = vegajet::blueprint;
namespace q = vegajet::quant;
namespace vm = vegajet::vm;

static bool expert_gemv(vm::Opcode op) {
    return op == vm::GemvQ8Dp4a || op == vm::GemvQ4Dot8 || op == vm::GemvQ4A8 ||
           op == vm::GemvQ3Dot8 || op == vm::GemvQ2Dot8 || op == vm::GemvIqPacked;
}

static void check_accessors() {
    Launch l;
    l.ops = {vm::GemvIqPacked, vm::GemvIqPacked};
    l.activation_layout = {ActivationLayout::Shared}; // malformed: too short
    VJ_CHECK(activation_layout_malformed(l));
    VJ_CHECK(activation_layout_at(l, 0) == ActivationLayout::Unknown);
    VJ_CHECK(activation_layout_at(l, 1) == ActivationLayout::Unknown);
    l.activation_layout = {ActivationLayout::Shared, ActivationLayout::SelectedSlot, ActivationLayout::Shared};
    VJ_CHECK(activation_layout_malformed(l));
    VJ_CHECK(activation_layout_at(l, 0) == ActivationLayout::Unknown); // too long
    l.activation_layout.clear();
    VJ_CHECK(!activation_layout_malformed(l));
    VJ_CHECK(activation_layout_at(l, 0) == ActivationLayout::Unknown);
    VJ_CHECK(activation_layout_at(l, 2) == ActivationLayout::Unknown);
    Launch empty;
    VJ_CHECK(!activation_layout_malformed(empty));
    VJ_CHECK(activation_layout_at(empty, 0) == ActivationLayout::Unknown);
    l.activation_layout = {static_cast<ActivationLayout>(255), ActivationLayout::SelectedSlot};
    VJ_CHECK(activation_layout_at(l, 0) == ActivationLayout::Unknown);
    VJ_CHECK(activation_layout_at(l, 2) == ActivationLayout::Unknown);
    VJ_CHECK(split_activation(ActivationLayout::Unknown, true));
    VJ_CHECK(!split_activation(ActivationLayout::Unknown, false));
    VJ_CHECK(!split_activation(ActivationLayout::Shared, true));
    VJ_CHECK(split_activation(ActivationLayout::SelectedSlot, false));
    VJ_CHECK(split_activation(static_cast<ActivationLayout>(255), true));
    VJ_CHECK(!split_activation(static_cast<ActivationLayout>(255), false));

    l.ops = {vm::GemvIqPacked};
    l.roles = {"misleading_down_exps.weight"};
    l.activation_layout = {ActivationLayout::Shared};
    VJ_CHECK(!split_activation(activation_layout_at(l, 0), true));
    l.roles[0] = "renamed_arbitrary";
    VJ_CHECK(!split_activation(activation_layout_at(l, 0), true));
    l.activation_layout[0] = ActivationLayout::SelectedSlot;
    VJ_CHECK(split_activation(activation_layout_at(l, 0), false));
    l.roles[0] = "ffn_gate_exps.weight";
    VJ_CHECK(split_activation(activation_layout_at(l, 0), false));
}

static void verify(const TokenPlan& p, bool unknown) {
    TokenPlan copied = p;
    VJ_CHECK(copied.launches.size() == p.launches.size());
    unsigned gate = 0, up = 0, down = 0;
    for (size_t li = 0; li < p.launches.size(); ++li) {
        const auto& l = p.launches[li];
        VJ_CHECK(copied.launches[li].activation_layout == l.activation_layout);
        VJ_CHECK(l.activation_layout.size() == l.ops.size());
        VJ_CHECK(l.roles.size() == l.ops.size());
        for (size_t i = 0; i < l.ops.size(); ++i) {
            const auto layout = activation_layout_at(l, i);
            const auto& role = l.roles[i];
            const bool is_gate = role == "ffn_gate_exps.weight";
            const bool is_up = role == "ffn_up_exps.weight";
            const bool is_down = role == "ffn_down_exps.weight";
            const bool expert = is_gate || is_up || is_down;
            if (is_gate) ++gate;
            if (is_up) ++up;
            if (is_down) ++down;
            if (expert) {
                VJ_CHECK(expert_gemv(l.ops[i]));
                VJ_CHECK(layout == (unknown ? ActivationLayout::Unknown :
                                    (is_down ? ActivationLayout::SelectedSlot : ActivationLayout::Shared)));
            } else {
                // No other op, including barriers and shared-expert GEMVs, may be annotated.
                VJ_CHECK(layout == ActivationLayout::Unknown);
                VJ_CHECK(l.activation_layout[i] == ActivationLayout::Unknown);
            }
            if (layout != ActivationLayout::Unknown) {
                VJ_CHECK(expert_gemv(l.ops[i]));
                VJ_CHECK(role.find("_exps.weight") != std::string::npos);
                VJ_CHECK(expert);
            }
        }
    }
    VJ_CHECK(gate == 1 && up == 1 && down == 1);
}

// ---- C01 first slice: unannotated / latent / post-norm / ambiguous / misleading / MTP producer cases ----------------

static bp::Description base_desc() {
    bp::Description d;
    d.dims.n_layers = 1; d.dims.d_model = 256;
    d.dims.n_q_heads = 4; d.dims.n_kv_heads = 1; d.dims.head_dim = 64;
    d.mixer = {bp::Mixer::Gqa}; d.ffn = {bp::Ffn::Moe};
    d.sliding = {false}; d.sparse_indexer = {false};
    return d;
}

static void add_tensor(bp::Description& d, const char* name) {
    bp::TensorSpec t;
    t.name = name;
    d.tensors.push_back(t);
}

static std::vector<std::pair<const Launch*, size_t>> expert_ops(const TokenPlan& p) {
    std::vector<std::pair<const Launch*, size_t>> r;
    for (const auto& l : p.launches)
        for (size_t i = 0; i < l.ops.size(); ++i)
            if (l.roles[i].find("_exps.weight") != std::string::npos) r.push_back({&l, i});
    return r;
}

// What the engine does for one expert op (vm_engine.cpp: split_activation(activation_layout_at, role.find("down"))).
static bool engine_split(const Launch& l, size_t i) {
    return split_activation(activation_layout_at(l, i), l.roles[i].find("down") != std::string::npos);
}

static void count_layouts(const TokenPlan& p, unsigned& shared, unsigned& slot, unsigned& unknown) {
    shared = slot = unknown = 0;
    for (const auto& e : expert_ops(p)) {
        switch (activation_layout_at(*e.first, e.second)) {
            case ActivationLayout::Shared: ++shared; break;
            case ActivationLayout::SelectedSlot: ++slot; break;
            default: ++unknown; break;
        }
    }
}

// Every expert op unannotated (3 or 3 routed ops), none of any other op annotated, and the canonical-role legacy
// decision (gate/up shared, down split) still holds, so Unknown never changes behaviour for canonical producers.
static void expect_all_unknown(const TokenPlan& p) {
    verify(p, true);
    unsigned sh, sl, un;
    count_layouts(p, sh, sl, un);
    VJ_CHECK(sh == 0 && sl == 0 && un == 3);
    for (const auto& e : expert_ops(p)) {
        const bool down = e.first->roles[e.second] == "ffn_down_exps.weight";
        VJ_CHECK(engine_split(*e.first, e.second) == down);
    }
}

static void expect_annotated(const TokenPlan& p) {
    verify(p, false);
    unsigned sh, sl, un;
    count_layouts(p, sh, sl, un);
    VJ_CHECK(sh == 2 && sl == 1 && un == 0);
    for (const auto& e : expert_ops(p)) {
        const bool down = e.first->roles[e.second] == "ffn_down_exps.weight";
        VJ_CHECK(engine_split(*e.first, e.second) == down);
    }
}

static bool has_op(const TokenPlan& p, vm::Opcode op) {
    for (const auto& l : p.launches)
        for (auto o : l.ops) if (o == op) return true;
    return false;
}

// Consumer semantics: the generic builder feeds experts int8 activations (ArResRmsQ8 -> ActMulQ8). The IQ expert
// consumer (vm_engine.cpp x_stride = 4*cols; vj_vm_moe_iq.hip, vm_interp.cpp) reads an FP32 activation slice per
// expert. The annotated IQ lowerings (qwen4exp) produce FP32 through ActMulF32. Until the generic IQ producer changes
// its activation encoding, annotating its slice stride would assert a layout it does not have, so it stays Unknown.
static void check_generic_iq_activation_encoding() {
    auto d = base_desc();
    const auto iq = build_token_plan(d, q::NativeFormat::VJ_IQ_PACKED, 3);
    VJ_CHECK(has_op(iq, vm::ActMulQ8) && !has_op(iq, vm::ActMulF32));
    VJ_CHECK(has_op(iq, vm::ArResRmsQ8));
    d.dims.hc_streams = 4; d.dims.hc_rank = 32;
    const auto q4e = build_token_plan(d, q::NativeFormat::VJ_IQ_PACKED, 3);
    VJ_CHECK(has_op(q4e, vm::ActMulF32));
    bool moe_iq = false;
    for (const auto& l : q4e.launches) moe_iq |= l.kernel == Kernel::MoeIq;
    VJ_CHECK(moe_iq);
    for (const auto& l : iq.launches) VJ_CHECK(l.kernel != Kernel::MoeIq);
}

// Producer contract only: Launch has no bound VM flags; engine binding is a separate consumer.
static void check_qwen_shared_expert() {
    for (auto fmt : {q::NativeFormat::VJ_Q4_DOT8, q::NativeFormat::VJ_IQ_PACKED}) {
        for (uint32_t tp : {1u, 3u}) {
            auto d = base_desc();
            d.dims.hc_streams = 4; d.dims.hc_rank = 32;
            add_tensor(d, "blk.0.ffn_up_shexp.weight");
            auto p = build_token_plan(d, fmt, tp);
            VJ_CHECK(p.complete());
            unsigned gate = 0, up = 0, down = 0;
            for (auto& l : p.launches) {
                VJ_CHECK(l.roles.size() == l.ops.size());
                VJ_CHECK(l.activation_layout.size() == l.ops.size());
                for (size_t i = 0; i < l.ops.size(); ++i) {
                    const auto& role = l.roles[i];
                    if (role == "ffn_gate_shexp.weight") ++gate;
                    else if (role == "ffn_up_shexp.weight") ++up;
                    else if (role == "ffn_down_shexp.weight") ++down;
                    else continue;
                    VJ_CHECK(l.ops[i] == vm::GemvQ8Dp4a);
                    VJ_CHECK(l.activation_layout[i] == ActivationLayout::Unknown);
                    VJ_CHECK(activation_layout_at(l, i) == ActivationLayout::Unknown);
                }
            }
            VJ_CHECK(gate == 1 && up == 1 && down == 1);
            verify(p, false);  // routed gate/up Shared, down SelectedSlot
        }
    }
}

static void check_generic_cases() {
    // unannotated generic IQ (plain, non-latent), with and without a shared expert, every TP width
    for (uint32_t tp : {1u, 2u, 3u, 8u}) {
        auto d = base_desc();
        expect_all_unknown(build_token_plan(d, q::NativeFormat::VJ_IQ_PACKED, tp));
        expect_annotated(build_token_plan(d, q::NativeFormat::VJ_Q4_DOT8, tp));  // asymmetry across ranks: unchanged
        add_tensor(d, "blk.0.ffn_up_shexp.weight");
        expect_all_unknown(build_token_plan(d, q::NativeFormat::VJ_IQ_PACKED, tp));
        expect_annotated(build_token_plan(d, q::NativeFormat::VJ_Q4_DOT8, tp));
    }
    // generic latent MoE: dataflow is not modelled (empty io), so no layout may be claimed, for any format
    {
        auto d = base_desc();
        d.ffn = {bp::Ffn::LatentMoe};
        expect_all_unknown(build_token_plan(d, q::NativeFormat::VJ_Q4_DOT8, 1));
        expect_all_unknown(build_token_plan(d, q::NativeFormat::VJ_IQ_PACKED, 1));
        const auto p = build_token_plan(d, q::NativeFormat::VJ_Q4_DOT8, 1);
        for (const auto& l : p.launches)
            for (size_t i = 0; i < l.ops.size(); ++i)
                if (l.roles[i].find("_exps.weight") != std::string::npos) VJ_CHECK(l.io[i].empty());
    }
    // post-norm (sandwich) generic blocks: the residual path is not modelled, so Unknown
    for (const char* post : {"blk.0.post_ffw_norm.weight", "blk.0.post_attention_norm.weight"}) {
        auto d = base_desc();
        add_tensor(d, post);
        expect_all_unknown(build_token_plan(d, q::NativeFormat::VJ_Q4_DOT8, 1));
        expect_all_unknown(build_token_plan(d, q::NativeFormat::VJ_IQ_PACKED, 1));
    }
    // misleading labels: a tensor name that merely contains a post-norm token is treated conservatively (Unknown);
    // a near-miss without the delimiters, and expert-looking names on other tensors, do not change anything
    {
        auto d = base_desc();
        add_tensor(d, "blk.0.ffn_down_exps.post_ffw_norm.weight");
        expect_all_unknown(build_token_plan(d, q::NativeFormat::VJ_Q4_DOT8, 1));
        d = base_desc();
        add_tensor(d, "blk.0.post_ffw_norm_extra");
        add_tensor(d, "blk.0.ffn_down_exps_shadow.weight");
        expect_annotated(build_token_plan(d, q::NativeFormat::VJ_Q4_DOT8, 1));
    }
    // ambiguous families: neither qwen4exp nor hy4 predicates hold, so the generic builder decides
    {
        auto d = base_desc();
        d.dims.hc_rank = 32;  // low rank without hyper-connection streams: plain generic, still annotated (Q4)
        expect_annotated(build_token_plan(d, q::NativeFormat::VJ_Q4_DOT8, 1));
        d.dims.hc_rank = 0; d.dims.hc_streams = 4;  // streams without hc_rank and with a GQA mixer: not hy4
        expect_all_unknown(build_token_plan(d, q::NativeFormat::VJ_Q4_DOT8, 1));
        expect_all_unknown(build_token_plan(d, q::NativeFormat::VJ_IQ_PACKED, 1));
        d.dims.n_layers = 2;  // mixed GQA/MLA stack with streams: not all-MLA, so not hy4 either
        d.mixer = {bp::Mixer::Gqa, bp::Mixer::Mla}; d.ffn = {bp::Ffn::Moe, bp::Ffn::Moe};
        d.sliding = {false, false}; d.sparse_indexer = {false, false};
        d.dims.q_lora = 32;
        for (const auto& l : build_token_plan(d, q::NativeFormat::VJ_Q4_DOT8, 1).launches)
            for (size_t i = 0; i < l.ops.size(); ++i) VJ_CHECK(activation_layout_at(l, i) == ActivationLayout::Unknown);
    }
    // a trunk with no MoE layer has no expert op to annotate and never reports a layout
    {
        auto d = base_desc();
        d.ffn = {bp::Ffn::Dense};
        const auto p = build_token_plan(d, q::NativeFormat::VJ_Q4_DOT8, 1);
        for (const auto& l : p.launches)
            for (size_t i = 0; i < l.ops.size(); ++i) VJ_CHECK(activation_layout_at(l, i) == ActivationLayout::Unknown);
        VJ_CHECK(expert_ops(p).empty());
    }
    // refused shapes stay refused, not annotated: a plan with a mutilated layout vector is malformed
    {
        auto p = build_token_plan(base_desc(), q::NativeFormat::VJ_Q4_DOT8, 1);
        for (auto& l : p.launches) {
            if (l.activation_layout.empty()) continue;
            Launch m = l;
            m.activation_layout.pop_back();
            VJ_CHECK(activation_layout_malformed(m));
            for (size_t i = 0; i < m.ops.size(); ++i) VJ_CHECK(activation_layout_at(m, i) == ActivationLayout::Unknown);
        }
    }
}

// Misleading labels at the consumer: an annotation outranks the role string; only Unknown falls back to the name.
static void check_misleading_roles_on_plans() {
    const auto p = build_token_plan(base_desc(), q::NativeFormat::VJ_Q4_DOT8, 1);
    for (const auto& e : expert_ops(p)) {
        Launch l = *e.first;
        const bool truth = l.roles[e.second] == "ffn_down_exps.weight";
        for (const char* swapped : {"ffn_down_exps.weight", "ffn_gate_exps.weight", "x_down_y", "weird"}) {
            l.roles[e.second] = swapped;
            VJ_CHECK(engine_split(l, e.second) == truth);  // annotated: role text is irrelevant
        }
    }
    const auto u = build_token_plan(base_desc(), q::NativeFormat::VJ_IQ_PACKED, 1);
    for (const auto& e : expert_ops(u)) {
        Launch l = *e.first;
        l.roles[e.second] = "ffn_gate_exps.weight";
        VJ_CHECK(!engine_split(l, e.second));
        l.roles[e.second] = "ffn_down_exps.weight";
        VJ_CHECK(engine_split(l, e.second));  // known exposure: Unknown still depends on the label
    }
}

// Mirror of the embedded MTP drafter's synthetic description (vm_engine.cpp: n_layers = 1, Gqa mixer, last trunk FFN,
// tables cleared, tp = 1). The engine call itself needs a loaded model, so only the planner step is reproduced here.
static TokenPlan mtp_plan(const bp::Description& trunk, q::NativeFormat fmt) {
    bp::Description m = trunk;
    m.dims.n_layers = 1;
    m.mixer = {bp::Mixer::Gqa};
    m.ffn = {trunk.ffn.empty() ? bp::Ffn::Dense : trunk.ffn.back()};
    m.table_layers.clear();
    m.engram = {};
    m.no_rope.assign(1, 0);
    m.sliding = {false};
    m.sparse_indexer = {false};
    return build_token_plan(m, fmt, 1);
}

static void check_mtp_routes() {
    // trunk qwen4exp (streams + hc_rank): the MTP plan stays on the annotated lowering
    auto qd = base_desc();
    qd.dims.hc_streams = 4; qd.dims.hc_rank = 32;
    expect_annotated(mtp_plan(qd, q::NativeFormat::VJ_Q4_DOT8));
    expect_annotated(mtp_plan(qd, q::NativeFormat::VJ_IQ_PACKED));
    // trunk plain MoE: generic annotated for Q4, Unknown for IQ
    auto pd = base_desc();
    expect_annotated(mtp_plan(pd, q::NativeFormat::VJ_Q4_DOT8));
    expect_all_unknown(mtp_plan(pd, q::NativeFormat::VJ_IQ_PACKED));
    // trunk hy4 (iHC MLA, latent MoE): the main trunk is annotated, but its MTP plan is generic non-plain latent
    // and therefore Unknown: the engine falls back to the role-name decision on this route only
    auto hd = base_desc();
    hd.dims.hc_streams = 4; hd.dims.hc_rank = 0; hd.dims.q_lora = 32;
    hd.mixer = {bp::Mixer::Mla}; hd.ffn = {bp::Ffn::LatentMoe};
    expect_annotated(build_token_plan(hd, q::NativeFormat::VJ_Q4_DOT8, 3));
    expect_all_unknown(mtp_plan(hd, q::NativeFormat::VJ_Q4_DOT8));
    expect_all_unknown(mtp_plan(hd, q::NativeFormat::VJ_IQ_PACKED));
    // same trunk with a plain (non-latent) MoE final FFN: still streams > 1, so still not plain
    hd.ffn = {bp::Ffn::Moe};
    expect_all_unknown(mtp_plan(hd, q::NativeFormat::VJ_Q4_DOT8));
    // MTP with no trunk FFN descriptor (dense fallback): no expert op, nothing annotated
    auto nd = base_desc();
    nd.ffn.clear();
    VJ_CHECK(expert_ops(mtp_plan(nd, q::NativeFormat::VJ_Q4_DOT8)).empty());
}

// ---- C01 MTP consumer view -------------------------------------------------------------------------------------
// Mirror of the embedded MTP program loop (vm_engine.cpp ~4165-4410) restricted to what decides whether an expert op
// reads its layout: the plan must be complete and dataflow-clean; a launch with a malformed layout refuses; an op with
// no dataflow entry (empty io) is skipped (`mop_map.find` miss -> continue); an expert op whose opcode is not one of
// GemvQ8Dp4a / GemvQ4Dot8 / GemvQ4A8 reaches the final `else { mok = false; }` (refusal); only the three consumed
// opcodes evaluate split_activation(activation_layout_at(..), role.find("down")). Safety property pinned here:
// no MTP expert op is ever consumed with an Unknown layout, so the role-name fallback (vm_engine.cpp:4212) is not
// reachable from a build_token_plan product. The engine call itself needs a loaded model; this is the planner-side mirror.
struct MtpView {
    bool built = false;      // plan accepted for further MTP binding
    unsigned consumed = 0;   // expert ops that reach the split_activation call
    unsigned consumed_unknown = 0;
    unsigned skipped = 0;    // expert ops without dataflow (never emitted into the MTP program)
    unsigned refused = 0;    // expert ops with an opcode the MTP loop does not handle -> mok = false
};

static MtpView mtp_view(const TokenPlan& p) {
    MtpView v;
    if (!p.complete() || p.launches.empty()) return v;
    const auto flow = vegajet::vmflow::analyze(p, p.host_writes);
    if (!flow.errors.empty()) return v;
    v.built = true;
    for (size_t li = 0; li < p.launches.size(); ++li) {
        const auto& l = p.launches[li];
        if (activation_layout_malformed(l)) { v.built = false; return v; }
        for (size_t i = 0; i < l.ops.size(); ++i) {
            if (l.ops[i] == vm::GridBarrier) continue;
            const bool expert = i < l.roles.size() && l.roles[i].find("_exps.weight") != std::string::npos;
            if (!expert) continue;
            bool flowed = false;
            for (const auto& of : flow.ops) flowed |= of.launch == li && of.index == i;
            if (!flowed) { ++v.skipped; continue; }
            const auto op = l.ops[i];
            if (op != vm::GemvQ8Dp4a && op != vm::GemvQ4Dot8 && op != vm::GemvQ4A8) { ++v.refused; continue; }
            ++v.consumed;
            if (activation_layout_at(l, i) == ActivationLayout::Unknown) ++v.consumed_unknown;
        }
    }
    return v;
}

static void check_mtp_consumption() {
    const q::NativeFormat fmts[] = {q::NativeFormat::VJ_Q4_DOT8, q::NativeFormat::VJ_Q4_A8, q::NativeFormat::VJ_Q8_DP4A,
                                    q::NativeFormat::VJ_Q3_DOT8, q::NativeFormat::VJ_Q2_DOT8, q::NativeFormat::VJ_IQ_PACKED};
    const auto consumed_fmt = [](q::NativeFormat f) {
        return f == q::NativeFormat::VJ_Q4_DOT8 || f == q::NativeFormat::VJ_Q4_A8 || f == q::NativeFormat::VJ_Q8_DP4A;
    };
    struct Trunk { const char* name; bp::Description d; };
    std::vector<Trunk> trunks;
    {   auto d = base_desc(); trunks.push_back({"plain_moe", d});
        add_tensor(d, "blk.0.ffn_up_shexp.weight"); trunks.push_back({"plain_moe_shexp", d}); }
    {   auto d = base_desc(); d.dims.hc_streams = 4; d.dims.hc_rank = 32; trunks.push_back({"qwen4exp", d}); }
    {   auto d = base_desc(); d.dims.hc_streams = 4; d.dims.q_lora = 32; d.mixer = {bp::Mixer::Mla};
        d.ffn = {bp::Ffn::LatentMoe}; trunks.push_back({"hy4_latent", d});
        d.ffn = {bp::Ffn::Moe}; trunks.push_back({"hy4_moe_final", d}); }
    {   auto d = base_desc(); add_tensor(d, "blk.0.post_ffw_norm.weight"); trunks.push_back({"post_ffw", d}); }
    {   auto d = base_desc(); add_tensor(d, "blk.0.post_attention_norm.weight"); trunks.push_back({"post_attn", d}); }
    {   auto d = base_desc(); d.ffn = {bp::Ffn::LatentMoe}; trunks.push_back({"plain_latent", d}); }
    {   auto d = base_desc(); d.ffn = {bp::Ffn::Dense}; trunks.push_back({"dense", d}); }
    {   auto d = base_desc(); d.ffn.clear(); trunks.push_back({"no_ffn", d}); }

    for (const auto& t : trunks) {
        for (auto f : fmts) {
            const auto v = mtp_view(mtp_plan(t.d, f));
            // universal property: the name fallback is never reachable from a produced MTP plan
            VJ_CHECK(v.consumed_unknown == 0);
            const std::string n = t.name;
            const bool annotated_family = n == "plain_moe" || n == "plain_moe_shexp" || n == "qwen4exp";
            if (n == "qwen4exp") {
                // frozen lowering; with this synthetic description its MTP plan fails the dataflow check
                // (L0.fcq/fcs never read), so the drafter is not built. Either way nothing Unknown is consumed.
                VJ_CHECK(!v.built ? v.consumed == 0 : (consumed_fmt(f) ? v.consumed == 3 : v.consumed == 0));
            } else if (annotated_family && consumed_fmt(f)) {
                VJ_CHECK(v.built && v.consumed == 3 && v.skipped == 0 && v.refused == 0);
            } else if (n == "plain_moe" || n == "plain_moe_shexp") {
                // generic Q3/Q2/IQ: expert opcode not handled by the MTP loop -> refused, layout never read
                VJ_CHECK(v.consumed == 0 && v.refused == 3);
            } else if (n == "hy4_latent" || n == "hy4_moe_final" || n == "post_ffw" || n == "post_attn" ||
                       n == "plain_latent") {
                // unmodelled dataflow: expert ops have no flow entry, so they are skipped, not consumed
                VJ_CHECK(v.consumed == 0 && v.refused == 0);
            } else if (n == "dense" || n == "no_ffn") {
                VJ_CHECK(v.consumed == 0 && v.skipped == 0 && v.refused == 0);
            }
        }
    }
    // the observed non-consumption on the former "fallback" route (hy4 trunk), stated explicitly
    for (const char* which : {"hy4_latent", "hy4_moe_final"})
        for (const auto& t : trunks)
            if (std::string(t.name) == which) {
                const auto v = mtp_view(mtp_plan(t.d, q::NativeFormat::VJ_Q4_DOT8));
                VJ_CHECK(v.skipped == 3 && v.consumed == 0);
            }

    // negative control for the checker itself: strip annotations from a consumed plan and the view must flag it,
    // so a future producer that emits flowed-but-Unknown expert ops would fail this test.
    {
        auto p = mtp_plan(base_desc(), q::NativeFormat::VJ_Q4_DOT8);
        VJ_CHECK(mtp_view(p).consumed_unknown == 0 && mtp_view(p).consumed == 3);
        for (auto& l : p.launches) l.activation_layout.clear();
        VJ_CHECK(mtp_view(p).consumed_unknown == 3);
        // and a malformed layout is refused, not consumed
        auto m = mtp_plan(base_desc(), q::NativeFormat::VJ_Q4_DOT8);
        for (auto& l : m.launches) if (!l.activation_layout.empty()) l.activation_layout.pop_back();
        VJ_CHECK(!mtp_view(m).built);
    }
}

int main() {
    check_accessors();
    bp::Description d = base_desc();
    verify(build_token_plan(d, q::NativeFormat::VJ_Q4_DOT8, 3), false);
    verify(build_token_plan(d, q::NativeFormat::VJ_IQ_PACKED, 3), true);
    d.dims.hc_streams = 4; d.dims.hc_rank = 32;
    verify(build_token_plan(d, q::NativeFormat::VJ_IQ_PACKED, 3), false);
    verify(build_token_plan(d, q::NativeFormat::VJ_Q4_DOT8, 3), false);
    d.dims.hc_rank = 0; d.dims.q_lora = 32;
    d.mixer = {bp::Mixer::Mla}; d.ffn = {bp::Ffn::LatentMoe};
    verify(build_token_plan(d, q::NativeFormat::VJ_IQ_PACKED, 3), false);
    verify(build_token_plan(d, q::NativeFormat::VJ_Q4_DOT8, 3), false);
    check_qwen_shared_expert();
    check_generic_iq_activation_encoding();
    check_generic_cases();
    check_misleading_roles_on_plans();
    check_mtp_routes();
    check_mtp_consumption();
    std::puts("PASS test_n09_layout_contract");
}
