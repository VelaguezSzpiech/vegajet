// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ir_fusion_planner.hpp"
#include "ir/lower/gguf_adapter.hpp"

#include <algorithm>
#include <cctype>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

using namespace vegajet::fusion;
using universal::DType;
using universal::Dims;
using universal::Family;
using universal::Graph;
using universal::GraphBuilder;
using universal::Node;
using universal::NodeId;
using universal::OpAttrs;
using universal::OpKind;
using universal::Storage;
using universal::ValueDesc;
using universal::ValueId;
using universal::WeightRef;

#define CHECK(cond)                                                                        \
    do {                                                                                   \
        if (!(cond))                                                                       \
            throw std::runtime_error(std::string("CHECK failed: ") + #cond + " at line " + \
                                     std::to_string(__LINE__));                            \
    } while (false)

namespace {

std::string lowered(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}
bool has(const std::string& haystack, const std::string& needle) {
    return haystack.find(needle) != std::string::npos;
}
size_t count_kind(const std::vector<OpKind>& kinds, OpKind k) {
    return static_cast<size_t>(std::count(kinds.begin(), kinds.end(), k));
}

// No plan may present the unfused fallback as a tuned result, and no architecture name may
// reach the trace: the planner has no argument that could carry one.
void audit_language(const FusionPlan& plan) {
    const std::string text = lowered(plan.describe());
    CHECK(!has(text, "tuned"));
    CHECK(!has(text, "optimis"));
    CHECK(!has(text, "optimiz"));
    for (const char* arch : {"llama", "qwen", "mixtral", "gpt-oss", "gpt_oss"}) CHECK(!has(text, arch));
}

// Node-list assembly for shapes the schema-2 builder does not admit yet (standalone
// Quantize, SSMRecurrence): the planner consumes typed op kinds, so the fixture writes them
// directly instead of bending the group to the builder's current op set.
struct Raw {
    Graph graph;
    explicit Raw(Family family) {
        graph.schema_version = 2;
        graph.family = family;
    }
    ValueId value(DType dtype, Dims shape, Storage storage, const char* name) {
        ValueDesc v;
        v.id = static_cast<ValueId>(graph.values.size());
        v.dtype = dtype;
        v.shape = std::move(shape);
        v.storage = storage;
        v.debug_name = name;
        graph.values.push_back(std::move(v));
        const ValueId id = static_cast<ValueId>(graph.values.size() - 1);
        if (storage == Storage::Input) graph.inputs.push_back(id);
        return id;
    }
    ValueId token(const char* name) { return value(DType::F32, {1, 64}, Storage::Input, name); }
    ValueId hidden(const char* name) { return value(DType::F32, {1, 64}, Storage::Temporary, name); }
    ValueId weight(Dims shape, const char* name) {
        const ValueId id = value(DType::F32, shape, Storage::Weight, name);
        WeightRef w;
        w.id = static_cast<universal::WeightId>(graph.weights.size());
        w.value = id;
        w.tensor_name = name;
        graph.weights.push_back(std::move(w));
        return id;
    }
    void node(OpKind kind, std::vector<ValueId> ins, std::vector<ValueId> outs, OpAttrs attrs,
              const char* role, int32_t layer = 0) {
        Node n;
        n.id = static_cast<NodeId>(graph.nodes.size());
        n.layer = layer;
        n.kind = kind;
        n.inputs = std::move(ins);
        n.outputs = std::move(outs);
        n.attrs = std::move(attrs);
        n.role = role;
        graph.nodes.push_back(std::move(n));
    }
    Graph finish(std::vector<ValueId> outputs) {
        graph.outputs = std::move(outputs);
        return graph;
    }
};

// norm -> activation quantize -> projection, the group a quantizing lowering emits.
Graph quant_layer(Family family, bool escape) {
    Raw r(family);
    const auto x = r.token("x");
    const auto nw = r.weight({64}, "attn_norm.weight");
    const auto n = r.hidden("normed");
    const auto q8 = r.hidden("act_q8");
    const auto w = r.weight({64, 64}, "q_proj.weight");
    const auto y = r.hidden("y");
    r.node(OpKind::RMSNorm, {x, nw}, {n}, universal::NormAttrs{1e-5f}, "attn_norm");
    r.node(OpKind::Quantize, {n}, {q8}, universal::NoAttrs{}, "activation_q8");
    r.node(OpKind::Linear, {q8, w}, {y}, universal::NoAttrs{}, "q_proj");
    if (!escape) return r.finish({y});
    const auto e = r.hidden("escaped");
    r.node(OpKind::ResidualAdd, {n, y}, {e}, universal::NoAttrs{}, "escape");
    return r.finish({e});
}

// router -> gate -> up -> activation -> down -> combine, the routed-FFN block. Built with the
// schema-2 builder: this group is a legal graph today.
Graph moe_layer() {
    GraphBuilder b;
    b.graph.family = Family::PureMoE;
    auto z = b.value("z", DType::F32, {1, 64}, Storage::Input);
    auto rw = b.weight("router.weight", {4, 64});
    auto scores = b.value("scores", DType::F32, {1, 4});
    b.node(OpKind::Linear, {z, rw}, {scores}, universal::NoAttrs{}, "router_scores", 0);
    auto ids = b.value("ids", DType::U32, {1, 2});
    auto probs = b.value("probs", DType::F32, {1, 2});
    b.node(OpKind::MoERouter, {scores}, {ids, probs}, universal::RouterAttrs{2, true}, "router", 0);
    auto gw = b.weight("gate_exps.weight", {4, 64, 64});
    auto gate = b.value("gate", DType::F32, {1, 2, 64});
    b.node(OpKind::ExpertLinear, {z, ids, gw}, {gate}, universal::NoAttrs{}, "gate_up", 0);
    auto uw = b.weight("up_exps.weight", {4, 64, 64});
    auto up = b.value("up", DType::F32, {1, 2, 64});
    b.node(OpKind::ExpertLinear, {z, ids, uw}, {up}, universal::NoAttrs{}, "gate_up", 0);
    auto act = b.value("act", DType::F32, {1, 2, 64});
    b.node(OpKind::ActMul, {gate, up}, {act}, universal::ActivationAttrs{}, "expert_actmul", 0);
    auto dw = b.weight("down_exps.weight", {4, 64, 64});
    auto down = b.value("down", DType::F32, {1, 2, 64});
    b.node(OpKind::ExpertLinear, {act, ids, dw}, {down}, universal::NoAttrs{}, "down", 0);
    auto mixed = b.value("mixed", DType::F32, {1, 64});
    b.node(OpKind::ExpertCombine, {down, probs}, {mixed}, universal::NoAttrs{}, "expert_combine", 0);
    return b.finish({mixed});
}

// mixer -> residual add -> norm -> projection: the recurrence/attention difference is one op
// kind, and the tail after it is identical for both families.
Graph mix_layer(Family family, OpKind mixer) {
    Raw r(family);
    const auto x = r.token("x");
    const auto attended = r.hidden("attended");
    if (mixer == OpKind::SSMRecurrence) {
        r.node(OpKind::SSMRecurrence, {x}, {attended}, universal::StateAttrs{0}, "linear_attention");
    } else {
        const auto q = r.token("q");
        const auto k = r.token("k");
        r.node(OpKind::AttentionGQA, {q, k, x}, {attended},
               universal::AttentionAttrs{0.125f, true, 0, 0, false}, "attention");
    }
    const auto residual = r.hidden("residual");
    r.node(OpKind::ResidualAdd, {x, attended}, {residual}, universal::NoAttrs{}, "attn_residual");
    const auto nw = r.weight({64}, "ffn_norm.weight");
    const auto n = r.hidden("normed");
    r.node(OpKind::RMSNorm, {residual, nw}, {n}, universal::NormAttrs{1e-5f}, "ffn_norm");
    const auto w = r.weight({64, 64}, "down_proj.weight");
    const auto y = r.hidden("ffn");
    r.node(OpKind::Linear, {n, w}, {y}, universal::NoAttrs{}, "ffn_down");
    return r.finish({y});
}

void budget_constants() {
    const Budget& b = kDefaultBudget;
    CHECK(b.max_vgpr == 64);
    CHECK(b.max_text_bytes == 24576);
    CHECK(b.max_workgroups == 240);
}

// (a1) the norm+quant+proj group fuses and reports real modeled numbers.
void norm_quant_proj_fuses() {
    const auto g = quant_layer(Family::DenseGQA, false);
    CHECK(g.nodes.size() == 3);
    const auto plan = plan_fusion(g);
    CHECK(plan.candidates.size() == 1);
    const auto& c = plan.candidates.front();
    CHECK(c.group == "norm_quant_proj");
    CHECK(c.outcome == Outcome::Fused);
    CHECK(std::string(c.label()) == "fused");
    CHECK(c.reason.empty());
    CHECK(c.opcodes.size() == 2);
    CHECK(c.opcodes[0] == vegajet::vm::ArResRmsQ8);
    CHECK(c.opcodes[1] == vegajet::vm::GemvQ8Dp4a);
    CHECK(c.vgpr <= kDefaultBudget.max_vgpr);
    CHECK(c.text < kDefaultBudget.max_text_bytes);
    CHECK(c.workgroups <= kDefaultBudget.max_workgroups);
    CHECK(plan.covers_all());
    CHECK(plan.fused_count() == 1 && plan.unfused_count() == 0);
    CHECK(plan.fused_nodes == g.nodes.size());
    audit_language(plan);
    std::cout << "ok  norm_quant_proj_fuses\n" << plan.describe() << "\n";
}

// (a2) each hard budget refuses a candidate with a reason instead of degrading silently.
void budget_refusals() {
    const auto g = quant_layer(Family::DenseGQA, false);

    CostTable heavy_vgpr = default_cost_table();
    heavy_vgpr.set(OpKind::Linear, Cost{64, 3600});
    auto plan = plan_fusion(g, 1, kDefaultBudget, heavy_vgpr);
    CHECK(plan.candidates.size() == 1);
    CHECK(plan.candidates.front().outcome == Outcome::Unfused);
    CHECK(has(plan.candidates.front().reason, "vgpr 72 > 64"));
    CHECK(std::string(plan.candidates.front().label()) == "unfused (fallback)");
    CHECK(plan.fused_count() == 0);
    audit_language(plan);
    std::cout << "ok  vgpr refusal: " << plan.candidates.front().reason << "\n";

    CostTable heavy_text = default_cost_table();
    heavy_text.set(OpKind::Linear, Cost{48, 30000});
    plan = plan_fusion(g, 1, kDefaultBudget, heavy_text);
    CHECK(plan.candidates.front().outcome == Outcome::Unfused);
    CHECK(has(plan.candidates.front().reason, "text 32128 B >= 24576 B"));
    audit_language(plan);
    std::cout << "ok  text refusal: " << plan.candidates.front().reason << "\n";

    // The grid budget is the only one that moves with the step shape.
    const auto moe = moe_layer();
    const auto decode = plan_fusion(moe, 1);
    CHECK(decode.candidates.size() == 2);
    const auto& block = decode.candidates.at(1);
    CHECK(block.group == "moe_block");
    CHECK(block.outcome == Outcome::Fused);
    CHECK(block.needs_new_kernel);
    CHECK(std::string(block.label()) == "fused (new kernel)");
    CHECK(block.workgroups == 1);

    const auto prefill = plan_fusion(moe, 512);
    const auto& wide = prefill.candidates.at(1);
    CHECK(wide.outcome == Outcome::Unfused);
    CHECK(has(wide.reason, "workgroups 256 > 240"));
    audit_language(prefill);
    std::cout << "ok  grid refusal: " << wide.reason << "\n";
}

// A group whose interior value also feeds a node outside it cannot become one kernel.
void escaping_value_is_refused() {
    const auto g = quant_layer(Family::DenseGQA, true);
    const auto plan = plan_fusion(g);
    CHECK(plan.candidates.size() == 2);
    const auto& c = plan.candidates.front();
    CHECK(c.group == "norm_quant_proj");
    CHECK(c.outcome == Outcome::Unfused);
    CHECK(has(c.reason, "escapes the group"));
    CHECK(std::string(c.label()) == "unfused (fallback)");
    CHECK(plan.candidates.at(1).outcome == Outcome::Unfused);
    CHECK(has(plan.candidates.at(1).reason, "no fusion rule"));
    CHECK(plan.covers_all());
    audit_language(plan);
    std::cout << "ok  escaping_value_is_refused\n" << plan.describe() << "\n";
}

// (b1) one typed op vocabulary, selected by capability bits only.
void one_vocabulary_for_every_family() {
    using universal::lower::LayerShape;
    LayerShape dense;  // GQA + dense FFN
    LayerShape hybrid; // GDN mixer + routed FFN with a shared expert
    hybrid.recurrent_mixer = true;
    hybrid.routed_ffn = true;
    hybrid.shared_expert = true;

    const auto dk = universal::lower::layer_op_kinds(dense);
    const auto hk = universal::lower::layer_op_kinds(hybrid);
    CHECK(dk.front() == OpKind::RMSNorm && hk.front() == OpKind::RMSNorm);
    CHECK(dk.back() == OpKind::ResidualAdd && hk.back() == OpKind::ResidualAdd);
    CHECK(count_kind(dk, OpKind::AttentionGQA) == 1);
    CHECK(count_kind(hk, OpKind::SSMRecurrence) == 1);
    CHECK(count_kind(dk, OpKind::MoERouter) == 0);
    CHECK(count_kind(hk, OpKind::MoERouter) == 1);
    CHECK(count_kind(hk, OpKind::ExpertCombine) == 1);
    CHECK(count_kind(dk, OpKind::ExpertCombine) == 0);
    for (OpKind k : {OpKind::RMSNorm, OpKind::ResidualAdd, OpKind::ActMul}) {
        CHECK(count_kind(dk, k) >= 1);
        CHECK(count_kind(hk, k) >= 1);
    }
    // Both vocabularies are drawn from the same schema-2 op set: nothing family-specific exists.
    const std::vector<OpKind> known{OpKind::RMSNorm,       OpKind::Linear,        OpKind::QKNorm,
                                    OpKind::RoPE,          OpKind::PagedKVWrite,  OpKind::AttentionGQA,
                                    OpKind::AttentionMLA,  OpKind::SSMRecurrence, OpKind::ResidualAdd,
                                    OpKind::MoERouter,     OpKind::ExpertLinear,  OpKind::ActMul,
                                    OpKind::ExpertCombine};
    for (OpKind k : dk) CHECK(std::find(known.begin(), known.end(), k) != known.end());
    for (OpKind k : hk) CHECK(std::find(known.begin(), known.end(), k) != known.end());
    std::cout << "ok  one_vocabulary_for_every_family\n";
}

// (b2) the planner reads no family: same nodes, different descriptor family, same plan.
void family_field_is_not_read() {
    const auto dense = mix_layer(Family::DenseGQA, OpKind::AttentionGQA);
    const auto gdn = mix_layer(Family::HybridGDNMoE, OpKind::AttentionGQA);
    const auto p_dense = plan_fusion(dense);
    const auto p_gdn = plan_fusion(gdn);
    CHECK(p_dense.describe() == p_gdn.describe());
    CHECK(p_dense.fused_count() == p_gdn.fused_count());
    CHECK(p_dense.fused_count() >= 1);

    // A different mixer capability changes one op kind and nothing about the fusion decisions.
    const auto gqa = plan_fusion(mix_layer(Family::DenseGQA, OpKind::AttentionGQA));
    const auto gdn_mix = plan_fusion(mix_layer(Family::DenseGQA, OpKind::SSMRecurrence));
    CHECK(gqa.candidates.size() == gdn_mix.candidates.size());
    for (size_t i = 0; i < gqa.candidates.size(); ++i) {
        CHECK(gqa.candidates[i].group == gdn_mix.candidates[i].group);
        CHECK(gqa.candidates[i].outcome == gdn_mix.candidates[i].outcome);
        CHECK(gqa.candidates[i].opcodes == gdn_mix.candidates[i].opcodes);
    }
    const Candidate* fused = nullptr;
    for (const auto& c : gqa.candidates) if (c.group == "ar_rms") fused = &c;
    CHECK(fused != nullptr);
    CHECK(fused->outcome == Outcome::Fused);
    CHECK(fused->opcodes.size() == 1);
    CHECK(fused->opcodes[0] == vegajet::vm::ArResRmsQ8);
    audit_language(gqa);
    audit_language(gdn_mix);
    std::cout << "ok  family_field_is_not_read\n" << gqa.describe() << "\n";
}

// Cost table and capability map stay total over every schema-2 op kind.
void vocabulary_is_total() {
    for (uint32_t i = 0; i < kOpKindCount; ++i) {
        const auto k = static_cast<OpKind>(i);
        CHECK(std::string(op_name(k)) != "unknown");
        CHECK(capabilities(k) != 0);
    }
    CostTable t = default_cost_table();
    CHECK(t.get(OpKind::Linear).vgpr > 0 && t.get(OpKind::Linear).text > 0);
    CHECK(t.get(OpKind::View).vgpr == 0 && t.get(OpKind::View).text == 0);
    t.set(OpKind::Linear, Cost{1, 1});
    CHECK(t.get(OpKind::Linear).vgpr == 1);
    std::cout << "ok  vocabulary_is_total\n";
}

} // namespace

int main() {
    try {
        budget_constants();
        norm_quant_proj_fuses();
        budget_refusals();
        escaping_value_is_refused();
        one_vocabulary_for_every_family();
        family_field_is_not_read();
        vocabulary_is_total();
        std::cout << "test_ir_fusion_planner: all checks passed\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "test_ir_fusion_planner: FAILED: " << e.what() << "\n";
        return 1;
    }
}
