// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ir_fusion_planner.hpp"

#include <algorithm>
#include <string>

namespace vegajet::fusion {
namespace {

// A fused kernel runs its phases in one launch, so the register peak is the largest member
// plus one index/pointer set kept live across the phase switch; every extra phase pays its
// own branch and stride re-derivation in .text.
constexpr uint32_t kFusionVgprOverhead = 8;
constexpr uint32_t kFusionTextPerPhase = 64;
// Modeled rows per workgroup of a weight-streaming phase: this is what makes the grid
// budget scale with the step's token count, and it is the only shape-dependent budget.
constexpr uint32_t kTokensPerWorkgroup = 2;

uint32_t slot(OpKind k) { return static_cast<uint32_t>(k); }

// Index of the last non-alias node in [begin, end), or end when the range is aliases only.
size_t last_phase(const universal::Graph& g, size_t begin, size_t end) {
    size_t last = end;
    for (size_t i = begin; i < end; ++i) if (!is_alias(g.nodes[i].kind)) last = i;
    return last;
}

std::string budget_report(uint32_t vgpr, uint32_t text, uint32_t wg, const Budget& b) {
    return "vgpr " + std::to_string(vgpr) + " <= " + std::to_string(b.max_vgpr) +
           ", text " + std::to_string(text) + " B < " + std::to_string(b.max_text_bytes) +
           " B, wg " + std::to_string(wg) + " <= " + std::to_string(b.max_workgroups);
}

// Legality of a fused group, independent of its resource cost: one layer, no barrier, only
// schema-2 dtypes, and a single-use chain whose interior values are consumed only inside it.
bool legal_group(const universal::Graph& g, size_t begin, size_t end,
                 const std::vector<uint32_t>& uses, std::string* reason) {
    const size_t last = last_phase(g, begin, end);
    const int32_t layer = g.nodes[begin].layer;
    size_t phases = 0;
    for (size_t i = begin; i < end; ++i) {
        const universal::Node& n = g.nodes[i];
        if (is_alias(n.kind)) continue;
        ++phases;
        if (n.layer >= 0 && layer >= 0 && n.layer != layer) {
            *reason = "crosses a layer boundary";
            return false;
        }
        if (is_barrier(n.kind)) {
            *reason = "contains a barrier op";
            return false;
        }
        for (auto id : n.inputs) {
            if (id >= g.values.size()) {
                *reason = "input value out of range";
                return false;
            }
            if (g.values[id].dtype != universal::DType::F32 && g.values[id].dtype != universal::DType::U32) {
                *reason = "unsupported dtype";
                return false;
            }
        }
        if (i == last) continue; // the group's results are what the fused kernel returns
        for (auto id : n.outputs) {
            if (id >= g.values.size()) {
                *reason = "output value out of range";
                return false;
            }
            if (g.values[id].dtype != universal::DType::F32 && g.values[id].dtype != universal::DType::U32) {
                *reason = "unsupported dtype";
                return false;
            }
            uint32_t inside = 0;
            for (size_t j = begin; j < end; ++j)
                for (auto in : g.nodes[j].inputs) if (in == id) ++inside;
            if (inside == 0) {
                *reason = "value " + std::to_string(id) + " is never consumed";
                return false;
            }
            if (uses[id] != inside) {
                *reason = "value " + std::to_string(id) + " escapes the group";
                return false;
            }
        }
    }
    if (phases < 2) {
        *reason = "single-phase group";
        return false;
    }
    return true;
}

bool streams_weights(const universal::Graph& g, size_t begin, size_t end) {
    for (size_t i = begin; i < end; ++i) {
        if (is_alias(g.nodes[i].kind)) continue;
        if (capabilities(g.nodes[i].kind) & kStreamsWeights) return true;
    }
    return false;
}

} // namespace

uint32_t capabilities(OpKind k) {
    switch (k) {
    case OpKind::View:
    case OpKind::Embed: return kAlias;
    case OpKind::GridBarrier:
    case OpKind::AllReduce: return kBarrier;
    case OpKind::Linear: return kRowVectors | kStreamsWeights;
    case OpKind::RMSNorm: return kRowVectors | kRowReduce;
    case OpKind::ResidualAdd: return kRowVectors;
    case OpKind::RoPE: return kRowVectors;
    case OpKind::QKNorm: return kRowVectors | kRowReduce;
    case OpKind::PagedKVWrite: return kRowVectors;
    case OpKind::AttentionGQA:
    case OpKind::AttentionMLA:
    case OpKind::SSMRecurrence: return kMixer;
    case OpKind::MoERouter: return kRowVectors | kRowReduce | kRoutes;
    case OpKind::MoEFFN: return kRowVectors | kExpertGather | kStreamsWeights;
    case OpKind::ActMul: return kRowVectors;
    case OpKind::Quantize: return kRowVectors | kQuantizes;
    case OpKind::Softmax: return kRowVectors | kRowReduce;
    case OpKind::SiLU: return kRowVectors;
    case OpKind::ExpertLinear: return kRowVectors | kExpertGather | kStreamsWeights;
    case OpKind::ExpertCombine: return kRowVectors | kRowReduce;
    case OpKind::StateRead:
    case OpKind::StateWrite: return kRowVectors;
    case OpKind::Bias: return kRowVectors;
    }
    return 0;
}

bool is_alias(OpKind k) { return (capabilities(k) & kAlias) != 0; }
bool is_barrier(OpKind k) { return (capabilities(k) & kBarrier) != 0; }

Cost CostTable::get(OpKind k) const { return table[slot(k)]; }
void CostTable::set(OpKind k, Cost c) { table[slot(k)] = c; }

CostTable default_cost_table() {
    CostTable t;
    t.set(OpKind::Linear, {48, 3600});
    t.set(OpKind::RMSNorm, {24, 1100});
    t.set(OpKind::ResidualAdd, {16, 700});
    t.set(OpKind::RoPE, {28, 1600});
    t.set(OpKind::QKNorm, {26, 1200});
    t.set(OpKind::PagedKVWrite, {22, 900});
    t.set(OpKind::AttentionGQA, {64, 7200});
    t.set(OpKind::AttentionMLA, {64, 7600});
    t.set(OpKind::SSMRecurrence, {56, 5200});
    t.set(OpKind::MoERouter, {26, 1400});
    t.set(OpKind::MoEFFN, {48, 3800});
    t.set(OpKind::ActMul, {20, 1200});
    t.set(OpKind::Quantize, {18, 900});
    t.set(OpKind::Softmax, {20, 900});
    t.set(OpKind::SiLU, {18, 800});
    t.set(OpKind::ExpertLinear, {48, 3800});
    t.set(OpKind::ExpertCombine, {22, 900});
    t.set(OpKind::Bias, {16, 700});
    t.set(OpKind::StateRead, {16, 600});
    t.set(OpKind::StateWrite, {16, 600});
    t.set(OpKind::AllReduce, {24, 1200});
    // GridBarrier is host-side and View/Embed are aliases: none of them owns a phase.
    return t;
}

const std::vector<Rule>& fusion_rules() {
    using vegajet::vm::Opcode;
    // Longest shapes first, so the rule that consumes more of the chain wins.
    static const std::vector<Rule> rules = {
        {"moe_block",
         {OpKind::MoERouter, OpKind::ExpertLinear, OpKind::ExpertLinear, OpKind::ActMul,
          OpKind::ExpertLinear, OpKind::ExpertCombine},
         {}},
        {"moe_block_short",
         {OpKind::MoERouter, OpKind::ExpertLinear, OpKind::ActMul, OpKind::ExpertLinear,
          OpKind::ExpertCombine},
         {}},
        {"norm_quant_proj",
         {OpKind::RMSNorm, OpKind::Quantize, OpKind::Linear},
         {Opcode::ArResRmsQ8, Opcode::GemvQ8Dp4a}},
        {"gdn_block", {OpKind::SSMRecurrence, OpKind::RMSNorm, OpKind::ResidualAdd}, {}},
        {"ar_rms", {OpKind::ResidualAdd, OpKind::RMSNorm}, {Opcode::ArResRmsQ8}},
        {"quant_proj", {OpKind::Quantize, OpKind::Linear}, {Opcode::QuantizeF32, Opcode::GemvQ8Dp4a}},
        {"qk_rope", {OpKind::QKNorm, OpKind::RoPE}, {Opcode::QkNormRopeKv}},
        {"rms_rope", {OpKind::RMSNorm, OpKind::RoPE}, {Opcode::QkNormRopeKv}},
    };
    return rules;
}

const char* op_name(OpKind k) {
    switch (k) {
    case OpKind::Linear: return "Linear";
    case OpKind::RMSNorm: return "RMSNorm";
    case OpKind::ResidualAdd: return "ResidualAdd";
    case OpKind::AllReduce: return "AllReduce";
    case OpKind::RoPE: return "RoPE";
    case OpKind::QKNorm: return "QKNorm";
    case OpKind::PagedKVWrite: return "PagedKVWrite";
    case OpKind::AttentionGQA: return "AttentionGQA";
    case OpKind::AttentionMLA: return "AttentionMLA";
    case OpKind::SSMRecurrence: return "SSMRecurrence";
    case OpKind::MoERouter: return "MoERouter";
    case OpKind::MoEFFN: return "MoEFFN";
    case OpKind::ActMul: return "ActMul";
    case OpKind::Quantize: return "Quantize";
    case OpKind::GridBarrier: return "GridBarrier";
    case OpKind::Softmax: return "Softmax";
    case OpKind::SiLU: return "SiLU";
    case OpKind::ExpertLinear: return "ExpertLinear";
    case OpKind::ExpertCombine: return "ExpertCombine";
    case OpKind::StateRead: return "StateRead";
    case OpKind::StateWrite: return "StateWrite";
    case OpKind::Embed: return "Embed";
    case OpKind::View: return "View";
    case OpKind::Bias: return "Bias";
    }
    return "unknown";
}

const char* opcode_name(vegajet::vm::Opcode o) {
    switch (o) {
    case vegajet::vm::ArResRmsQ8: return "ArResRmsQ8";
    case vegajet::vm::GemvQ4A8: return "GemvQ4A8";
    case vegajet::vm::GemvQ8Dp4a: return "GemvQ8Dp4a";
    case vegajet::vm::QkNormRopeKv: return "QkNormRopeKv";
    case vegajet::vm::FlashDecodeGqa: return "FlashDecodeGqa";
    case vegajet::vm::GridBarrier: return "GridBarrier";
    case vegajet::vm::GemvQ4Dot8: return "GemvQ4Dot8";
    case vegajet::vm::MoeRouterTopK: return "MoeRouterTopK";
    case vegajet::vm::ActMulQ8: return "ActMulQ8";
    case vegajet::vm::MoeExpertCombine: return "MoeExpertCombine";
    case vegajet::vm::RmsF32: return "RmsF32";
    case vegajet::vm::PagedKvStore: return "PagedKvStore";
    case vegajet::vm::GatedDelta: return "GatedDelta";
    case vegajet::vm::LatentAttention: return "LatentAttention";
    case vegajet::vm::ResidualAddF32: return "ResidualAddF32";
    case vegajet::vm::QuantizeF32: return "QuantizeF32";
    case vegajet::vm::GemvF32: return "GemvF32";
    case vegajet::vm::ActMulF32: return "ActMulF32";
    case vegajet::vm::MoeGateUpF32: return "MoeGateUpF32";
    case vegajet::vm::MoeDownF32: return "MoeDownF32";
    case vegajet::vm::ConvertF32ToF16: return "ConvertF32ToF16";
    default: break; // the descriptor ABI grows; an unlisted opcode still plans
    }
    return "unknown";
}

const char* Candidate::label() const {
    if (outcome == Outcome::Unfused) return "unfused (fallback)";
    return needs_new_kernel ? "fused (new kernel)" : "fused";
}

std::string Candidate::describe() const {
    std::string s = "  nodes [" + std::to_string(begin) + "," + std::to_string(end) + ") " + group;
    s += ": " + std::string(label());
    s += " (vgpr " + std::to_string(vgpr) + ", text " + std::to_string(text) + " B, wg " +
         std::to_string(workgroups) + ")";
    for (size_t i = 0; i < opcodes.size(); ++i)
        s += std::string(i ? ", " : " via ") + opcode_name(opcodes[i]);
    if (!reason.empty()) s += "; reason: " + reason;
    return s;
}

size_t FusionPlan::fused_count() const {
    size_t n = 0;
    for (const auto& c : candidates) if (c.outcome == Outcome::Fused) ++n;
    return n;
}

size_t FusionPlan::unfused_count() const {
    size_t n = 0;
    for (const auto& c : candidates) if (c.outcome == Outcome::Unfused) ++n;
    return n;
}

bool FusionPlan::covers_all() const {
    size_t at = 0;
    for (const auto& c : candidates) {
        if (c.begin != at || c.end <= c.begin) return false;
        at = c.end;
    }
    return at == total_nodes;
}

namespace {
const char* stage_name(Stage s) {
    switch (s) {
    case Stage::Match: return "match";
    case Stage::Legality: return "legality";
    case Stage::Decision: return "decision";
    }
    return "stage";
}
} // namespace

std::string FusionPlan::describe() const {
    std::string s = "fusion: " + std::to_string(fused_count()) + " fused / " +
                    std::to_string(unfused_count()) + " unfused, " + std::to_string(fused_nodes) +
                    " of " + std::to_string(total_nodes) + " nodes fused, tokens " +
                    std::to_string(tokens);
    for (const auto& c : candidates) {
        s += "\n" + c.describe();
        for (const auto& t : c.trace) s += "\n    " + std::string(stage_name(t.stage)) + ": " + t.detail;
    }
    return s;
}

FusionPlan plan_fusion(const universal::Graph& g, uint32_t tokens, const Budget& budget,
                       const CostTable& costs) {
    FusionPlan plan;
    plan.budget = budget;
    plan.tokens = tokens ? tokens : 1;
    plan.total_nodes = g.nodes.size();

    std::vector<uint32_t> uses(g.values.size(), 0);
    for (const auto& n : g.nodes)
        for (auto id : n.inputs) if (id < uses.size()) ++uses[id];

    const auto& rules = fusion_rules();
    size_t i = 0;
    while (i < g.nodes.size()) {
        size_t first = i;
        while (first < g.nodes.size() && is_alias(g.nodes[first].kind)) ++first;

        Candidate c;
        c.begin = i;
        if (first >= g.nodes.size()) {
            c.end = g.nodes.size();
            c.group = "op";
            c.reason = "alias-only tail";
            c.trace.push_back({Stage::Match, "no phase to fuse"});
            c.trace.push_back({Stage::Decision, "unfused: " + c.reason});
            if (c.end > c.begin) plan.candidates.push_back(std::move(c));
            break;
        }

        const Rule* hit = nullptr;
        size_t end = 0;
        for (const auto& r : rules) {
            size_t j = first, k = 0;
            bool ok = true;
            while (k < r.kinds.size()) {
                while (j < g.nodes.size() && is_alias(g.nodes[j].kind)) ++j;
                if (j >= g.nodes.size() || g.nodes[j].kind != r.kinds[k]) {
                    ok = false;
                    break;
                }
                ++j;
                ++k;
            }
            if (ok) {
                hit = &r;
                end = j;
                break;
            }
        }

        if (!hit) {
            c.end = first + 1;
            c.group = "op";
            c.reason = std::string("no fusion rule starts at ") + op_name(g.nodes[first].kind);
            c.vgpr = costs.get(g.nodes[first].kind).vgpr;
            c.text = costs.get(g.nodes[first].kind).text;
            c.workgroups = (capabilities(g.nodes[first].kind) & kStreamsWeights) ? plan.tokens : 1;
            c.trace.push_back({Stage::Match, "no rule matched"});
            c.trace.push_back({Stage::Decision, "unfused: " + c.reason});
            plan.candidates.push_back(std::move(c));
            i = first + 1;
            continue;
        }

        c.end = end;
        c.group = hit->name;
        c.opcodes = hit->opcodes;
        c.needs_new_kernel = hit->opcodes.empty();
        c.trace.push_back({Stage::Match, "matched " + std::string(hit->name) + " (" +
                                             std::to_string(hit->kinds.size()) + " phases)"});

        uint32_t vgpr = 0, text = 0, phases = 0;
        for (size_t n = c.begin; n < c.end; ++n) {
            if (is_alias(g.nodes[n].kind)) continue;
            ++phases;
            const Cost cost = costs.get(g.nodes[n].kind);
            vgpr = std::max(vgpr, cost.vgpr);
            text += cost.text;
        }
        if (phases > 1) {
            vgpr += kFusionVgprOverhead;
            text += kFusionTextPerPhase * (phases - 1);
        }
        c.vgpr = vgpr;
        c.text = text;
        c.workgroups = streams_weights(g, c.begin, c.end)
                           ? std::max<uint32_t>(1, (plan.tokens + kTokensPerWorkgroup - 1) / kTokensPerWorkgroup)
                           : 1;

        std::string reason;
        if (!legal_group(g, c.begin, c.end, uses, &reason)) {
            c.outcome = Outcome::Unfused;
            c.reason = reason;
            c.trace.push_back({Stage::Legality, "rejected: " + reason});
            c.trace.push_back({Stage::Decision, "unfused: " + reason});
        } else {
            c.trace.push_back({Stage::Legality, "legal: one layer, single-use chain, schema-2 dtypes"});
            if (c.vgpr > budget.max_vgpr) {
                c.reason = "vgpr " + std::to_string(c.vgpr) + " > " + std::to_string(budget.max_vgpr);
            } else if (c.text >= budget.max_text_bytes) {
                c.reason = "text " + std::to_string(c.text) + " B >= " + std::to_string(budget.max_text_bytes) + " B";
            } else if (c.workgroups > budget.max_workgroups) {
                c.reason = "workgroups " + std::to_string(c.workgroups) + " > " +
                           std::to_string(budget.max_workgroups);
            }
            if (c.reason.empty()) {
                c.outcome = Outcome::Fused;
                std::string detail = "fused: " + budget_report(c.vgpr, c.text, c.workgroups, budget);
                if (c.needs_new_kernel) detail += "; no shipped opcode covers the group (new kernel)";
                c.trace.push_back({Stage::Decision, detail});
            } else {
                c.outcome = Outcome::Unfused;
                c.trace.push_back({Stage::Decision, "unfused: " + c.reason});
            }
        }

        if (c.outcome == Outcome::Fused) plan.fused_nodes += c.nodes();
        plan.candidates.push_back(std::move(c));
        i = end;
    }
    return plan;
}

} // namespace vegajet::fusion
