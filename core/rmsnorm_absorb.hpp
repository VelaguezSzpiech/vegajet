// SPDX-License-Identifier: AGPL-3.0-only
// Lossless load-time RMSNorm diagonal absorption (W_tilde = W * diag(gamma)) and runtime Q8_1 scalar collapse.
//
// Model-agnostic dataflow planner: inspects a lowered TokenPlan + vmflow::Flow and identifies every RMSNorm op
// (RmsF32, ArResRmsQ8, GatedNorm with learned gamma, HcNorm) whose normalized outputs feed ONLY repackable linear
// GEMV projections (never non-linear consumers like HcReduce/HcPost/PagedKvStore/PleConv, never lossless disk-block
// VJ_IQ_PACKED tensors, and never shared/tied tensors consumed by an unabsorbed path such as token_embd.weight).
//
// Mathematical equivalence:
//   W * (gamma * (c * x)) == (W * diag(gamma)) * (c * x),   where c = rsqrt(mean(x^2) + eps).
// Under block-32 Q8_1 (or Sub4) activation quantization, because c > 0 is a per-vector scalar:
//   max_i |c * x_i| = c * max_i |x_i|  ==>  round(127 * (c * x_i) / (c * m_b)) == round(127 * x_i / m_b),
// so the quantized int8 codes are identical and c folds losslessly into the block scale s_b = (m_b / 127) * c.
#pragma once

#include "core/vm_dataflow.hpp"
#include "core/vm_layer_program.hpp"

#include <cmath>
#include <cstdint>
#include <functional>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace vegajet::rmsnorm_absorb {

// Conservative safety bound on |gamma_i| to guarantee zero FP16 block-scale overflow when folding W_tilde = W * diag(gamma).
constexpr float kMaxAbsorbGamma = 256.0f;

inline bool gamma_is_absorbable(const float* gamma, uint64_t len) {
    if (!gamma || len == 0) return false;
    for (uint64_t i = 0; i < len; ++i) {
        const float g = gamma[i];
        if (!std::isfinite(g) || std::fabs(g) > kMaxAbsorbGamma) return false;
    }
    return true;
}

// Multiplies each row of W [rows, cols] elementwise by gamma[(gamma_off + c) % gamma_len].
// Handles both full-width norms (gamma_len == cols) and per-head tiled norms (gamma_len == dv, cols == nv_local * dv).
inline void apply_diag_gamma_rows(float* w, uint64_t rows, uint64_t cols, const float* gamma, uint64_t gamma_len,
                                  uint64_t gamma_off = 0) {
    if (!w || !gamma || gamma_len == 0 || rows == 0 || cols == 0) return;
    if (gamma_len == cols && gamma_off == 0) {
        for (uint64_t r = 0; r < rows; ++r) {
            float* row = w + r * cols;
            for (uint64_t c = 0; c < cols; ++c) row[c] *= gamma[c];
        }
        return;
    }
    for (uint64_t r = 0; r < rows; ++r) {
        float* row = w + r * cols;
        for (uint64_t c = 0; c < cols; ++c) row[c] *= gamma[(gamma_off + c) % gamma_len];
    }
}

struct AbsorptionPlan {
    // (launch_idx, op_idx) of every norm op whose gamma has been absorbed into its downstream projections.
    std::set<std::pair<size_t, size_t>> absorbed_ops;
    // Maps projection tensor name -> absorbed norm gamma tensor name.
    std::map<std::string, std::string> weight_to_norm;
    // Maps norm gamma tensor name -> list of (launch_idx, op_idx) that absorbed it (for post-check rollback if gamma fails).
    std::map<std::string, std::vector<std::pair<size_t, size_t>>> norm_to_ops;

    bool is_absorbed(size_t launch_idx, size_t op_idx) const {
        return absorbed_ops.count({launch_idx, op_idx}) != 0;
    }
    const std::string* norm_for_weight(const std::string& weight_name) const {
        const auto it = weight_to_norm.find(weight_name);
        return it == weight_to_norm.end() ? nullptr : &it->second;
    }
    void drop_norm(const std::string& norm_name) {
        const auto it = norm_to_ops.find(norm_name);
        if (it != norm_to_ops.end()) {
            for (const auto& k : it->second) absorbed_ops.erase(k);
            norm_to_ops.erase(it);
        }
        for (auto wit = weight_to_norm.begin(); wit != weight_to_norm.end();) {
            if (wit->second == norm_name)
                wit = weight_to_norm.erase(wit);
            else
                ++wit;
        }
    }
};

// Purely dataflow-driven, model-agnostic absorption planner.
//   resolve_role(layer, role) -> canonical GGUF tensor name ("" if absent/unresolved).
//   can_absorb_weight(weight_name, norm_name) -> true iff weight_name is a repackable linear projection (not VJ_IQ_PACKED,
//                                                not host-mapped / tied embedding, and cols % gamma_len == 0).
inline AbsorptionPlan plan_rmsnorm_absorption(
    const vmplan::TokenPlan& plan, const vmflow::Flow& flow,
    const std::function<std::string(int32_t layer, const std::string& role)>& resolve_role,
    const std::function<bool(const std::string& weight_name, const std::string& norm_name)>& can_absorb_weight) {
    AbsorptionPlan out;
    if (!flow.ok() || flow.ops.empty()) return out;

    const auto is_candidate_norm = [](vm::Opcode op) {
        return op == vm::RmsF32 || op == vm::ArResRmsQ8 || op == vm::GatedNorm || op == vm::HcNorm;
    };
    const auto is_linear_gemv = [](vm::Opcode op) {
        return vmplan::is_gemv_op(op) && op != vm::GemvIqPacked;
    };

    // Map every op in flow.ops to its resolved role tensor name (if any).
    std::vector<std::string> op_tensor(flow.ops.size());
    for (size_t i = 0; i < flow.ops.size(); ++i) {
        const auto& fo = flow.ops[i];
        if (fo.launch >= plan.launches.size()) continue;
        const auto& L = plan.launches[fo.launch];
        if (fo.index >= L.roles.size() || L.roles[fo.index].empty()) continue;
        op_tensor[i] = resolve_role(L.layer, L.roles[fo.index]);
    }

    // Track every op that consumes a given weight tensor so we can reject weights shared with unabsorbed ops.
    std::map<std::string, std::set<size_t>> weight_users;
    for (size_t i = 0; i < flow.ops.size(); ++i) {
        if (vmplan::is_gemv_op(flow.ops[i].op) && !op_tensor[i].empty()) weight_users[op_tensor[i]].insert(i);
    }

    struct Candidate {
        size_t flow_idx = 0;
        size_t launch = 0, index = 0;
        std::string norm_tensor;
        std::set<size_t> consumer_flow_idxs;
        std::set<std::string> consumer_weights;
    };
    std::vector<Candidate> cands;

    for (size_t i = 0; i < flow.ops.size(); ++i) {
        const auto& fo = flow.ops[i];
        if (!is_candidate_norm(fo.op)) continue;
        if (op_tensor[i].empty()) continue;  // e.g. GateOnly GatedNorm or HcFlat without gamma

        // Collect normalized outputs written by this norm op (for ArResRmsQ8, $res is the unnormalized residual).
        std::set<std::string> norm_vals;
        for (const std::string& wv : fo.writes) {
            if (fo.op == vm::ArResRmsQ8 && wv == "$res") continue;
            norm_vals.insert(wv);
        }
        if (norm_vals.empty()) continue;

        // Scan forward in program order to find ALL consumers of norm_vals before each value is overwritten.
        std::set<std::string> live = norm_vals;
        std::set<size_t> consumers;
        std::set<std::string> cweights;
        bool valid = true;

        for (size_t j = i + 1; j < flow.ops.size() && !live.empty(); ++j) {
            const auto& co = flow.ops[j];
            bool reads_any = false;
            for (const std::string& rv : co.reads) {
                if (live.count(rv)) {
                    reads_any = true;
                    break;
                }
            }
            if (reads_any) {
                if (!is_linear_gemv(co.op) || op_tensor[j].empty() ||
                    !can_absorb_weight(op_tensor[j], op_tensor[i])) {
                    valid = false;
                    break;
                }
                consumers.insert(j);
                cweights.insert(op_tensor[j]);
            }
            for (const std::string& wv : co.writes) live.erase(wv);
        }
        if (!valid || consumers.empty()) continue;

        // Check if any value in norm_vals is token-global '$' or sink '!' (escapes past the plan).
        for (const std::string& wv : norm_vals) {
            if (!wv.empty() && (wv[0] == '$' || wv[0] == '!')) {
                valid = false;
                break;
            }
        }
        if (!valid) continue;

        cands.push_back({i, fo.launch, fo.index, op_tensor[i], std::move(consumers), std::move(cweights)});
    }

    // Conflict resolution: a weight tensor W can be folded with gamma iff EVERY GEMV op using W in the entire plan
    // is fed by an absorbed norm with the SAME norm_tensor.
    std::map<std::string, std::string> claimed_norm;
    std::map<std::string, std::set<size_t>> claimed_users;
    for (const auto& c : cands) {
        for (const std::string& wt : c.consumer_weights) {
            auto it = claimed_norm.find(wt);
            if (it == claimed_norm.end())
                claimed_norm[wt] = c.norm_tensor;
            else if (it->second != c.norm_tensor)
                claimed_norm[wt] = "__CONFLICT__";
        }
        for (size_t u : c.consumer_flow_idxs) claimed_users[op_tensor[u]].insert(u);
    }

    for (const auto& c : cands) {
        bool ok = true;
        for (const std::string& wt : c.consumer_weights) {
            if (claimed_norm[wt] != c.norm_tensor) {
                ok = false;
                break;
            }
            if (claimed_users[wt].size() != weight_users[wt].size()) {
                ok = false;
                break;
            }
        }
        if (!ok) continue;
        out.absorbed_ops.insert({c.launch, c.index});
        out.norm_to_ops[c.norm_tensor].push_back({c.launch, c.index});
        for (const std::string& wt : c.consumer_weights) out.weight_to_norm[wt] = c.norm_tensor;
    }
    return out;
}

}  // namespace vegajet::rmsnorm_absorb
