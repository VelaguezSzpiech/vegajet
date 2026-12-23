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

#include "core/quant_repacker.hpp"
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

// Coarse plausibility bound on |gamma_i|: a gamma outside it is never folded. It is NOT a representability guarantee
// (a folded block scale also depends on W): device_image() checks every scale it writes for a folded image and fails
// with kFoldNotRepresentable, and the engine then keeps that whole gamma unabsorbed.
constexpr float kMaxAbsorbGamma = 256.0f;

// Which upload paths can fold a gamma. FP8-block tensors (scaled) rewritten to 4 bit, kept as native FP8 or converted to
// BF16 are built by calls without a gamma argument; every other path takes one.
inline bool upload_path_takes_gamma(bool scaled, bool woa_w4, bool qkv_w4, bool fp8_native, bool bf16_image) {
    return !(scaled && (woa_w4 || qkv_w4 || fp8_native || bf16_image));
}

// One image build of a tensor whose norm is absorbed: take() hands the gamma to the packer and remembers it, so a path that
// never asked for it is an error instead of a silently missing norm weight.
struct GammaUse {
    const float* gamma = nullptr;
    bool taken = false;
    const float* take() { taken = gamma != nullptr; return gamma; }
    bool lost() const { return gamma && !taken; }
};

// First tensor promised a folded gamma that no upload folded in; empty when the plan was carried out completely.
template <class WeightToNorm, class Names>
std::string first_unfolded(const WeightToNorm& weight_to_norm, const Names& folded) {
    for (const auto& kv : weight_to_norm)
        if (!folded.count(kv.first)) return kv.first;
    return {};
}

inline bool gamma_is_absorbable(const float* gamma, uint64_t len) {
    if (!gamma || len == 0) return false;
    for (uint64_t i = 0; i < len; ++i) {
        const float g = gamma[i];
        if (!std::isfinite(g) || std::fabs(g) > kMaxAbsorbGamma) return false;
    }
    return true;
}

// Error marker of a folded image whose native scales (or FP32 values) would not be finite. Only a gamma fold can
// produce it, so the caller can tell it apart from every other image failure and roll the gamma back.
inline constexpr char kFoldNotRepresentable[] = "rmsnorm_absorb: folded image not representable";
inline bool is_fold_not_representable(const std::string& why) {
    return why.find(kFoldNotRepresentable) != std::string::npos;
}

// The gamma layout a norm op's unabsorbed kernel reads. Full: one gamma entry per normalised element (RmsF32,
// ArResRmsQ8: gamma_len == the reduction width K of every consumer). PerHead: one head's gamma repeated over every
// head (GatedNorm: gamma_len == the declared head width, K a whole number of heads). None: no fold (HcNorm's
// descriptor always binds its gamma, so folding it would apply gamma twice).
enum class GammaLayout { None, Full, PerHead };

inline GammaLayout gamma_layout(vm::Opcode op) {
    switch (op) {
        case vm::RmsF32:
        case vm::ArResRmsQ8: return GammaLayout::Full;
        case vm::GatedNorm: return GammaLayout::PerHead;
        default: return GammaLayout::None;
    }
}

// Extent contract of an exact fold, on GLOBAL extents (rank-local K slices fold gamma[(c0 + c) % gamma_len] with
// their global column c0). gamma_len: the norm tensor's element count; head: the op's declared per-head width;
// k: the consumer projection's global reduction width. Anything else is a malformed norm, not a fold candidate.
inline bool gamma_extent_ok(GammaLayout layout, uint64_t gamma_len, uint64_t head, uint64_t k) {
    if (gamma_len == 0 || k == 0) return false;
    switch (layout) {
        case GammaLayout::Full: return gamma_len == k;
        case GammaLayout::PerHead: return head != 0 && gamma_len == head && k % head == 0;
        case GammaLayout::None: break;
    }
    return false;
}

// Tiled bit-copy veto. A gamma that TILES the reduction dimension (gamma_len < k, e.g. GatedNorm's per-head ssm_norm)
// folded into a projection whose unabsorbed image is a bit copy of its disk blocks (quant::native_represents_losslessly)
// would need decode -> x gamma -> a second quantisation the unabsorbed path never performs; such a fold is vetoed.
// This is a compatibility veto only: an allowed fold is still a requantisation unless its source is requantised anyway.
// Decided from the disk type, the chosen native format and the two extents only, never from tensor names.
inline bool tiled_bitcopy_fold_vetoed(quant::NativeFormat fmt, quant::DiskQuantType disk, uint64_t gamma_len,
                                      uint64_t k) {
    if (gamma_len == 0 || k == 0) return true;
    if (gamma_len >= k) return false;
    return quant::native_represents_losslessly(fmt, disk);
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
//                                                not host-mapped / tied embedding) whose extents and source representation
//                                                allow this norm's gamma to be folded into it (per-consumer veto).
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
            if (fo.op == vm::ArResRmsQ8 && wv.rfind("$res", 0) == 0) continue;  // $res / $res2: the residual row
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

    // Conflict resolution to a FIXED POINT: a weight tensor W can be folded with gamma iff EVERY GEMV op using W in the
    // entire plan is fed by a SURVIVING absorbed norm with the SAME norm_tensor. Rejecting one candidate removes its
    // consumers from the claims, which can strand another candidate's shared image (A -> X,Y; B -> Y,Z; C -> Z,T: a veto
    // on T rejects C, then B, then A), so the check repeats over the survivors until nothing changes. One pass over
    // provisional candidates could keep A folding Y while B still reads Y with its own gamma applied.
    std::vector<bool> alive(cands.size(), true);
    for (bool changed = true; changed;) {
        changed = false;
        std::map<std::string, std::string> claimed_norm;
        std::map<std::string, std::set<size_t>> claimed_users;
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            if (!alive[ci]) continue;
            const auto& c = cands[ci];
            for (const std::string& wt : c.consumer_weights) {
                auto it = claimed_norm.find(wt);
                if (it == claimed_norm.end())
                    claimed_norm[wt] = c.norm_tensor;
                else if (it->second != c.norm_tensor)
                    it->second = "__CONFLICT__";
            }
            for (size_t u : c.consumer_flow_idxs) claimed_users[op_tensor[u]].insert(u);
        }
        for (size_t ci = 0; ci < cands.size(); ++ci) {
            if (!alive[ci]) continue;
            for (const std::string& wt : cands[ci].consumer_weights) {
                if (claimed_norm[wt] != cands[ci].norm_tensor || claimed_users[wt].size() != weight_users[wt].size()) {
                    alive[ci] = false;
                    changed = true;
                    break;
                }
            }
        }
    }

    for (size_t ci = 0; ci < cands.size(); ++ci) {
        if (!alive[ci]) continue;
        const auto& c = cands[ci];
        out.absorbed_ops.insert({c.launch, c.index});
        out.norm_to_ops[c.norm_tensor].push_back({c.launch, c.index});
        for (const std::string& wt : c.consumer_weights) out.weight_to_norm[wt] = c.norm_tensor;
    }
    return out;
}

// Independent post-condition of a plan (after the planner and after every drop_norm): every runtime use of every
// folded image reads an activation produced by a surviving absorbed norm op with the SAME gamma, every absorbed op
// feeds only images folded with its own gamma, and every folded gamma still has a surviving producer. Recomputed from
// the flow, not from the planner's bookkeeping. why: the first violation.
inline bool absorption_consistent(const vmplan::TokenPlan& plan, const vmflow::Flow& flow,
                                  const std::function<std::string(int32_t layer, const std::string& role)>& resolve_role,
                                  const AbsorptionPlan& ap, std::string* why) {
    const auto bad = [&](const std::string& m) {
        if (why) *why = m;
        return false;
    };
    if (ap.weight_to_norm.empty() && ap.absorbed_ops.empty() && ap.norm_to_ops.empty()) return true;
    if (!flow.ok()) return bad("flow is invalid");
    std::vector<std::string> op_tensor(flow.ops.size());
    std::vector<bool> absorbed(flow.ops.size(), false);
    size_t n_absorbed = 0;
    for (size_t i = 0; i < flow.ops.size(); ++i) {
        const auto& fo = flow.ops[i];
        if (fo.launch >= plan.launches.size()) continue;
        const auto& L = plan.launches[fo.launch];
        if (fo.index < L.roles.size() && !L.roles[fo.index].empty()) op_tensor[i] = resolve_role(L.layer, L.roles[fo.index]);
        absorbed[i] = ap.is_absorbed(fo.launch, fo.index);
        n_absorbed += absorbed[i];
    }
    if (n_absorbed != ap.absorbed_ops.size()) return bad("an absorbed op is not in the flow");
    size_t listed = 0;
    for (const auto& kv : ap.norm_to_ops) {
        if (kv.second.empty()) return bad(kv.first + ": gamma with no absorbed op");
        listed += kv.second.size();
        for (const auto& k : kv.second) {
            if (!ap.is_absorbed(k.first, k.second)) return bad(kv.first + ": listed op is not absorbed");
        }
    }
    if (listed != ap.absorbed_ops.size()) return bad("absorbed ops and their gamma lists disagree");
    for (const auto& kv : ap.weight_to_norm)
        if (!ap.norm_to_ops.count(kv.second)) return bad(kv.first + ": folded with " + kv.second + ", which no op absorbs");
    for (size_t i = 0; i < flow.ops.size(); ++i) {
        if (absorbed[i] && op_tensor[i].empty()) return bad("absorbed op without a gamma");
        if (absorbed[i] && !ap.norm_to_ops.count(op_tensor[i])) return bad(op_tensor[i] + ": absorbed op not listed");
    }
    for (size_t j = 0; j < flow.ops.size(); ++j) {
        const auto& co = flow.ops[j];
        if (!vmplan::is_gemv_op(co.op) || op_tensor[j].empty()) continue;
        const std::string* g = ap.norm_for_weight(op_tensor[j]);
        if (!g) continue;
        // the producer of the activation this folded image multiplies: the last earlier writer of its first operand
        if (co.reads.empty()) return bad(op_tensor[j] + ": folded GEMV reads nothing");
        size_t p = SIZE_MAX;
        for (size_t i = j; i-- > 0;) {
            bool w = false;
            for (const std::string& wv : flow.ops[i].writes) w = w || wv == co.reads[0];
            if (w) {
                p = i;
                break;
            }
        }
        if (p == SIZE_MAX || !absorbed[p] || op_tensor[p] != *g)
            return bad(op_tensor[j] + ": folded with " + *g + " but its activation " + co.reads[0] +
                       " is not produced by an absorbed op with that gamma");
    }
    for (size_t i = 0; i < flow.ops.size(); ++i) {
        if (!absorbed[i]) continue;
        std::set<std::string> live;
        for (const std::string& wv : flow.ops[i].writes)
            if (!(flow.ops[i].op == vm::ArResRmsQ8 && wv.rfind("$res", 0) == 0)) live.insert(wv);
        for (size_t j = i + 1; j < flow.ops.size() && !live.empty(); ++j) {
            bool reads = false;
            for (const std::string& rv : flow.ops[j].reads) reads = reads || live.count(rv) != 0;
            if (reads) {
                const std::string* g = op_tensor[j].empty() ? nullptr : ap.norm_for_weight(op_tensor[j]);
                if (!vmplan::is_gemv_op(flow.ops[j].op) || !g || *g != op_tensor[i])
                    return bad(op_tensor[i] + ": absorbed op feeds " +
                               (op_tensor[j].empty() ? std::string("an op without a weight") : op_tensor[j]) +
                               ", which is not folded with it");
            }
            for (const std::string& wv : flow.ops[j].writes) live.erase(wv);
        }
    }
    return true;
}

}  // namespace vegajet::rmsnorm_absorb
