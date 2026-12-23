// SPDX-License-Identifier: AGPL-3.0-only
// Plan-derived report for the DS41 lowering: per-layer op / byte tables read off the lowered TokenPlan (every byte is
// attributed through a role the plan names; nothing is looked up by layer index), descriptor checks, the w13 guards.
#include "core/vm_lower_ds41.hpp"
#include "core/ds41_woa_w4.hpp"
#include "core/vm_ds41_dispatch.hpp"

#include "core/json_lite.hpp"
#include "core/vm_dataflow.hpp"

#include <algorithm>
#include <cstdio>
#include <regex>
#include <set>
#include <sstream>

namespace vegajet::vmplan {
namespace {

namespace g = ::ds41::guards;

uint64_t cdiv(uint64_t a, uint64_t b) { return b ? (a + b - 1) / b : 0; }
uint64_t q4_dot8_bytes(uint64_t r, uint64_t c) { return r * (c / 2 + cdiv(c, 32) * 2); }
uint64_t q8_dp4a_bytes(uint64_t r, uint64_t c) { return r * (c + cdiv(c, 32) * 2); }

const char* op_name(vm::Opcode o) {
    switch (o) {
        case vm::GridBarrier: return "GridBarrier"; case vm::ArResRmsQ8: return "ArResRmsQ8";
        case vm::GemvQ8Dp4a: return "GemvQ8Dp4a"; case vm::GemvQ4Dot8: return "GemvQ4Dot8";
        case vm::GemvQ4A8: return "GemvQ4A8";
        case vm::GemvQ3Dot8: return "GemvQ3Dot8"; case vm::GemvQ2Dot8: return "GemvQ2Dot8";
        case vm::GemvF32: return "GemvF32"; case vm::QkNormRopeKv: return "QkNormRopeKv";
        case vm::MoeRouterTopK: return "MoeRouterTopK"; case vm::ActMulQ8: return "ActMulQ8";
        case vm::MoeExpertCombine: return "MoeExpertCombine"; case vm::RmsF32: return "RmsF32";
        case vm::PagedKvStore: return "PagedKvStore"; case vm::LatentAttention: return "LatentAttention";
        case vm::ResidualAddF32: return "ResidualAddF32"; case vm::QuantizeF32: return "QuantizeF32";
        case vm::HcNorm: return "HcNorm"; case vm::HcReduce: return "HcReduce"; case vm::HcPost: return "HcPost";
        case vm::IndexerScore: return "IndexerScore"; case vm::IndexerTopK: return "IndexerTopK";
        case vm::KPoolGate: return "KPoolGate"; case vm::EngramRows: return "EngramRows";
        case vm::DsparkLookup: return "DsparkLookup";
        case vm::EngramGate: return "EngramGate"; case vm::EngramDelta: return "EngramDelta";
        case vm::ArTile: return "ArTile"; case vm::ReduceArgmax: return "ReduceArgmax";
        default: return "Op";
    }
}

struct Bytes { uint64_t total = 0, rank0 = 0; bool found = false, gemvish = false; uint64_t rows = 0, cols = 0; };

// Device bytes this token reads from `role` of layer L, and what the critical rank (rank 0) holds of them.
Bytes role_bytes(const Ds41Spec& S, const Ds41LayerSpec* L, const std::string& role, Ds41Recipe rec, uint32_t tp,
                 uint32_t kept, vm::Opcode op = vm::GemvF32) {
    Bytes b;
    const bool w4 = rec == Ds41Recipe::BTrunkW4 || rec == Ds41Recipe::DTrunkW4;
    const bool d_rec = rec == Ds41Recipe::DTrunkW4;
    const bool routed = role == "ffn_gate_exps.weight" || role == "ffn_down_exps.weight" || role == "ffn_up_exps.weight";
    uint32_t topk = L && L->mtp ? S.mtp_top_k : S.top_k;
    if (routed) {
        if (!L) return b;
        if (L->mtp) {
            uint32_t cap = S.toggles.dspark_max_experts;
            if (S.toggles.max_experts != 6u && S.toggles.max_experts < cap) cap = S.toggles.max_experts;
            if (cap < topk) topk = cap;  // VEGAJET_DSPARK_MAX_EXPERTS: only mtp.0/1/2 active routed reads shrink
        }
        const int k = role == "ffn_gate_exps.weight" ? 0 : role == "ffn_down_exps.weight" ? 1 : 2;
        const Ds41Tensor& E = L->expert[k];
        if (!E.rows) return b;
        b.found = b.gemvish = true; b.rows = E.rows; b.cols = E.cols;
        quant::NativeFormat rfmt = (k == 1 || d_rec) ? quant::NativeFormat::VJ_Q3_DOT8 : quant::NativeFormat::VJ_Q2_DOT8;
        if (!L->mtp && ds41_hybrid_q2_layer(S, L->id) && (k == 0 || k == 2)) rfmt = quant::NativeFormat::VJ_Q2_DOT8;
        const auto& q2 = S.toggles.q2_moe_layers;
        if (!L->mtp && (k != 1 || S.toggles.q2_down) && std::find(q2.begin(), q2.end(), L->id) != q2.end())
            rfmt = quant::NativeFormat::VJ_Q2_DOT8;
        if (L->mtp && S.toggles.dspark_q2_experts) rfmt = quant::NativeFormat::VJ_Q2_DOT8;
        const uint64_t per = rec == Ds41Recipe::Verbatim
                                 ? E.src_bytes
                                 : quant::sub4_tensor_bytes(rfmt, E.rows, E.cols, 64);
        b.total = per * topk;
        b.rank0 = cdiv(b.total, tp);  // routed ff is split row-wise (w1 / w3) and K-wise (w2) over the ranks
        return b;
    }
    const Ds41Tensor* T = nullptr;
    if (!role.empty() && role[0] == '/') {
        const auto it = S.global.find(role);
        if (it != S.global.end()) T = &it->second;
    } else if (L) {
        const auto it = L->t.find(role);
        if (it != L->t.end()) T = &it->second;
    }
    if (role == "engram_embed.weight") {  // only the hashed rows are read: engram_cols rows of (head_dim fp8 + E8M0 per 32)
        b.found = true;
        b.total = b.rank0 = static_cast<uint64_t>(S.engram_cols) * (S.engram_head_dim + S.engram_head_dim / 32);
        return b;
    }
    if (!T) return b;
    b.found = true; b.rows = T->rows; b.cols = T->cols;
    const bool trunk_w4 = role == "attn_q_b.weight" || role == "attn_o_b.weight" || role == "indexer.attn_q_b.weight" ||
                          role == "ffn_gate_shexp.weight" || role == "ffn_down_shexp.weight" || role == "ffn_up_shexp.weight";
    const bool fp8_trunk = T->dtype == "F8_E4M3";
    const bool qkv_w4_role = S.toggles.qkv_w4 &&
                             woa_w4::trunk_w4_role(role.c_str(), L ? L->id : -1, L ? L->mtp : false,
                                                   S.toggles.trunk_all_w4);
    b.gemvish = fp8_trunk || role == "/output.weight";
    if (qkv_w4_role) b.total = q4_dot8_bytes(T->rows, T->cols);
    else if (w4 && trunk_w4) b.total = q4_dot8_bytes(T->rows, T->cols);
    else if (role == "/output.weight") b.total = q8_dp4a_bytes(T->rows, T->cols);
    else if (role == "ffn_gate_inp.weight") {  // the pruned bank keeps `kept` rows
        const uint64_t rows = rec == Ds41Recipe::Verbatim ? T->rows : std::min<uint64_t>(kept, T->rows);
        b.total = rows * T->cols * (T->src_bytes / std::max<uint64_t>(1, T->rows * T->cols));
        if (!b.total) b.total = T->src_bytes * rows / std::max<uint64_t>(1, T->rows);
    } else if (role == "exp_probs_b.bias" || role == "exp_probs_b_vl.bias") {  // routing-side bias follows the kept experts
        const uint64_t elems = std::max<uint64_t>(1, T->rows * T->cols);
        const uint64_t keep = rec == Ds41Recipe::Verbatim ? elems : std::min<uint64_t>(kept, elems);
        b.total = T->src_bytes * keep / elems;
    } else if (op == vm::GemvQ8Dp4a && !fp8_trunk && role != "/output.weight") {
        b.total = q8_dp4a_bytes(T->rows, T->cols);  // a BF16 / F32 projection run through the Q8 image (the index / MLA kernels' GEMV)
        b.gemvish = true;
    } else b.total = T->src_bytes;  // FP8_BLOCK (weight + E8M0 grid) / BF16 / F32 exactly as stored
    // critical-rank share
    const bool mixer_whole = ds41_replicate_mixer(S, tp);  // w29 s4b: the replicated mixer is read whole on every rank
    if (mixer_whole && (role == "attn_q_b.weight" || role == "attn_o_a.weight" || role == "attn_o_b.weight")) b.rank0 = b.total;
    else if (role == "attn_q_b.weight") b.rank0 = b.total * cdiv(S.heads, tp) / std::max<uint32_t>(1, S.heads);
    else if (role == "attn_o_a.weight" || role == "attn_o_b.weight")
        b.rank0 = b.total * cdiv(S.o_groups, tp) / std::max<uint32_t>(1, S.o_groups);
    else if (role == "ffn_gate_shexp.weight" || role == "ffn_down_shexp.weight" || role == "ffn_up_shexp.weight" ||
             role == "/output.weight" || role == "mtp_markov_head.weight" || role == "mtp_markov_embed.weight")
        b.rank0 = cdiv(b.total, tp);
    else b.rank0 = b.total;  // replicated (see TokenPlan::replicated_roles)
    return b;
}

enum class Cat { Attn, Indexer, Compressor, Router, Routed, Shared, Hc, Engram, Norms, Other };
Cat cat_of(const std::string& r) {
    if (r.rfind("indexer.", 0) == 0) return r == "indexer.k_norm.weight" ? Cat::Norms : Cat::Indexer;
    if (r.rfind("attn_comp_", 0) == 0) return r == "attn_comp_norm.weight" ? Cat::Norms : Cat::Compressor;
    if (r.rfind("attn_q_", 0) == 0 || r == "attn_kv.weight" || r == "attn_o_a.weight" || r == "attn_o_b.weight" ||
        r == "attn_sinks.weight") return r == "attn_q_a_norm.weight" ? Cat::Norms : Cat::Attn;
    if (r.rfind("ffn_gate_inp", 0) == 0 || r.rfind("exp_probs_b", 0) == 0) return Cat::Router;
    if (r.find("_exps.") != std::string::npos) return Cat::Routed;
    if (r.find("_shexp.") != std::string::npos) return Cat::Shared;
    if (r.rfind("hc_", 0) == 0) return Cat::Hc;
    if (r.rfind("engram_", 0) == 0) return Cat::Engram;
    if (r.find("norm") != std::string::npos) return Cat::Norms;
    return Cat::Other;
}

std::string strip_role(std::string r, bool* optional) {
    *optional = false;
    const size_t bar = r.find('|');
    if (bar != std::string::npos) r = r.substr(0, bar);
    if (!r.empty() && r.back() == '?') { *optional = true; r.pop_back(); }
    return r;
}

const char* trunk_label(Ds41Recipe r) { return (r == Ds41Recipe::BTrunkW4 || r == Ds41Recipe::DTrunkW4) ? "VJ_Q4_DOT8 (attn q_b/o_b, indexer q_b, shared) + FP8_BLOCK" : "FP8_BLOCK"; }
const char* routed_label(Ds41Recipe r) { return r == Ds41Recipe::Verbatim ? "FP4_UE8M0 (verbatim)" : (r == Ds41Recipe::DTrunkW4 ? "VJ_Q3_DOT8 all (Recipe D)" : "VJ_Q2_DOT8 gate/up + VJ_Q3_DOT8 down"); }

}  // namespace

bool Ds41Report::lowered_all() const {
    for (const auto& l : layers) if (!l.lowered) return false;
    for (const auto& l : mtp) if (!l.lowered) return false;
    return generic_fallbacks == 0 && bad_descriptors == 0;
}

Ds41Report analyze_ds41(const Ds41Spec& S, const TokenPlan& plan, Ds41Recipe rec, uint32_t tp, uint32_t kept) {
    Ds41Report R;
    std::set<std::string> all_gap_ops;
    R.model = S.model; R.recipe = recipe_name(rec); R.tp = tp; R.kept_experts = rec == Ds41Recipe::Verbatim ? S.n_experts : kept;
    R.source = "safetensors";
    const vmflow::Flow flow = vmflow::analyze(plan, plan.host_writes);
    std::map<int, std::vector<std::string>> flow_err;  // layer -> messages (-2 = global)
    static const std::regex lay("L(\\d+)\\.");
    for (const std::string& e : flow.errors) {
        std::smatch m;
        flow_err[std::regex_search(e, m, lay) ? std::stoi(m[1]) : -2].push_back(e);
    }
    std::map<int, uint32_t> unann;
    static const std::regex ul("layer (\\d+)");
    for (const std::string& e : flow.unannotated) {
        std::smatch m;
        ++unann[std::regex_search(e, m, ul) ? std::stoi(m[1]) : -2];
    }

    for (const Ds41LayerSpec& L : S.layers) {
        const int li = L.mtp ? static_cast<int>(S.cfg.n_layers) + L.id : L.id;
        Ds41LayerReport r;
        r.layer = L.id; r.mtp = L.mtp; r.ratio = L.ratio;
        const uint32_t layer_kept = rec == Ds41Recipe::Verbatim ? (L.experts_present ? L.experts_present : S.n_experts)
                                   : L.packed_router_rows ? L.packed_router_rows
                                   : (L.mtp && S.mtp_n_experts) ? S.mtp_n_experts : kept;
        r.kept_experts = layer_kept;
        r.cls = g::shape_name(L.shape);
        r.has_indexer = L.index_source; r.has_engram = L.engram;
        r.fmt_routed = routed_label(rec); r.fmt_trunk = trunk_label(rec);
        std::set<std::string> seen;
        bool any = false;
        std::set<std::string> gap_ops;
        // Resolve one role (or 'a|b' alternatives) against this block, reject an unresolved non-optional role,
        // check the block-quantised GEMV K grid, and attribute its bytes to the per-category table once.
        const auto account_role = [&](const std::string& alts, vm::Opcode op) {
            // control roles carry a scalar (the SwiGLU clamp limit), not a tensor: nothing to resolve or size
            if (alts == "expert_swiglu_limit") return;
            bool opt = false;
            // an alternatives list resolves to the first spelling the block carries
            std::string role, cand;
            std::stringstream ss(alts);
            bool resolved = false;
            while (std::getline(ss, cand, '|')) {
                role = strip_role(cand, &opt);
                if (role_bytes(S, &L, role, rec, tp, layer_kept, op).found) { resolved = true; break; }
            }
            if (!resolved) {
                if (!opt) {
                    ++r.bad_descriptors;
                    r.problems.push_back("role " + alts + " does not resolve to a tensor of the block");
                }
                return;
            }
            if (!seen.insert(role).second) return;
            const Bytes b = role_bytes(S, &L, role, rec, tp, layer_kept, op);
            // static descriptor geometry: a block-quantised GEMV needs K on the 32-value block grid
            if (is_gemv_op(op) && b.cols && b.cols % 32) {
                ++r.bad_descriptors;
                r.problems.push_back("role " + role + ": K=" + std::to_string(b.cols) + " is not a multiple of 32");
            }
            switch (cat_of(role)) {
                case Cat::Attn: r.b_attn += b.total; break;
                case Cat::Indexer: r.b_indexer += b.total; break;
                case Cat::Compressor: r.b_compressor += b.total; break;
                case Cat::Router: r.b_router += b.total; break;
                case Cat::Routed: r.b_routed += b.total; break;
                case Cat::Shared: r.b_shared += b.total; break;
                case Cat::Hc: r.b_hc += b.total; break;
                case Cat::Engram: r.b_engram += b.total; break;
                default: r.b_norms += b.total; break;
            }
            r.rank0 += b.rank0;
        };
        for (const Launch& l : plan.launches) {
            if (l.layer != li) continue;
            any = true;
            ++r.launches;
            for (size_t i = 0; i < l.ops.size(); ++i) {
                if (l.ops[i] == vm::GridBarrier) { ++r.barriers; continue; }
                ++r.ops[op_name(l.ops[i])];
                const bool mega_op = l.tag == vmds41::kTagHcBoundaryFused && l.attrs.count("raw_mega") &&
                                     (l.ops[i] == vm::GemvQ4Dot8 || l.ops[i] == vm::MoeRouterTopK);
                const bool hc_prologue = l.tag == vmds41::kTagDualQkvRms && l.attrs.count("sol_dual") && i < 9;
                if (!mega_op && !kernel_runs(hc_prologue ? Kernel::Ds41Aux : l.kernel, l.ops[i],
                                            l.tag == vmds41::kTagAttnChain, l.tag == vmds41::kTagDualQkvRms, l.tag.c_str())) {
                    ++r.kernel_gaps; gap_ops.insert(std::string(kernel_name(l.kernel)) + " has no " + op_name(l.ops[i]));
                }
                // The k7 launches (VJ_DS41_K7_MOE) and the single-pass router bind their weights by role in the
                // engine, not as plan operands: name every role they read here so the routed / shared / router banks
                // are still reached, resolved and sized exactly as the bytecode FFN's GEMV roles are.
                std::vector<std::string> role_list;
                if (l.kernel == Kernel::Ds41K7) {
                    if (l.tag == vmds41::kTagK7Gu || l.tag == vmds41::kTagK7Q2)
                        role_list = {"ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_gate_shexp.weight", "ffn_up_shexp.weight"};
                    else if (l.tag == vmds41::kTagK7Down) role_list = {"ffn_down_exps.weight", "ffn_down_shexp.weight"};
                    else if (l.tag == vmds41::kTagRouterGemv) role_list = {"ffn_gate_inp.weight", "ffn_norm.weight"};
                    else if (l.tag == vmds41::kTagRouterFused)
                        role_list = {"ffn_gate_inp.weight", "ffn_norm.weight", "exp_probs_b.bias"};
                } else if (i < l.roles.size() && !l.roles[i].empty()) {
                    role_list.push_back(l.roles[i]);
                }
                for (const std::string& alts : role_list) account_role(alts, l.ops[i]);
            }
        }
        // VJ_DS41_FUSE_ATTN_BOUNDARY=1 (k7 path): hc_attn_boundary_fused is owned by the next layer for its attention
        // roles, but the engine binds its down banks from the k7_layer whose FFN it closes. Account those two routed /
        // shared down roles on the k7_layer, exactly as the unfused k7_down launch would.
        for (const Launch& b : plan.launches) {
            if (b.tag != vmds41::kTagHcAttnBoundaryFused) continue;
            const auto k7 = b.attrs.find("k7");
            const auto k7l = b.attrs.find("k7_layer");
            if (k7 == b.attrs.end() || k7->second <= 0.5 || k7l == b.attrs.end()) continue;
            if (static_cast<int32_t>(k7l->second) != li) continue;
            account_role("ffn_down_exps.weight", vm::ArTile);
            account_role("ffn_down_shexp.weight", vm::ArTile);
        }
        r.total = r.b_attn + r.b_indexer + r.b_compressor + r.b_router + r.b_routed + r.b_shared + r.b_hc + r.b_engram + r.b_norms;
        // the byte-bearing tensors every block must have been reached through the plan
        for (const char* must : {"attn_q_a.weight", "attn_q_b.weight", "attn_o_a.weight", "attn_o_b.weight", "ffn_gate_inp.weight",
                                 "hc_attn_fn.weight", "hc_ffn_fn.weight"})
            if (!seen.count(must)) { ++r.bad_descriptors; r.problems.push_back(std::string("plan never reads ") + must); }
        if (seen.count("ffn_gate_exps.weight") == 0 || seen.count("ffn_up_exps.weight") == 0 || seen.count("ffn_down_exps.weight") == 0) {
            ++r.bad_descriptors; r.problems.push_back("plan does not reach all three routed expert banks");
        }
        if (L.experts_present == 0) { ++r.bad_descriptors; r.problems.push_back("block carries no routed experts"); }
        if (L.shape == g::MlaShape::Count) { ++r.bad_descriptors; r.problems.push_back("unsupported (ratio, kv-source, index-source) combination"); }
        if (const auto it = flow_err.find(li); it != flow_err.end()) {
            r.bad_descriptors += static_cast<uint32_t>(it->second.size());
            for (const auto& e : it->second) r.problems.push_back("dataflow: " + e);
        }
        if (const auto it = unann.find(li); it != unann.end()) r.generic_fallbacks += it->second;
        for (const auto& g2 : gap_ops) all_gap_ops.insert(g2);
        r.lowered = any && r.generic_fallbacks == 0 && r.bad_descriptors == 0;
        R.generic_fallbacks += r.generic_fallbacks;
        R.bad_descriptors += r.bad_descriptors;
        if (!L.mtp) {  // DSpark blocks are a separate pass (draft), not part of the decode token
            R.total += r.total;
            R.rank0 += r.rank0;
        }
        (L.mtp ? R.mtp : R.layers).push_back(std::move(r));
    }
    // head
    for (const Launch& l : plan.launches) {
        if (l.layer != -1) continue;
        ++R.head_launches;
        for (size_t i = 0; i < l.ops.size(); ++i) {
            if (l.ops[i] == vm::GridBarrier) continue;
            ++R.head_ops[op_name(l.ops[i])];
            if (i < l.roles.size() && !l.roles[i].empty()) {
                const Bytes b = role_bytes(S, nullptr, l.roles[i], rec, tp, R.kept_experts, l.ops[i]);
                if (!b.found) { ++R.bad_descriptors; continue; }
                R.head_bytes += b.total; R.head_rank0 += b.rank0;
            }
        }
    }
    R.total += R.head_bytes; R.rank0 += R.head_rank0;
    for (const auto& m : R.mtp) { R.dspark_extra += 0; (void)m; }
    // DSpark extras (per draft pass): block-0 main projection, the Markov head and the confidence head
    for (const char* role : {"mtp_main_proj.weight", "mtp_markov_head.weight", "mtp_confidence.weight", "mtp_main_norm.weight", "mtp_norm.weight"})
        for (const Ds41LayerSpec& L : S.layers) {
            if (!L.mtp) continue;
            const Bytes b = role_bytes(S, &L, role, rec, tp, R.kept_experts);
            if (b.found) { R.dspark_extra += b.total; R.dspark_extra_rank0 += b.rank0; }
        }
    R.launches = static_cast<uint32_t>(plan.launches.size());
    for (const auto& m : plan.missing) {
        std::string s = m.capability;
        if (!m.layers.empty()) s += " [" + std::to_string(m.layers.size()) + " layer(s)]";
        R.missing.push_back(s);
    }
    (void)all_gap_ops;  // the per-kernel opcode gaps are already named in plan.missing by the lowering
    R.fit_unverified = {
        "KPoolGate is the HY4 gated pool (softmax(gate + ape) . value); the DS41 Compressor pools `ratio` tokens with a learned softmax gate and no ape (ratio 1 = plain projection + norm)",
        "LatentAttention absorbs a per-head v_b; DS41 attends over the shared latent itself (V = K), adds attn_sink and applies an inverse RoPE to the output",
        "EngramRows/Gate/Delta are the HY4 form (lookup_norm, pre_gamma, hc_scale); DS41 Engram gates with q_weight * k_weight and copysign(sqrt|dot|), values from wkv",
        "QkNormRopeKv: DS41 RoPE is adjacent-pair complex; ratio-0 layers and the DSpark MTP blocks use theta 10000 with NO YaRN (original_seq_len 0), ratio > 0 layers use theta 160000 + YaRN (core/vj_rope_complex_yarn.hpp); window KV is stored FP8 (E4M3), compressed KV FP4-act-quant (16 / E4M3)",
        "FP8_BLOCK trunk tensors (wq_a, wkv, wo_a, compressor) run as GemvQ8Dp4a: needs the load-time FP8 -> Q8 repack (+6% bytes) or an FP8-block GEMV",
    };
    // w13 guards
    std::vector<g::Mixer> mixers(S.cfg.n_layers + S.cfg.n_mtp_layers, g::Mixer::Mla);
    const auto fnd = g::validate_config(S.cfg, mixers);
    if (!g::has_errors(fnd) && fnd.empty()) R.guards_config = "ok";
    else {
        std::string s;
        for (const auto& f : fnd) s += (f.error ? "ERROR: " : "warn: ") + f.msg + "; ";
        R.guards_config = g::has_errors(fnd) ? s : "ok (" + s + ")";
    }
    g::StraightRegistry reg;  // the engine ships straight programs for ple / gdn / gqa / moe / head only: no MLA shape is registered
    std::ostringstream os;
    const auto cov = g::straight_coverage_report(S.cfg, reg, os);
    R.straight_text = os.str();
    R.straight_total = cov.layers_total;
    R.straight_ok = cov.layers_straight;
    return R;
}

std::string report_json(const Ds41Report& R) {
    using json::quote;
    std::ostringstream o;
    const auto layer = [&](const Ds41LayerReport& l) {
        o << "{\"layer\":" << l.layer << ",\"mtp\":" << (l.mtp ? "true" : "false") << ",\"kept_experts\":" << l.kept_experts
          << ",\"class\":" << quote(l.cls)
          << ",\"compress_ratio\":" << l.ratio << ",\"has_indexer\":" << (l.has_indexer ? "true" : "false")
          << ",\"has_engram\":" << (l.has_engram ? "true" : "false") << ",\"launches\":" << l.launches
          << ",\"barriers\":" << l.barriers << ",\"ops\":{";
        bool f = true;
        for (const auto& kv : l.ops) { o << (f ? "" : ",") << quote(kv.first) << ":" << kv.second; f = false; }
        o << "},\"generic_fallbacks\":" << l.generic_fallbacks << ",\"bad_descriptors\":" << l.bad_descriptors << ",\"kernel_gaps\":" << l.kernel_gaps
          << ",\"lowered\":" << (l.lowered ? "true" : "false") << ",\"active_bytes\":{\"attn\":" << l.b_attn
          << ",\"indexer\":" << l.b_indexer << ",\"compressor\":" << l.b_compressor << ",\"router\":" << l.b_router
          << ",\"routed_experts\":" << l.b_routed << ",\"shared_expert\":" << l.b_shared << ",\"hc\":" << l.b_hc
          << ",\"engram_rows\":" << l.b_engram << ",\"norms\":" << l.b_norms << ",\"total\":" << l.total
          << "},\"active_bytes_per_rank\":" << l.rank0 << ",\"fmt\":{\"routed\":" << quote(l.fmt_routed)
          << ",\"trunk\":" << quote(l.fmt_trunk) << "},\"problems\":[";
        for (size_t i = 0; i < l.problems.size(); ++i) o << (i ? "," : "") << quote(l.problems[i]);
        o << "]}";
    };
    o << "{\"schema\":\"ds41-plan/1\",\"model\":" << quote(R.model) << ",\"source\":" << quote(R.source)
      << ",\"recipe\":" << quote(R.recipe) << ",\"tp\":" << R.tp << ",\"kept_experts\":" << R.kept_experts
      << ",\"n_layers\":" << R.layers.size() << ",\"layers\":[";
    for (size_t i = 0; i < R.layers.size(); ++i) { o << (i ? "," : ""); layer(R.layers[i]); }
    o << "],\"head\":{\"launches\":" << R.head_launches << ",\"active_bytes\":" << R.head_bytes
      << ",\"active_bytes_per_rank\":" << R.head_rank0 << ",\"ops\":{";
    bool f = true;
    for (const auto& kv : R.head_ops) { o << (f ? "" : ",") << quote(kv.first) << ":" << kv.second; f = false; }
    uint64_t dsp = R.dspark_extra, dsp_r = R.dspark_extra_rank0;
    uint32_t dl = 0;
    for (const auto& m : R.mtp) { dsp += m.total; dsp_r += m.rank0; dl += m.launches; }
    o << "}},\"dspark\":{\"layers\":" << R.mtp.size() << ",\"launches\":" << dl << ",\"active_bytes\":" << dsp
      << ",\"active_bytes_per_rank\":" << dsp_r << ",\"m\":6,\"blocks\":[";
    for (size_t i = 0; i < R.mtp.size(); ++i) { o << (i ? "," : ""); layer(R.mtp[i]); }
    uint32_t lay_launches = R.head_launches;
    for (const auto& l : R.layers) lay_launches += l.launches;
    o << "]},\"totals\":{\"launches\":" << lay_launches << ",\"active_bytes\":" << (R.total) << ",\"active_bytes_rank0\":"
      << R.rank0 << ",\"generic_fallbacks\":" << R.generic_fallbacks << ",\"bad_descriptors\":" << R.bad_descriptors
      << ",\"straight_layers\":" << R.straight_ok << ",\"straight_layers_total\":" << R.straight_total << ",\"missing\":[";
    for (size_t i = 0; i < R.missing.size(); ++i) o << (i ? "," : "") << quote(R.missing[i]);
    o << "],\"fit_unverified\":[";
    for (size_t i = 0; i < R.fit_unverified.size(); ++i) o << (i ? "," : "") << quote(R.fit_unverified[i]);
    o << "]},\"guards\":{\"validate_config\":" << quote(R.guards_config) << ",\"straight_coverage\":" << quote(R.straight_text)
      << "}}\n";
    return o.str();
}

std::string report_text(const Ds41Report& R) {
    std::ostringstream o;
    char b[512];
    const auto mb = [](uint64_t v) { return static_cast<double>(v) / 1e6; };
    o << "DS41 dry-lower: model " << R.model << ", recipe " << R.recipe << ", TP=" << R.tp << ", kept experts "
      << R.kept_experts << "\n";
    o << "  " << std::string(112, '-') << "\n";
    std::snprintf(b, sizeof b, "  %-5s %-20s %3s %4s %4s %5s %4s %4s | %8s %8s %8s %8s %8s | %9s %9s\n", "layer", "class", "rat",
                  "idx", "eng", "launch", "fb", "bad", "attn MB", "idx MB", "cmp MB", "rtr MB", "routed MB", "total MB", "rank0 MB");
    o << b;
    const auto row = [&](const Ds41LayerReport& l) {
        std::snprintf(b, sizeof b, "  %c%-4d %-20s %3d %4s %4s %5u %4u %4u | %8.2f %8.2f %8.2f %8.2f %8.2f | %9.2f %9.2f%s\n",
                      l.mtp ? 'm' : ' ', l.layer, l.cls.c_str(), l.ratio, l.has_indexer ? "yes" : "-", l.has_engram ? "yes" : "-",
                      l.launches, l.generic_fallbacks, l.bad_descriptors, mb(l.b_attn), mb(l.b_indexer), mb(l.b_compressor),
                      mb(l.b_router), mb(l.b_routed), mb(l.total), mb(l.rank0), l.lowered ? "" : "  <-- NOT LOWERED");
        o << b;
        for (const auto& pr : l.problems) o << "        ! " << pr << "\n";
    };
    for (const auto& l : R.layers) row(l);
    for (const auto& l : R.mtp) row(l);
    uint32_t nl = 0, nm = 0;
    for (const auto& l : R.layers) nl += l.lowered;
    for (const auto& l : R.mtp) nm += l.lowered;
    o << "  head: " << R.head_launches << " launch(es), " << mb(R.head_bytes) << " MB, rank0 " << mb(R.head_rank0)
      << " MB;  DSpark extras (main_proj + markov/confidence heads): " << mb(R.dspark_extra) << " MB\n";
    std::snprintf(b, sizeof b, "  LOWERED: %u/%zu backbone layers%s; %u/%zu DSpark blocks | generic fallbacks %u | bad descriptors %u\n",
                  nl, R.layers.size(), "", nm, R.mtp.size(), R.generic_fallbacks, R.bad_descriptors);
    o << b;
    std::snprintf(b, sizeof b, "  per-token active bytes: %.3f MB whole model (selected layers + head), critical rank0 %.3f MB (%.4f GB)\n",
                  mb(R.total), mb(R.rank0), static_cast<double>(R.rank0) / 1e9);
    o << b;
    o << "  w13 validate_config: " << R.guards_config << "\n";
    o << "  " << R.straight_text;
    o << "  TokenPlan::missing = " << R.missing.size() << "\n";
    o << "  kernel-capability gaps (TokenPlan::missing, NOT counted as fallbacks):\n";
    for (const auto& m : R.missing) o << "    - " << m << "\n";
    o << "  opcode fit not yet verified numerically:\n";
    for (const auto& m : R.fit_unverified) o << "    - " << m << "\n";
    return o.str();
}

}  // namespace vegajet::vmplan
