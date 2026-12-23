// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_bringup.hpp"

#include "core/ds41_dump_hidden.hpp"
#include "core/dspark_shortlist.hpp"
#include "core/fp8_block_bf16.hpp"
#include "core/moe_dot8_select.hpp"
#include "core/quant_repacker.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_weight_upload.hpp"
#include "models/ds41_names.hpp"

#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <cstring>
#include <cmath>
#include <map>
#include <set>

namespace vegajet::bringup {
namespace {

namespace mf = vjpack::manifest;
using quant::NativeFormat;

bool exists(const std::string& p) { struct stat st {}; return ::stat(p.c_str(), &st) == 0; }
bool is_dir(const std::string& p) { struct stat st {}; return ::stat(p.c_str(), &st) == 0 && S_ISDIR(st.st_mode); }
uint64_t cdiv(uint64_t a, uint64_t b) { return b ? (a + b - 1) / b : 0; }
uint64_t q4_dot8_bytes(uint64_t r, uint64_t c) { return r * (c / 2 + cdiv(c, 32) * 2); }

std::string scope_of(const vmplan::Ds41LayerSpec& L) { return std::string(L.mtp ? "mtp." : "layers.") + std::to_string(L.id) + "."; }

const char* kW4Roles[] = {"attn_q_b.weight", "attn_o_b.weight", "indexer.attn_q_b.weight",
                          "ffn_gate_shexp.weight", "ffn_down_shexp.weight", "ffn_up_shexp.weight"};
bool is_w4_role(const std::string& r) { for (const char* x : kW4Roles) if (r == x) return true; return false; }

std::string weight_to_scale(const std::string& w) {
    return w.size() > 7 && w.compare(w.size() - 7, 7, ".weight") == 0 ? w.substr(0, w.size() - 7) + ".scale" : std::string();
}

void fill_dims(const SafetensorsSet& set, const vmplan::Ds41Spec& S, blueprint::Dims* d) {
    const auto num = [&](const char* k, double dflt = 0.0) { double v = 0; return set.config_num(k, v) ? v : dflt; };
    blueprint::Dims& D = *d;
    D = blueprint::Dims{};
    D.d_model = S.hidden; D.vocab = S.vocab;
    D.n_layers = static_cast<uint32_t>(S.selection_backbone.size());
    D.nextn_layers = static_cast<uint32_t>(S.selection_mtp.size());
    D.n_q_heads = S.heads; D.n_kv_heads = static_cast<uint32_t>(num("num_key_value_heads", 1));
    D.head_dim = S.head_dim;
    D.swa_window = S.window; D.swa_kv_heads = D.n_kv_heads; D.swa_head_dim = S.head_dim;
    D.q_lora = S.q_lora; D.kv_lora = S.head_dim; D.qk_rope = S.rope; D.qk_nope = S.head_dim > S.rope ? S.head_dim - S.rope : 0;
    D.v_head_dim = S.head_dim;
    D.n_experts = S.n_experts; D.top_k = S.top_k;
    D.expert_ff = static_cast<uint32_t>(num("moe_intermediate_size"));
    D.shared_ff = D.expert_ff * static_cast<uint32_t>(num("n_shared_experts", 1));
    D.hc_streams = S.hc;
    D.hc_rank = S.hc ? (2 + S.hc) * S.hc : 0;
    D.idx_heads = S.idx_heads; D.idx_dim = S.idx_dim; D.idx_top_k = S.idx_topk;
    D.expert_norm = S.norm_topk_prob ? 1 : 0; D.expert_scale = S.route_scale;
    D.engram_dim = S.engram_head_dim; D.engram_ngram = static_cast<uint32_t>(num("engram_max_ngram_size"));
    D.ngram_lookups = S.engram_cols;
    D.rms_eps = static_cast<float>(S.cfg.norm_eps);
    D.rope_base = static_cast<float>(S.cfg.rope_theta); D.rope_dims = S.rope;
    D.rope_scale = static_cast<float>(S.cfg.rope_factor); D.rope_orig_ctx = S.cfg.original_seq_len;
    D.yarn_beta_fast = static_cast<float>(S.cfg.beta_fast); D.yarn_beta_slow = static_cast<float>(S.cfg.beta_slow);
    D.rope_scaling_type = S.cfg.rope_factor > 1.0 ? "yarn" : "";
}

}  // namespace

bool is_pack_dir(const std::string& p) {
    return is_dir(p) && exists(p + "/pack.json") && exists(p + "/" + mf::kIndexFile);
}

std::vector<uint32_t> pack_expert_ids(const vjpack::manifest::Index& idx, bool mtp, int layer) {
    std::set<uint32_t> ids;
    for (const mf::IndexEntry& en : idx.entries) {
        ds41::Name n;
        if (!ds41::classify(en.name, n) || n.scale || n.expert < 0 || n.role != "ffn_gate_exps.weight") continue;
        if (mtp && n.mtp == layer && n.layer < 0) ids.insert(static_cast<uint32_t>(n.expert));
        else if (!mtp && n.mtp < 0 && n.layer == layer) ids.insert(static_cast<uint32_t>(n.expert));
    }
    return std::vector<uint32_t>(ids.begin(), ids.end());
}

bool open_and_plan(const std::string& pack_dir, const Options& o, Result* r, std::string* err) {
    const auto no = [&](const std::string& m) { if (err) *err = m; return false; };
    *r = Result{};
    r->pack_dir = pack_dir;
    r->sizing_only = o.sizing_only;
    std::string e;
    // 1. the pack, through the engine's own seam (manifest + index + payload size agreement)
    if (!r->manifest.load(pack_dir, &e)) return no("pack manifest: " + e);
    vmengine::WeightStreamer ws;
    if (!ws.open(pack_dir, &e)) return no("pack open: " + e);
    if (!ws.pack_mode()) return no("pack open: the streamer did not enter pack mode");
    r->index = ws.pack_index();
    const auto& fitq = ws.fitq_layers();
    if (!fitq.empty()) {
        const char* enable = std::getenv("VJ_DS41_FITQ");
        if (ws.fitq_signed()) {
            const char* t3 = std::getenv("VJ_DS41_FITQ_T3");
            if (o.tp != 3 || !t3 || std::string(t3) != "1") return no("signed FITQ requires VJ_DS41_FITQ_T3=1 and TP3");
        } else if (!o.sizing_only || o.tp != 3 || !enable || std::string(enable) != "1")
            return no("input-only FITQ requires VJ_DS41_FITQ=1, TP3 and sizing_only");
    }
    // 2. the checkpoint config + headers the pack was made from
    std::vector<std::string> cand;
    if (!o.source_dir.empty()) cand.push_back(o.source_dir);
    if (!r->manifest.source_dir.empty()) cand.push_back(r->manifest.source_dir);
    cand.push_back(pack_dir + "/../source");
    cand.push_back(pack_dir + "/source");
    SafetensorsSet set;
    for (const std::string& c : cand)
        if (is_dir(c) && set.open(c) && set.config()) { r->source_dir = c; break; }
    if (r->source_dir.empty()) return no("no checkpoint config beside the pack (tried --source, the manifest's source dir, <pack>/../source)");
    vmplan::Ds41Spec& S = r->spec;
    if (!vmplan::load_ds41_spec(set, o.layers, o.mtp, S, &e)) return no("checkpoint spec: " + e);
    if (!S.unknown.empty()) return no("checkpoint has " + std::to_string(S.unknown.size()) + " tensor name(s) the name map does not know (first: " + S.unknown[0] + ")");
    // 3. recipe from what the pack actually stores
    bool has_q4 = false, has_sub4 = false;
    for (const auto& f : r->manifest.formats) {
        has_q4 |= f.format == quant::native_format_name(NativeFormat::VJ_Q4_DOT8);
        has_sub4 |= f.format == quant::native_format_name(NativeFormat::VJ_Q2_DOT8) || f.format == quant::native_format_name(NativeFormat::VJ_Q3_DOT8);
    }
    // Retain Recipe D's trunk, shared W4 and Q3 draft. Routed FITQ has its own layer descriptor.
    bool routed_q2 = false, routed_q3 = !fitq.empty();
    for (const auto& en : r->index.entries) {
        if (en.name.find(".experts.") == std::string::npos || !en.converted) continue;
        if (en.format == static_cast<uint32_t>(NativeFormat::VJ_Q3_DOT8)) routed_q3 = true;
        if (en.format == static_cast<uint32_t>(NativeFormat::VJ_Q2_DOT8)) routed_q2 = true;
    }
    r->recipe = has_q4 ? ((routed_q3 && !routed_q2) ? vmplan::Ds41Recipe::DTrunkW4 : vmplan::Ds41Recipe::BTrunkW4)
                       : has_sub4 ? vmplan::Ds41Recipe::B : vmplan::Ds41Recipe::Verbatim;
    const uint32_t kept = static_cast<uint32_t>(r->manifest.prune.kept_experts);
    // 3b. Engram toggle: a pack with no external Engram table at all (the 2-layer twin) plans no Engram launch instead of failing
    // on tensors it never carried. A pack with only some of its Engram tables stays a hard error in step 9.
    bool engram_off_warn = false;
    {
        bool any_layer = false, any_table = false;
        for (const vmplan::Ds41LayerSpec& L : S.layers) {
            if (!L.engram) continue;
            any_layer = true;
            const std::string en_name = ds41::hf_name_of(scope_of(L), "engram_embed.weight");
            if (r->index.find(en_name)) any_table = true;
            for (const auto& ex : r->manifest.external)  // Opus MLA_VK_SEAM_SPEC s4 E10: tables >= 1 GiB stay in the source shards
                if (ex.name == en_name) any_table = true;
        }
        if (any_layer && !S.toggles.engram) engram_off_warn = true;  // VJ_DS41_ENGRAM=0 with Engram layers in the selection
        if (any_layer && !any_table) {
            S.toggles.engram = false;
            r->engram_text.clear();
        }
    }
    // 3c. Load-time DSpark/MTP expert remap: Recipe D prunes mtp.0/1/2 to a subset of the checkpoint's 128
    // experts while keeping original (non-contiguous) expert ids. The pack's router tensors still hold the full
    // 128 rows, so the load path remaps the kept bank to dense 0..kept-1 and prunes the router rows to the same
    // ids. Lower with the effective kept count so the DSpark router / MoE dispatch never picks past the bank.
    {
        uint32_t mtp_kept = 0;
        for (const vmplan::Ds41LayerSpec& L : S.layers) {
            if (!L.mtp) continue;
            const std::vector<uint32_t> ids = pack_expert_ids(r->index, true, L.id);
            if (ids.empty()) continue;
            r->mtp_experts[L.id] = ids;
            if (L.experts_present && ids.size() > L.experts_present)
                return no("DSpark mtp." + std::to_string(L.id) + ": pack stores " + std::to_string(ids.size()) +
                          " experts, checkpoint declares " + std::to_string(L.experts_present));
            if (mtp_kept && mtp_kept != ids.size())
                return no("DSpark mtp." + std::to_string(L.id) + ": kept expert count " + std::to_string(ids.size()) +
                          " differs from the other DSpark blocks (" + std::to_string(mtp_kept) + ")");
            mtp_kept = static_cast<uint32_t>(ids.size());
        }
        if (mtp_kept) S.mtp_n_experts = mtp_kept;
    }
    // 3d. Per-layer kept experts: the checkpoint config can still say 384 on a converted pack whose
    // routed bank (and pruned router image) stores a different count per block. Record every backbone
    // block's effective count unconditionally (ragged Recipe E and uniform Recipe D alike); the lowering,
    // report and executor all size each layer's router / expert descriptors from it.
    for (auto& L : S.layers) {
        if (L.mtp) continue;
        uint32_t rows = 0;
        for (const auto& lk : r->manifest.prune.layers)
            if (lk.layer == static_cast<uint32_t>(L.id)) { rows = static_cast<uint32_t>(lk.ids.size()); break; }
        if (!rows) {
            const auto* gate = r->index.find(ds41::hf_name_of(scope_of(L), "ffn_gate_inp.weight"));
            if (gate && gate->rows <= S.n_experts) rows = static_cast<uint32_t>(gate->rows);
        }
        if (rows) L.packed_router_rows = rows;
        if (const auto it = fitq.find(L.id); it != fitq.end()) {
            L.fitq_format = it->second;
            L.fitq_signed = ws.fitq_signed();
            if (!rows || rows > S.n_experts || rows < S.top_k) return no("FITQ: invalid router count");
        }
    }
    // 4. Dims + TokenPlan (+ activation formats are assigned inside lower_ds41)
    fill_dims(set, S, &r->dims);
    r->plan = vmplan::lower_ds41(S, r->recipe, o.tp);
    r->report = vmplan::analyze_ds41(S, r->plan, r->recipe, o.tp, kept);
    for (const auto& l : r->plan.launches)
        for (size_t i = 0; i < l.flags.size(); ++i) r->sub4_activation_ops += (l.flags[i] & vm::Sub4Activation) ? 1u : 0u;
    // 5. routed-expert object from the model's SwiGLU limit
    if (!moe_dot8::limit_supported(S.swiglu_limit)) return no("swiglu_limit " + std::to_string(S.swiglu_limit) + " has no built clamp object (only 0 or " + std::to_string(moe_dot8::kClampLimit) + ")");
    moe_dot8::set_swiglu_limit(S.swiglu_limit);
    r->moe_object = moe_dot8::object_for(S.swiglu_limit);

    // 6. weight mapping: every tensor the plan binds, found in the pack with the geometry / format the lowering assumes
    WeightCheck& W = r->wc;
    const mf::Index& idx = r->index;
    // Opus MLA_VK_SEAM_SPEC s3/s4 fail-closed audit: a DS41 backbone launch must not carry the legacy HY4 attention / Engram ops
    // (LatentAttention, KPoolGate, IndexerScore, IndexerTopK, QkNormRopeKv, PagedKvStore, EngramRows/Gate/Delta) in an
    // interpreted (non-standalone) kernel. The standalone ring write keeps PagedKvStore only as its nominal opcode.
    {
        static const vm::Opcode kLegacy[] = {vm::LatentAttention, vm::KPoolGate, vm::IndexerScore, vm::IndexerTopK, vm::QkNormRopeKv,
                                             vm::PagedKvStore, vm::EngramRows, vm::EngramGate, vm::EngramDelta};
        uint64_t legacy = 0, standalone_nominal = 0, backbone = 0;
        for (const auto& l : r->plan.launches) {
            const bool bb = l.layer >= 0 && l.layer < static_cast<int32_t>(S.cfg.n_layers);
            if (!bb) continue;
            ++backbone;
            for (vm::Opcode op : l.ops) {
                if (std::find(std::begin(kLegacy), std::end(kLegacy), op) == std::end(kLegacy)) continue;
                if (vmplan::is_standalone(l.kernel)) { ++standalone_nominal; continue; }
                ++legacy;
                W.fail("layers." + std::to_string(l.layer) + ": legacy HY4 op " + "opcode " + std::to_string(uint32_t(op)) + " in a DS41 backbone launch (" + vmplan::kernel_name(l.kernel) + ")");
            }
        }
        r->legacy_text = std::to_string(legacy) + " legacy HY4 LatentAttention/Engram/KPoolGate/IndexerScore/IndexerTopK/QkNormRopeKv/PagedKvStore ops in " +
                         std::to_string(backbone) + " backbone launches (" + std::to_string(standalone_nominal) + " standalone nominal carriers)";
    }
    std::map<std::string, std::set<int>> experts_in_pack;  // "layers.N." -> expert ids present as w1
    for (const mf::IndexEntry& en : idx.entries) {
        ds41::Name n;
        if (!ds41::classify(en.name, n) || n.expert < 0 || n.role != "ffn_gate_exps.weight" || n.scale) continue;
        experts_in_pack[(n.mtp >= 0 ? "mtp." + std::to_string(n.mtp) : "layers." + std::to_string(n.layer)) + "."].insert(n.expert);
    }
    const uint64_t br = r->manifest.block_quant.present && r->manifest.block_quant.block[0] ? r->manifest.block_quant.block[0] : 32;
    const uint64_t bc = r->manifest.block_quant.present && r->manifest.block_quant.block[1] ? r->manifest.block_quant.block[1] : 32;
    const uint64_t o_dg = S.o_groups ? uint64_t(S.heads) * S.head_dim / S.o_groups : 0;
    for (const vmplan::Ds41LayerSpec& L : S.layers) {
        const std::string scope = scope_of(L);
        for (const auto& kv : L.t) {
            const std::string& role = kv.first;
            const std::string name = ds41::hf_name_of(scope, role);
            if (name.empty()) continue;
            if (role == "engram_embed.weight" && !idx.find(name) &&
                std::any_of(r->manifest.external.begin(), r->manifest.external.end(), [&](const auto& ex) { return ex.name == name; }))
                continue;  // external two-region table: never uploaded (host-decoded rows), validated in step 9
            ++W.expected;
            const mf::IndexEntry* en = idx.find(name);
            if (!en) { ++W.missing; W.fail(name + ": not in pack.idx"); continue; }
            ++W.mapped;
            const StTensor* src = set.tensor(name);
            if (src) {
                const uint64_t rows = src->n_dims >= 2 ? src->ne[0] : src->ne[0], cols = src->n_dims >= 2 ? src->ne[1] : 1;
                if (en->converted) {
                    if (en->rows != rows || en->cols != cols) { ++W.mismatched; W.fail(name + ": packed " + std::to_string(en->rows) + "x" + std::to_string(en->cols) + " vs checkpoint " + std::to_string(rows) + "x" + std::to_string(cols)); }
                } else if (en->bytes == src->n_bytes && en->rows == rows && en->cols == cols &&
                           L.mtp && (role == "ffn_gate_inp.weight" || role == "exp_probs_b.bias" || role == "exp_probs_b_vl.bias") &&
                           r->mtp_experts.count(L.id) && !r->mtp_experts.at(L.id).empty()) {
                    // full checkpoint-sized MTP router: the executor prunes its rows to the kept ids at load time
                    ++W.routers_pruned;
                } else if (en->bytes != src->n_bytes) {
                    uint64_t kept_l = 0;
                    if (!L.mtp) {
                        for (const auto& lk : r->manifest.prune.layers) if (lk.layer == uint32_t(L.id)) kept_l = lk.ids.size();
                    } else if (const auto kit = r->mtp_experts.find(L.id); kit != r->mtp_experts.end()) {
                        kept_l = kit->second.size();
                    }
                    const uint64_t lead = src->ne[0];
                    const bool pruned_slice = kept_l && lead && src->n_bytes % lead == 0 && en->bytes == src->n_bytes / lead * kept_l;
                    const bool router = role == "ffn_gate_inp.weight" || role == "exp_probs_b.bias" || role == "exp_probs_b_vl.bias";
                    if (pruned_slice && router) {
                        ++W.routers_pruned;  // the router keeps one row / bias per kept expert
                    } else if (pruned_slice) {
                        ++W.recovered;
                        r->source_overrides.push_back({name, en->bytes, src->n_bytes});
                    } else {
                        ++W.mismatched;
                        W.fail(name + ": verbatim payload " + std::to_string(en->bytes) + " B vs checkpoint " + std::to_string(src->n_bytes) + " B");
                    }
                }
                if (const StTensor* sc = set.scale_of(name); sc && !en->converted) {
                    const mf::IndexEntry* se = idx.find(weight_to_scale(name));
                    ++W.scales_checked;
                    if (!se) { ++W.missing; W.fail(weight_to_scale(name) + ": scale companion not in pack.idx"); }
                    else if (se->bytes != sc->n_bytes) { ++W.mismatched; W.fail(weight_to_scale(name) + ": scale payload size differs from the checkpoint"); }
                }
            }
            if ((r->recipe == vmplan::Ds41Recipe::BTrunkW4 || r->recipe == vmplan::Ds41Recipe::DTrunkW4) && is_w4_role(role)) {
                ++W.w4_checked;
                const bool fmt_ok = en->converted && en->format == static_cast<uint32_t>(NativeFormat::VJ_Q4_DOT8);
                if (!fmt_ok) { ++W.mismatched; W.fail(name + ": expected a converted VJ_Q4_DOT8 plane set"); }
                else if (en->bytes != q4_dot8_bytes(en->rows, en->cols)) { ++W.mismatched; W.fail(name + ": VJ_Q4_DOT8 byte count does not describe its geometry"); }
            }
            if (role == "attn_o_a.weight") {
                // the grouped output projection reads bf16 [groups][R][dg]: the FP8 payload + its UE8M0 grid are dequantised at upload
                ++W.wo_a_layers;
                const bool geom = en->rows == uint64_t(S.o_groups) * S.o_lora && en->cols == o_dg;
                const mf::IndexEntry* se = idx.find(weight_to_scale(name));
                if (en->converted || !geom || !se || se->rows != cdiv(en->rows, br) || se->cols != cdiv(en->cols, bc)) {
                    ++W.mismatched;
                    W.fail(name + ": not a verbatim FP8 [groups*R][dg] weight with a [" + std::to_string(cdiv(en->rows, br)) + "][" + std::to_string(cdiv(en->cols, bc)) + "] scale grid");
                }
                W.wo_a_bf16_bytes_per_layer = fp8bf16::grouped_image_bytes(S.o_groups, S.o_lora, o_dg);
            }
        }
        // routed experts: stored bank = kept ids, gate/up Q2 + down Q3 (recipe B) at group 64
        const std::vector<uint32_t> mtp_kept = L.mtp ? pack_expert_ids(idx, true, L.id) : std::vector<uint32_t>{};
        if (L.expert[0].rows) {
            const auto it = experts_in_pack.find(scope);
            uint64_t want = 0;
            if (L.mtp) {
                want = mtp_kept.empty() ? (it == experts_in_pack.end() ? 0 : it->second.size()) : mtp_kept.size();
            } else {
                for (const auto& lk : r->manifest.prune.layers) if (!L.mtp && lk.layer == uint32_t(L.id)) want = lk.ids.size();
                if (!want) want = L.experts_present;
            }
            const uint64_t have = it == experts_in_pack.end() ? 0 : it->second.size();
            if (have != want || (L.mtp && (!have || (L.experts_present && have > L.experts_present)))) {
                const std::string m = scope + "ffn.experts: pack stores " + std::to_string(have) + " of " + std::to_string(want) + " experts";
                ++W.mismatched;
                W.fail(m);
            }
            if (have != want) continue;
            for (uint64_t dense = 0; dense < have; ++dense)
                for (int k = 0; k < 3; ++k) {
                    static const char* const rl[3] = {"ffn_gate_exps.weight", "ffn_down_exps.weight", "ffn_up_exps.weight"};
                    const int src_ex = (!mtp_kept.empty() && dense < mtp_kept.size()) ? int(mtp_kept[dense]) : int(dense);
                    const std::string name = ds41::hf_name_of(scope, rl[k], src_ex);
                    ++W.expected;
                    const mf::IndexEntry* en = idx.find(name);
                    if (!en) { ++W.missing; W.fail(name + ": not in pack.idx"); continue; }
                    ++W.mapped; ++W.routed_checked;
                    if (L.fitq_format) {
                        if (en->format != L.fitq_format || en->rows != L.expert[k].rows || en->cols != L.expert[k].cols ||
                            have != L.packed_router_rows) W.fail(name + ": FITQ projection disagrees with layer geometry");
                        continue;  // open_pack validated the codec, metadata and byte extents
                    }
                    if (r->recipe == vmplan::Ds41Recipe::Verbatim) continue;
                    const NativeFormat nf = (k == 1 || r->recipe == vmplan::Ds41Recipe::DTrunkW4) ? NativeFormat::VJ_Q3_DOT8 : NativeFormat::VJ_Q2_DOT8;
                    const mf::IndexEntry* shape = &*en;
                    if (!en->converted || en->format != static_cast<uint32_t>(nf) || en->group != 64 ||
                        en->bytes != quant::sub4_tensor_bytes(nf, shape->rows, shape->cols, 64)) {
                        ++W.mismatched;
                        W.fail(name + ": expected a converted " + quant::native_format_name(nf) + " group-64 tensor");
                    }
                }
        }
    }
    // globals the head / embedding read
    for (const char* g : {"embed.weight", "head.weight", "norm.weight"}) {
        ++W.expected;
        if (!idx.find(g)) { ++W.missing; W.fail(std::string(g) + ": not in pack.idx"); } else ++W.mapped;
    }
    // 7. wo_a accepted as bf16 by the dispatcher (real attrs, a bf16-sized image) and refused when handed the FP8-sized one
    if (S.o_groups && S.o_lora && o_dg) {
        vmds41::WoAIn in;
        in.groups = S.o_groups; in.R = S.o_lora; in.dg = static_cast<uint32_t>(o_dg); in.o_stride = in.groups * in.dg;
        in.o = 0x1000; in.o_bytes = uint64_t(in.o_stride) * 2; in.out = 0x2000; in.out_bytes = uint64_t(in.groups) * in.R * 4; in.wo_a = 0x3000;
        in.wo_a_bytes = W.wo_a_bf16_bytes_per_layer ? W.wo_a_bf16_bytes_per_layer : fp8bf16::grouped_image_bytes(in.groups, in.R, in.dg);
        vmling::Dispatch d;
        std::string why;
        r->wo_a_accepted_bf16 = vmds41::pack_wo_a(in, &d, &why);
        in.wo_a_bytes /= 2;
        std::string why2;
        if (vmds41::pack_wo_a(in, &d, &why2)) { r->wo_a_accepted_bf16 = false; W.fail("wo_a: the dispatcher accepted an FP8-sized image"); }
        if (!r->wo_a_accepted_bf16) W.fail("wo_a: dispatcher refused the bf16 image: " + why);
    } else {
        W.fail("wo_a: no grouped output projection geometry in the checkpoint config");
    }
    // 8. payload probe: dequantise the first rows of one wo_a to bf16 from the real pack bytes
    if (o.probe_payload) {
        for (const vmplan::Ds41LayerSpec& L : S.layers) {
            if (!L.t.count("attn_o_a.weight")) continue;
            const std::string name = ds41::hf_name_of(scope_of(L), "attn_o_a.weight");
            vmengine::TensorImage img;
            std::string pw;
            const uint64_t take = std::min<uint64_t>(br * 2, S.o_groups * S.o_lora);
            if (!ws.fp8_block_bf16(name, weight_to_scale(name), br, bc, 0, take, &img, &pw)) { W.fail("wo_a bf16 probe: " + pw); break; }
            const auto* v = reinterpret_cast<const uint16_t*>(img.bytes.data());
            double mx = 0; bool fin = true;
            for (size_t i = 0; i < img.bytes.size() / 2; ++i) { const float f = fp8bf16::bf16_to_f32(v[i]); fin &= std::isfinite(f); mx = std::max<double>(mx, std::fabs(f)); }
            r->wo_a_probe_text = name + " rows [0," + std::to_string(take) + ") -> bf16 " + std::to_string(img.bytes.size()) + " B, max|w| " + std::to_string(mx) + (fin ? ", all finite" : ", NON-FINITE");
            if (!fin) W.fail("wo_a bf16 probe: non-finite values");
            break;
        }
    }
    // 8b. truncated pack tensors: read the real ones from the checkpoint now, so a pack that cannot be repaired fails here
    if (o.probe_payload && !r->source_overrides.empty()) {
        std::vector<SourceTensor> full;
        std::string oe;
        if (resolve_source_overrides(*r, &full, &oe)) {
            uint64_t pb = 0, sb = 0;
            for (const auto& so : r->source_overrides) { pb += so.pack_bytes; sb += so.source_bytes; }
            r->override_text = std::to_string(full.size()) + " tensor(s) read in full from " + r->source_dir + " (" + std::to_string(sb) + " B; the pack holds a verified byte prefix of " + std::to_string(pb) + " B)";
        } else {
            W.fail("source overrides: " + oe);
        }
    }
    // 9. Engram: split-tensor (two-region) layout check
    for (const vmplan::Ds41LayerSpec& L : S.layers) {
        if (!L.engram || !S.toggles.engram) continue;
        const std::string wn = ds41::hf_name_of(scope_of(L), "engram_embed.weight"), sn = weight_to_scale(wn);
        const mf::IndexEntry *we = idx.find(wn), *se = idx.find(sn);
        if (!we && !se) {
            // External (two-region) table: left in the source shards (pack.json `external`), mirrored on the Engram volume.
            // The reader opens it with TableSource::two_region (plain IORING_OP_READ + O_DIRECT, never READ_FIXED).
            const vjpack::manifest::ExternalTensor *ew = nullptr, *es = nullptr;
            for (const auto& ex : r->manifest.external) { if (ex.name == wn) ew = &ex; if (ex.name == sn) es = &ex; }
            if (!ew || !es) { W.fail(wn + ": Engram embed weight/scale pair is neither in pack.idx nor in pack.json external"); continue; }
            const uint64_t hd = S.engram_head_dim;
            if (!hd || hd % 32 || ew->bytes % hd || es->bytes % (hd / 32) || ew->bytes / hd != es->bytes / (hd / 32) || ew->mirror_path.empty() ||
                ew->source_shard.empty() || es->source_shard != ew->source_shard) {
                W.fail(wn + ": external Engram weight/scale do not describe one two-region table of head_dim " + std::to_string(hd));
                continue;
            }
            const std::string shard = ew->mirror_path + "/" + ew->source_shard;
            if (::access(shard.c_str(), R_OK) != 0) { W.fail(wn + ": external shard " + shard + " is not readable"); continue; }
            r->engram_sources.push_back({static_cast<uint32_t>(L.id), shard, ew->shard_offset, es->shard_offset, ew->bytes / hd});
            r->engram_text += (r->engram_text.empty() ? "" : "; ") + scope_of(L) + "engram.embed: " + std::to_string(ew->bytes / hd) + " rows, weight " + std::to_string(hd) + " B + scale " + std::to_string(hd / 32) + " B (external two-region, " + shard + ", plain IORING_OP_READ + O_DIRECT)";
            continue;
        }
        if (!we || !se) { W.fail(wn + ": Engram embed weight/scale pair not in pack.idx"); continue; }
        const uint64_t hd = S.engram_head_dim;
        if (we->cols != hd || se->cols != hd / 32 || we->rows != se->rows) W.fail(wn + ": split Engram tensors do not match head_dim " + std::to_string(hd));
        r->engram_text += (r->engram_text.empty() ? "" : "; ") + scope_of(L) + "engram.embed: " + std::to_string(we->rows) + " rows, weight " + std::to_string(hd) + " B + scale " + std::to_string(hd / 32) + " B (two-region, read in place)";
    }
    if (engram_off_warn)
        W.warnings.push_back("VJ_DS41_ENGRAM=0: the Engram launches are dropped and the residual stream misses the Engram injection of layers 1 / 14; the output is NOT parity");
    // 9b. the host reader's hash-table image: VJ_ENGRAM_HASH_TABLES, then <pack>/ and <source>/engram_hash_tables.bin. A missing image
    // is a warning here (the dry run opens no device) and a hard refusal when the engine is created.
    if (!r->engram_sources.empty()) {
        std::vector<std::string> cand;
        if (const char* env = std::getenv("VJ_ENGRAM_HASH_TABLES"); env && *env) cand.push_back(env);
        cand.push_back(r->pack_dir + "/engram_hash_tables.bin");
        cand.push_back(r->source_dir + "/engram_hash_tables.bin");
        for (const std::string& c : cand)
            if (::access(c.c_str(), R_OK) == 0) { r->engram_tables_path = c; break; }
        if (r->engram_tables_path.empty())
            W.warnings.push_back("Engram: no engram_hash_tables.bin (VJ_ENGRAM_HASH_TABLES, <pack>/, <source>/): a live run refuses until it is supplied, or run with VJ_DS41_ENGRAM=0 (output is then NOT parity)");
        else
            r->engram_text += " [hash tables: " + r->engram_tables_path + "]";
    }
    // 10. optional features
    {
        const dspark::ShortlistPath sp = dspark::resolve_path(pack_dir, /*allow_auto=*/true);
        bool armed_ok = false;
        if (!sp.path.empty()) {
            dspark::Shortlist sl;
            std::string sw;
            if (dspark::load(sp.path, &sl, &sw)) {
                if (sl.vocab != S.vocab) sw = "DSpark shortlist vocab " + std::to_string(sl.vocab) +
                                                " != checkpoint vocab " + std::to_string(S.vocab);
                else if (!dspark::balanced(sl)) sw = "DSpark shortlist is not striped across all ranks (never a Rank-0 solo head)";
                else {
                    armed_ok = true;
                    std::string stripes;
                    for (uint32_t i = 0; i < sl.rank_count.size(); ++i) stripes += (i ? "/" : "") + std::to_string(sl.rank_count[i]);
                    r->shortlist_text = std::string("armed: ") + std::to_string(sl.n) + "/" + std::to_string(sl.vocab) +
                                        " ids, draft head only, " + std::to_string(sl.n_ranks) + "-way balanced stripes " +
                                        stripes + ", object " + dspark::kEngineObject +
                                        (sp.auto_discovered ? " (auto-detected)" : "");
                }
                if (!armed_ok) {
                    if (!sp.explicit_env) {
                        std::fprintf(stderr, "[vegajet] DSpark shortlist auto-detect ignored (%s): %s\n",
                                     sp.path.c_str(), sw.c_str());
                    } else {
                        W.fail("DSpark shortlist: " + sw);
                    }
                }
            } else if (!sp.explicit_env) {
                std::fprintf(stderr, "[vegajet] DSpark shortlist auto-detect ignored (%s): %s\n",
                             sp.path.c_str(), sw.c_str());
            } else {
                W.fail("DSpark shortlist: " + sw);
            }
        }
        if (!armed_ok)
            r->shortlist_text = std::string("off (set ") + dspark::kEnvVar + "=<file> to arm)";
    }
    if (!o.dump_hidden.empty()) {
        const size_t sl = o.dump_hidden.find_last_of('/');
        const std::string dir = sl == std::string::npos ? "." : o.dump_hidden.substr(0, sl);
        if (::access(dir.c_str(), W_OK) != 0) W.fail("--dump-hidden: " + dir + " is not writable");
        r->dump_text = std::string(dumphidden::kMarker) + " -> " + o.dump_hidden;
    }
    if (!o.dump_logits.empty()) {
        const size_t sl = o.dump_logits.find_last_of('/');
        const std::string dir = sl == std::string::npos ? "." : o.dump_logits.substr(0, sl);
        if (::access(dir.c_str(), W_OK) != 0) W.fail("--dump-logits: " + dir + " is not writable");
        r->logits_dump_text = "VJLG v1 -> " + o.dump_logits;
    }
    return true;
}

bool resolve_source_overrides(const Result& r, std::vector<SourceTensor>* out, std::string* err) {
    const auto no = [&](const std::string& m) { if (err) *err = m; return false; };
    out->clear();
    if (r.source_overrides.empty()) return true;
    SafetensorsSet set;
    if (!set.open(r.source_dir)) return no("source " + r.source_dir + ": " + set.error());
    vmengine::WeightStreamer ws;
    std::string e;
    if (!ws.open(r.pack_dir, &e)) return no("pack open: " + e);
    for (const Result::SourceOverride& so : r.source_overrides) {
        const StTensor* t = set.tensor(so.name);
        if (!t) return no(so.name + ": not in the checkpoint at " + r.source_dir);
        if (t->n_bytes != so.source_bytes) return no(so.name + ": checkpoint holds " + std::to_string(t->n_bytes) + " B, the plan recorded " + std::to_string(so.source_bytes) + " B");
        SourceTensor st;
        st.name = so.name;
        st.bytes.resize(static_cast<size_t>(t->n_bytes));
        if (!set.read(*t, st.bytes.data())) return no(so.name + ": cannot read the checkpoint payload");
        std::vector<uint8_t> packed;
        if (!ws.read_range(so.name, 0, so.pack_bytes, &packed, &e)) return no(so.name + ": cannot read the pack payload: " + e);
        if (packed.size() != so.pack_bytes || so.pack_bytes > st.bytes.size() || std::memcmp(packed.data(), st.bytes.data(), so.pack_bytes) != 0)
            return no(so.name + ": the pack payload is not a byte prefix of the checkpoint tensor (the override would disagree with the pack)");
        out->push_back(std::move(st));
    }
    return true;
}

int run_dry(const std::string& pack_dir, const Options& o, std::FILE* out, Result* planned) {
    Result local;
    Result& r = planned ? *planned : local;
    std::string err;
    if (!open_and_plan(pack_dir, o, &r, &err)) {
        std::fprintf(out, "ds41 pack: %s\n", err.c_str());
        return 2;
    }
    const auto& m = r.manifest;
    std::fprintf(out, "ds41 pack: %s\n", pack_dir.c_str());
    std::fprintf(out, "  pack: %s v%u, %llu tensors indexed, %.2f GB payload in %zu shard(s); arch %s\n", "vj-sub4-pack", 2u,
                 static_cast<unsigned long long>(r.index.entries.size()), double(m.data_bytes) / 1e9, m.data_shards.size(), m.arch.c_str());
    std::fprintf(out, "  source config: %s\n", r.source_dir.c_str());
    const blueprint::Dims& D = r.dims;
    std::fprintf(out, "  Dims: d_model %u vocab %u layers %u (+%u nextn) heads %u head_dim %u q_lora %u rope %u hc %u experts %u top_k %u expert_ff %u idx %ux%u top%u\n",
                 D.d_model, D.vocab, D.n_layers, D.nextn_layers, D.n_q_heads, D.head_dim, D.q_lora, D.qk_rope, D.hc_streams, D.n_experts, D.top_k, D.expert_ff, D.idx_heads, D.idx_dim, D.idx_top_k);
    std::fprintf(out, "  recipe: %s, tp %u, %u launches/token, lowered backbone %zu/%zu, generic fallbacks %u, bad descriptors %u\n",
                 vmplan::recipe_name(r.recipe), o.tp, r.report.launches, [&] { size_t n = 0; for (const auto& l : r.report.layers) n += l.lowered; return n; }(),
                 r.report.layers.size(), r.report.generic_fallbacks, r.report.bad_descriptors);
    std::fprintf(out, "  TokenPlan::missing = %zu\n", r.plan.missing.size());
    for (const auto& g : r.plan.missing) std::fprintf(out, "    missing: %s (layers %zu)\n", g.capability.c_str(), g.layers.size());
    std::fprintf(out, "  activation format: %u quantise ops emit int4 {scale, sum} for their Dot8 readers (GemvQ4Dot8 <- Sub4Activation)\n", r.sub4_activation_ops);
    std::fprintf(out, "  weight mapping: %llu expected, %llu mapped, %llu missing, %llu mismatched (%llu W4 trunk, %llu routed, %llu scale companions)\n",
                 static_cast<unsigned long long>(r.wc.expected), static_cast<unsigned long long>(r.wc.mapped), static_cast<unsigned long long>(r.wc.missing),
                 static_cast<unsigned long long>(r.wc.mismatched), static_cast<unsigned long long>(r.wc.w4_checked),
                 static_cast<unsigned long long>(r.wc.routed_checked), static_cast<unsigned long long>(r.wc.scales_checked));
    std::fprintf(out, "  router tensors pruned to the kept experts: %llu (expected)\n", static_cast<unsigned long long>(r.wc.routers_pruned));
    if (r.wc.recovered) {
        std::fprintf(out, "  WARNING: %llu pack tensor(s) are truncated prefixes of the checkpoint tensor (prune rule hit a non-expert tensor); the executor must read them from the checkpoint:\n",
                     static_cast<unsigned long long>(r.wc.recovered));
        for (size_t i = 0; i < r.source_overrides.size() && i < 4; ++i)
            std::fprintf(out, "    %s: pack %llu B of %llu B\n", r.source_overrides[i].name.c_str(),
                         static_cast<unsigned long long>(r.source_overrides[i].pack_bytes), static_cast<unsigned long long>(r.source_overrides[i].source_bytes));
        if (r.source_overrides.size() > 4) std::fprintf(out, "    ... %zu more\n", r.source_overrides.size() - 4);
    }
    if (!r.override_text.empty()) std::fprintf(out, "  source overrides: %s\n", r.override_text.c_str());
    std::fprintf(out, "  wo_a: %s as bf16 [%u groups][%u R][%llu dg] (%llu B per layer, %llu layers; FP8 block-%llux%llu dequantised at upload, not the Q8 repack)\n",
                 r.wo_a_accepted_bf16 ? "accepted" : "NOT accepted", r.spec.o_groups, r.spec.o_lora,
                 static_cast<unsigned long long>(r.spec.o_groups ? uint64_t(r.spec.heads) * r.spec.head_dim / r.spec.o_groups : 0),
                 static_cast<unsigned long long>(r.wc.wo_a_bf16_bytes_per_layer), static_cast<unsigned long long>(r.wc.wo_a_layers),
                 static_cast<unsigned long long>(r.manifest.block_quant.block[0]), static_cast<unsigned long long>(r.manifest.block_quant.block[1]));
    if (!r.wo_a_probe_text.empty()) std::fprintf(out, "  wo_a payload probe: %s\n", r.wo_a_probe_text.c_str());
    std::fprintf(out, "  routed experts: %s (swiglu_limit %g -> %s)\n", r.moe_object.c_str(), double(r.spec.swiglu_limit),
                 r.spec.swiglu_limit > 0 ? "clamp object selected" : "default object");
    std::fprintf(out, "  legacy ops: %s\n", r.legacy_text.c_str());
    std::fprintf(out, "  engram: %s\n", r.engram_text.empty() ? "none selected" : r.engram_text.c_str());
    std::fprintf(out, "  engram I/O: plain IORING_OP_READ + O_DIRECT (IORING_OP_READ_FIXED is never used: ntfs3 -> -EFAULT)\n");
    std::fprintf(out, "  dspark shortlist: %s\n", r.shortlist_text.c_str());
    std::fprintf(out, "  dump-hidden: %s\n", r.dump_text.empty() ? (std::string(dumphidden::kMarker) + " (no --dump-hidden given)").c_str() : r.dump_text.c_str());
    std::fprintf(out, "  dump-logits: %s\n", r.logits_dump_text.empty() ? "VJLG v1 (no --dump-logits given)" : r.logits_dump_text.c_str());
    for (const std::string& w : r.wc.warnings) std::fprintf(out, "  WARNING: %s\n", w.c_str());
    for (const std::string& e : r.wc.errors) std::fprintf(out, "  ERROR: %s\n", e.c_str());
    if (r.wc.error_count > r.wc.errors.size()) std::fprintf(out, "  ... %llu more error(s)\n", static_cast<unsigned long long>(r.wc.error_count - r.wc.errors.size()));
    std::fprintf(out, "  dry-run: %s (no device was opened)\n", r.ok() ? "PASS" : "FAIL");
    return r.ok() ? 0 : 1;
}

}  // namespace vegajet::bringup
