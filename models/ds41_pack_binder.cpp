// SPDX-License-Identifier: AGPL-3.0-only
// Converted-pack -> universal::Executor binder: canonical blk.<N>.<role> TensorSpecs, Description, FormatDecision
// and per-tensor FP8-block / routed-expert metadata. Lives in the models library because it calls the universal
// executor's public factory and role classifier (vegajet_models links vegajet_core).
#include "core/ds41_bringup.hpp"

#include "core/ds41_woa_w4.hpp"
#include "core/ds41_dspark_q2.hpp"
#include "core/fp8_block_bf16.hpp"
#include "core/moe_dot8_select.hpp"
#include "core/quant_repacker.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_lower_ds41.hpp"
#include "core/vm_weight_upload.hpp"
#include "models/ds41_names.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <map>
#include <set>
#include <cstdlib>
#include <string>
#include <vector>

namespace vegajet::bringup {
namespace {

namespace mf = vjpack::manifest;
using quant::NativeFormat;

std::string scope_of(const vmplan::Ds41LayerSpec& L) { return std::string(L.mtp ? "mtp." : "layers.") + std::to_string(L.id) + "."; }
std::string weight_to_scale(const std::string& w) {
    return w.size() > 7 && w.compare(w.size() - 7, 7, ".weight") == 0 ? w.substr(0, w.size() - 7) + ".scale" : std::string();
}

}  // namespace

std::unique_ptr<universal::Executor> build_executor(const Result& r, const std::vector<SourceTensor>& overrides,
                                                    std::string* err) {
    const auto no = [&](const std::string& m) {
        if (err) *err = m;
        return std::unique_ptr<universal::Executor>();
    };
    if (r.pack_dir.empty()) return no("pack executor: no pack directory");
    const vmplan::Ds41Spec& S = r.spec;
    const auto& idx = r.index;
    // Recipe D mtp.0/1/2 keep a pruned subset of the checkpoint's 128 experts (original ids, stored as a dense
    // 0..kept-1 bank by the executor): the load path remaps the bank and prunes the router rows to the same ids.
    std::map<int, std::vector<uint32_t>> mtp_kept;
    for (const vmplan::Ds41LayerSpec& L : S.layers)
        if (L.mtp) mtp_kept[L.id] = pack_expert_ids(idx, true, L.id);
    std::map<std::string, const SourceTensor*> ov_by_name;
    for (const auto& t : overrides) ov_by_name[t.name] = &t;
    // Roles read by a standalone wo_a dispatch need the bf16 [groups][R][dg] image, not the Q8 trunk image.
    std::set<std::string> bf16_wo_a;
    for (const auto& l : r.plan.launches) {
        if (l.tag != vmds41::kTagWoA) continue;
        for (const auto& role : l.roles) {
            if (role.empty()) continue;
            bf16_wo_a.insert(role[0] == '/' ? role.substr(1)
                                             : "blk." + std::to_string(l.layer) + "." + role);
        }
    }
    std::vector<universal::TensorSpec> tensors;
    std::map<std::string, std::vector<std::pair<int, const mf::IndexEntry*>>> expert_groups;
    const uint64_t br = r.manifest.block_quant.present && r.manifest.block_quant.block[0]
                            ? r.manifest.block_quant.block[0] : 32;
    const uint64_t bc = r.manifest.block_quant.present && r.manifest.block_quant.block[1]
                            ? r.manifest.block_quant.block[1] : 32;
    const bool trunk_all_w4 = woa_w4::trunk_all_env_on();
    auto make_spec = [&](const std::string& name, const std::string& hf, const mf::IndexEntry* pe,
                         const mf::IndexEntry* sc, bool bf16_image, const std::string& role,
                         int layer_idx = -1, bool is_mtp = false) {
        if (!pe) return;
        universal::TensorSpec ts;
        ts.name = name;
        ts.role = universal::classify_tensor(name);
        if (!role.empty()) {
            // Explicit routed-expert / shared-expert / draft classification follows the canonical role.
            if (role.find("_exps.") != std::string::npos) ts.role = quant::TensorRole::RoutedMoE;
            else if (role.find("_shexp.") != std::string::npos) ts.role = quant::TensorRole::SharedExpert;
        }
        ts.disk_type = pe->disk_type;
        ts.present = true;
        uint64_t cols = pe->cols, rows = pe->rows;
        if (const auto oit = ov_by_name.find(hf); oit != ov_by_name.end() && oit->second) {
            const uint64_t rb = vmengine::disk_row_bytes(pe->disk_type, cols);
            if (rb && oit->second->bytes.size() % rb == 0)
                rows = static_cast<uint64_t>(oit->second->bytes.size()) / rb;
        }
        if (role == "ffn_gate_inp.weight" || role == "exp_probs_b.bias" || role == "exp_probs_b_vl.bias") {
            if (is_mtp) {
                const auto kit = mtp_kept.find(layer_idx);
                if (kit != mtp_kept.end() && !kit->second.empty()) rows = kit->second.size();
            } else {
                // Per-layer ragged keep list: a backbone router stored unpruned is row-selected by the
                // WeightStreamer alias, so the executor's TensorSpec must carry the same kept row count.
                for (const auto& lk : r.manifest.prune.layers)
                    if (lk.layer == static_cast<uint32_t>(layer_idx)) {
                        if (pe->rows > lk.ids.size()) rows = lk.ids.size();
                        break;
                    }
            }
        }
        if (cols == 1 && rows > 1) ts.shape = {rows};
        else ts.shape = {cols, rows};
        if (sc && pe->disk_type == static_cast<uint32_t>(quant::DiskQuantType::F8_E4M3)) {
            ts.scale_name = sc->name;
            ts.scale_block_rows = static_cast<uint32_t>(br);
            ts.scale_block_cols = static_cast<uint32_t>(bc);
            // VJ_DS41_WOA_FP8 (default 1): the grouped wo_a stays native FP8 + UE8M0 (1.25 GiB/rank instead of 2.5 GiB bf16)
            const char* woa_env = std::getenv("VJ_DS41_WOA_FP8");
            const bool woa_fp8 = !woa_env || std::string(woa_env) != "0";
            ts.fp8_native_weight = bf16_image && woa_fp8;
            ts.bf16_weight_image = bf16_image && !woa_fp8;
            // VJ_DS41_WOA_W4=1 / VJ_DS41_TRUNK_ALL_W4=1 / VJ_DS41_DSPARK_W4_MTP=1: transcode verbatim FP8-block wo_a to native VJ_Q4_DOT8.
            const bool mtp_woa = is_mtp && ds41_dspark_q2::w4_mtp_env_on() &&
                                 ds41_dspark_q2::w4_mtp_woa_role(role.c_str());
            ts.woa_w4_weight = ts.fp8_native_weight && (woa_w4::env_on() || mtp_woa);
            // VJ_DS41_QKV_W4=1 / VJ_DS41_TRUNK_ALL_W4=1 / VJ_DS41_DSPARK_W4_MTP=1: transcode verbatim FP8-block trunk/MTP tensors to VJ_Q4_DOT8.
            const bool mtp_qkv = is_mtp && ds41_dspark_q2::w4_mtp_env_on() &&
                                 ds41_dspark_q2::w4_mtp_qkv_role(role.c_str());
            const bool mtp_main = is_mtp && layer_idx == 0 && ds41_dspark_q2::w4_mtp_env_on() &&
                                  ds41_dspark_q2::w4_mtp_main_proj_role(role.c_str());
            ts.qkv_w4_weight = ((woa_w4::qkv_env_on() && woa_w4::trunk_w4_role(role.c_str(), layer_idx, is_mtp, trunk_all_w4)) ||
                                mtp_qkv || mtp_main) &&
                               pe->disk_type == static_cast<uint32_t>(quant::DiskQuantType::F8_E4M3) && sc &&
                               br == 32 && bc == 32;
        }
        tensors.push_back(std::move(ts));
    };
    // Globals: canonical GGUF role -> pack HF spelling.
    const std::pair<const char*, const char*> globals[] = {
        {"/token_embd.weight", "embed.weight"},
        {"/output.weight", "head.weight"},
        {"/output_norm.weight", "norm.weight"},
    };
    for (const auto& g : globals) {
        if (!S.global.count(g.first)) continue;
        const std::string canonical = std::string(g.first).substr(1);
        const mf::IndexEntry* pe = idx.find(g.second);
        if (!pe) return no("pack executor: global tensor " + std::string(g.second) + " (" + canonical + ") is not in pack.idx");
        const std::string sn = weight_to_scale(g.second);
        const mf::IndexEntry* sc = sn.empty() ? nullptr : idx.find(sn);
        make_spec(canonical, g.second, pe, sc, false, std::string(), -1, false);
        if (canonical == "token_embd.weight" && pe->cols > 1) {
            // Host-mapped embedding table: keep setup_replica from allocating it in VRAM.
            // (TableSpec is appended to the Description below.)
        }
    }
    const bool dspark = vmplan::ds41_toggles_from_env().dspark;
    // Per-layer non-expert tensors.
    std::set<int> selected_blocks;
    for (const vmplan::Ds41LayerSpec& L : S.layers) {
        if (!dspark && L.mtp) continue;
        const int el = L.mtp ? static_cast<int>(S.cfg.n_layers) + L.id : L.id;
        selected_blocks.insert(el);
        const std::string scope = scope_of(L);
        for (const auto& kv : L.t) {
            const std::string& role = kv.first;
            const std::string hf = ds41::hf_name_of(scope, role);
            if (hf.empty()) continue;
            if (role == "engram_embed.weight")
                continue;  // Engram lookup table is always host-decoded (never uploaded to GPU VRAM)
            const mf::IndexEntry* pe = idx.find(hf);
            if (!pe) return no("pack executor: " + std::string(L.mtp ? "mtp." : "layers.") + std::to_string(L.id) +
                               "." + role + " (" + hf + ") is not in pack.idx");
            const std::string sn = weight_to_scale(hf);
            const mf::IndexEntry* sc = sn.empty() ? nullptr : idx.find(sn);
            const std::string name = "blk." + std::to_string(el) + "." + role;
            make_spec(name, hf, pe, sc, bf16_wo_a.count(name) != 0, role, L.id, L.mtp);
        }
        // Routed experts: gather the per-expert pack entries into one synthetic 3-D TensorSpec per role.
        const int n_exp_layer = static_cast<int>(S.cfg.n_layers) + (L.mtp ? L.id : 0);
        (void)n_exp_layer;
    }
    // VJ_DS41_DSPARK=0 lowers the backbone only: the MTP (DSpark) blocks keep a pruned, non-contiguous expert subset in the
    // Recipe D pack and are never bound, so their banks must not fail the whole pack's executor.
    for (const mf::IndexEntry& en : idx.entries) {
        ds41::Name n;
        if (!ds41::classify(en.name, n) || n.scale || n.expert < 0) continue;
        if (!dspark && n.mtp >= 0) continue;
        if (n.role != "ffn_gate_exps.weight" && n.role != "ffn_down_exps.weight" && n.role != "ffn_up_exps.weight") continue;
        const int el = n.mtp >= 0 ? static_cast<int>(S.cfg.n_layers) + n.mtp : n.layer;
        // Match the non-expert selection. A two-layer prefill safety replay
        // must not allocate all 40 expert banks from the physical index.
        if (!selected_blocks.count(el)) continue;
        const std::string alias = "blk." + std::to_string(el) + "." + n.role;
        expert_groups[alias].push_back({n.expert, &en});
    }
    for (auto& kv : expert_groups) {
        auto& v = kv.second;
        std::sort(v.begin(), v.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        bool contiguous = true;
        for (size_t i = 0; i < v.size(); ++i)
            if (v[i].first != static_cast<int>(i)) contiguous = false;
        const int el_for_bank = kv.first.rfind("blk.", 0) == 0 ? std::atoi(kv.first.c_str() + 4) : -1;
        // DSpark (MTP) blocks may store a pruned, non-contiguous source-id subset (Recipe D mtp.0/1/2 keep 44 of 128);
        // WeightStreamer remaps the sorted kept entries to dense 0..kept-1 at load time. Backbone banks stay strict.
        if (!contiguous && el_for_bank < static_cast<int>(S.cfg.n_layers))
            return no("pack executor: " + kv.first + " expert ids are not contiguous 0..n-1");
        const mf::IndexEntry* e0 = v.front().second;
        for (const auto& e : v)
            if (e.second->rows != e0->rows || e.second->cols != e0->cols)
                return no("pack executor: " + kv.first + " expert geometry differs across experts");
        universal::TensorSpec ts;
        ts.name = kv.first;
        ts.role = quant::TensorRole::RoutedMoE;
        ts.disk_type = e0->disk_type;
        ts.present = true;
        ts.experts = static_cast<uint32_t>(v.size());
        ts.shape = {e0->cols, e0->rows * static_cast<uint64_t>(v.size())};
        tensors.push_back(std::move(ts));
    }
    if (tensors.empty()) return no("pack executor: no tensors could be derived from the pack index");

    // Description from the checkpoint-derived Dims plus the structure the manifest/config records.
    blueprint::Description desc;
    desc.blueprint = "vj-sub4-pack";
    desc.arch = r.manifest.arch.empty() ? S.model : r.manifest.arch;
    desc.dims = r.dims;
    const uint32_t nl = desc.dims.n_layers;
    desc.mixer.assign(nl, blueprint::Mixer::Mla);
    desc.ffn.assign(nl, blueprint::Ffn::Moe);
    desc.sliding.assign(nl, S.window > 0);
    desc.sparse_indexer.assign(nl, false);
    desc.swiglu_clamp_exp.assign(nl, S.swiglu_limit);
    desc.swiglu_clamp_shexp.assign(nl, S.swiglu_limit);
    for (const vmplan::Ds41LayerSpec& L : S.layers)
        if (!L.mtp && L.id >= 0 && static_cast<uint32_t>(L.id) < nl) desc.sparse_indexer[static_cast<size_t>(L.id)] = L.index_source;
    for (const auto& ts : tensors) {
        blueprint::TensorSpec bt;
        bt.name = ts.name;
        bt.shapes.push_back(ts.shape);
        desc.tensors.push_back(std::move(bt));
        if (ts.name == "token_embd.weight" && ts.shape.size() >= 2) {
            blueprint::TableSpec tb;
            tb.tensor = ts.name;
            tb.rows = ts.shape[1];
            tb.row_elems = static_cast<uint32_t>(ts.shape[0]);
            tb.purpose = "embed";
            desc.tables.push_back(std::move(tb));
        }
    }
    ops::ModelDesc model;
    model.arch = desc.arch;
    model.d_model = desc.dims.d_model;
    model.vocab = desc.dims.vocab;
    model.dense_ff = desc.dims.dense_ff;
    model.attn.n_q_heads = desc.dims.n_q_heads;
    model.attn.n_kv_heads = desc.dims.n_kv_heads;
    model.attn.head_dim = desc.dims.head_dim;
    model.attn.q_lora = desc.dims.q_lora;
    model.attn.kv_lora = desc.dims.kv_lora;
    model.attn.qk_rope = desc.dims.qk_rope;
    model.attn.qk_nope = desc.dims.qk_nope;
    model.attn.v_head_dim = desc.dims.v_head_dim;
    model.attn.o_groups = S.o_groups;
    model.attn.o_lora_rank = S.o_lora;
    model.attn.sliding_window = desc.dims.swa_window;
    model.attn.index_topk = S.idx_topk;
    model.attn.index_head_dim = S.idx_dim;
    model.attn.n_index_heads = S.idx_heads;
    model.moe.n_experts = S.n_experts;
    model.moe.top_k = S.top_k;
    model.moe.expert_ff = desc.dims.expert_ff;
    model.moe.shared_ff = desc.dims.shared_ff;
    model.hc.streams = S.hc;
    model.hc.iters = S.hc_iters;
    model.mixer.assign(nl, ops::MixerKind::Mla);
    model.ffn.assign(nl, ops::FfnKind::Moe);
    model.attn_kv_lora.assign(nl, desc.dims.kv_lora);
    model.attn_compress_ratio.assign(nl, 0);
    model.hc_mask.assign(nl, S.hc ? 1 : 0);
    model.fmt_dense = quant::NativeFormat::VJ_Q8_DP4A;
    model.fmt_expert = quant::NativeFormat::VJ_Q2_DOT8;
    model.fmt_head = quant::NativeFormat::VJ_Q8_DP4A;

    universal::FormatDecision fd;
    fd.dense = quant::NativeFormat::VJ_Q8_DP4A;
    fd.expert = quant::NativeFormat::VJ_Q2_DOT8;
    uint64_t best = 0;
    for (const auto& f : r.manifest.formats) {
        for (quant::NativeFormat cand : {NativeFormat::VJ_Q2_DOT8, NativeFormat::VJ_Q3_DOT8}) {
            if (f.format == quant::native_format_name(cand) && f.tensors > best) {
                best = f.tensors;
                fd.expert = cand;
            }
        }
    }
    if (!best) {
        uint64_t q4 = 0;
        for (const auto& f : r.manifest.formats)
            if (f.format == quant::native_format_name(NativeFormat::VJ_Q4_DOT8)) q4 = f.tensors;
        if (q4) fd.expert = quant::NativeFormat::VJ_Q4_DOT8;
    }
    fd.total_bytes = r.manifest.data_bytes;
    fd.budget_bytes = r.manifest.data_bytes;
    fd.n_tensors = static_cast<uint32_t>(tensors.size());
    for (const auto& f : r.manifest.formats) {
        if (f.format == quant::native_format_name(NativeFormat::VJ_Q2_DOT8) ||
            f.format == quant::native_format_name(NativeFormat::VJ_Q3_DOT8))
            fd.expert_bytes += f.bytes;
        else
            fd.dense_bytes += f.bytes;
    }
    fd.expert_note = "converted pack manifest: " + std::string(quant::native_format_name(fd.expert));
    auto ex = universal::make_pack_executor(r.pack_dir, std::move(desc), model, std::move(tensors), fd,
                                            r.manifest.data_bytes);
    if (!ex) return no("pack executor: make_pack_executor failed");
    if (err) err->clear();
    return ex;
}


}  // namespace vegajet::bringup
