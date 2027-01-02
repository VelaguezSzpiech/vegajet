// SPDX-License-Identifier: AGPL-3.0-only
#include "core/model_desc_from_source.hpp"

#include "core/quant_registry.hpp"

#include <algorithm>
#include <cstdlib>
#include <map>
#include <set>

namespace vegajet::desc {

namespace {

bool contains(const std::string& s, const char* needle) { return s.find(needle) != std::string::npos; }

bool ends_with(const std::string& s, const char* suffix) {
    const size_t n = std::char_traits<char>::length(suffix);
    return s.size() >= n && s.compare(s.size() - n, n, suffix) == 0;
}

// The block index a tensor belongs to, and the scope it sits in ("layers"/"mtp"). Tensors outside an indexed
// block scope (embeddings, the final norm) report false.
bool block_index(const std::string& name, uint32_t& index, bool* drafter = nullptr) {
    if (drafter) *drafter = name.find(".mtp.") != std::string::npos || name.rfind("mtp.", 0) == 0;
    size_t pos = 0;
    while ((pos = name.find('.', pos + 1)) != std::string::npos) {
        size_t i = pos + 1, j = i;
        while (j < name.size() && name[j] >= '0' && name[j] <= '9') ++j;
        if (j > i && j < name.size() && name[j] == '.') {
            index = static_cast<uint32_t>(std::strtoul(name.substr(i, j - i).c_str(), nullptr, 10));
            return true;
        }
    }
    return false;
}

uint32_t cfg(const SafetensorsSet& s, std::initializer_list<const char*> keys) {
    for (const char* k : keys) {
        double v = 0;
        if (s.config_num(k, v) && v > 0) return static_cast<uint32_t>(v);
    }
    return 0;
}

quant::NativeFormat format_from_name(const std::string& n) {
    for (quant::NativeFormat f : {quant::NativeFormat::VJ_Q2_DOT8, quant::NativeFormat::VJ_Q3_DOT8,
                                  quant::NativeFormat::VJ_Q4_DOT8, quant::NativeFormat::VJ_Q8_DP4A,
                                  quant::NativeFormat::VJ_IQ_PACKED}) {
        const char* name = quant::native_format_name(f);
        if (name && n == name) return f;
    }
    return quant::NativeFormat::VJ_Q8_DP4A;
}

}  // namespace

ops::MixerKind mixer_from_tensors(const std::vector<std::string>& block_tensors) {
    bool compressor = false, latent = false, recurrent = false, gqa = false;
    for (const auto& n : block_tensors) {
        if (!contains(n, "attn")) continue;
        if (contains(n, "compressor")) compressor = true;
        else if (contains(n, "indexer") || contains(n, "kv_a_proj") || contains(n, "q_a_proj") ||
                 contains(n, "kv_lora") || contains(n, "kv_b_proj") ||
                 // single-KV-head latent attention with a low-rank query and a grouped low-rank output
                 contains(n, "attn.wq_a") || contains(n, "attn.wkv") || contains(n, "attn.wo_a"))
            latent = true;
        else if (contains(n, "conv1d") || contains(n, "ssm") || contains(n, "delta")) recurrent = true;
        else if (contains(n, "q_proj") || contains(n, "qkv") || contains(n, "k_proj")) gqa = true;
    }
    // A compressor is a latent block whose cache is additionally folded; report the strictly more specific
    // kind so the planner emits the compressor op too.
    if (compressor) return ops::MixerKind::Hca;
    if (latent) return ops::MixerKind::Mla;
    if (recurrent) return ops::MixerKind::Gdn;
    (void)gqa;
    return ops::MixerKind::Gqa;
}

bool from_safetensors(const SafetensorsSet& s, ops::ModelDesc& out, std::string* err) {
    out = ops::ModelDesc{};
    rig::ModelSummary sum;
    if (!rig::summarize_safetensors(s, sum, err)) return false;
    if (!sum.n_layer || !sum.n_embd || !sum.n_expert) {
        if (err) *err = "checkpoint does not declare layers, width and experts";
        return false;
    }

    out.arch = sum.arch;
    out.d_model = static_cast<uint32_t>(sum.n_embd);
    out.vocab = static_cast<uint32_t>(cfg(s, {"vocab_size", "n_vocab"}));
    out.moe.n_experts = static_cast<uint32_t>(sum.n_expert);
    out.moe.top_k = static_cast<uint32_t>(sum.n_expert_used);
    out.moe.latent = cfg(s, {"moe_latent_size", "moe_latent_dim"});
    out.moe.n_groups = cfg(s, {"n_group", "num_expert_groups"});
    out.moe.group_topk = cfg(s, {"topk_group", "num_groups_selected"});

    auto& a = out.attn;
    a.qk_nope = cfg(s, {"qk_nope_head_dim", "hybrid_mla_qk_nope_head_dim"});
    a.qk_rope = cfg(s, {"qk_rope_head_dim", "hybrid_mla_qk_rope_head_dim", "qk_pos_emb_head_dim"});
    a.v_head_dim = cfg(s, {"v_head_dim", "hybrid_mla_v_head_dim"});
    a.q_lora = cfg(s, {"q_lora_rank", "hybrid_mla_q_lora_rank"});
    a.kv_lora = cfg(s, {"kv_lora_rank", "hybrid_mla_kv_lora_rank"});
    a.o_groups = cfg(s, {"o_groups"});
    a.o_lora_rank = cfg(s, {"o_lora_rank"});
    a.sliding_window = cfg(s, {"sliding_window", "window_size"});
    {
        double v = 0;
        if (s.config_num("compress_rope_theta", v) && v > 0) a.compress_rope_theta = v;
        // A layer id can legitimately be 0, so these two read the raw number instead of going through cfg().
        for (const char* k : {"candidate_source_layer_id", "candidate_source_layer"})
            if (s.config_num(k, v)) { a.candidate_source_layer_id = static_cast<int32_t>(v); break; }
        a.candidate_topk_blocks = cfg(s, {"candidate_topk_blocks"});
        a.candidate_block_size = cfg(s, {"candidate_block_size"});
    }
    a.index_topk = cfg(s, {"index_topk"});
    a.index_head_dim = cfg(s, {"index_head_dim"});
    a.n_index_heads = cfg(s, {"index_n_heads"});
    // Head counts and width: the latent fields above describe the bottleneck, these describe the heads.
    a.n_q_heads = static_cast<uint32_t>(cfg(s, {"num_attention_heads", "hybrid_mla_num_attention_heads", "n_head"}));
    a.n_kv_heads = static_cast<uint32_t>(cfg(s, {"num_key_value_heads", "hybrid_mla_num_key_value_heads", "n_head_kv"}));
    a.head_dim = cfg(s, {"head_dim"});
    if (!a.n_q_heads && sum.n_head) a.n_q_heads = static_cast<uint32_t>(sum.n_head);
    if (!a.n_kv_heads) a.n_kv_heads = 1;
    if (!a.head_dim) a.head_dim = a.qk_nope + a.qk_rope;
    // Single-KV-head latent attention that states only the head width and its rotary tail (the cached row is the head
    // itself: [nope | rope]), as opposed to a kv_lora_rank + qk_nope pair: the nope part is what the rotary tail leaves.
    if (!a.qk_nope && a.head_dim > a.qk_rope && a.qk_rope && a.o_groups) a.qk_nope = a.head_dim - a.qk_rope;
    if (!a.kv_lora && a.qk_nope && a.o_groups) a.kv_lora = a.qk_nope;
    if (!a.v_head_dim) a.v_head_dim = a.head_dim;

    out.hc.streams = cfg(s, {"hc_mult", "hc_streams"});
    out.hc.iters = cfg(s, {"hc_sinkhorn_iters"});

    // Per-block evidence, and the tables a block or the head ships with.
    std::vector<int64_t> ratios;
    auto read_array = [&](std::initializer_list<const char*> keys, std::vector<int64_t>& values, bool& present) {
        present = false;
        for (const char* key : keys) {
            if (!s.config_value(key)) continue;
            present = true;
            if (s.config_int_array(key, values)) return true;
            if (err) *err = std::string(key) + " must be an array of integer values";
            return false;
        }
        return true;
    };
    bool has_ratios = false;
    if (!read_array({"compress_ratios"}, ratios, has_ratios)) return false;
    if (std::any_of(ratios.begin(), ratios.end(), [](int64_t r) { return r < 0 || uint64_t(r) > UINT32_MAX; })) {
        if (err) *err = "compress_ratios entry outside uint32 range";
        return false;
    }
    std::map<uint32_t, std::vector<std::string>> blocks;
    for (const auto& t : s.tensors()) {
        uint32_t idx = 0;
        bool drafter = false;
        if (!block_index(t.name, idx, &drafter)) {
            if (ends_with(t.name, "multimax_ranges") && t.ne[0]) out.multimax_parts = static_cast<uint32_t>(t.ne[0]);
            continue;
        }
        // A speculative drafter block is a separate stack with its own cache: it is not a trunk layer and must
        // not inflate the trunk plan. Its tensors stay in the pack; it is planned when drafting is enabled.
        if (drafter) continue;
        blocks[idx].push_back(t.name);
    }
    uint32_t seen = 0;
    for (const auto& kv : blocks) ++seen;
    out.mixer.assign(std::max<uint32_t>(seen, static_cast<uint32_t>(sum.n_layer)), ops::MixerKind::Gqa);
    out.ffn.assign(out.mixer.size(), ops::FfnKind::Moe);
    out.attn_kv_lora.assign(out.mixer.size(), a.kv_lora);
    out.attn_compress_ratio.assign(out.mixer.size(), 0);
    out.hc_mask.assign(out.mixer.size(), 0);
    for (const auto& kv : blocks) {
        const uint32_t L = kv.first;
        if (L >= out.mixer.size()) continue;
        out.mixer[L] = mixer_from_tensors(kv.second);
        // A block is dense exactly when it carries a plain FFN and no expert bank.
        bool bank = false, dense_ffn = false;
        for (const auto& n : kv.second) {
            if (contains(n, "hyper_connection") || contains(n, "hc_attn_fn") || contains(n, "hc_ffn_fn")) out.hc_mask[L] = 1;
            if (contains(n, ".experts.") || contains(n, "block_sparse_moe")) bank = true;
            if (contains(n, "mlp.up_proj") || contains(n, "mlp.gate_proj")) dense_ffn = true;
        }
        out.ffn[L] = (dense_ffn && !bank) ? ops::FfnKind::Dense : ops::FfnKind::Moe;
        if (has_ratios && L < ratios.size() && ratios[L] > 0)
            out.attn_compress_ratio[L] = static_cast<uint32_t>(ratios[L]);
    }
    // Cross-layer sharing: the config lists the layers that own a compressed-KV cache / publish an index list; every other
    // compressed layer reads the nearest earlier one. Absent lists leave the vectors empty (no sharing).
    {
        std::vector<int64_t> kv_src, idx_src;
        bool has_kv = false, has_idx = false;
        if (!read_array({"kv_source_layer_ids", "kv_source_layers"}, kv_src, has_kv) ||
            !read_array({"index_source_layer_ids", "index_source_layers"}, idx_src, has_idx)) return false;
        if (has_kv && !ops::assign_shared_sources(kv_src, out.attn_compress_ratio, out.attn_kv_source_layer_id, true, err)) return false;
        if (has_idx && !ops::assign_shared_sources(idx_src, out.attn_compress_ratio, out.attn_index_source_layer_id, true, err)) return false;
        if (!ops::validate_kv_share(out, err)) return false;
    }
    // Expert width and shared width come from the bank's own tensors. A blockwise-quant scale grid sits next
    // to its weight with a shape derived from the block geometry, so it must never be read as a projection.
    auto is_scale_grid = [](const std::string& n) {
        return ends_with(n, "_scale_inv") || ends_with(n, ".scale_inv") || ends_with(n, ".scales");
    };
    for (const auto& t : s.tensors()) {
        if (is_scale_grid(t.name)) continue;
        if (contains(t.name, ".experts.") && contains(t.name, "w1") && t.n_dims == 2 && !out.moe.expert_ff)
            out.moe.expert_ff = static_cast<uint32_t>(t.ne[0]);
        if (contains(t.name, "shared_experts") && contains(t.name, "w1") && t.n_dims == 2 && !out.moe.shared_ff)
            out.moe.shared_ff = static_cast<uint32_t>(t.ne[0]);
        if (contains(t.name, "up_proj") && t.n_dims == 2 && !out.dense_ff) out.dense_ff = static_cast<uint32_t>(t.ne[0]);
    }
    if (!out.moe.shared_ff) out.moe.shared_ff = cfg(s, {"n_shared_experts"}) * out.moe.expert_ff;
    if (!out.moe.expert_ff) out.moe.expert_ff = cfg(s, {"moe_intermediate_size", "intermediate_size"});
    if (!out.dense_ff) out.dense_ff = cfg(s, {"intermediate_size"});

    // Formats: a block format is whatever the engine's repacker targets for the stored dtype.
    out.fmt_dense = quant::NativeFormat::VJ_Q8_DP4A;
    out.fmt_head = quant::NativeFormat::VJ_Q8_DP4A;
    out.fmt_expert = quant::NativeFormat::VJ_Q2_DOT8;
    return true;
}

bool from_manifest(const vjpack::manifest::Manifest& m, ops::ModelDesc& out, std::string* err) {
    out = ops::ModelDesc{};
    const auto& st = m.structure;
    if (st.layers.empty()) {
        if (err) *err = "pack manifest records no per-layer structure (rebuild it from the source)";
        return false;
    }
    if (!m.n_layer || !m.n_embd || !m.n_expert) {
        if (err) *err = "pack manifest does not declare layers, width and experts";
        return false;
    }
    out.arch = m.arch;
    out.d_model = static_cast<uint32_t>(m.n_embd);
    out.vocab = 0;
    out.moe.n_experts = static_cast<uint32_t>(m.n_expert);
    out.moe.top_k = static_cast<uint32_t>(m.n_expert_used);
    out.moe.latent = st.moe_latent;
    out.moe.n_groups = st.moe_groups;
    out.moe.group_topk = st.moe_group_topk;

    auto& a = out.attn;
    a.qk_nope = st.qk_nope;
    a.qk_rope = st.qk_rope;
    a.v_head_dim = st.v_head_dim;
    a.q_lora = st.q_lora;
    a.kv_lora = st.layers.empty() ? 0 : st.layers.front().kv_lora;
    a.o_groups = st.o_groups;
    a.index_topk = st.index_topk;
    a.index_head_dim = st.index_head_dim;
    a.n_index_heads = st.n_index_heads;
    a.n_q_heads = static_cast<uint32_t>(m.n_head);
    a.n_kv_heads = static_cast<uint32_t>(m.n_head_kv);
    a.head_dim = static_cast<uint32_t>(m.head_dim);
    if (!a.head_dim) a.head_dim = a.qk_nope + a.qk_rope;

    out.hc.streams = st.hc_streams;
    out.hc.iters = st.hc_iters;
    out.multimax_parts = st.multimax_parts;

    out.mixer.resize(st.layers.size());
    out.ffn.assign(st.layers.size(), ops::FfnKind::Moe);
    out.attn_kv_lora.resize(st.layers.size());
    out.attn_compress_ratio.resize(st.layers.size());
    out.hc_mask.assign(st.layers.size(), 0);
    for (size_t L = 0; L < st.layers.size(); ++L) {
        out.mixer[L] = static_cast<ops::MixerKind>(st.layers[L].mixer);
        out.ffn[L] = static_cast<ops::FfnKind>(st.layers[L].ffn);
        out.hc_mask[L] = st.layers[L].hc;
        out.attn_kv_lora[L] = st.layers[L].kv_lora;
        out.attn_compress_ratio[L] = st.layers[L].compress;
    }

    if (!st.sharing_recorded && std::any_of(out.attn_compress_ratio.begin(), out.attn_compress_ratio.end(),
                                            [](uint32_t ratio) { return ratio != 0; })) {
        if (err) *err = "compressed pack lacks cache-sharing metadata: rebuild its manifest from the source with vj_fp8_pack --rebuild-manifest";
        return false;
    }
    out.attn_kv_source_layer_id = st.kv_source;
    out.attn_index_source_layer_id = st.index_source;
    if (!ops::validate_kv_share(out, err)) return false;
    // Index ownership follows the same compression rules as cache ownership.
    if (!st.index_source.empty()) {
        std::vector<int64_t> owners;
        for (size_t L = 0; L < st.index_source.size(); ++L)
            if (st.index_source[L] == static_cast<int32_t>(L)) owners.push_back(static_cast<int64_t>(L));
        std::vector<int32_t> expected;
        if (!ops::assign_shared_sources(owners, out.attn_compress_ratio, expected, true, err)) return false;
        if (expected != st.index_source) {
            if (err) *err = "pack index ownership disagrees with compressed source layers";
            return false;
        }
    }

    // Totals the manifest already carries: header rows of the head, expert and dense widths.
    uint64_t vocab = 0, expert_ff = 0, shared_ff = 0, dense_ff = 0;
    for (const auto& p : m.patterns) {
        if (ends_with(p.pattern, "lm_head.weight") && p.rows) vocab = p.rows;
        if (contains(p.pattern, ".experts.") && contains(p.pattern, "w") && p.rows && !expert_ff) expert_ff = p.rows;
        if (contains(p.pattern, "shared_experts") && contains(p.pattern, "w") && p.rows && !shared_ff) shared_ff = p.rows;
        if (contains(p.pattern, "up_proj") && p.rows && !dense_ff) dense_ff = p.rows;
    }
    out.vocab = static_cast<uint32_t>(vocab);
    out.moe.expert_ff = static_cast<uint32_t>(expert_ff);
    out.moe.shared_ff = static_cast<uint32_t>(shared_ff);
    out.dense_ff = static_cast<uint32_t>(dense_ff);

    // Stored formats decide the descriptor's formats, so a plan describes the artifact rather than a guess.
    uint64_t best = 0;
    out.fmt_expert = quant::NativeFormat::VJ_Q2_DOT8;
    for (const auto& f : m.formats) {
        // The expert bank's stored format is whichever substituted format covers the most tensors.
        const auto cand = format_from_name(f.format);
        if (cand != quant::NativeFormat::VJ_Q2_DOT8 && cand != quant::NativeFormat::VJ_Q3_DOT8) continue;
        if (f.tensors > best) {
            best = f.tensors;
            out.fmt_expert = cand;
        }
    }
    out.fmt_dense = quant::NativeFormat::VJ_Q8_DP4A;
    out.fmt_head = quant::NativeFormat::VJ_Q8_DP4A;
    return true;
}

}  // namespace vegajet::desc
