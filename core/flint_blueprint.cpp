// SPDX-License-Identifier: AGPL-3.0-only
#include "core/flint_blueprint.hpp"

#include <algorithm>

namespace vegajet::blueprint {

const char* const kFlintPreTokenizer[kFlintPreTokenizerCount] = {
    "\\p{N}{1,3}",
    "[一-龥぀-ゟ゠-ヿ]+",
    "[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]*[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]+(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?|[^\\r\\n\\p{L}\\p{N}]?[\\p{Lu}\\p{Lt}\\p{Lm}\\p{Lo}\\p{M}]+[\\p{Ll}\\p{Lm}\\p{Lo}\\p{M}]*(?:'[sS]|'[tT]|'[rR][eE]|'[vV][eE]|'[mM]|'[lL][lL]|'[dD])?| ?[\\p{P}\\p{S}]+[\\r\\n]*|\\s*[\\r\\n]+|\\s+(?!\\S)|\\s+",
};

namespace {

using Shape = std::vector<uint64_t>;

bool need(const GgufFile& f, const char* key, uint32_t& out, std::string* why) {
    uint64_t v = 0;
    if (!f.get_arch_u64(key, v) || v == 0 || v > UINT32_MAX) {
        if (why) *why = f.architecture() + "." + key + " missing or invalid";
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

// Required key whose 0 is meaningful (leading_dense_block_count, expert_weights_norm).
bool scalar(const GgufFile& f, const char* key, uint32_t& out, std::string* why) {
    uint64_t v = 0;
    if (!f.get_arch_u64(key, v) || v > UINT32_MAX) {
        if (why) *why = f.architecture() + "." + key + " missing or invalid";
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

uint32_t opt(const GgufFile& f, const char* key, uint32_t fallback) {
    uint64_t v = 0;
    return f.get_arch_u64(key, v) && v <= UINT32_MAX ? static_cast<uint32_t>(v) : fallback;
}

// attention.sliding_window_pattern / attention.rope_pattern: one 0/1 entry per layer. The real file stores both as
// GGUF bool arrays, and the reader keeps a bool array's values only on the exact int64 path (GgufValue::arr_num
// stays 0.0 for a bool element), so these are read through read_int_array - never through the retained numeric form.
// Absent key: returns true with an empty mask (the caller decides whether that is an error).
bool layer_mask(const GgufFile& f, const char* key, uint32_t n_layers, std::vector<bool>& out, std::string* why) {
    out.clear();
    std::vector<int64_t> v;
    if (!f.read_int_array(f.architecture() + "." + key, v)) return true;
    if (v.size() < n_layers) {
        if (why)
            *why = f.architecture() + "." + key + " has " + std::to_string(v.size()) + " entries for " +
                   std::to_string(n_layers) + " layers";
        return false;
    }
    for (uint32_t L = 0; L < n_layers; ++L) out.push_back(v[L] != 0);
    return true;
}

bool common(const GgufFile& f, Description& d, std::string* why) {
    d.arch = f.architecture();
    uint32_t blocks = 0;
    if (!need(f, "embedding_length", d.dims.d_model, why) || !need(f, "block_count", blocks, why)) return false;
    d.dims.nextn_layers = std::min(blocks - 1, opt(f, "nextn_predict_layers", 0));
    d.dims.n_layers = blocks - d.dims.nextn_layers;
    if (const GgufTensorInfo* o = f.tensor("output.weight")) d.dims.vocab = static_cast<uint32_t>(o->ne[1]);
    else if (const GgufTensorInfo* e = f.tensor("token_embd.weight")) d.dims.vocab = static_cast<uint32_t>(e->ne[1]);
    if (!d.dims.vocab) {
        if (why) *why = "neither output.weight nor token_embd.weight present";
        return false;
    }
    if (d.dims.nextn_layers)
        d.notes.push_back(std::to_string(d.dims.nextn_layers) + " MTP / nextn layer(s) excluded from the main stack");
    return true;
}

// ---- tensor-map builders (ne order: [in, out(, experts)])
struct Map {
    std::vector<TensorSpec>& out;
    void add(const std::string& n, std::vector<Shape> s, bool req = true) { out.push_back({n, std::move(s), req}); }
};

void globals(Map m, const Dims& D) {
    m.add("token_embd.weight", {{D.d_model, D.vocab}});
    m.add("output_norm.weight", {{D.d_model}});
    m.add("output.weight", {{D.d_model, D.vocab}});
}

// Gated GQA with per-head QK norm: flint packs no output gate into attn_q (create_tensor_qkv + separate norms).
void gqa(Map m, const std::string& p, const Dims& D) {
    const uint64_t q = uint64_t(D.n_q_heads) * D.head_dim, kv = uint64_t(D.n_kv_heads) * D.head_dim;
    m.add(p + "attn_q.weight", {{D.d_model, q}});
    m.add(p + "attn_k.weight", {{D.d_model, kv}});
    m.add(p + "attn_v.weight", {{D.d_model, kv}});
    m.add(p + "attn_output.weight", {{q, D.d_model}});
    m.add(p + "attn_q_norm.weight", {{D.head_dim}});
    m.add(p + "attn_k_norm.weight", {{D.head_dim}});
}

void dense_ffn(Map m, const std::string& p, uint32_t d, uint32_t ff) {
    m.add(p + "ffn_gate.weight", {{d, ff}});
    m.add(p + "ffn_up.weight", {{d, ff}});
    m.add(p + "ffn_down.weight", {{ff, d}});
}

// Routed experts in d_model width plus one shared expert; the router's selection bias is optional in the file.
void moe(Map m, const std::string& p, const Dims& D) {
    m.add(p + "ffn_gate_inp.weight", {{D.d_model, D.n_experts}});
    m.add(p + "ffn_exp_probs_b.bias", {{D.n_experts}}, false);
    for (const char* n : {"ffn_gate_exps.weight", "ffn_up_exps.weight"})
        m.add(p + n, {{D.d_model, D.expert_ff, D.n_experts}});
    m.add(p + "ffn_down_exps.weight", {{D.expert_ff, D.d_model, D.n_experts}});
    m.add(p + "ffn_gate_shexp.weight", {{D.d_model, D.shared_ff}});
    m.add(p + "ffn_up_shexp.weight", {{D.d_model, D.shared_ff}});
    m.add(p + "ffn_down_shexp.weight", {{D.shared_ff, D.d_model}});
}

}  // namespace

bool flint_no_rope(const GgufFile& f, std::vector<bool>& no_rope, std::string* why) {
    no_rope.clear();
    uint32_t blocks = 0;
    if (!need(f, "block_count", blocks, why)) return false;
    const uint32_t n_layers = blocks - std::min(blocks - 1, opt(f, "nextn_predict_layers", 0));
    std::vector<bool> rope;
    if (!layer_mask(f, "attention.rope_pattern", n_layers, rope, why)) return false;
    // llama.cpp fills rope_pattern with 1 and lets the GGUF key clear entries, so an absent key means RoPE everywhere.
    no_rope.assign(n_layers, false);
    for (size_t L = 0; L < rope.size(); ++L) no_rope[L] = !rope[L];
    if (why) why->clear();
    return true;
}

bool describe_flint(const GgufFile& f, Description& out, std::string* why) {
    std::vector<bool> no_rope;
    return describe_flint(f, out, no_rope, why);
}

bool describe_flint(const GgufFile& f, Description& out, std::vector<bool>& no_rope, std::string* why) {
    no_rope.clear();
    Description d;
    if (!common(f, d, why)) return false;
    read_rope(f, d);  // dims.rope_* / yarn_* and no_rope from attention.rope_pattern (re-validated below)
    Dims& D = d.dims;
    uint32_t key_len = 0, value_len = 0, gating = 0, norm = 0, lead = 0;
    f.get_str("tokenizer.ggml.pre", d.tokenizer_pre);
    if (!need(f, "attention.head_count", D.n_q_heads, why) || !need(f, "attention.head_count_kv", D.n_kv_heads, why) ||
        !need(f, "attention.key_length", key_len, why) || !need(f, "attention.value_length", value_len, why) ||
        !need(f, "attention.sliding_window", D.swa_window, why) || !need(f, "expert_count", D.n_experts, why) ||
        !need(f, "expert_used_count", D.top_k, why) || !need(f, "expert_feed_forward_length", D.expert_ff, why) ||
        !need(f, "expert_shared_feed_forward_length", D.shared_ff, why) || !scalar(f, "expert_gating_func", gating, why) ||
        !scalar(f, "expert_weights_norm", norm, why) || !scalar(f, "leading_dense_block_count", lead, why))
        return false;
    // models/flint.cpp asserts one head geometry for Q, K, V and RoPE (n_embd_head_k == n_embd_head_v == n_rot).
    if (key_len != value_len) {
        if (why)
            *why = d.arch + ": attention.key_length (" + std::to_string(key_len) + ") and attention.value_length (" +
                   std::to_string(value_len) + ") must agree";
        return false;
    }
    D.head_dim = key_len;
    if (gating != 1 && gating != 2) {
        if (why)
            *why = d.arch + ": expert_gating_func must be 1 (softmax) or 2 (sigmoid), got " + std::to_string(gating);
        return false;
    }
    if (norm > 1) {
        if (why) *why = d.arch + ": expert_weights_norm must be 0 or 1, got " + std::to_string(norm);
        return false;
    }
    D.expert_gating = gating;  // 2 = sigmoid router (the flint file stores 2)
    D.expert_norm = norm;
    double ws = 0.0;
    D.expert_scale = f.get_f64(d.arch + ".expert_weights_scale", ws) ? static_cast<float>(ws) : 0.0f;
    if (D.top_k > D.n_experts) {
        if (why)
            *why = d.arch + ": expert_used_count " + std::to_string(D.top_k) + " exceeds expert_count " +
                   std::to_string(D.n_experts);
        return false;
    }
    D.leading_dense = lead;
    if (D.leading_dense > D.n_layers) {
        if (why)
            *why = d.arch + ": leading_dense_block_count " + std::to_string(D.leading_dense) + " exceeds block_count " +
                   std::to_string(D.n_layers);
        return false;
    }
    if (D.leading_dense && !need(f, "feed_forward_length", D.dense_ff, why)) return false;
    // A sliding-window mask is structural (it decides which layers are bounded); the RoPE mask is optional.
    if (!layer_mask(f, "attention.sliding_window_pattern", D.n_layers, d.sliding, why)) return false;
    if (d.sliding.empty()) {
        if (why) *why = d.arch + ": needs attention.sliding_window_pattern (one entry per layer)";
        return false;
    }
    std::vector<bool> rope;
    if (!layer_mask(f, "attention.rope_pattern", D.n_layers, rope, why)) return false;
    no_rope.assign(D.n_layers, false);  // llama.cpp: RoPE everywhere unless attention.rope_pattern clears a layer
    for (size_t L = 0; L < rope.size(); ++L) no_rope[L] = !rope[L];
    d.no_rope.assign(no_rope.begin(), no_rope.end());  // the validated mask, one byte per layer

    for (uint32_t L = 0; L < D.n_layers; ++L) {
        d.mixer.push_back(Mixer::Gqa);
        d.ffn.push_back(L < D.leading_dense ? Ffn::Dense : Ffn::Moe);
    }
    Map m{d.tensors};
    globals(m, D);
    for (uint32_t L = 0; L < D.n_layers; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        m.add(p + "attn_norm.weight", {{D.d_model}});
        m.add(p + "ffn_norm.weight", {{D.d_model}});
        gqa(m, p, D);
        m.add(p + "attn_sinks.weight", {{D.n_q_heads}});
        if (d.ffn[L] == Ffn::Dense) dense_ffn(m, p, D.d_model, D.dense_ff);
        else moe(m, p, D);
    }
    uint32_t windowed = 0, rope_free = 0;
    bool rope_free_is_full_attention = true;
    for (uint32_t L = 0; L < D.n_layers; ++L) {
        windowed += d.sliding[L] ? 1 : 0;
        rope_free += no_rope[L] ? 1 : 0;
        rope_free_is_full_attention = rope_free_is_full_attention && (no_rope[L] == !d.sliding[L]);
    }
    if (D.leading_dense)
        d.notes.push_back(std::to_string(D.leading_dense) + " leading dense block(s), the rest routed MoE with " +
                          std::to_string(D.n_experts) + " experts top-" + std::to_string(D.top_k) + " (" +
                          (D.expert_gating == 2 ? "sigmoid" : "softmax") + " router)");
    d.notes.push_back(std::to_string(windowed) + " of " + std::to_string(D.n_layers) + " GQA layers use a " +
                      std::to_string(D.swa_window) + "-token sliding window");
    d.notes.push_back(std::to_string(rope_free) + " of " + std::to_string(D.n_layers) + " layers skip RoPE" +
                      (rope_free_is_full_attention ? " (the full-attention layers)" : "") +
                      "; carried in Description::no_rope");
    // Copied in place: blueprint::describe() has already stored the blueprint name in out, and no other
    // blueprint field is this one's to overwrite.
    out.arch = d.arch;
    out.tokenizer_pre = d.tokenizer_pre;
    out.dims = d.dims;
    out.mixer = std::move(d.mixer);
    out.ffn = std::move(d.ffn);
    out.sliding = std::move(d.sliding);
    out.no_rope = std::move(d.no_rope);
    out.tensors = std::move(d.tensors);
    out.notes = std::move(d.notes);
    if (why) why->clear();
    return true;
}

}  // namespace vegajet::blueprint
