// SPDX-License-Identifier: AGPL-3.0-only
#include "models/model_blueprints.hpp"

#include "core/flint_blueprint.hpp"

#include <algorithm>
#include <set>

namespace vegajet::blueprint {

const char* mixer_name(Mixer m) {
    switch (m) {
        case Mixer::Gdn: return "gdn";
        case Mixer::Gqa: return "gqa";
        case Mixer::Swa: return "swa";
        case Mixer::Mla: return "mla";
        case Mixer::Kda: return "kda";
    }
    return "?";
}

const char* ffn_name(Ffn f) {
    switch (f) {
        case Ffn::Dense: return "dense";
        case Ffn::Moe: return "moe";
        case Ffn::LatentMoe: return "latent-moe";
    }
    return "?";
}

uint32_t Description::count(Mixer m) const { return static_cast<uint32_t>(std::count(mixer.begin(), mixer.end(), m)); }
uint32_t Description::count(Ffn f) const { return static_cast<uint32_t>(std::count(ffn.begin(), ffn.end(), f)); }

namespace {

using Shape = std::vector<uint64_t>;

bool need(const GgufFile& f, const char* key, uint32_t& out, std::string* err) {
    uint64_t v = 0;
    // llama.cpp reads many hparams with get_key_or_arr: a per-layer array whose entries are all equal is that scalar;
    // differing entries (per-layer widths) are not modelled and refused by name
    if (!f.get_arch_u64(key, v))
        if (const GgufValue* a = f.find(f.architecture() + "." + key); a && a->is_array() && !a->arr_num.empty()) {
            const double first = a->arr_num[0];
            for (const double x : a->arr_num)
                if (x != first) {
                    if (err) *err = f.architecture() + "." + key + " differs per layer (not supported)";
                    return false;
                }
            v = first > 0 ? static_cast<uint64_t>(first) : 0;
        }
    if (v == 0 || v > UINT32_MAX) {
        if (err) *err = f.architecture() + "." + key + " missing or invalid";
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

uint32_t opt(const GgufFile& f, const char* key, uint32_t fallback) {
    uint64_t v = 0;
    return f.get_arch_u64(key, v) && v <= UINT32_MAX ? static_cast<uint32_t>(v) : fallback;
}

const GgufValue* arch_array(const GgufFile& f, const char* key, uint32_t min_len) {
    const GgufValue* v = f.find(f.architecture() + "." + key);
    return v && v->is_array() && v->arr_num.size() >= min_len ? v : nullptr;
}

bool common(const GgufFile& f, Description& d, std::string* err) {
    d.arch = f.architecture();
    uint32_t blocks = 0;
    if (!need(f, "embedding_length", d.dims.d_model, err) || !need(f, "block_count", blocks, err)) return false;
    d.dims.nextn_layers = std::min(blocks - 1, opt(f, "nextn_predict_layers", 0));
    d.dims.n_layers = blocks - d.dims.nextn_layers;
    if (const GgufTensorInfo* o = f.tensor("output.weight")) d.dims.vocab = static_cast<uint32_t>(o->ne[1]);
    else if (const GgufTensorInfo* e = f.tensor("token_embd.weight")) d.dims.vocab = static_cast<uint32_t>(e->ne[1]);
    if (!d.dims.vocab) { if (err) *err = "neither output.weight nor token_embd.weight present"; return false; }
    if (d.dims.nextn_layers) d.notes.push_back(std::to_string(d.dims.nextn_layers) + " MTP / nextn layer(s) excluded from the main stack");
    // Expert router (llama.cpp build_moe_ffn): gating 1 softmax (the default), 2 sigmoid (+ exp_probs_b selection
    // bias); norm_w renormalizes the chosen weights; w_scale multiplies them.
    d.dims.expert_gating = opt(f, "expert_gating_func", 1);
    d.dims.expert_norm = opt(f, "expert_weights_norm", 0);
    double ws = 0.0;
    d.dims.expert_scale = f.get_f64(d.arch + ".expert_weights_scale", ws) ? static_cast<float>(ws) : 0.0f;
    read_rope(f, d);
    return true;
}

// ---- tensor-map builders (ne order: [in, out(, experts)])
struct Map {
    std::vector<TensorSpec>& out;
    void add(const std::string& n, std::vector<Shape> s, bool req = true) { out.push_back({n, std::move(s), req}); }
};

void globals(Map m, const Dims& D, bool tied_ok) {
    m.add("token_embd.weight", {{D.d_model, D.vocab}});
    m.add("output_norm.weight", {{D.d_model}});
    m.add("output.weight", {{D.d_model, D.vocab}}, !tied_ok);
}

void gqa(Map m, const std::string& p, const Dims& D, bool gated_q, bool qk_norm_required) {
    const uint64_t q = uint64_t(D.n_q_heads) * D.head_dim, kv = uint64_t(D.n_kv_heads) * D.head_dim;
    std::vector<Shape> qs = {{D.d_model, q}};
    if (gated_q) qs.push_back({D.d_model, 2 * q});  // query + output gate packed
    m.add(p + "attn_q.weight", qs);
    m.add(p + "attn_k.weight", {{D.d_model, kv}});
    m.add(p + "attn_v.weight", {{D.d_model, kv}});
    m.add(p + "attn_output.weight", {{q, D.d_model}});
    m.add(p + "attn_q_norm.weight", {{D.head_dim}}, qk_norm_required);
    m.add(p + "attn_k_norm.weight", {{D.head_dim}}, qk_norm_required);
}

void gdn(Map m, const std::string& p, const Dims& D) {
    const uint64_t qkv = 2ull * D.gdn_k_groups * D.gdn_k_dim + uint64_t(D.gdn_v_heads) * D.gdn_v_dim;
    const uint64_t v = uint64_t(D.gdn_v_heads) * D.gdn_v_dim;
    m.add(p + "attn_qkv.weight", {{D.d_model, qkv}});      // required by HEAD's ornith loader as well
    m.add(p + "attn_gate.weight", {{D.d_model, v}});
    m.add(p + "ssm_out.weight", {{v, D.d_model}});
    m.add(p + "ssm_a", {{D.gdn_v_heads}});
    m.add(p + "ssm_alpha.weight", {{D.d_model, D.gdn_v_heads}}, false);
    m.add(p + "ssm_beta.weight", {{D.d_model, D.gdn_v_heads}}, false);
    m.add(p + "ssm_conv1d.weight", {{D.conv_kernel, qkv}}, false);
    m.add(p + "ssm_dt.bias", {{D.gdn_v_heads}}, false);
    m.add(p + "ssm_norm.weight", {{D.gdn_v_dim}}, false);
}

void dense_ffn(Map m, const std::string& p, uint32_t d, uint32_t ff) {
    m.add(p + "ffn_gate.weight", {{d, ff}});
    m.add(p + "ffn_up.weight", {{d, ff}});
    m.add(p + "ffn_down.weight", {{ff, d}});
}

void shared_expert(Map m, const std::string& p, const Dims& D) {
    if (!D.shared_ff) return;
    m.add(p + "ffn_gate_shexp.weight", {{D.d_model, D.shared_ff}});
    m.add(p + "ffn_up_shexp.weight", {{D.d_model, D.shared_ff}});
    m.add(p + "ffn_down_shexp.weight", {{D.shared_ff, D.d_model}});
    m.add(p + "ffn_gate_inp_shexp.weight", {{D.d_model}, {D.d_model, 1}}, false);
}

void moe(Map m, const std::string& p, const Dims& D, uint32_t width) {
    m.add(p + "ffn_gate_inp.weight", {{D.d_model, D.n_experts}});
    m.add(p + "ffn_gate_exps.weight", {{width, D.expert_ff, D.n_experts}});
    m.add(p + "ffn_up_exps.weight", {{width, D.expert_ff, D.n_experts}});
    m.add(p + "ffn_down_exps.weight", {{D.expert_ff, width, D.n_experts}});
    shared_expert(m, p, D);
}

void tables(Description& d) {
    const Dims& D = d.dims;
    if (D.ple_dim) {
        d.tables.push_back({"per_layer_token_embd.weight", D.vocab, D.n_layers * D.ple_dim, "ple"});
        d.tensors.push_back({"per_layer_token_embd.weight", {{uint64_t(D.n_layers) * D.ple_dim, D.vocab}}, true});
    }
    if (D.engram_rows) {
        d.tables.push_back({"engram_embd.weight", D.engram_rows, D.engram_dim, "engram"});
        d.tensors.push_back({"engram_embd.weight", {{D.engram_dim, D.engram_rows}}, true});
    }
}

// ---- blueprints
bool describe_flash_next(const GgufFile& f, Description& d, std::string* err) {
    if (!common(f, d, err)) return false;
    Dims& D = d.dims;
    uint32_t inner = 0;
    if (!need(f, "attention.head_count", D.n_q_heads, err) || !need(f, "attention.head_count_kv", D.n_kv_heads, err) ||
        !need(f, "ssm.group_count", D.gdn_k_groups, err) || !need(f, "ssm.time_step_rank", D.gdn_v_heads, err) ||
        !need(f, "ssm.state_size", D.gdn_k_dim, err) || !need(f, "ssm.inner_size", inner, err) ||
        !need(f, "ssm.conv_kernel", D.conv_kernel, err) || !need(f, "expert_count", D.n_experts, err) ||
        !need(f, "expert_used_count", D.top_k, err) || !need(f, "expert_feed_forward_length", D.expert_ff, err))
        return false;
    D.head_dim = opt(f, "attention.key_length", D.d_model / D.n_q_heads);
    D.gdn_v_dim = inner / D.gdn_v_heads;
    D.shared_ff = opt(f, "expert_shared_feed_forward_length", 0);
    D.ple_dim = opt(f, "embedding_length_per_layer_input", 0);
    // Present-but-unusable recurrent metadata is refused by key; full_attention_interval only stands in when the key
    // is absent. Accepted lengths: the trunk (n_layers) or every block (n_layers + nextn_layers).
    const std::string rec_key = d.arch + ".attention.recurrent_layers";
    std::vector<int64_t> rec;
    bool has_rec = false;
    if (const GgufValue* rv = f.find(rec_key)) {
        has_rec = true;
        if (!rv->is_array()) {
            if (err) *err = rec_key + " is not an integer array";
            return false;
        }
        const uint64_t len = rv->arr_len;
        if (len != D.n_layers && len != uint64_t(D.n_layers) + D.nextn_layers) {
            if (err) *err = rec_key + " has " + std::to_string(len) + " entries for " + std::to_string(D.n_layers) + " layers";
            return false;
        }
        // The retained-array reader converts doubles to int64_t. A rounded 2^63 is already outside its range.
        if (std::any_of(rv->arr_num.begin(), rv->arr_num.end(), [](double v) { return !(v >= -0x1p63 && v < 0x1p63); })) {
            if (err) *err = rec_key + " contains an out-of-range value";
            return false;
        }
        if (!f.read_int_array(rec_key, rec)) {
            if (err) *err = rec_key + " is not an integer array";
            return false;
        }
        if (rec.size() != len) {
            if (err) *err = rec_key + " could not be read in full";
            return false;
        }
    }
    const uint32_t interval = opt(f, "full_attention_interval", 0);
    if (!has_rec && !interval) {
        if (err) *err = d.arch + ": needs attention.recurrent_layers or full_attention_interval for the GDN/GQA pattern";
        return false;
    }
    for (uint32_t L = 0; L < D.n_layers; ++L) {
        const bool recurrent = has_rec ? rec[L] != 0 : (L + 1) % interval != 0;
        d.mixer.push_back(recurrent ? Mixer::Gdn : Mixer::Gqa);
        d.ffn.push_back(Ffn::Moe);
    }
    Map m{d.tensors};
    globals(m, D, true);
    for (uint32_t L = 0; L < D.n_layers; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        m.add(p + "attn_norm.weight", {{D.d_model}});
        m.add(p + "post_attention_norm.weight", {{D.d_model}});
        if (d.mixer[L] == Mixer::Gdn) gdn(m, p, D);
        else gqa(m, p, D, true, false);
        moe(m, p, D, D.d_model);
    }
    tables(d);
    return true;
}

// ---- shared pieces of the hyper-connection / sparse-indexer / n-gram-table models
std::vector<uint32_t> u32_array(const GgufValue* v) {
    std::vector<uint32_t> out;
    if (v)
        for (double x : v->arr_num) out.push_back(x >= 0 && x <= double(UINT32_MAX) ? static_cast<uint32_t>(x) : 0);
    return out;
}

// Per-layer query heads: "attention.head_count" may be a scalar or one entry per layer.
bool heads_per_layer(const GgufFile& f, Description& d, std::string* err) {
    Dims& D = d.dims;
    if (const GgufValue* a = arch_array(f, "attention.head_count", D.n_layers)) {
        d.q_heads = u32_array(a);
        d.q_heads.resize(D.n_layers);
        D.n_q_heads = *std::max_element(d.q_heads.begin(), d.q_heads.end());
        for (uint32_t h : d.q_heads)
            if (!h) { if (err) *err = d.arch + ".attention.head_count has a zero entry"; return false; }
        if (std::all_of(d.q_heads.begin(), d.q_heads.end(), [&](uint32_t h) { return h == D.n_q_heads; })) d.q_heads.clear();
        return true;
    }
    return need(f, "attention.head_count", D.n_q_heads, err);
}

uint32_t heads_at(const Description& d, uint32_t L) { return d.q_heads.empty() ? d.dims.n_q_heads : d.q_heads[L]; }

// Bool-per-layer key ("attention.sliding_window_pattern", "attention.indexer.types"); `required` turns a missing key
// into an error, otherwise it reads as missing (all-false).
//
// The real headers store these as GGUF bool arrays (element type 7). They are read through read_int_array, which
// expands every element of an integer array from the file: the retained numeric view (GgufValue::arr_num) only
// carries the first kMaxRetainedArray elements of a long array and is not the exact path the reader guarantees, so a
// mask read from it silently degrades to a run of zeros. read_int_array covers both encodings (bool and integer).
bool layer_flags(const GgufFile& f, const Description& d, const char* key, bool required, std::vector<bool>& out,
                 std::string* err) {
    out.clear();
    std::vector<int64_t> v;
    if (!f.read_int_array(d.arch + "." + key, v)) {
        if (required) { if (err) *err = d.arch + ": needs " + key + " (one entry per layer)"; return false; }
        return true;
    }
    if (v.size() < d.dims.n_layers) {
        if (err)
            *err = d.arch + "." + key + " has " + std::to_string(v.size()) + " entries for " +
                   std::to_string(d.dims.n_layers) + " layers";
        return false;
    }
    for (uint32_t L = 0; L < d.dims.n_layers; ++L) out.push_back(v[L] != 0);
    return true;
}

// n-gram hash table (Qwen4 "PLE", HY4 Engram): one table tensor [row_dim, rows]; rows are the per-head
// vocabularies summed, once per injecting layer. Every count comes from the ple.* keys and is cross-checked
// against the tensor's own row count by check_tensors().
bool ngram_table(const GgufFile& f, Description& d, std::string* err) {
    Dims& D = d.dims;
    d.table_layers = u32_array(arch_array(f, "ple.layers", 1));
    if (d.table_layers.empty()) return true;
    uint32_t heads = 0;
    if (!need(f, "embedding_length_per_layer_input", D.ple_dim, err) || !need(f, "ple.ngram_size", D.engram_ngram, err) ||
        !need(f, "ple.heads_per_ngram", heads, err))
        return false;
    for (uint32_t L : d.table_layers)
        if (L >= D.n_layers) { if (err) *err = d.arch + ".ple.layers names layer " + std::to_string(L) + " of " + std::to_string(D.n_layers); return false; }
    if (D.engram_ngram < 2) { if (err) *err = d.arch + ".ple.ngram_size must be at least 2"; return false; }
    D.ngram_lookups = heads * (D.engram_ngram - 1);
    // One vocabulary per lookup, either shared by every injecting layer (qwen4exp) or listed per layer (HY4).
    const size_t n_tl = d.table_layers.size();
    const GgufValue* sizes = arch_array(f, "ple.head_vocab_sizes", D.ngram_lookups);
    if (!sizes || (sizes->arr_len != D.ngram_lookups && sizes->arr_len != uint64_t(D.ngram_lookups) * n_tl) ||
        sizes->arr_num.size() != sizes->arr_len) {
        if (err) *err = d.arch + ".ple.head_vocab_sizes needs " + std::to_string(D.ngram_lookups) + " or " +
                        std::to_string(uint64_t(D.ngram_lookups) * n_tl) + " entries";
        return false;
    }
    uint64_t rows = 0;
    for (double v : sizes->arr_num) rows += static_cast<uint64_t>(v);
    if (sizes->arr_len == D.ngram_lookups) rows *= n_tl;
    // The stored table is the summed vocabularies, optionally padded up to a multiple of a power-of-two row count
    // (256 on Flash-Next, 512 on Qwen4-35B-A3B): accepted only when the stored rows are exactly that padding.
    if (const GgufTensorInfo* t = f.tensor("per_layer_token_embd.weight"); t && t->n_dims == 2 && t->ne[1] > rows)
        for (uint64_t pad = 256; pad <= 4096; pad *= 2)
            if (t->ne[1] == (rows + pad - 1) / pad * pad) {
                rows = t->ne[1];
                break;
            }
    D.engram_rows = rows;
    D.engram_dim = D.ple_dim;
    // HY4 Engram hash (the table carries engram.pad_token_id): multipliers per layer and n-gram position, per-column
    // bucket offsets / prime sizes, the token map and the pad token. All or nothing: a table with a pad token but no
    // token map cannot be hashed. qwen4exp's PLE form has no engram.* keys and is not affected.
    const GgufValue* mult = arch_array(f, "ple.layer_multipliers", 1);
    if (mult && f.find(d.arch + ".engram.pad_token_id")) {
        EngramHash& h = d.engram;
        const GgufValue* offs = arch_array(f, "ple.head_offsets", 1);
        const GgufValue* tmap = arch_array(f, "engram.token_map", 1);
        std::vector<int64_t> tmap_all, mult_all;  // past the reader's 4096-entry retention cap, exact 64-bit
        uint64_t pad = 0;
        const size_t cols = size_t(D.ngram_lookups) * n_tl;
        if (!offs || !tmap || !f.read_int_array(d.arch + ".engram.token_map", tmap_all) ||
            !f.read_int_array(d.arch + ".ple.layer_multipliers", mult_all) || !f.get_arch_u64("engram.pad_token_id", pad) ||
            mult_all.size() != n_tl * D.engram_ngram || offs->arr_num.size() != cols || sizes->arr_num.size() != cols ||
            pad >= tmap_all.size()) {
            if (err)
                *err = d.arch + ": Engram hash metadata incomplete or inconsistent (ple.layer_multipliers " +
                       std::to_string(mult_all.size()) + " of " + std::to_string(n_tl * D.engram_ngram) +
                       ", ple.head_offsets " + std::to_string(offs ? offs->arr_num.size() : 0) + " / head_vocab_sizes " +
                       std::to_string(sizes->arr_num.size()) + " of " + std::to_string(cols) + ", engram.token_map " +
                       std::to_string(tmap_all.size()) + " entries, engram.pad_token_id " + std::to_string(pad) + ")";
            return false;
        }
        for (int64_t v : mult_all) h.mult.push_back(static_cast<uint64_t>(v));
        for (size_t c = 0; c < cols; ++c) {
            const double o = offs->arr_num[c], p = sizes->arr_num[c];
            if (p < 2 || o < 0 || o + p > double(INT32_MAX)) {
                if (err) *err = d.arch + ": Engram head " + std::to_string(c) + " bucket range out of range";
                return false;
            }
            h.offsets.push_back(static_cast<uint32_t>(o));
            h.primes.push_back(static_cast<uint32_t>(p));
        }
        for (int64_t v : tmap_all) h.token_map.push_back(static_cast<int32_t>(v));
        h.pad_id = static_cast<uint32_t>(pad);
    }
    d.tables.push_back({"per_layer_token_embd.weight", D.engram_rows, D.ple_dim, "engram"});
    d.tensors.push_back({"per_layer_token_embd.weight", {{D.ple_dim, D.engram_rows}}, true});
    return true;
}

bool is_table_layer(const Description& d, uint32_t L) {
    return std::find(d.table_layers.begin(), d.table_layers.end(), L) != d.table_layers.end();
}

// qwen4exp (Qwen3.8-Flash-Next and the Qwen4 preview family), as the real GGUF stores it: hybrid GDN + gated GQA
// (full_attention_interval), a QSA top-k indexer on every attention layer, 4-stream hyper-connections in place of
// the plain pre-norms, routed MoE + shared expert on every layer, and an n-gram hash table read by ple.layers.
bool describe_qwen4exp(const GgufFile& f, Description& d, std::string* err) {
    if (!common(f, d, err)) return false;
    Dims& D = d.dims;
    uint32_t inner = 0;
    if (!need(f, "attention.head_count", D.n_q_heads, err) || !need(f, "attention.head_count_kv", D.n_kv_heads, err) ||
        !need(f, "attention.key_length", D.head_dim, err) || !need(f, "ssm.group_count", D.gdn_k_groups, err) ||
        !need(f, "ssm.time_step_rank", D.gdn_v_heads, err) || !need(f, "ssm.state_size", D.gdn_k_dim, err) ||
        !need(f, "ssm.inner_size", inner, err) || !need(f, "ssm.conv_kernel", D.conv_kernel, err) ||
        !need(f, "expert_count", D.n_experts, err) || !need(f, "expert_used_count", D.top_k, err) ||
        !need(f, "expert_feed_forward_length", D.expert_ff, err) || !need(f, "hyper_connection.count", D.hc_streams, err) ||
        !need(f, "hyper_connection.low_rank", D.hc_rank, err) || !need(f, "attention.indexer.head_count", D.idx_heads, err) ||
        !need(f, "attention.indexer.key_length", D.idx_dim, err) || !need(f, "attention.indexer.top_k", D.idx_top_k, err))
        return false;
    if (inner % D.gdn_v_heads) { if (err) *err = d.arch + ": ssm.inner_size is not a multiple of ssm.time_step_rank"; return false; }
    D.gdn_v_dim = inner / D.gdn_v_heads;
    D.shared_ff = opt(f, "expert_shared_feed_forward_length", 0);
    const uint32_t interval = opt(f, "full_attention_interval", 0);
    if (!interval) { if (err) *err = d.arch + ": needs full_attention_interval for the GDN/GQA pattern"; return false; }
    for (uint32_t L = 0; L < D.n_layers; ++L) {
        const bool attn = (L + 1) % interval == 0;
        d.mixer.push_back(attn ? Mixer::Gqa : Mixer::Gdn);
        d.ffn.push_back(Ffn::Moe);
        d.sparse_indexer.push_back(attn);
    }
    const uint64_t wide = uint64_t(D.hc_streams) * D.d_model;
    Map m{d.tensors};
    m.add("token_embd.weight", {{D.d_model, D.vocab}});
    m.add("output.weight", {{D.d_model, D.vocab}});
    m.add("output_hc_down.weight", {{wide, D.hc_rank}});
    m.add("output_hc_up.weight", {{D.hc_rank, wide}});
    m.add("output_hc_norm.weight", {{wide}});
    if (!ngram_table(f, d, err)) return false;
    const uint32_t ple_kernel = opt(f, "ple.conv_kernel", D.conv_kernel);
    // Two stored layouts of the same graph, told apart by the file's own tensors (never by its name):
    //   split (Qwen3.8-Flash-Next): hc_<site>_down + hc_<site>_inject, attn_qkv + attn_gate, ssm_alpha + ssm_beta;
    //   fused (Qwen4-35B-A3B):      hc_<site>_down_inject [wide, rank + hc], attn_qkv_gate [d, qkv + v],
    //                               ssm_beta_alpha [d, 2 * v_heads].
    const bool fused_hc = f.tensor("blk.0.hc_attn_down_inject.weight") != nullptr;
    bool fused_gdn = false;
    for (uint32_t L = 0; L < D.n_layers && !fused_gdn; ++L)
        fused_gdn = d.mixer[L] == Mixer::Gdn && f.tensor("blk." + std::to_string(L) + ".attn_qkv_gate.weight");
    const uint64_t qkv = 2ull * D.gdn_k_groups * D.gdn_k_dim + uint64_t(D.gdn_v_heads) * D.gdn_v_dim;
    const uint64_t gv = uint64_t(D.gdn_v_heads) * D.gdn_v_dim;
    for (uint32_t L = 0; L < D.n_layers + D.nextn_layers; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        const bool mtp = L >= D.n_layers;  // NextN draft layer: accepted and mapped, not part of the main stack
        for (const char* site : {"attn", "ffn"}) {
            const std::string h = p + "hc_" + site + "_";
            if (fused_hc) {
                m.add(h + "down_inject.weight", {{wide, uint64_t(D.hc_rank) + D.hc_streams}}, !mtp);
            } else {
                m.add(h + "down.weight", {{wide, D.hc_rank}}, !mtp);
                m.add(h + "inject.weight", {{wide, D.hc_streams}}, !mtp);
            }
            m.add(h + "up.weight", {{D.hc_rank, wide}}, !mtp);
            m.add(h + "norm.weight", {{wide}}, !mtp);
        }
        if (mtp) {  // full-attention layer + MoE + the nextn head (draft); shapes as the trunk's attention layers
            const uint64_t q = uint64_t(D.n_q_heads) * D.head_dim, kv = uint64_t(D.n_kv_heads) * D.head_dim;
            m.add(p + "attn_q.weight", {{D.d_model, q}, {D.d_model, 2 * q}}, false);
            m.add(p + "attn_k.weight", {{D.d_model, kv}}, false);
            m.add(p + "attn_v.weight", {{D.d_model, kv}}, false);
            m.add(p + "attn_output.weight", {{q, D.d_model}}, false);
            m.add(p + "attn_q_norm.weight", {{D.head_dim}}, false);
            m.add(p + "attn_k_norm.weight", {{D.head_dim}}, false);
            m.add(p + "indexer.q_proj.weight", {{D.d_model, uint64_t(D.idx_heads) * D.idx_dim}}, false);
            m.add(p + "indexer.k_proj.weight", {{D.d_model, D.idx_dim}}, false);
            m.add(p + "indexer.q_norm.weight", {{D.idx_dim}}, false);
            m.add(p + "indexer.k_norm.weight", {{D.idx_dim}}, false);
            m.add(p + "ffn_gate_inp.weight", {{D.d_model, D.n_experts}}, false);
            for (const char* n : {"ffn_gate_exps.weight", "ffn_up_exps.weight"})
                m.add(p + n, {{D.d_model, D.expert_ff, D.n_experts}}, false);
            m.add(p + "ffn_down_exps.weight", {{D.expert_ff, D.d_model, D.n_experts}}, false);
            m.add(p + "ffn_gate_shexp.weight", {{D.d_model, D.shared_ff}}, false);
            m.add(p + "ffn_up_shexp.weight", {{D.d_model, D.shared_ff}}, false);
            m.add(p + "ffn_down_shexp.weight", {{D.shared_ff, D.d_model}}, false);
            m.add(p + "ffn_gate_inp_shexp.weight", {{D.d_model}, {D.d_model, 1}}, false);
            m.add(p + "nextn.eh_proj.weight", {{2ull * D.d_model, D.d_model}}, false);
            m.add(p + "nextn.enorm.weight", {{D.d_model}}, false);
            m.add(p + "nextn.hnorm.weight", {{D.d_model}, {wide}}, false);  // stream-wide on Qwen4-35B-A3B
            m.add(p + "nextn.shared_head_norm.weight", {{D.d_model}}, false);
            m.add(p + "nextn.hc_head_down.weight", {{wide, D.hc_rank}}, false);
            m.add(p + "nextn.hc_head_up.weight", {{D.hc_rank, wide}}, false);
            m.add(p + "nextn.hc_head_norm.weight", {{wide}}, false);
            continue;
        }
        if (d.mixer[L] == Mixer::Gdn && fused_gdn) {
            m.add(p + "attn_qkv_gate.weight", {{D.d_model, qkv + gv}});
            m.add(p + "ssm_beta_alpha.weight", {{D.d_model, 2ull * D.gdn_v_heads}});
            m.add(p + "ssm_out.weight", {{gv, D.d_model}});
            m.add(p + "ssm_a", {{D.gdn_v_heads}});
            m.add(p + "ssm_conv1d.weight", {{D.conv_kernel, qkv}}, false);
            m.add(p + "ssm_dt.bias", {{D.gdn_v_heads}}, false);
            m.add(p + "ssm_norm.weight", {{D.gdn_v_dim}}, false);
        } else if (d.mixer[L] == Mixer::Gdn) {
            gdn(m, p, D);
        } else {
            gqa(m, p, D, true, true);
            m.add(p + "indexer.q_proj.weight", {{D.d_model, uint64_t(D.idx_heads) * D.idx_dim}});
            m.add(p + "indexer.k_proj.weight", {{D.d_model, D.idx_dim}});
            m.add(p + "indexer.q_norm.weight", {{D.idx_dim}});
            m.add(p + "indexer.k_norm.weight", {{D.idx_dim}});
        }
        moe(m, p, D, D.d_model);
        if (is_table_layer(d, L)) {
            m.add(p + "ple_conv1d.weight", {{ple_kernel, wide}});
            m.add(p + "ple_key.weight", {{D.d_model, wide}});
            m.add(p + "ple_value.weight", {{D.d_model, D.d_model}});
            for (const char* n : {"ple_norm_conv", "ple_norm_key", "ple_norm_query"}) m.add(p + n + ".weight", {{wide}});
        }
    }
    d.notes.push_back(std::to_string(D.hc_streams) + "-stream hyper-connections (rank " + std::to_string(D.hc_rank) +
                      ") replace the residual pre-norms");
    d.notes.push_back("QSA indexer (" + std::to_string(D.idx_heads) + " heads x " + std::to_string(D.idx_dim) +
                      ", top-" + std::to_string(D.idx_top_k) + ") on " + std::to_string(d.count(Mixer::Gqa)) +
                      " attention layers");
    // The real file also carries an mRoPE section table (rope.dimension_sections); this engine rotates from one
    // position id, so only the 1-D table is built.
    std::vector<int64_t> sections;
    if (f.read_int_array(d.arch + ".rope.dimension_sections", sections) && !sections.empty())
        d.notes.push_back("mRoPE rope.dimension_sections stored (sections " + std::to_string(sections.size()) +
                          "): the engine builds a single-position 1-D table");
    if (D.rope_dims && D.head_dim && D.rope_dims < D.head_dim)
        d.notes.push_back("partial rotary: " + std::to_string(D.rope_dims) + " of the " + std::to_string(D.head_dim) +
                          "-dim key rotate");
    return true;
}

// hy_v4_flash (HY4-Flash), as the real GGUF stores it: absorbed MLA with a q-LoRA on every layer (per-head
// attn_k_b / attn_v_b, a sigmoid output gate and attention sinks), per-layer head counts, a sliding window on the
// layers attention.sliding_window_pattern marks, a kpool DSA indexer where attention.indexer.types is set,
// 4-stream hyper-connections, leading dense blocks, LatentMoE (ffn_routed_down d->latent, experts in the latent
// width, ffn_routed_up latent->d) with a d-wide shared expert, and an Engram n-gram table read by ple.layers.
bool describe_hy_v4_flash(const GgufFile& f, Description& d, std::string* err) {
    if (!common(f, d, err)) return false;
    Dims& D = d.dims;
    uint32_t k_mla = 0, shared_count = 0;
    if (!heads_per_layer(f, d, err) || !need(f, "attention.head_count_kv", D.n_kv_heads, err) ||
        !need(f, "attention.q_lora_rank", D.q_lora, err) || !need(f, "attention.kv_lora_rank", D.kv_lora, err) ||
        !need(f, "rope.dimension_count", D.qk_rope, err) || !need(f, "attention.key_length_mla", k_mla, err) ||
        !need(f, "attention.value_length_mla", D.v_head_dim, err) || !need(f, "attention.sliding_window", D.swa_window, err) ||
        !need(f, "expert_count", D.n_experts, err) || !need(f, "expert_used_count", D.top_k, err) ||
        !need(f, "expert_feed_forward_length", D.expert_ff, err) || !need(f, "expert_latent_length", D.latent, err) ||
        !need(f, "hyper_connection.count", D.hc_streams, err))
        return false;
    if (k_mla <= D.qk_rope) { if (err) *err = d.arch + ": attention.key_length_mla must exceed rope.dimension_count"; return false; }
    D.qk_nope = k_mla - D.qk_rope;
    shared_count = opt(f, "expert_shared_count", 0);
    D.shared_ff = shared_count * D.expert_ff;
    D.leading_dense = opt(f, "leading_dense_block_count", 0);
    if (D.leading_dense && !need(f, "feed_forward_length", D.dense_ff, err)) return false;
    if (!layer_flags(f, d, "attention.sliding_window_pattern", true, d.sliding, err) ||
        !layer_flags(f, d, "attention.indexer.types", false, d.sparse_indexer, err))
        return false;
    const bool any_indexer = std::find(d.sparse_indexer.begin(), d.sparse_indexer.end(), true) != d.sparse_indexer.end();
    if (any_indexer && (!need(f, "attention.indexer.head_count", D.idx_heads, err) ||
                        !need(f, "attention.indexer.key_length", D.idx_dim, err) ||
                        !need(f, "attention.indexer.top_k", D.idx_top_k, err) ||
                        !need(f, "attention.indexer.kpool", D.idx_kpool, err)))
        return false;
    // kpool_select_tail is a bool in the GGUF; llama.cpp defaults it to true when absent
    if (any_indexer) D.idx_kpool_tail = opt(f, "attention.indexer.kpool_select_tail", 1) ? 1u : 0u;
    if (any_indexer && D.idx_kpool_tail && D.idx_top_k / D.idx_kpool < 2) {
        if (err) *err = d.arch + ": attention.indexer.top_k / kpool must be >= 2 with kpool_select_tail";
        return false;
    }
    for (uint32_t L = 0; L < D.n_layers; ++L) {
        d.mixer.push_back(Mixer::Mla);
        d.ffn.push_back(L < D.leading_dense ? Ffn::Dense : Ffn::LatentMoe);
    }
    const uint64_t wide = uint64_t(D.hc_streams) * D.d_model, hc2 = 2ull * D.hc_streams;
    Map m{d.tensors};
    globals(m, D, false);
    m.add("output_hc_base.weight", {{D.hc_streams}});
    m.add("output_hc_fn.weight", {{wide, D.hc_streams}});
    m.add("output_hc_scale.weight", {{1}});
    if (!ngram_table(f, d, err)) return false;
    for (uint32_t L = 0; L < D.n_layers; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        const uint64_t H = heads_at(d, L);
        for (const char* n : {"attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"}) m.add(p + n + ".weight", {{D.d_model}});
        for (const char* site : {"attn", "ffn"}) {
            const std::string h = p + "hc_" + site + "_";
            m.add(h + "base.weight", {{hc2}});
            m.add(h + "fn.weight", {{wide, hc2}});
            m.add(h + "scale.weight", {{2}});
        }
        m.add(p + "attn_q_a.weight", {{D.d_model, D.q_lora}});
        m.add(p + "attn_q_a_norm.weight", {{D.q_lora}});
        m.add(p + "attn_q_b.weight", {{D.q_lora, H * k_mla}});
        m.add(p + "attn_kv_a_mqa.weight", {{D.d_model, uint64_t(D.kv_lora) + D.qk_rope}});
        m.add(p + "attn_kv_a_norm.weight", {{D.kv_lora}});
        m.add(p + "attn_k_b.weight", {{D.qk_nope, D.kv_lora, H}});     // one [nope x kv_lora] matrix per head
        m.add(p + "attn_v_b.weight", {{D.kv_lora, D.v_head_dim, H}});  // one [kv_lora x v] matrix per head
        m.add(p + "attn_output.weight", {{H * D.v_head_dim, D.d_model}});
        m.add(p + "attn_gate.weight", {{D.d_model, H * D.v_head_dim}});
        m.add(p + "attn_sinks.weight", {{H}});
        if (!d.sparse_indexer.empty() && d.sparse_indexer[L]) {
            m.add(p + "indexer.attn_k.weight", {{D.d_model, D.idx_dim}});
            m.add(p + "indexer.attn_q_b.weight", {{D.q_lora, uint64_t(D.idx_heads) * D.idx_dim}});
            m.add(p + "indexer.k_norm.weight", {{D.idx_dim}});
            m.add(p + "indexer.proj.weight", {{D.d_model, D.idx_heads}});
            m.add(p + "indexer_compressor_ape.weight", {{D.idx_dim, D.idx_kpool}});
            m.add(p + "indexer_compressor_gate.weight", {{D.idx_dim, D.idx_dim}});
            m.add(p + "indexer_compressor_norm.weight", {{D.idx_dim}});
            m.add(p + "indexer_compressor_value.weight", {{D.idx_dim, D.idx_dim}});
        }
        if (d.ffn[L] == Ffn::Dense) {
            dense_ffn(m, p, D.d_model, D.dense_ff);
        } else {
            m.add(p + "ffn_routed_down.weight", {{D.d_model, D.latent}});
            m.add(p + "ffn_routed_up.weight", {{D.latent, D.d_model}});
            m.add(p + "exp_probs_b.bias", {{D.n_experts}});
            moe(m, p, D, D.latent);  // router on d_model, experts in the latent width, shared expert d-wide
        }
        if (is_table_layer(d, L)) {
            // The Engram KV projection maps the concatenated lookups to a fixed number of d-wide outputs; that
            // count has no key of its own, so it is taken as "any" here and pinned by engram_kv_b's second dim.
            m.add(p + "engram_kv.weight", {{uint64_t(D.ple_dim) * D.ngram_lookups, 0}});
            m.add(p + "engram_kv_b.weight", {{D.d_model, 0}});
            m.add(p + "engram_gate.weight", {{D.d_model, D.hc_streams}});
            m.add(p + "engram_hc_scale.weight", {{D.d_model, D.hc_streams}});
            m.add(p + "engram_lookup_norm.weight", {{D.ple_dim, D.ngram_lookups}});
            m.add(p + "engram_pre_gamma.weight", {{D.d_model}});
        }
    }
    uint32_t windowed = 0;
    for (bool b : d.sliding) windowed += b;
    d.notes.push_back(std::to_string(windowed) + " of " + std::to_string(D.n_layers) + " MLA layers use a " +
                      std::to_string(D.swa_window) + "-token sliding window");
    // The real file stores a second base for the sliding-window layers (rope.freq_base_swa); Dims carries one.
    if (const GgufValue* c = arch_array(f, "swiglu_clamp_exp", D.n_layers))
        for (uint32_t L = 0; L < D.n_layers; ++L) d.swiglu_clamp_exp.push_back(static_cast<float>(c->arr_num[L]));
    double swa_base = 0.0;
    // llama.cpp's rope type for this architecture is LLAMA_ROPE_TYPE_NORM: rotary pairs are adjacent on disk
    D.rope_interleaved = true;
    if (f.get_arch_f64("rope.freq_base_swa", swa_base)) D.rope_base_swa = static_cast<float>(swa_base);
    if (f.get_arch_f64("rope.freq_base_swa", swa_base) && static_cast<float>(swa_base) != D.rope_base)
        d.notes.push_back("sliding-window layers rotate with rope.freq_base_swa " + std::to_string(swa_base) +
                          " and full-attention layers with rope.freq_base " + std::to_string(double(D.rope_base)) +
                          " (Dims carries one base: one theta table per base)");
    // Dims::head_dim stays 0 here (the geometry is k_mla / v_head_dim), so the rotary width is compared with k_mla.
    if (D.rope_dims && k_mla && D.rope_dims < k_mla)
        d.notes.push_back("partial rotary: " + std::to_string(D.rope_dims) + " of the " + std::to_string(k_mla) +
                          "-wide MLA key rotate (" + std::to_string(D.qk_rope) + " rope dims ride on kv_a)");
    if (!d.q_heads.empty()) d.notes.push_back("query heads vary per layer (largest " + std::to_string(D.n_q_heads) + ")");
    return true;
}

// qwen3moe (Qwen3-MoE, llama.cpp names): GQA with QK norm, routed MoE on every layer, optional shared expert.
bool describe_qwen3moe(const GgufFile& f, Description& d, std::string* err) {
    if (!common(f, d, err)) return false;
    Dims& D = d.dims;
    if (!need(f, "attention.head_count", D.n_q_heads, err) || !need(f, "attention.head_count_kv", D.n_kv_heads, err) ||
        !need(f, "expert_count", D.n_experts, err) || !need(f, "expert_used_count", D.top_k, err) ||
        !need(f, "expert_feed_forward_length", D.expert_ff, err))
        return false;
    D.head_dim = opt(f, "attention.key_length", D.d_model / D.n_q_heads);
    D.shared_ff = opt(f, "expert_shared_feed_forward_length", 0);
    d.mixer.assign(D.n_layers, Mixer::Gqa);
    d.ffn.assign(D.n_layers, Ffn::Moe);
    Map m{d.tensors};
    globals(m, D, true);
    for (uint32_t L = 0; L < D.n_layers; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        m.add(p + "attn_norm.weight", {{D.d_model}});
        m.add(p + "ffn_norm.weight", {{D.d_model}});
        gqa(m, p, D, false, true);
        moe(m, p, D, D.d_model);
    }
    return true;
}

// DeepSeek V3 / V4 base models: no base-model GGUF has been available to confirm the V4 tensor layout (only an
// Engram table shard and a DFlash draft), so the family is refused before anything is sized rather than guessed.
bool describe_deepseek_refused(const GgufFile& f, Description& d, std::string* err) {
    d.arch = f.architecture();
    if (err)
        *err = d.arch + ": DeepSeek base-model blueprint not written: no base GGUF has been available to confirm its "
                        "tensor layout (only an Engram table shard and a DFlash draft were found)";
    return false;
}

bool describe_draft_refused(const GgufFile& f, Description& d, std::string* err) {
    d.arch = f.architecture();
    if (err) *err = d.arch + " is a draft model conditioned on a target's hidden states; it is wired as the drafter of "
                             "its target (blueprint::describe_draft), never run on its own";
    return false;
}

bool describe_dense27(const GgufFile& f, Description& d, std::string* err) {
    if (!common(f, d, err)) return false;
    Dims& D = d.dims;
    if (!need(f, "attention.head_count", D.n_q_heads, err) || !need(f, "attention.head_count_kv", D.n_kv_heads, err) ||
        !need(f, "feed_forward_length", D.dense_ff, err))
        return false;
    D.head_dim = opt(f, "attention.key_length", D.d_model / D.n_q_heads);
    d.mixer.assign(D.n_layers, Mixer::Gqa);
    d.ffn.assign(D.n_layers, Ffn::Dense);
    Map m{d.tensors};
    globals(m, D, true);
    for (uint32_t L = 0; L < D.n_layers; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        m.add(p + "attn_norm.weight", {{D.d_model}});
        m.add(p + "ffn_norm.weight", {{D.d_model}});
        gqa(m, p, D, false, true);
        dense_ffn(m, p, D.d_model, D.dense_ff);
    }
    return true;
}

// bailingmoe3 (Ling-3.2 Air / Flash), as the real GGUF stores it; reference llama.cpp src/models/bailingmoe3.cpp
// (load_arch_hparams / load_arch_tensors / graph / graph_mtp). Per layer, attention.head_count_kv picks the token
// mixer: 0 = Kimi delta attention (separate q/k/v short convolutions, per-channel safe gate ssm_f_a, sigmoid output
// gate ssm_g_a, per-head RMS ssm_norm), non-zero = absorbed MLA (no q-LoRA unless attention.q_lora_rank is set,
// per-head attn_k_b / attn_v_b, a per-head sigmoid gate attn_gate [d, n_head]). FFN: leading_dense_block_count dense
// SwiGLU blocks, then a sigmoid router with exp_probs_b, group-limited top-k, expert_weights_norm / _scale, plus one
// always-present shared expert. block_count counts the nextn block (blk.<n_layers>: MLA + MoE + nextn.eh_proj /
// enorm / hnorm and layer_output_norm, llama.cpp's shared_head_norm), which is mapped but not part of the main stack.
bool describe_bailingmoe3(const GgufFile& f, Description& d, std::string* err) {
    if (!common(f, d, err)) return false;
    Dims& D = d.dims;
    const auto fail = [&](const std::string& why) {
        if (err) *err = d.arch + ": " + why;
        return false;
    };
    // a key llama.cpp reads with get_key(..., required) whose value may legitimately be 0
    const auto need0 = [&](const char* key, uint32_t& out) {
        uint64_t v = 0;
        if (!f.get_arch_u64(key, v) || v > UINT32_MAX) return fail(std::string(key) + " missing or invalid");
        out = static_cast<uint32_t>(v);
        return true;
    };
    uint32_t kda_dim = 0, k_mla = 0, shared_count = 0, gating = 0;
    if (!need(f, "attention.head_count", D.n_q_heads, err) || !need(f, "kda.head_dim", kda_dim, err) ||
        !need(f, "ssm.conv_kernel", D.conv_kernel, err) || !need(f, "attention.kv_lora_rank", D.kv_lora, err) ||
        !need(f, "rope.dimension_count", D.qk_rope, err) || !need(f, "attention.key_length_mla", k_mla, err) ||
        !need(f, "attention.value_length_mla", D.v_head_dim, err) || !need(f, "expert_count", D.n_experts, err) ||
        !need(f, "expert_used_count", D.top_k, err) || !need(f, "expert_feed_forward_length", D.expert_ff, err) ||
        !need(f, "expert_gating_func", gating, err) || !need0("expert_shared_count", shared_count) ||
        !need0("leading_dense_block_count", D.leading_dense))
        return false;
    if (gating != 2) return fail("expert_gating_func " + std::to_string(gating) + " (only 2 = sigmoid with exp_probs_b is modelled)");
    if (k_mla <= D.qk_rope) return fail("attention.key_length_mla must exceed rope.dimension_count");
    D.qk_nope = k_mla - D.qk_rope;
    D.q_lora = opt(f, "attention.q_lora_rank", 0);
    if (uint64_t kl = 0; f.get_arch_u64("attention.key_length", kl) && kl != uint64_t(D.kv_lora) + D.qk_rope)
        return fail("attention.key_length " + std::to_string(kl) + " is not kv_lora_rank + rope.dimension_count (" +
                    std::to_string(uint64_t(D.kv_lora) + D.qk_rope) + ")");
    if (uint64_t vs = 0; f.get_arch_u64("vocab_size", vs) && vs != D.vocab)
        return fail("vocab_size " + std::to_string(vs) + " differs from the vocabulary tensors (" + std::to_string(D.vocab) + ")");
    if (D.top_k > D.n_experts) return fail("expert_used_count exceeds expert_count");
    if (D.leading_dense > D.n_layers) return fail("leading_dense_block_count exceeds the main stack");
    if (D.leading_dense && !need(f, "feed_forward_length", D.dense_ff, err)) return false;
    // llama.cpp: n_ff_shexp defaults to n_ff_exp * max(1, n_expert_shared); the shared expert is always loaded
    D.shared_ff = opt(f, "expert_shared_feed_forward_length", 0);
    if (!D.shared_ff) D.shared_ff = D.expert_ff * std::max(1u, shared_count);
    // group-limited routing, validated as llama.cpp's load_hparams asserts it
    D.expert_groups = opt(f, "expert_group_count", 0);
    D.expert_groups_used = opt(f, "expert_group_used_count", 0);
    if (D.expert_groups > 1 && (D.expert_groups >= D.n_experts || D.n_experts % D.expert_groups ||
                                D.expert_groups_used == 0 || D.expert_groups_used >= D.expert_groups ||
                                D.top_k > D.n_experts / D.expert_groups * D.expert_groups_used))
        return fail("expert_group_count " + std::to_string(D.expert_groups) + " / expert_group_used_count " +
                    std::to_string(D.expert_groups_used) + " is not a valid grouping of " + std::to_string(D.n_experts) +
                    " experts for top-" + std::to_string(D.top_k));
    // KDA: llama.cpp asserts the safe gate (default true) and a negative lower bound
    uint64_t safe = 1;
    if (f.find(d.arch + ".kda.safe_gate") && !f.get_arch_u64("kda.safe_gate", safe)) return fail("kda.safe_gate unreadable");
    if (!safe) return fail("kda.safe_gate = false (only the safe gate is defined by the reference)");
    double lb = 0.0;
    if (!f.get_arch_f64("kda.gate_lower_bound", lb) || !(lb < 0.0)) return fail("kda.gate_lower_bound missing or not negative");
    D.kda_gate_lower_bound = static_cast<float>(lb);
    D.gdn_k_groups = D.gdn_v_heads = D.n_q_heads;  // GDN-shaped state: one key head per value head
    D.gdn_k_dim = D.gdn_v_dim = kda_dim;
    // the layer kind: attention.head_count_kv per block (n_layers or n_layers + nextn entries), or one scalar
    const uint32_t all = D.n_layers + D.nextn_layers;
    std::vector<int64_t> kv;
    if (const GgufValue* v = f.find(d.arch + ".attention.head_count_kv"); v && v->is_array()) {
        if (!f.read_int_array(d.arch + ".attention.head_count_kv", kv) || (kv.size() != D.n_layers && kv.size() != all))
            return fail("attention.head_count_kv has " + std::to_string(kv.size()) + " entries for " + std::to_string(all) + " blocks");
    } else if (uint64_t s = 0; f.get_arch_u64("attention.head_count_kv", s)) {
        kv.assign(all, static_cast<int64_t>(s));
    } else {
        return fail("attention.head_count_kv missing");
    }
    for (uint32_t L = 0; L < kv.size(); ++L)
        if (kv[L] < 0 || kv[L] > 1)
            return fail("attention.head_count_kv[" + std::to_string(L) + "] = " + std::to_string(kv[L]) +
                        " (0 = KDA, 1 = the single latent KV head of absorbed MLA)");
    if (D.nextn_layers && kv.size() == all)
        for (uint32_t L = D.n_layers; L < all; ++L)
            if (!kv[L]) return fail("nextn block " + std::to_string(L) + " is not an MLA block");
    for (uint32_t L = 0; L < D.n_layers; ++L) {
        d.mixer.push_back(kv[L] ? Mixer::Mla : Mixer::Kda);
        d.ffn.push_back(L < D.leading_dense ? Ffn::Dense : Ffn::Moe);
    }
    if (d.count(Mixer::Mla)) D.n_kv_heads = 1;
    // per-layer clamps (get_key_or_arr over every block; a scalar is the same limit everywhere)
    const auto clamps = [&](const char* key, std::vector<float>& out) {
        out.clear();
        if (const GgufValue* c = arch_array(f, key, D.n_layers)) {
            for (uint32_t L = 0; L < D.n_layers; ++L) out.push_back(static_cast<float>(c->arr_num[L]));
        } else if (double x = 0.0; f.get_arch_f64(key, x)) {
            out.assign(D.n_layers, static_cast<float>(x));
        }
        if (std::all_of(out.begin(), out.end(), [](float x) { return !(x > 1e-6f); })) out.clear();
    };
    clamps("swiglu_clamp_exp", d.swiglu_clamp_exp);
    clamps("swiglu_clamp_shexp", d.swiglu_clamp_shexp);
    // llama.cpp's rope type for bailingmoe3 (src/llama-model.cpp llama_model_rope_type): LLAMA_ROPE_TYPE_MROPE when
    // the file carries an M-RoPE section table (hparams.use_mrope(): sections[0] > 0 && sections[1] > 0), else
    // LLAMA_ROPE_TYPE_NORM. MROPE rotates NEOX-style pairs (i, i + rot/2: ggml rope_multi rotate_pairs(n_dims,
    // n_dims/2)) and a text token's positions are [p, p, p, 0] (llama-batch.cpp), so while the fourth section is empty
    // every rotary pair turns by p * base^(-2i/rot): exactly split-half NEOX RoPE, i.e. NOT interleaved. The released
    // Ling-3.2-Air GGUF stores sections [8, 12, 12, 0]; treating it as NORM (adjacent pairs) scrambled q_pe / k_pe of
    // every MLA layer at every position > 0.
    {
        std::vector<int64_t> sec;
        const bool have = f.read_int_array(d.arch + ".rope.dimension_sections", sec) && !sec.empty();
        const bool mrope = have && sec.size() >= 2 && sec[0] > 0 && sec[1] > 0;
        if (mrope) {
            int64_t used = 0;
            for (size_t i = 0; i < sec.size() && i < 3; ++i) used += std::max<int64_t>(sec[i], 0);
            if (sec.size() > 3 && sec[3] > 0)
                return fail("rope.dimension_sections[3] = " + std::to_string(sec[3]) +
                            ": a text token's fourth M-RoPE position is 0, which split-half RoPE at p does not reproduce");
            if (D.qk_rope && used * 2 < int64_t(D.qk_rope))
                return fail("rope.dimension_sections cover " + std::to_string(used * 2) + " of " +
                            std::to_string(D.qk_rope) + " rotary dims (the rest would take the zero fourth position)");
        }
        D.rope_interleaved = !mrope;
    }
    if (D.rope_dims && D.rope_dims != D.qk_rope)
        return fail("rope.dimension_count " + std::to_string(D.rope_dims) + " != the MLA rotary width " + std::to_string(D.qk_rope));

    const uint64_t H = D.n_q_heads, inner = H * kda_dim;
    Map m{d.tensors};
    globals(m, D, true);  // output.weight is optional in llama.cpp (tied to token_embd when absent)
    for (uint32_t L = 0; L < all; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        const bool mtp = L >= D.n_layers, req = !mtp;
        m.add(p + "attn_norm.weight", {{D.d_model}}, req);
        m.add(p + "ffn_norm.weight", {{D.d_model}}, req);
        if (!mtp && d.mixer[L] == Mixer::Kda) {
            for (const char* t : {"attn_q.weight", "attn_k.weight", "attn_v.weight", "ssm_f_a.weight", "ssm_g_a.weight"})
                m.add(p + t, {{D.d_model, inner}});
            for (const char* t : {"ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight"})
                m.add(p + t, {{D.conv_kernel, 1, inner}, {D.conv_kernel, inner}});
            m.add(p + "ssm_beta.weight", {{D.d_model, H}});
            m.add(p + "ssm_a", {{1, H}, {H}});
            m.add(p + "ssm_dt.bias", {{inner}});
            m.add(p + "ssm_norm.weight", {{kda_dim}});
            m.add(p + "attn_output.weight", {{inner, D.d_model}});
        } else {
            if (D.q_lora) {
                m.add(p + "attn_q_a.weight", {{D.d_model, D.q_lora}}, req);
                m.add(p + "attn_q_a_norm.weight", {{D.q_lora}}, req);
                m.add(p + "attn_q_b.weight", {{D.q_lora, H * k_mla}}, req);
            } else {
                m.add(p + "attn_q.weight", {{D.d_model, H * k_mla}}, req);
            }
            m.add(p + "attn_kv_a_mqa.weight", {{D.d_model, uint64_t(D.kv_lora) + D.qk_rope}}, req);
            m.add(p + "attn_kv_a_norm.weight", {{D.kv_lora}}, req);
            m.add(p + "attn_k_b.weight", {{D.qk_nope, D.kv_lora, H}}, req);     // one [nope x kv_lora] matrix per head
            m.add(p + "attn_v_b.weight", {{D.kv_lora, D.v_head_dim, H}}, req);  // one [kv_lora x v] matrix per head
            m.add(p + "attn_gate.weight", {{D.d_model, H}}, req);               // one sigmoid gate per head
            m.add(p + "attn_output.weight", {{H * D.v_head_dim, D.d_model}}, req);
        }
        if (!mtp && L < D.leading_dense) {
            dense_ffn(m, p, D.d_model, D.dense_ff);
        } else {
            m.add(p + "ffn_gate_inp.weight", {{D.d_model, D.n_experts}}, req);
            m.add(p + "exp_probs_b.bias", {{D.n_experts}}, req);
            for (const char* t : {"ffn_gate_exps.weight", "ffn_up_exps.weight"})
                m.add(p + t, {{D.d_model, D.expert_ff, D.n_experts}}, req);
            m.add(p + "ffn_down_exps.weight", {{D.expert_ff, D.d_model, D.n_experts}}, req);
            m.add(p + "ffn_gate_shexp.weight", {{D.d_model, D.shared_ff}}, req);
            m.add(p + "ffn_up_shexp.weight", {{D.d_model, D.shared_ff}}, req);
            m.add(p + "ffn_down_shexp.weight", {{D.shared_ff, D.d_model}}, req);
        }
        if (mtp) {  // graph_mtp: eh_proj(concat(enorm(embd), hnorm(h))), MLA + MoE, then the shared head norm
            m.add(p + "nextn.eh_proj.weight", {{2ull * D.d_model, D.d_model}}, false);
            m.add(p + "nextn.enorm.weight", {{D.d_model}}, false);
            m.add(p + "nextn.hnorm.weight", {{D.d_model}}, false);
            m.add(p + "layer_output_norm.weight", {{D.d_model}}, false);
        }
    }
    d.notes.push_back(std::to_string(d.count(Mixer::Kda)) + " KDA + " + std::to_string(d.count(Mixer::Mla)) +
                      " MLA layers (attention.head_count_kv), " + std::to_string(D.leading_dense) + " leading dense");
    if (D.expert_groups > 1)
        d.notes.push_back("group-limited routing: " + std::to_string(D.expert_groups) + " groups of " +
                          std::to_string(D.n_experts / D.expert_groups) + ", " + std::to_string(D.expert_groups_used) +
                          " kept (top-2 sum), then top-" + std::to_string(D.top_k));
    if (!d.swiglu_clamp_exp.empty() || !d.swiglu_clamp_shexp.empty())
        d.notes.push_back("post-SiLU clamps (min(silu(g), L) * clamp(u, -L, L)) on some routed / shared experts");
    std::vector<int64_t> sections;
    if (f.read_int_array(d.arch + ".rope.dimension_sections", sections) && !sections.empty())
        d.notes.push_back("rope.dimension_sections stored (" + std::to_string(sections.size()) + " sections): " +
                          (D.rope_interleaved ? std::string("not M-RoPE, llama.cpp rotates with LLAMA_ROPE_TYPE_NORM (adjacent pairs)")
                                              : std::string("llama.cpp LLAMA_ROPE_TYPE_MROPE, text positions [p,p,p,0] = "
                                                            "split-half (NEOX) pairs")));
    if (D.rope_dims && D.rope_dims < k_mla)
        d.notes.push_back("partial rotary: " + std::to_string(D.rope_dims) + " of the " + std::to_string(k_mla) +
                          "-wide MLA key rotate");
    return true;
}

// The registry holds the Description-only overload of describe_flint (the other one also returns the RoPE mask).
bool describe_flint_registry(const GgufFile& f, Description& d, std::string* err) {
    return describe_flint(f, d, err);
}

} // namespace

void read_rope(const GgufFile& f, Description& d) {
    Dims& D = d.dims;
    double v = 0.0;
    uint64_t u = 0;
    d.no_rope.clear();
    if (f.get_arch_f64("attention.layer_norm_rms_epsilon", v) && v > 0.0) D.rms_eps = static_cast<float>(v);
    if (f.get_arch_f64("rope.freq_base", v) && v > 0.0) D.rope_base = static_cast<float>(v);
    if (f.get_arch_u64("rope.dimension_count", u) && u <= UINT32_MAX) D.rope_dims = static_cast<uint32_t>(u);
    f.get_str(d.arch + ".rope.scaling.type", D.rope_scaling_type);
    if (f.get_arch_f64("rope.scaling.factor", v) && v > 0.0) D.rope_scale = static_cast<float>(v);
    if (f.get_arch_u64("rope.scaling.original_context_length", u) && u <= UINT32_MAX)
        D.rope_orig_ctx = static_cast<uint32_t>(u);
    if (f.get_arch_f64("rope.scaling.attn_factor", v)) D.rope_attn_factor = static_cast<float>(v);
    if (f.get_arch_f64("rope.scaling.yarn_beta_fast", v)) D.yarn_beta_fast = static_cast<float>(v);
    if (f.get_arch_f64("rope.scaling.yarn_beta_slow", v)) D.yarn_beta_slow = static_cast<float>(v);
    if (f.get_arch_f64("rope.scaling.yarn_ext_factor", v)) D.yarn_ext_factor = static_cast<float>(v);
    if (f.get_arch_f64("rope.scaling.yarn_attn_factor", v)) D.yarn_attn_factor = static_cast<float>(v);
    // llama.cpp starts every layer with RoPE enabled and lets a 0 in attention.rope_pattern clear one (has_rope).
    // A mask shorter than the stack is ignored here: flint, which needs it validated, reads it itself.
    std::vector<int64_t> pattern;
    if (f.read_int_array(d.arch + ".attention.rope_pattern", pattern) && pattern.size() >= D.n_layers)
        for (uint32_t L = 0; L < D.n_layers; ++L) d.no_rope.push_back(pattern[L] == 0 ? 1 : 0);
}

// Frontier MLA/GQA + MoE metadata-driven adapter (GLM-5.3-Flash, ERNIE-5.5-Flash, DeepSeek-V4.1-Flash):
// reads every dimension, mixer kind (MLA vs GQA), HCA cross-attn, embedded MTP/DSpark, and NVMe Engram
// table purely from GGUF metadata and tensor roles — zero hardcoded layer counts or model dimensions.
bool describe_frontier_moe(const GgufFile& f, Description& d, std::string* err) {
    if (!common(f, d, err)) return false;
    Dims& D = d.dims;
    if (!need(f, "attention.head_count", D.n_q_heads, err) ||
        !need(f, "attention.head_count_kv", D.n_kv_heads, err) ||
        !need(f, "expert_count", D.n_experts, err) ||
        !need(f, "expert_used_count", D.top_k, err) ||
        !need(f, "expert_feed_forward_length", D.expert_ff, err))
        return false;
    D.q_lora = opt(f, "attention.q_lora_rank", 0);
    D.kv_lora = opt(f, "attention.kv_lora_rank", 0);
    D.qk_rope = opt(f, "rope.dimension_count", 0);
    const uint32_t k_mla = opt(f, "attention.key_length_mla", 0);
    D.v_head_dim = opt(f, "attention.value_length_mla", 0);
    const bool is_mla = (D.kv_lora > 0 && k_mla > D.qk_rope);
    if (is_mla) {
        D.qk_nope = k_mla - D.qk_rope;
        if (D.v_head_dim == 0) D.v_head_dim = D.qk_nope;
    } else {
        D.head_dim = opt(f, "attention.key_length", D.d_model / std::max(D.n_q_heads, 1u));
        D.v_head_dim = opt(f, "attention.value_length", D.head_dim);
    }
    D.leading_dense = opt(f, "leading_dense_block_count", 0);
    D.dense_ff = opt(f, "feed_forward_length", D.expert_ff);
    const uint32_t shared_count = opt(f, "expert_shared_count", 0);
    D.shared_ff = shared_count ? (shared_count * D.expert_ff) : opt(f, "expert_shared_feed_forward_length", 0);
    D.hc_streams = opt(f, "hyper_connection.count", 0);
    D.hc_rank = opt(f, "hyper_connection.rank", 0);
    // Optional sparse DSA indexer & Engram NVMe table metadata
    layer_flags(f, d, "attention.indexer.types", false, d.sparse_indexer, nullptr);
    if (std::find(d.sparse_indexer.begin(), d.sparse_indexer.end(), true) != d.sparse_indexer.end()) {
        D.idx_heads = opt(f, "attention.indexer.head_count", 0);
        D.idx_dim = opt(f, "attention.indexer.key_length", 0);
        D.idx_top_k = opt(f, "attention.indexer.top_k", 0);
        D.idx_kpool = opt(f, "attention.indexer.kpool", 0);
    }
    for (uint32_t L = 0; L < D.n_layers; ++L) {
        d.mixer.push_back(is_mla ? Mixer::Mla : Mixer::Gqa);
        d.ffn.push_back(L < D.leading_dense ? Ffn::Dense : Ffn::Moe);
    }
    Map m{d.tensors};
    globals(m, D, false);
    if (!f.find(d.arch + ".engram.pad_token_id")) {
        // Optional host-resident / NVMe O_DIRECT Engram table when present
        if (const GgufTensorInfo* eng = f.tensor("engram_embd.weight"); eng && eng->n_dims == 2) {
            D.engram_dim = static_cast<uint32_t>(eng->ne[0]);
            D.engram_rows = eng->ne[1];
            d.tables.push_back({"engram_embd.weight", D.engram_rows, D.engram_dim, "engram"});
            m.add("engram_embd.weight", {{D.engram_dim, D.engram_rows}}, false);
        }
    } else {
        if (!ngram_table(f, d, err)) return false;
    }
    for (uint32_t L = 0; L < D.n_layers + D.nextn_layers; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        const bool mtp = L >= D.n_layers;
        m.add(p + "attn_norm.weight", {{D.d_model}}, !mtp);
        m.add(p + "ffn_norm.weight", {{D.d_model}}, !mtp);
        if (is_mla) {
            if (D.q_lora) m.add(p + "attn_q_a.weight", {{D.d_model, D.q_lora}}, !mtp);
            m.add(p + "attn_kv_a_mqa.weight", {{D.d_model, uint64_t(D.kv_lora) + D.qk_rope}}, !mtp);
            m.add(p + "attn_output.weight", {{uint64_t(D.n_q_heads) * D.v_head_dim, D.d_model}}, !mtp);
        } else {
            gqa(m, p, D, false, !mtp);
        }
        if (L < D.leading_dense) {
            dense_ffn(m, p, D.d_model, D.dense_ff);
        } else {
            m.add(p + "ffn_gate_inp.weight", {{D.d_model, D.n_experts}}, !mtp);
            for (const char* n : {"ffn_gate_exps.weight", "ffn_up_exps.weight"})
                m.add(p + n, {{D.d_model, D.expert_ff, D.n_experts}}, !mtp);
            m.add(p + "ffn_down_exps.weight", {{D.expert_ff, D.d_model, D.n_experts}}, !mtp);
            if (D.shared_ff) {
                m.add(p + "ffn_gate_shexp.weight", {{D.d_model, D.shared_ff}}, false);
                m.add(p + "ffn_up_shexp.weight", {{D.d_model, D.shared_ff}}, false);
                m.add(p + "ffn_down_shexp.weight", {{D.shared_ff, D.d_model}}, false);
            }
        }
        // Optional HCA cross-attention & embedded DSpark / NextN projections
        m.add(p + "hca_cross_q.weight", {{D.d_model, D.d_model}}, false);
        m.add(p + "hca_cross_kv.weight", {{D.d_model, D.d_model}}, false);
        m.add(p + "dspark.eh_proj.weight", {{2ull * D.d_model, D.d_model}}, false);
        m.add(p + "nextn.eh_proj.weight", {{2ull * D.d_model, D.d_model}}, false);
    }
    return true;
}

const std::vector<Blueprint>& blueprints() {
    // Accepted general.architecture values. qwen3next / qwen3 / qwen3moe are llama.cpp names; qwen4exp and
    // hy_v4_flash were read from the headers of the real Qwen3.8-Flash-Next and HY4-Flash GGUFs; flint is
    // core/flint_blueprint.cpp. Frontier MoE adapters (GLM-5.3-Flash, ERNIE-5.5-Flash, DeepSeek-V4.1-Flash)
    // share the metadata-driven describe_frontier_moe path.
    static const std::vector<Blueprint> all = {
        {"qwen3.8-flash-next", {"qwen3next", "qwen38next"}, describe_flash_next},
        {"qwen4exp", {"qwen4exp"}, describe_qwen4exp},
        {"hy4-flash", {"hy_v4_flash"}, describe_hy_v4_flash},
        {"flint", {"flint"}, describe_flint_registry},
        {"ling3", {"bailingmoe3"}, describe_bailingmoe3},
        {"qwen3.8-27b", {"qwen3", "qwen35", "qwen38"}, describe_dense27},
        {"qwen3-moe", {"qwen3moe"}, describe_qwen3moe},
        {"glm5-flash", {"glm5", "glm53", "glm5-next", "glm5_moe", "glm4_moe"}, describe_frontier_moe},
        {"ernie5-flash", {"ernie5", "ernie55", "ernie5_5", "ernie5_moe", "ernie_moe"}, describe_frontier_moe},
        {"deepseek-v4-flash", {"deepseek_v4_flash", "deepseek41_flash"}, describe_frontier_moe},
        {"deepseek (refused)", {"deepseek2", "deepseek3", "deepseek4", "deepseek41", "deepseek_v4"}, describe_deepseek_refused},
        {"dflash (draft)", {"dflash", "dflash2", "dfly", "dfly2", "dspark"}, describe_draft_refused},
    };
    return all;
}

const Blueprint* find_by_name(const std::string& name) {
    for (const auto& b : blueprints())
        if (name == b.name) return &b;
    return nullptr;
}

const Blueprint* find_for(const GgufFile& f) {
    const std::string a = f.architecture();
    for (const auto& b : blueprints())
        if (std::find(b.archs.begin(), b.archs.end(), a) != b.archs.end()) return &b;
    return nullptr;
}

bool describe(const GgufFile& f, Description& out, std::string* err, const Blueprint* bp) {
    out = Description{};
    if (!bp) bp = find_for(f);
    if (!bp) { if (err) *err = "no blueprint for architecture '" + f.architecture() + "'"; return false; }
    out.blueprint = bp->name;
    f.get_str("tokenizer.ggml.pre", out.tokenizer_pre);
    if (!bp->describe(f, out, err)) return false;
    if (err) err->clear();
    return true;
}

TensorCheck check_tensors(const GgufFile& f, const Description& d) {
    TensorCheck c;
    std::set<std::string> known;
    std::vector<std::string> missing, shape_errors, unexpected;
    // Reserve room for every category even when an earlier one has many failures.
    auto dims = [](const auto& shape) {
        std::string result = "[";
        for (size_t i = 0; i < shape.size(); ++i)
            result += (i ? "," : "") + std::to_string(shape[i]);
        return result + "]";
    };
    auto expected = [&](const TensorSpec& s) {
        std::string result;
        const size_t limit = std::min<size_t>(s.shapes.size(), 8);
        for (size_t i = 0; i < limit; ++i) result += (i ? " or " : "") + dims(s.shapes[i]);
        if (s.shapes.size() > limit) result += " or ...";
        return result.empty() ? std::string("<no alternatives>") : result;
    };
    auto actual = [&](const GgufTensorInfo& t) {
        std::vector<uint64_t> shape(t.ne, t.ne + t.n_dims);
        return dims(shape);
    };
    for (const auto& s : d.tensors) {
        ++c.checked;
        known.insert(s.name);
        const GgufTensorInfo* t = f.tensor(s.name);
        if (!t) {
            if (s.required) {
                ++c.missing_required;
                if (missing.size() < 11)
                    missing.push_back("missing " + s.name + " expected " + expected(s) + " actual <absent>");
            }
            else ++c.missing_optional;
            continue;
        }
        ++c.present;
        bool match = false;
        for (const auto& shape : s.shapes) {
            if (shape.size() != t->n_dims) continue;
            bool all = true;
            for (size_t i = 0; i < shape.size(); ++i) all = all && (shape[i] == 0 || shape[i] == t->ne[i]);
            match = match || all;
        }
        if (!match) {
            ++c.bad_shape;
            if (shape_errors.size() < 11)
                shape_errors.push_back("shape " + s.name + " expected " + expected(s) + " actual " + actual(*t));
        }
    }
    for (const auto& t : f.tensors())
        if (!known.count(t.name)) {
            ++c.unexpected;
            if (unexpected.size() < 10)
                unexpected.push_back("unexpected " + t.name + " expected <absent> actual " + actual(t));
        }
    c.problems.insert(c.problems.end(), missing.begin(), missing.end());
    c.problems.insert(c.problems.end(), shape_errors.begin(), shape_errors.end());
    c.problems.insert(c.problems.end(), unexpected.begin(), unexpected.end());
    return c;
}

bool lower(const Description& d, ops::ModelDesc& m, std::vector<std::string>& notes, std::string* err) {
    m = ops::ModelDesc{};
    notes.clear();
    const Dims& D = d.dims;
    m.arch = d.arch;
    m.d_model = D.d_model;
    m.vocab = D.vocab;
    m.dense_ff = D.dense_ff;
    const bool has_gqa = d.count(Mixer::Gqa) > 0, has_swa = d.count(Mixer::Swa) > 0, has_mla = d.count(Mixer::Mla) > 0;
    if (has_gqa) m.attn = {D.n_q_heads, D.n_kv_heads, D.head_dim};
    else if (has_swa) m.attn = {D.n_q_heads, D.swa_kv_heads, D.swa_head_dim};
    else if (has_mla) m.attn = {D.n_q_heads, 1, D.kv_lora + D.qk_rope};  // latent KV: sequence-sharded by HEAD's sharder
    if (has_swa) notes.push_back("SWA layers lowered to GQA: plan their steps with ctx_tokens <= " + std::to_string(D.swa_window));
    if (has_mla && (has_swa || has_gqa))
        notes.push_back("MLA layers share the planner's single attention geometry (" + std::to_string(m.attn.n_kv_heads) +
                        " KV heads x " + std::to_string(m.attn.head_dim) + "); their latent KV (" +
                        std::to_string(D.kv_lora + D.qk_rope) + " per token) is not modelled");
    if (has_mla && !has_swa && !has_gqa) notes.push_back("MLA lowered to single-KV attention (absorbed form)");
    m.gdn = {D.gdn_k_groups, D.gdn_v_heads, D.gdn_k_dim, D.gdn_v_dim, D.conv_kernel};
    m.moe = {D.n_experts, D.top_k, D.expert_ff, D.shared_ff, ops::ExpertShard::SplitFf};
    for (size_t L = 0; L < d.mixer.size(); ++L) {
        // KDA is a delta-rule recurrence with the GDN state geometry (Dims::gdn_*): planned as GDN
        const bool recurrent = d.mixer[L] == Mixer::Gdn || d.mixer[L] == Mixer::Kda;
        m.mixer.push_back(recurrent ? ops::MixerKind::Gdn : ops::MixerKind::Gqa);
        m.ffn.push_back(d.ffn[L] == Ffn::Dense ? ops::FfnKind::Dense : ops::FfnKind::Moe);
    }
    m.attn_q_heads = d.q_heads;
    if (!d.q_heads.empty())
        notes.push_back("per-layer query heads carried in ModelDesc::attn_q_heads; the step planner sizes every layer "
                        "at the largest (" + std::to_string(D.n_q_heads) + ")");
    if (d.count(Mixer::Kda))
        notes.push_back("KDA layers planned as GDN (same [heads, dv, dk] state); their per-key-channel decay is not "
                        "modelled by the step planner");
    if (D.expert_groups > 1)
        notes.push_back("group-limited routing (" + std::to_string(D.expert_groups_used) + " of " +
                        std::to_string(D.expert_groups) + " groups) is not modelled by the step planner");
    if (d.count(Ffn::LatentMoe))
        notes.push_back("LatentMoE lowered to MoE: the step planner treats experts as " + std::to_string(D.d_model) +
                        "-wide, they are " + std::to_string(D.latent) + "-wide behind ffn_routed_down/up; the format "
                        "gate prices the real tensors");
    if (D.hc_streams)
        notes.push_back(std::to_string(D.hc_streams) + "-stream hyper-connections are not modelled by the step planner");
    if (std::find(d.sparse_indexer.begin(), d.sparse_indexer.end(), true) != d.sparse_indexer.end())
        notes.push_back("sparse top-" + std::to_string(D.idx_top_k) + " indexer layers planned as dense attention");
    if (!d.tables.empty()) notes.push_back("embedding tables (PLE / Engram) are host-resident and fetched by row, not planned");
    return ops::validate_model_desc(m, err);
}

bool table_desc(const GgufFile& f, const TableSpec& t, int fd, prefetch::TableDesc& out, std::string* err) {
    const GgufTensorInfo* ti = f.tensor(t.tensor);
    if (!ti || ti->n_dims != 2) { if (err) *err = "table tensor " + t.tensor + " missing or not 2D"; return false; }
    out = prefetch::TableDesc{};
    if (ti->type == 1) out.fmt = prefetch::RowFormat::F16;        // GGML_TYPE_F16
    else if (ti->type == 2) out.fmt = prefetch::RowFormat::Q4;    // GGML_TYPE_Q4_0
    else { if (err) *err = "table " + t.tensor + ": only F16 and Q4_0 rows can be prefetched as stored"; return false; }
    out.fd = fd;
    out.row_elems = static_cast<uint32_t>(ti->ne[0]);
    out.n_rows = ti->ne[1];
    out.file_offset = f.data_offset() + ti->offset;
    if (out.row_bytes() == 0) { if (err) *err = "table " + t.tensor + ": row length invalid for its type"; return false; }
    return true;
}

bool describe_draft(const GgufFile& f, DraftDesc& out, std::string* err) {
    out = DraftDesc{};
    const auto fail = [err](const std::string& why) { if (err) *err = why; return false; };
    out.arch = f.architecture();
    if (out.arch != "dflash" && out.arch != "dflash2" && out.arch != "dfly" && out.arch != "dfly2" &&
        out.arch != "dspark")
        return fail("'" + out.arch + "' is not a known draft architecture (dflash/dflash2/dfly2/dspark)");
    const auto u = [&](const char* k, uint32_t& v) {
        uint64_t x = 0;
        if (!f.get_arch_u64(k, x) || x == 0 || x > UINT32_MAX) return false;
        v = static_cast<uint32_t>(x);
        return true;
    };
    if (!u("block_count", out.n_layers) || !u("embedding_length", out.d_model) || !u("expert_count", out.n_experts) ||
        !u("expert_used_count", out.top_k) || !u("expert_feed_forward_length", out.expert_ff) ||
        !u("block_size", out.block_size))
        return fail(out.arch + ": block_count, embedding_length, expert_count, expert_used_count, "
                               "expert_feed_forward_length and block_size are required");
    const GgufValue* t = f.find(out.arch + ".target_layers");
    if (!t || !t->is_array() || t->arr_num.empty()) return fail(out.arch + ".target_layers missing");
    for (double v : t->arr_num) out.target_layers.push_back(static_cast<uint32_t>(v));
    uint64_t conf = 0;
    out.confidence_head = f.get_u64(out.arch + ".has_confidence_head", conf) && conf != 0;
    for (const auto& ti : f.tensors()) {
        const uint64_t nb = ti.n_bytes();
        if (nb == 0) return fail(out.arch + ": tensor " + ti.name + " has no byte size for GGML type " + std::to_string(ti.type));
        out.total_bytes += nb;
        if (ti.name.find("_exps.") == std::string::npos) continue;
        if (ti.n_dims != 3 || ti.ne[2] != out.n_experts)
            return fail(out.arch + ": " + ti.name + " is not a [in, out, " + std::to_string(out.n_experts) + "] expert tensor");
        if (out.expert_bytes == 0) out.expert_type = ti.type;
        else if (ti.type != out.expert_type) return fail(out.arch + ": routed experts mix GGML types");
        out.expert_bytes += nb;
    }
    if (out.expert_bytes == 0) return fail(out.arch + ": no routed expert tensor found");
    if (err) err->clear();
    return true;
}

bool describe_table_shard(const GgufFile& f, HostTableShard& out, std::string* err) {
    out = HostTableShard{};
    const auto fail = [err](const std::string& why) { if (err) *err = why; return false; };
    if (f.tensors().size() != 1) return fail("a table shard holds exactly one tensor, this file has " + std::to_string(f.tensors().size()));
    const GgufTensorInfo& t = f.tensors().front();
    if (t.name != "per_layer_token_embd.weight" && t.name != "engram_embd.weight")
        return fail(t.name + " is not an n-gram table tensor");
    if (t.n_dims != 2) return fail(t.name + " is not 2-D");
    out.tensor = t.name;
    out.row_elems = static_cast<uint32_t>(t.ne[0]);
    out.rows = t.ne[1];
    out.type = t.type;
    out.bytes = t.n_bytes();
    if (out.bytes == 0) return fail(t.name + ": no byte size for GGML type " + std::to_string(t.type));
    out.split_no = f.split_no();
    out.split_count = f.split_count();
    for (const auto& k : f.keys())
        if (k.size() > 14 && k.compare(k.size() - 14, 14, ".engram.source") == 0) f.get_str(k, out.source);
    if (err) err->clear();
    return true;
}

} // namespace vegajet::blueprint
