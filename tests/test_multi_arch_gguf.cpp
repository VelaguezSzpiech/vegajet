// SPDX-License-Identifier: AGPL-3.0-only
// Multi-architecture GGUF header checks on synthetic files: no real model file, no GPU, nothing outside a temp file.
//   flint   core/flint_blueprint.cpp: dims, the per-layer sliding-window and no-RoPE masks (including the same masks
//           stored as the GGUF bool arrays the real header uses), the sigmoid router keys, the tensor map checked
//           against a file generated from it, the structural rejections, and the pre-tokenizer literals;
//   the four shipped blueprints (dense, qwen3moe, qwen4exp, hy_v4_flash) still bind by general.architecture through
//   the public API, describe a header on its own, and match every tensor of a file generated from that description.
#include "core/flint_blueprint.hpp"
#include "models/model_blueprints.hpp"
#include "tests/test_common.hpp"

#include <algorithm>
#include <cstdio>
#include <functional>
#include <string>
#include <vector>

using namespace vegajet;
using namespace vegajet::blueprint;

namespace {

uint32_t failures = 0;

void check(bool ok, const std::string& what, const std::string& detail = std::string()) {
    if (!ok) ++failures;
    std::printf("%s %s%s%s\n", ok ? "ok  " : "FAIL", what.c_str(), detail.empty() ? "" : " -- ", detail.c_str());
}

using Meta = std::function<void(vjtest::GgufWriter&)>;

// Metadata + one F32 tensor per spec (an "any extent" 0 becomes 4); returns the temp file path.
std::string build(const Meta& meta, const std::vector<TensorSpec>& tensors, const std::string& tag) {
    vjtest::GgufWriter w;
    meta(w);
    for (const auto& t : tensors) {
        std::vector<uint64_t> ne = t.shapes.front();
        for (auto& e : ne) if (e == 0) e = 4;
        uint64_t n = 1;
        for (uint64_t e : ne) n *= e;
        w.tensor(t.name, ne, 0, std::vector<uint8_t>(n * 4, 0));
    }
    return vjtest::write_temp(w.build(), tag);
}

const std::vector<TensorSpec> kEmbeddings = {{"token_embd.weight", {{64, 128}}, true},
                                             {"output.weight", {{64, 128}}, true}};

uint64_t fnv1a64(const std::string& s) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (unsigned char c : s) {
        h ^= c;
        h *= 0x100000001b3ull;
    }
    return h;
}

// ---- flint ------------------------------------------------------------------------------------------------
constexpr uint32_t kFlintLayers = 6;
// The RoPE gate is its own key: these two masks deliberately differ so the no-RoPE vector cannot be derived
// from the sliding-window one by accident.
const std::vector<int32_t> kFlintSwa{0, 0, 1, 1, 1, 0};
const std::vector<int32_t> kFlintRope{1, 0, 1, 1, 0, 1};
const std::vector<bool> kWantSwa{false, false, true, true, true, false};
const std::vector<bool> kWantNoRope{false, true, false, false, true, false};

struct FlintKeys {
    bool sliding = true, rope = true, gating = true;
    uint32_t key_len = 16, value_len = 16, rope_entries = kFlintLayers;
};

// Flint at tiny dims, every structural key the real header carries (2 leading dense blocks, then routed MoE).
void flint_meta(vjtest::GgufWriter& w, const FlintKeys& o = FlintKeys{}) {
    const std::string a = "flint.";
    w.kv_str("general.architecture", "flint");
    w.kv_str("tokenizer.ggml.pre", "flint");
    w.kv_u32(a + "embedding_length", 64);
    w.kv_u32(a + "block_count", kFlintLayers);
    w.kv_u32(a + "feed_forward_length", 160);
    w.kv_u32(a + "attention.head_count", 4);
    w.kv_u32(a + "attention.head_count_kv", 2);
    w.kv_u32(a + "attention.key_length", o.key_len);
    w.kv_u32(a + "attention.value_length", o.value_len);
    w.kv_u32(a + "attention.sliding_window", 128);
    if (o.sliding) w.kv_arr_i32(a + "attention.sliding_window_pattern", kFlintSwa);
    if (o.rope) {
        std::vector<int32_t> r(kFlintRope.begin(), kFlintRope.begin() + std::min<size_t>(o.rope_entries, kFlintRope.size()));
        if (o.rope_entries > r.size()) r.resize(o.rope_entries, 1);
        w.kv_arr_i32(a + "attention.rope_pattern", r);
    }
    w.kv_u32(a + "expert_count", 8);
    w.kv_u32(a + "expert_used_count", 2);
    w.kv_u32(a + "expert_feed_forward_length", 32);
    w.kv_u32(a + "expert_shared_feed_forward_length", 96);
    w.kv_u32(a + "expert_shared_count", 3);
    if (o.gating) w.kv_u32(a + "expert_gating_func", 2);  // sigmoid router, as the real file stores it
    w.kv_bool(a + "expert_weights_norm", true);
    w.kv_f32(a + "expert_weights_scale", 1.0f);
    w.kv_u32(a + "leading_dense_block_count", 2);
}

// The registry entry the header documents, so flint is bound here exactly as the registry will bind it.
bool (*const kDescribeFlint)(const GgufFile&, Description&, std::string*) =
    static_cast<bool (*)(const GgufFile&, Description&, std::string*)>(&describe_flint);
const Blueprint kFlintBinding{"flint", {"flint"}, kDescribeFlint};

void flint_header() {
    const std::string p = build([](vjtest::GgufWriter& w) { flint_meta(w); }, kEmbeddings, "multi_flint_hdr");
    GgufFile f;
    check(f.open(p), "flint: header opens", f.error());
    Description d;
    std::string err;
    check(describe(f, d, &err, &kFlintBinding), "flint: describes through the public blueprint API", err);
    check(d.blueprint == "flint" && d.arch == "flint", "flint: blueprint name and general.architecture", d.blueprint);
    check(d.tokenizer_pre == "flint", "flint: tokenizer.ggml.pre carried", d.tokenizer_pre);
    check(d.dims.n_layers == kFlintLayers && d.dims.nextn_layers == 0, "flint: 6 main layers, no MTP layer");
    check(d.dims.d_model == 64 && d.dims.vocab == 128, "flint: d_model / vocab",
          std::to_string(d.dims.d_model) + " / " + std::to_string(d.dims.vocab));
    check(d.dims.n_q_heads == 4 && d.dims.n_kv_heads == 2 && d.dims.head_dim == 16,
          "flint: 4 query heads, 2 KV heads, head_dim 16");
    check(d.dims.swa_window == 128, "flint: sliding window 128");
    check(d.dims.n_experts == 8 && d.dims.top_k == 2 && d.dims.expert_ff == 32 && d.dims.shared_ff == 96,
          "flint: 8 experts top-2, expert_ff 32, shared expert 96");
    check(d.dims.leading_dense == 2 && d.dims.dense_ff == 160, "flint: 2 leading dense blocks of 160");
    check(d.dims.expert_gating == 2 && d.dims.expert_norm == 1 && d.dims.expert_scale == 1.0f,
          "flint: sigmoid router metadata (expert_gating_func 2, weights_norm, weights_scale)");
    check(d.count(Mixer::Gqa) == kFlintLayers && d.q_heads.empty() && d.sparse_indexer.empty(),
          "flint: every layer is GQA at one head count, no sparse indexer");
    check(d.count(Ffn::Dense) == 2 && d.count(Ffn::Moe) == 4, "flint: dense lead, routed MoE after");
    check(d.sliding == kWantSwa, "flint: per-layer sliding-window mask");
    std::vector<bool> no_rope;
    check(flint_no_rope(f, no_rope, &err), "flint: flint_no_rope", err);
    check(no_rope == kWantNoRope, "flint: per-layer no-RoPE mask from attention.rope_pattern");
    check(d.no_rope == std::vector<uint8_t>(kWantNoRope.begin(), kWantNoRope.end()),
          "flint: the same mask is carried in Description::no_rope");
    check(d.dims.rope_base == 10000.0f && d.dims.rope_dims == 0 && d.dims.rope_scaling_type.empty(),
          "flint: RoPE metadata defaults with no rope.* scaling keys");
    check(d.tables.empty() && d.table_layers.empty() && d.engram.token_map.empty(),
          "flint: no host-resident n-gram table");
    for (const auto& n : d.notes) std::printf("   note: %s\n", n.c_str());
    std::remove(p.c_str());
}

void flint_map() {
    const std::string p1 = build([](vjtest::GgufWriter& w) { flint_meta(w); }, kEmbeddings, "multi_flint_pre");
    GgufFile f1;
    check(f1.open(p1), "flint: descriptor pass opens", f1.error());
    Description d;
    std::string err;
    check(describe(f1, d, &err, &kFlintBinding), "flint: descriptor pass describes", err);
    std::remove(p1.c_str());

    const std::string p2 = build([](vjtest::GgufWriter& w) { flint_meta(w); }, d.tensors, "multi_flint_map");
    GgufFile f2;
    check(f2.open(p2), "flint: tensor-map file opens", f2.error());
    Description d2;
    check(describe(f2, d2, &err, &kFlintBinding), "flint: tensor-map file describes", err);
    const TensorCheck c = check_tensors(f2, d2);
    check(c.ok() && c.unexpected == 0 && c.missing_optional == 0 && c.present == c.checked,
          "flint: every tensor the map names has the claimed shape",
          std::to_string(c.present) + " present, " + std::to_string(c.missing_required) + " missing, " +
              std::to_string(c.bad_shape) + " misshapen, " + std::to_string(c.unexpected) + " unexpected");
    for (const auto& problem : c.problems) std::printf("   problem: %s\n", problem.c_str());

    const GgufTensorInfo* q = f2.tensor("blk.2.attn_q.weight");
    check(q && q->n_dims == 2 && q->ne[0] == 64 && q->ne[1] == 64, "flint: attn_q is [d, n_q_heads x head_dim]");
    const GgufTensorInfo* k = f2.tensor("blk.2.attn_k.weight");
    check(k && k->ne[0] == 64 && k->ne[1] == 32, "flint: attn_k is [d, n_kv_heads x head_dim]");
    const GgufTensorInfo* sink = f2.tensor("blk.2.attn_sinks.weight");
    check(sink && sink->n_dims == 1 && sink->ne[0] == 4, "flint: attention sinks are [n_q_heads]");
    const GgufTensorInfo* down = f2.tensor("blk.2.ffn_down_exps.weight");
    check(down && down->n_dims == 3 && down->ne[0] == 32 && down->ne[1] == 64 && down->ne[2] == 8,
          "flint: routed experts are [expert_ff, d, n_experts]");
    const GgufTensorInfo* shexp = f2.tensor("blk.2.ffn_gate_shexp.weight");
    check(shexp && shexp->ne[0] == 64 && shexp->ne[1] == 96,
          "flint: the shared expert is expert_shared_feed_forward_length wide");
    check(f2.tensor("blk.0.ffn_gate.weight") && !f2.tensor("blk.0.ffn_gate_exps.weight") &&
              !f2.tensor("blk.2.ffn_gate.weight"),
          "flint: the lead layers are dense, the rest routed");

    ops::ModelDesc m;
    std::vector<std::string> notes;
    check(lower(d2, m, notes, &err), "flint: lowers to ModelDesc", err);
    check(m.attn.n_q_heads == 4 && m.attn.n_kv_heads == 2 && m.attn.head_dim == 16 && m.moe.n_experts == 8 &&
              m.n_layers() == kFlintLayers,
          "flint: lowered attention geometry, expert count and layer count");
    for (const auto& n : notes) std::printf("   lowering note: %s\n", n.c_str());
    std::remove(p2.c_str());
}

// GgufWriter writes int32 arrays only; the real flint header stores attention.sliding_window_pattern and
// attention.rope_pattern as GGUF bool arrays (element type 7), which the reader keeps as numbers only on its exact
// int64 path. This emitter reproduces that encoding, so a regression to the retained numeric form (all zeros) shows.
struct Bytes {
    std::vector<uint8_t> kv;
    uint64_t n_kv = 0;
    void put(const void* p, size_t n) {
        kv.insert(kv.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
    }
    void u32(uint32_t v) { put(&v, 4); }
    void u64(uint64_t v) { put(&v, 8); }
    void str(const std::string& s) { u64(s.size()); put(s.data(), s.size()); }
    void head(const std::string& k, uint32_t type) { str(k); u32(type); ++n_kv; }
    void kv_u32(const std::string& k, uint32_t v) { head(k, 4); u32(v); }
    void kv_str(const std::string& k, const std::string& v) { head(k, 8); str(v); }
    void kv_arr_bool(const std::string& k, const std::vector<bool>& v) {
        head(k, 9); u32(7); u64(v.size());
        for (bool x : v) { uint8_t b = x ? 1 : 0; put(&b, 1); }
    }
};

std::string flint_bool_mask_file() {
    const std::string a = "flint.";
    Bytes w;
    w.kv_str("general.architecture", "flint");
    w.kv_arr_bool(a + "attention.sliding_window_pattern", kWantSwa);
    w.kv_arr_bool(a + "attention.rope_pattern", {true, false, true, true, false, true});
    w.kv_u32(a + "embedding_length", 64);
    w.kv_u32(a + "block_count", kFlintLayers);
    w.kv_u32(a + "feed_forward_length", 160);
    w.kv_u32(a + "attention.head_count", 4);
    w.kv_u32(a + "attention.head_count_kv", 2);
    w.kv_u32(a + "attention.key_length", 16);
    w.kv_u32(a + "attention.value_length", 16);
    w.kv_u32(a + "attention.sliding_window", 128);
    w.kv_u32(a + "expert_count", 8);
    w.kv_u32(a + "expert_used_count", 2);
    w.kv_u32(a + "expert_feed_forward_length", 32);
    w.kv_u32(a + "expert_shared_feed_forward_length", 96);
    w.kv_u32(a + "expert_gating_func", 2);
    w.kv_u32(a + "expert_weights_norm", 1);
    w.kv_u32(a + "leading_dense_block_count", 2);

    std::vector<uint8_t> out;
    const auto push = [&out](const void* p, size_t n) {
        out.insert(out.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
    };
    const auto u32 = [&push](uint32_t v) { push(&v, 4); };
    const auto u64 = [&push](uint64_t v) { push(&v, 8); };
    push("GGUF", 4);
    u32(3);
    u64(2);  // token_embd + output, one F32 [64, 128] row block each
    u64(w.n_kv);
    out.insert(out.end(), w.kv.begin(), w.kv.end());
    const uint64_t row_bytes = 64ull * 128ull * 4ull;
    size_t index = 0;
    for (const char* name : {"token_embd.weight", "output.weight"}) {
        const std::string n = name;
        const uint64_t off = row_bytes * index++;
        u64(n.size());
        push(n.data(), n.size());
        u32(2);  // n_dims
        u64(64);
        u64(128);
        u32(0);  // GGML_TYPE_F32
        u64(off);
    }
    while (out.size() % 32) out.push_back(0);
    out.resize(out.size() + 2 * row_bytes, 0);
    return vjtest::write_temp(out, "multi_flint_bool");
}

void flint_bool_masks() {
    const std::string p = flint_bool_mask_file();
    GgufFile f;
    check(f.open(p), "flint: header with GGUF bool-array masks opens", f.error());
    Description d;
    std::string err;
    check(describe(f, d, &err, &kFlintBinding), "flint: describes from bool-array masks", err);
    check(d.sliding == kWantSwa, "flint: sliding mask read from a bool array");
    check(d.no_rope == std::vector<uint8_t>(kWantNoRope.begin(), kWantNoRope.end()),
          "flint: Description::no_rope read from a bool array");
    std::vector<bool> no_rope;
    check(flint_no_rope(f, no_rope, &err) && no_rope == kWantNoRope, "flint: no-RoPE mask read from a bool array");
    std::remove(p.c_str());
}

void flint_rejects() {
    const auto rejects = [](const FlintKeys& o, const char* want, const char* tag) {
        const std::string p = build([&o](vjtest::GgufWriter& w) { flint_meta(w, o); }, kEmbeddings, tag);
        GgufFile f;
        if (!f.open(p)) return false;
        Description d;
        std::string err;
        const bool ok = describe(f, d, &err, &kFlintBinding);
        std::remove(p.c_str());
        return !ok && err.find(want) != std::string::npos;
    };
    {
        FlintKeys o;
        o.sliding = false;
        check(rejects(o, "sliding_window_pattern", "multi_flint_noswa"),
              "flint: a header without attention.sliding_window_pattern is refused");
    }
    {
        FlintKeys o;
        o.rope_entries = kFlintLayers - 1;
        check(rejects(o, "rope_pattern", "multi_flint_shortrope"),
              "flint: a short attention.rope_pattern is refused");
    }
    {
        FlintKeys o;
        o.value_len = 8;
        check(rejects(o, "must agree", "multi_flint_hd"), "flint: key_length and value_length must agree");
    }
    {
        FlintKeys o;
        o.gating = false;
        check(rejects(o, "expert_gating_func", "multi_flint_nogate"),
              "flint: a header without expert_gating_func is refused");
    }
}

void flint_pretokenizer() {
    // Byte-exact copies of llama.cpp LLAMA_VOCAB_PRE_TYPE_FLINT (src/llama-vocab.cpp): FNV-1a 64 of each literal
    // as the BPE splitter receives it. A re-typed literal changes the hash.
    const uint64_t want[kFlintPreTokenizerCount] = {16224246136869591321ull, 9880768426235783801ull,
                                                    7079689941522736024ull};
    check(kFlintPreTokenizerCount == 3, "flint: three pre-tokenizer expressions");
    for (uint32_t i = 0; i < kFlintPreTokenizerCount; ++i) {
        const std::string expr = kFlintPreTokenizer[i];
        check(fnv1a64(expr) == want[i], "flint: pre-tokenizer literal " + std::to_string(i) + " is llama.cpp's",
              std::to_string(expr.size()) + " chars");
    }
}

// ---- the shipped blueprints ---------------------------------------------------------------------------------
void arch_common(vjtest::GgufWriter& w, const char* arch, uint32_t blocks) {
    w.kv_str("general.architecture", arch);
    w.kv_u32(std::string(arch) + ".embedding_length", 64);
    w.kv_u32(std::string(arch) + ".block_count", blocks);
    w.kv_u32(std::string(arch) + ".attention.head_count", 4);
}

void dense_meta(vjtest::GgufWriter& w) {
    const std::string a = "qwen3.";
    arch_common(w, "qwen3", 6);
    w.kv_u32(a + "attention.head_count_kv", 2);
    w.kv_u32(a + "attention.key_length", 16);
    w.kv_u32(a + "feed_forward_length", 160);
}

void qwen3moe_meta(vjtest::GgufWriter& w) {
    const std::string a = "qwen3moe.";
    arch_common(w, "qwen3moe", 2);
    w.kv_u32(a + "attention.head_count_kv", 2);
    w.kv_u32(a + "attention.key_length", 16);
    w.kv_u32(a + "expert_count", 8);
    w.kv_u32(a + "expert_used_count", 2);
    w.kv_u32(a + "expert_feed_forward_length", 32);
}

void qwen4exp_meta(vjtest::GgufWriter& w) {
    const std::string a = "qwen4exp.";
    w.kv_str("general.architecture", "qwen4exp");
    w.kv_str("tokenizer.ggml.pre", "qwen35");
    w.kv_u32(a + "embedding_length", 64);
    w.kv_u32(a + "block_count", 4);
    w.kv_u32(a + "attention.head_count", 4);
    w.kv_u32(a + "attention.head_count_kv", 2);
    w.kv_u32(a + "attention.key_length", 16);
    w.kv_u32(a + "ssm.group_count", 2);
    w.kv_u32(a + "ssm.time_step_rank", 4);
    w.kv_u32(a + "ssm.state_size", 16);
    w.kv_u32(a + "ssm.inner_size", 64);
    w.kv_u32(a + "ssm.conv_kernel", 4);
    w.kv_u32(a + "full_attention_interval", 4);
    w.kv_u32(a + "expert_count", 8);
    w.kv_u32(a + "expert_used_count", 2);
    w.kv_u32(a + "expert_feed_forward_length", 32);
    w.kv_u32(a + "expert_shared_feed_forward_length", 32);
    w.kv_u32(a + "hyper_connection.count", 4);
    w.kv_u32(a + "hyper_connection.low_rank", 16);
    w.kv_u32(a + "attention.indexer.head_count", 2);
    w.kv_u32(a + "attention.indexer.key_length", 16);
    w.kv_u32(a + "attention.indexer.top_k", 64);
    w.kv_arr_i32(a + "ple.layers", {1});
    w.kv_u32(a + "ple.ngram_size", 3);
    w.kv_u32(a + "ple.heads_per_ngram", 2);
    w.kv_u32(a + "ple.conv_kernel", 4);
    w.kv_u32(a + "embedding_length_per_layer_input", 8);
    w.kv_arr_i32(a + "ple.head_vocab_sizes", {10, 11, 12, 13});
}

void hy4_meta(vjtest::GgufWriter& w) {
    const std::string a = "hy_v4_flash.";
    w.kv_str("general.architecture", "hy_v4_flash");
    w.kv_str("tokenizer.ggml.pre", "hy_v4");
    w.kv_u32(a + "embedding_length", 64);
    w.kv_u32(a + "block_count", 4);
    w.kv_arr_i32(a + "attention.head_count", {4, 4, 8, 8});
    w.kv_u32(a + "attention.head_count_kv", 1);
    w.kv_u32(a + "attention.q_lora_rank", 32);
    w.kv_u32(a + "attention.kv_lora_rank", 16);
    w.kv_u32(a + "rope.dimension_count", 8);
    w.kv_u32(a + "attention.key_length_mla", 24);
    w.kv_u32(a + "attention.value_length_mla", 16);
    w.kv_u32(a + "attention.sliding_window", 128);
    w.kv_arr_i32(a + "attention.sliding_window_pattern", {0, 1, 1, 0});
    w.kv_arr_i32(a + "attention.indexer.types", {1, 0, 0, 1});
    w.kv_u32(a + "attention.indexer.head_count", 2);
    w.kv_u32(a + "attention.indexer.key_length", 16);
    w.kv_u32(a + "attention.indexer.top_k", 64);
    w.kv_u32(a + "attention.indexer.kpool", 4);
    w.kv_u32(a + "expert_count", 8);
    w.kv_u32(a + "expert_used_count", 2);
    w.kv_u32(a + "expert_feed_forward_length", 32);
    w.kv_u32(a + "expert_latent_length", 32);
    w.kv_u32(a + "expert_shared_count", 1);
    w.kv_u32(a + "leading_dense_block_count", 1);
    w.kv_u32(a + "feed_forward_length", 96);
    w.kv_u32(a + "hyper_connection.count", 4);
    w.kv_arr_i32(a + "ple.layers", {1, 3});
    w.kv_u32(a + "ple.ngram_size", 3);
    w.kv_u32(a + "ple.heads_per_ngram", 2);
    w.kv_u32(a + "embedding_length_per_layer_input", 8);
    w.kv_arr_i32(a + "ple.head_vocab_sizes", {10, 11, 12, 13, 20, 21, 22, 23});
}

// Pass 1: the header plus the two embedding tensors only -> the registry binds it by general.architecture and the
// blueprint describes it. Pass 2: the full tensor map from that description -> every tensor matches its spec.
Description arch_roundtrip(const Meta& meta, const char* want_blueprint, const std::string& tag, uint32_t want_layers,
                           Mixer want_first, uint32_t want_q_heads, uint32_t want_kv_heads, uint32_t want_dense,
                           uint32_t want_experts) {
    const std::string p1 = build(meta, kEmbeddings, tag + "_hdr");
    GgufFile f1;
    check(f1.open(p1), tag + ": header opens", f1.error());
    check(find_for(f1) == find_by_name(want_blueprint), tag + ": binds to its blueprint by general.architecture");
    Description d;
    std::string err;
    check(describe(f1, d, &err), tag + ": describes the header alone", err);
    check(d.blueprint == want_blueprint && d.dims.n_layers == want_layers, tag + ": blueprint and layer count",
          d.blueprint);
    check(d.mixer.size() == want_layers && d.mixer[0] == want_first && d.dims.n_q_heads == want_q_heads &&
              d.dims.n_kv_heads == want_kv_heads,
          tag + ": first mixer kind and attention heads");
    check(d.count(Ffn::Dense) == want_dense && d.count(Ffn::Moe) + d.count(Ffn::LatentMoe) == want_experts,
          tag + ": dense / expert layer split");
    std::remove(p1.c_str());
    const std::string p2 = build(meta, d.tensors, tag);
    GgufFile f2;
    check(f2.open(p2), tag + ": tensor-map file opens", f2.error());
    Description d2;
    check(describe(f2, d2, &err), tag + ": tensor-map file describes", err);
    const TensorCheck c = check_tensors(f2, d2);
    check(c.ok() && c.unexpected == 0 && c.missing_optional == 0 && c.present == c.checked,
          tag + ": every tensor of the generated file matches the map",
          std::to_string(c.present) + " present, " + std::to_string(c.missing_required) + " missing, " +
              std::to_string(c.bad_shape) + " misshapen, " + std::to_string(c.unexpected) + " unexpected" +
              (c.problems.empty() ? "" : "; first: " + c.problems.front()));
    std::remove(p2.c_str());
    return d2;
}

void shipped_archs() {
    {
        const Description d = arch_roundtrip(dense_meta, "qwen3.8-27b", "multi_dense", 6, Mixer::Gqa, 4, 2, 6, 0);
        check(d.dims.head_dim == 16 && d.dims.dense_ff == 160 && d.tables.empty(),
              "dense: head_dim 16, ff 160, no host table");
    }
    {
        const Description d = arch_roundtrip(qwen3moe_meta, "qwen3-moe", "multi_q3moe", 2, Mixer::Gqa, 4, 2, 0, 2);
        check(d.dims.n_experts == 8 && d.dims.top_k == 2 && d.dims.expert_ff == 32, "qwen3moe: 8 experts top-2");
    }
    {
        const Description d = arch_roundtrip(qwen4exp_meta, "qwen4exp", "multi_q4exp", 4, Mixer::Gdn, 4, 2, 0, 4);
        check(d.count(Mixer::Gdn) == 3 && d.mixer[3] == Mixer::Gqa && d.sparse_indexer == std::vector<bool>({false, false, false, true}),
              "qwen4exp: GDN 3:1 with the QSA indexer on the attention layer");
        check(d.dims.hc_streams == 4 && d.tables.size() == 1 && d.tables[0].rows == 46 &&
                  d.table_layers == std::vector<uint32_t>({1}),
              "qwen4exp: 4-stream hyper-connections and the single n-gram table");
    }
    {
        const Description d = arch_roundtrip(hy4_meta, "hy4-flash", "multi_hy4", 4, Mixer::Mla, 8, 1, 1, 3);
        check(d.q_heads == std::vector<uint32_t>({4, 4, 8, 8}) && d.dims.n_q_heads == 8 && d.dims.qk_nope == 16,
              "hy_v4_flash: per-layer query heads, MLA nope = key_length_mla - rope");
        check(d.sliding == std::vector<bool>({false, true, true, false}) && d.dims.latent == 32 &&
                  d.dims.leading_dense == 1,
              "hy_v4_flash: sliding-window mask, latent width, leading dense block");
    }
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    flint_header();
    flint_map();
    flint_bool_masks();
    flint_rejects();
    flint_pretokenizer();
    shipped_archs();
    std::printf("test_multi_arch_gguf: %u failure(s)\n", failures);
    if (!failures) std::printf("PASS\n");
    return failures ? 1 : 0;
}
