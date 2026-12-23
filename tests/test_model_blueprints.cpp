// SPDX-License-Identifier: AGPL-3.0-only
// models/model_blueprints on synthetic GGUF files (tiny dims; no real model files): metadata -> layer pattern for
// qwen3.8-flash-next (GDN/GQA 3:1, MoE + shared, PLE), hy4-flash (hy_v4_flash: MLA with per-head k_b / v_b, per-layer
// heads, sliding window, indexer, LatentMoE, Engram), qwen4exp (GDN + QSA, HC, n-gram table), qwen3moe and
// qwen3.8-27b (dense GQA); full tensor maps checked against files generated from them,
// mutations caught (missing / reshaped / unexpected tensors), missing structural keys rejected, lowering to HEAD's
// ModelDesc + build_step_plan on 1 and 3 GPUs, and PLE / Engram rows streamed out of the GGUF by the prefetcher.
#include "models/model_blueprints.hpp"
#include "core/universal_executor.hpp"
#include "tests/test_common.hpp"

#include <csignal>
#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <functional>

using namespace vegajet;
using namespace vegajet::blueprint;

namespace {

// Every fixture lands in $TMPDIR (the harness points it at the isolated build area); tests/test_common.hpp's own
// write_temp is a shared helper with a fixed system-temp prefix, so this test never calls it.
std::string scratch_write(const std::vector<uint8_t>& bytes, const std::string& tag) {
    const char* dir = std::getenv("TMPDIR");
    VJ_CHECK(dir != nullptr && dir[0] == '/');
    const std::string path = std::string(dir) + "/vj_bp_" + tag + "_" + std::to_string(getpid()) + ".bin";
    FILE* f = std::fopen(path.c_str(), "wb");
    VJ_CHECK(f != nullptr);
    VJ_CHECK(bytes.empty() || std::fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
    std::fclose(f);
    return path;
}

uint8_t pat(const std::string& name, size_t i) { return static_cast<uint8_t>((name.size() * 131 + i * 7) & 0xFF); }

using Meta = std::function<void(vjtest::GgufWriter&)>;

// Writes metadata + the given tensors (zeros, except table tensors which get a recognizable pattern).
std::string write(const Meta& meta, const std::vector<TensorSpec>& tensors, const std::string& tag,
                  const std::function<bool(const std::string&)>& skip = nullptr,
                  const std::function<void(std::string&, std::vector<uint64_t>&)>& mutate = nullptr) {
    vjtest::GgufWriter w;
    meta(w);
    for (const auto& t : tensors) {
        if (skip && skip(t.name)) continue;
        std::string name = t.name;
        std::vector<uint64_t> ne = t.shapes.front();
        for (auto& e : ne) if (e == 0) e = 5;  // "any extent" in the map: any concrete value will do
        if (mutate) mutate(name, ne);
        uint64_t n = 1;
        for (auto e : ne) n *= e;
        uint32_t type = 0;
        std::vector<uint8_t> data;
        if (name == "engram_embd.weight") {  // Q4_0 rows
            type = 2;
            data.resize(n / 32 * 18);
        } else if (name == "per_layer_token_embd.weight") {  // F16 rows
            type = 1;
            data.resize(n * 2);
        } else {
            data.resize(n * 4);
        }
        if (type) for (size_t i = 0; i < data.size(); ++i) data[i] = pat(name, i);
        w.tensor(name, ne, type, data);
    }
    return scratch_write(w.build(), tag);
}

// Pass 1: metadata + embeddings only -> describe; pass 2: the full tensor map from that description.
Description roundtrip(const Meta& meta, const std::string& tag, std::string& path) {
    const std::vector<TensorSpec> embed = {{"token_embd.weight", {{64, 128}}, true}, {"output.weight", {{64, 128}}, true}};
    const std::string p1 = write(meta, embed, tag + "_meta");
    GgufFile f1;
    VJ_CHECK(f1.open(p1));
    Description d;
    std::string err;
    VJ_CHECK(describe(f1, d, &err));
    std::remove(p1.c_str());
    path = write(meta, d.tensors, tag);
    GgufFile f2;
    VJ_CHECK(f2.open(path));
    Description d2;
    VJ_CHECK(describe(f2, d2, &err));
    const TensorCheck c = check_tensors(f2, d2);
    if (!c.ok() || c.unexpected) for (const auto& p : c.problems) std::printf("    %s\n", p.c_str());
    VJ_CHECK(c.ok() && c.unexpected == 0 && c.missing_optional == 0 && c.present == c.checked);
    return d2;
}

void common_meta(vjtest::GgufWriter& w, const char* arch, uint32_t blocks) {
    w.kv_str("general.architecture", arch);
    w.kv_u32(std::string(arch) + ".embedding_length", 64);
    w.kv_u32(std::string(arch) + ".block_count", blocks);
    w.kv_u32(std::string(arch) + ".attention.head_count", 4);
}

void flash_next_meta(vjtest::GgufWriter& w, bool pattern) {
    const std::string a = "qwen3next.";
    common_meta(w, "qwen3next", 9);  // 8 main layers + 1 MTP layer
    w.kv_u32(a + "nextn_predict_layers", 1);
    w.kv_u32(a + "attention.head_count_kv", 2);
    w.kv_u32(a + "attention.key_length", 16);
    w.kv_u32(a + "ssm.group_count", 2);
    w.kv_u32(a + "ssm.time_step_rank", 4);
    w.kv_u32(a + "ssm.state_size", 16);
    w.kv_u32(a + "ssm.inner_size", 64);
    w.kv_u32(a + "ssm.conv_kernel", 4);
    if (pattern) w.kv_u32(a + "full_attention_interval", 4);
    w.kv_u32(a + "expert_count", 16);
    w.kv_u32(a + "expert_used_count", 4);
    w.kv_u32(a + "expert_feed_forward_length", 32);
    w.kv_u32(a + "expert_shared_feed_forward_length", 32);
    w.kv_u32(a + "embedding_length_per_layer_input", 8);
}

// hy_v4_flash at tiny dims, every key the real HY4-Flash header carries for structure.
void hy4_meta(vjtest::GgufWriter& w, bool pattern, bool sizes = true) {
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
    w.kv_f32(a + "rope.freq_base", 10000000.0f);      // the base the full-attention layers rotate with
    w.kv_f32(a + "rope.freq_base_swa", 10000.0f);     // the sliding-window layers: Dims carries one base
    w.kv_u32(a + "attention.key_length_mla", 24);  // nope 16 + rope 8
    w.kv_u32(a + "attention.value_length_mla", 16);
    w.kv_u32(a + "attention.sliding_window", 128);
    if (pattern) w.kv_arr_i32(a + "attention.sliding_window_pattern", {0, 1, 1, 0});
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
    if (sizes) w.kv_arr_i32(a + "ple.head_vocab_sizes", {10, 11, 12, 13, 20, 21, 22, 23});  // per layer: 4 x 2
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
    w.kv_arr_i32(a + "ple.head_vocab_sizes", {10, 11, 12, 13});  // shared by every injecting layer
    w.kv_arr_i32(a + "rope.dimension_sections", {11, 11, 10, 0});  // the real file's mRoPE sections
}

void qwen3moe_meta(vjtest::GgufWriter& w) {
    const std::string a = "qwen3moe.";
    common_meta(w, "qwen3moe", 2);
    w.kv_u32(a + "attention.head_count_kv", 2);
    w.kv_u32(a + "attention.key_length", 16);
    w.kv_u32(a + "expert_count", 8);
    w.kv_u32(a + "expert_used_count", 2);
    w.kv_u32(a + "expert_feed_forward_length", 32);
}

void dense_meta(vjtest::GgufWriter& w) {
    const std::string a = "qwen3.";
    common_meta(w, "qwen3", 6);
    w.kv_u32(a + "attention.head_count_kv", 2);
    w.kv_u32(a + "attention.key_length", 16);
    w.kv_u32(a + "feed_forward_length", 160);
}

// The same dense model with the full RoPE scaling metadata llama.cpp reads (no shipped fixture carries rope.scaling.*,
// so every one of those keys is exercised here): 8 of the 16 key dims rotate, over an 8192-token train context.
void dense_rope_meta(vjtest::GgufWriter& w) {
    dense_meta(w);
    const std::string a = "qwen3.";
    w.kv_f32(a + "rope.freq_base", 1000000.0f);
    w.kv_f32(a + "attention.layer_norm_rms_epsilon", 1e-5f);  // read into Dims::rms_eps (default 1e-6)
    w.kv_u32(a + "rope.dimension_count", 8);
    w.kv_str(a + "rope.scaling.type", "yarn");
    w.kv_f32(a + "rope.scaling.factor", 4.0f);
    w.kv_u32(a + "rope.scaling.original_context_length", 8192);
    w.kv_f32(a + "rope.scaling.attn_factor", 1.25f);  // distinct from yarn.scaling.attn_factor
    w.kv_f32(a + "rope.scaling.yarn_beta_fast", 16.0f);
    w.kv_f32(a + "rope.scaling.yarn_beta_slow", 0.5f);
    w.kv_f32(a + "rope.scaling.yarn_ext_factor", 1.0f);
    w.kv_f32(a + "rope.scaling.yarn_attn_factor", 0.707f);
}

// The real hy_v4_flash header stores attention.sliding_window_pattern and attention.indexer.types as GGUF bool
// arrays (element type 7); layer_flags() reads masks through GgufFile::read_int_array, which expands exactly those.
// GgufWriter emits int32 arrays only and cannot be extended from here (tests/test_common.hpp is shared), so this
// fixture writes the same header through RawGguf, which can emit an array of any element type. The flag bytes go out
// as one little-endian u32 because RawGguf has no bare byte append (four layers fit in one).
std::string hy4_bool_mask_file() {
    const std::string a = "hy_v4_flash.";
    vjtest::RawGguf r(2, 0);
    r.kv_str("general.architecture", "hy_v4_flash");
    r.kv_str("tokenizer.ggml.pre", "hy_v4");
    r.kv_u32(a + "embedding_length", 64);
    r.kv_u32(a + "block_count", 4);
    r.kv_arr_scalars(a + "attention.head_count", 5, 4);  // int32 per layer: 4, 4, 8, 8
    for (uint32_t h : {4u, 4u, 8u, 8u}) r.u32(h);
    r.kv_u32(a + "attention.head_count_kv", 1);
    r.kv_u32(a + "attention.q_lora_rank", 32);
    r.kv_u32(a + "attention.kv_lora_rank", 16);
    r.kv_u32(a + "rope.dimension_count", 8);
    r.kv_u32(a + "attention.key_length_mla", 24);
    r.kv_u32(a + "attention.value_length_mla", 16);
    r.kv_u32(a + "attention.sliding_window", 128);
    r.kv_arr_scalars(a + "attention.sliding_window_pattern", 7, 4);  // GGUF bool array
    r.u32(0x00010100u);                                              // element bytes {0, 1, 1, 0}
    r.kv_arr_scalars(a + "attention.indexer.types", 7, 4);           // GGUF bool array
    r.u32(0x01000001u);                                              // element bytes {1, 0, 0, 1}
    r.kv_u32(a + "attention.indexer.head_count", 2);
    r.kv_u32(a + "attention.indexer.key_length", 16);
    r.kv_u32(a + "attention.indexer.top_k", 64);
    r.kv_u32(a + "attention.indexer.kpool", 4);
    r.kv_u32(a + "expert_count", 8);
    r.kv_u32(a + "expert_used_count", 2);
    r.kv_u32(a + "expert_feed_forward_length", 32);
    r.kv_u32(a + "expert_latent_length", 32);
    r.kv_u32(a + "expert_shared_count", 1);
    r.kv_u32(a + "leading_dense_block_count", 1);
    r.kv_u32(a + "feed_forward_length", 96);
    r.kv_u32(a + "hyper_connection.count", 4);
    r.kv_arr_scalars(a + "ple.layers", 5, 2);  // int32 per layer: the layers that read the table
    r.u32(1);
    r.u32(3);
    r.kv_u32(a + "ple.ngram_size", 3);
    r.kv_u32(a + "ple.heads_per_ngram", 2);
    r.kv_u32(a + "embedding_length_per_layer_input", 8);
    r.kv_arr_scalars(a + "ple.head_vocab_sizes", 5, 8);
    for (uint32_t n : {10u, 11u, 12u, 13u, 20u, 21u, 22u, 23u}) r.u32(n);
    const uint64_t row = 64ull * 128ull * 4ull;  // one F32 [64, 128] embedding block
    r.tensor("token_embd.weight", {64, 128}, 0, 0);
    r.tensor("output.weight", {64, 128}, 0, row);
    return scratch_write(r.build(2 * row), "bp_hy4_boolmask");
}

void plan_ok(const ops::ModelDesc& m) {
    for (uint32_t gpus : {1u, 3u}) {
        ops::TpDesc tp;
        for (uint32_t g = 0; g < gpus; ++g) { tp.bw_gbs.push_back(g == 0 && gpus == 3 ? 820.0 : 880.0); tp.n_cu.push_back(60); }
        ops::StepPlan sp;
        std::string err;
        VJ_CHECK(ops::build_step_plan(m, tp, {1, false, 4096}, sp, &err));
        VJ_CHECK(!sp.ops.empty() && (gpus == 1) == (sp.count(ops::OpKind::AllReduce) == 0));
    }
}

void stream_table(const std::string& path, const GgufFile& f, const Description& d, const char* purpose) {
    const TableSpec* t = nullptr;
    for (const auto& x : d.tables) if (x.purpose == purpose) t = &x;
    VJ_CHECK(t != nullptr);
    const int fd = ::open(path.c_str(), O_RDONLY);
    VJ_CHECK(fd >= 0);
    prefetch::TableDesc td;
    std::string err;
    VJ_CHECK(table_desc(f, *t, fd, td, &err));
    VJ_CHECK(td.n_rows == t->rows && td.row_elems == t->row_elems);
    prefetch::RowPrefetcher p(td, prefetch::PrefetchConfig{64, 16}, std::make_unique<prefetch::PreadvBackend>(2));
    VJ_CHECK(p.ok());
    const uint32_t rb = td.row_bytes();
    const uint32_t rows[] = {0, 1, 2, 3, static_cast<uint32_t>(td.n_rows - 1)};
    p.prefetch(rows, 5);
    std::vector<uint8_t> buf(rb);
    for (uint32_t r : rows) {
        VJ_CHECK(p.fetch(r, buf.data(), &err));
        for (uint32_t i = 0; i < rb; ++i) VJ_CHECK(buf[i] == pat(t->tensor, size_t(r) * rb + i));
    }
    std::vector<float> fl(td.row_elems);
    VJ_CHECK(p.fetch_f32(1, fl.data(), &err));
    ::close(fd);
}


// ======================================================================================================================
// Offline generated fixtures. Everything below writes tiny GGUF files into $TMPDIR and drives the production describe /
// check_tensors / lower / universal::open_executor paths on them. Expected values are literals worked out by hand from
// the dimensions in each fixture's metadata (d=64, vocab=128, head_dim=16, ...): none is read back from the
// blueprint's own tensor map, which is only used to *write* the passing variants.
// ======================================================================================================================
struct NT { std::string name; std::vector<uint64_t> ne; };

std::string emit(const Meta& meta, const std::vector<NT>& tensors, const std::string& tag) {
    vjtest::GgufWriter w;
    meta(w);
    for (const auto& t : tensors) {
        uint64_t n = 1;
        for (auto e : t.ne) n *= e;
        w.tensor(t.name, t.ne, 0, std::vector<uint8_t>(n * 4));
    }
    return scratch_write(w.build(), tag);
}

struct Opened {
    GgufFile f;
    Description d;
    std::string err;
    bool ok = false;
    std::string path;
};

// Opens `path` and runs describe (optionally forced to `forced`).
bool describe_file(const std::string& path, Opened& o, const char* forced = nullptr) {
    o.path = path;
    if (!o.f.open(path)) { o.err = "open failed"; return false; }
    o.ok = describe(o.f, o.d, &o.err, forced ? find_by_name(forced) : nullptr);
    return o.ok;
}

bool contains(const std::string& hay, const char* needle) { return hay.find(needle) != std::string::npos; }

std::string refusal_of(const std::string& path) {
    universal::ExecutorOptions o;
    o.artifact = path;
    std::string r;
    auto ex = universal::open_executor(o, &r);
    VJ_CHECK(ex == nullptr);
    VJ_CHECK(!r.empty());
    return r;
}

const TensorSpec* spec(const Description& d, const std::string& name) {
    for (const auto& t : d.tensors) if (t.name == name) return &t;
    return nullptr;
}
// exactly one accepted shape, equal to `shape`
bool one_shape(const Description& d, const std::string& name, const std::vector<uint64_t>& shape) {
    const TensorSpec* t = spec(d, name);
    return t && t->shapes.size() == 1 && t->shapes[0] == shape;
}
bool accepts(const Description& d, const std::string& name, const std::vector<uint64_t>& shape) {
    const TensorSpec* t = spec(d, name);
    if (!t) return false;
    for (const auto& s : t->shapes) if (s == shape) return true;
    return false;
}

// ---- qwen3moe trunk written from a hand-kept tensor list (d=64 vocab=128 heads=4 kv=2 head_dim=16 experts=8 ff=32)
void q3moe_meta_n(vjtest::GgufWriter& w, uint32_t blocks, uint32_t nextn, const char* arch = "qwen3moe") {
    const std::string a = std::string(arch) + ".";
    common_meta(w, arch, blocks);
    if (nextn) w.kv_u32(a + "nextn_predict_layers", nextn);
    w.kv_u32(a + "attention.head_count_kv", 2);
    w.kv_u32(a + "attention.key_length", 16);
    w.kv_u32(a + "expert_count", 8);
    w.kv_u32(a + "expert_used_count", 2);
    w.kv_u32(a + "expert_feed_forward_length", 32);
}

std::vector<NT> q3moe_layer(uint32_t L) {
    const std::string p = "blk." + std::to_string(L) + ".";
    return {{p + "attn_norm.weight", {64}},        {p + "ffn_norm.weight", {64}},
            {p + "attn_q.weight", {64, 64}},       {p + "attn_k.weight", {64, 32}},
            {p + "attn_v.weight", {64, 32}},       {p + "attn_output.weight", {64, 64}},
            {p + "attn_q_norm.weight", {16}},      {p + "attn_k_norm.weight", {16}},
            {p + "ffn_gate_inp.weight", {64, 8}},  {p + "ffn_gate_exps.weight", {64, 32, 8}},
            {p + "ffn_up_exps.weight", {64, 32, 8}}, {p + "ffn_down_exps.weight", {32, 64, 8}}};
}

std::vector<NT> q3moe_trunk(uint32_t layers) {
    std::vector<NT> t = {{"token_embd.weight", {64, 128}}, {"output_norm.weight", {64}}, {"output.weight", {64, 128}}};
    for (uint32_t L = 0; L < layers; ++L) for (auto& x : q3moe_layer(L)) t.push_back(x);
    return t;
}

// ---- dense qwen3 trunk (feed_forward_length 160)
std::vector<NT> dense_trunk(uint32_t layers) {
    std::vector<NT> t = {{"token_embd.weight", {64, 128}}, {"output_norm.weight", {64}}, {"output.weight", {64, 128}}};
    for (uint32_t L = 0; L < layers; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        for (auto& x : std::vector<NT>{{p + "attn_norm.weight", {64}}, {p + "ffn_norm.weight", {64}},
                                       {p + "attn_q.weight", {64, 64}}, {p + "attn_k.weight", {64, 32}},
                                       {p + "attn_v.weight", {64, 32}}, {p + "attn_output.weight", {64, 64}},
                                       {p + "attn_q_norm.weight", {16}}, {p + "attn_k_norm.weight", {16}},
                                       {p + "ffn_gate.weight", {64, 160}}, {p + "ffn_up.weight", {64, 160}},
                                       {p + "ffn_down.weight", {160, 64}}})
            t.push_back(x);
    }
    return t;
}

void dense_meta_n(vjtest::GgufWriter& w, uint32_t blocks, const char* pre = nullptr, const char* name = nullptr) {
    common_meta(w, "qwen3", blocks);
    if (pre) w.kv_str("tokenizer.ggml.pre", pre);
    if (name) w.kv_str("general.name", name);
    w.kv_u32("qwen3.attention.head_count_kv", 2);
    w.kv_u32("qwen3.attention.key_length", 16);
    w.kv_u32("qwen3.feed_forward_length", 160);
}

// ---- hy4 with per-test knobs
struct Hy4 {
    std::vector<int32_t> heads{4, 4, 8, 8}, kv{}, sliding{0, 1, 1, 0}, ple{1, 3};
    std::vector<int32_t> sizes{10, 11, 12, 13, 20, 21, 22, 23};
    uint32_t leading_dense = 1, ngram = 3, top_k = 64;
    bool dense_ff = true;
};

// hy4_meta() cannot override keys (a GGUF key must not repeat), so the knob version writes the header itself.
void hy4_header(vjtest::GgufWriter& w, const Hy4& o) {
    const std::string a = "hy_v4_flash.";
    w.kv_str("general.architecture", "hy_v4_flash");
    w.kv_str("tokenizer.ggml.pre", "hy_v4");
    w.kv_u32(a + "embedding_length", 64);
    w.kv_u32(a + "block_count", 4);
    w.kv_arr_i32(a + "attention.head_count", o.heads);
    if (o.kv.empty()) w.kv_u32(a + "attention.head_count_kv", 1);
    else w.kv_arr_i32(a + "attention.head_count_kv", o.kv);
    w.kv_u32(a + "attention.q_lora_rank", 32);
    w.kv_u32(a + "attention.kv_lora_rank", 16);
    w.kv_u32(a + "rope.dimension_count", 8);
    w.kv_u32(a + "attention.key_length_mla", 24);
    w.kv_u32(a + "attention.value_length_mla", 16);
    w.kv_u32(a + "attention.sliding_window", 128);
    w.kv_arr_i32(a + "attention.sliding_window_pattern", o.sliding);
    w.kv_arr_i32(a + "attention.indexer.types", {1, 0, 0, 1});
    w.kv_u32(a + "attention.indexer.head_count", 2);
    w.kv_u32(a + "attention.indexer.key_length", 16);
    w.kv_u32(a + "attention.indexer.top_k", o.top_k);
    w.kv_u32(a + "attention.indexer.kpool", 4);
    w.kv_u32(a + "expert_count", 8);
    w.kv_u32(a + "expert_used_count", 2);
    w.kv_u32(a + "expert_feed_forward_length", 32);
    w.kv_u32(a + "expert_latent_length", 32);
    w.kv_u32(a + "expert_shared_count", 1);
    w.kv_u32(a + "leading_dense_block_count", o.leading_dense);
    if (o.dense_ff) w.kv_u32(a + "feed_forward_length", 96);
    w.kv_u32(a + "hyper_connection.count", 4);
    w.kv_arr_i32(a + "ple.layers", o.ple);
    w.kv_u32(a + "ple.ngram_size", o.ngram);
    w.kv_u32(a + "ple.heads_per_ngram", 2);
    w.kv_u32(a + "embedding_length_per_layer_input", 8);
    w.kv_arr_i32(a + "ple.head_vocab_sizes", o.sizes);
}

std::string embeds_only(const Meta& meta, const std::string& tag) {
    return emit(meta, {{"token_embd.weight", {64, 128}}, {"output.weight", {64, 128}}}, tag);
}

void remove_all(std::initializer_list<std::string> paths) { for (const auto& p : paths) std::remove(p.c_str()); }

// ---------------------------------------------------------------------------------------------------------------------
// 1. Registry: alias table, ambiguity, near-miss labels, refusal-by-name families
void fx_registry() {
    struct Row { const char* name; std::vector<const char*> archs; };
    // Hand-kept copy of the intended registry. Order matters only for the name list.
    const std::vector<Row> want = {
        {"qwen3.8-flash-next", {"qwen3next", "qwen38next"}},
        {"qwen4exp", {"qwen4exp"}},
        {"hy4-flash", {"hy_v4_flash"}},
        {"flint", {"flint"}},
        {"ling3", {"bailingmoe3"}},
        {"qwen3.8-27b", {"qwen3", "qwen35", "qwen38"}},
        {"qwen3-moe", {"qwen3moe"}},
        {"glm5-flash", {"glm5", "glm53", "glm5-next", "glm5_moe", "glm4_moe"}},
        {"ernie5-flash", {"ernie5", "ernie55", "ernie5_5", "ernie5_moe", "ernie_moe"}},
        {"deepseek-v4-flash", {"deepseek_v4_flash", "deepseek41_flash"}},
        {"deepseek (refused)", {"deepseek2", "deepseek3", "deepseek4", "deepseek41", "deepseek_v4"}},
        {"dflash (draft)", {"dflash", "dflash2", "dfly", "dfly2", "dspark"}},
    };
    const auto& bps = blueprints();
    VJ_CHECK(bps.size() == want.size());
    std::vector<std::string> seen;
    for (size_t i = 0; i < want.size(); ++i) {
        VJ_CHECK(std::string(bps[i].name) == want[i].name);
        VJ_CHECK(bps[i].archs.size() == want[i].archs.size());
        for (size_t k = 0; k < want[i].archs.size(); ++k) VJ_CHECK(bps[i].archs[k] == want[i].archs[k]);
        VJ_CHECK(bps[i].describe != nullptr);
        for (const auto& a : bps[i].archs) seen.push_back(a);
    }
    // Ambiguity: find_for() takes the first match, so one label owned by two blueprints would be resolved silently by
    // registry order. No label may repeat, and no blueprint name may repeat.
    std::vector<std::string> sorted = seen;
    std::sort(sorted.begin(), sorted.end());
    VJ_CHECK(std::adjacent_find(sorted.begin(), sorted.end()) == sorted.end());
    std::vector<std::string> names;
    for (const auto& b : bps) names.push_back(b.name);
    std::sort(names.begin(), names.end());
    VJ_CHECK(std::adjacent_find(names.begin(), names.end()) == names.end());
    // Every alias resolves (via a real file's general.architecture) to exactly its blueprint.
    for (const auto& r : want)
        for (const char* a : r.archs) {
            const std::string p = embeds_only([a](vjtest::GgufWriter& w) { w.kv_str("general.architecture", a); }, "fx_alias");
            Opened o;
            VJ_CHECK(o.f.open(p));
            const Blueprint* b = find_for(o.f);
            VJ_CHECK(b != nullptr && std::string(b->name) == r.name && b == find_by_name(r.name));
            std::remove(p.c_str());
        }
    // Near-miss labels: case, whitespace, prefix, suffix, separators, a neighbour's name. None may resolve.
    for (const char* a : {"Qwen3", "QWEN3NEXT", "qwen3 ", " qwen3", "qwen", "qwen3moe2", "qwen3-moe", "qwen3_moe", "qwen3.8-27b",
                          "hy_v4", "hy4", "hy4-flash", "hy_v4_flash ", "Hy_V4_Flash", "flint2", "qwen4", "qwen4exp-mtp",
                          "glm", "glm5.3", "ernie", "ernie5-flash", "deepseek", "deepseek5", "dflash3", "unknownarch", "qwen3\n"}) {
        const std::string p = embeds_only([a](vjtest::GgufWriter& w) { w.kv_str("general.architecture", a); }, "fx_near");
        Opened o;
        VJ_CHECK(o.f.open(p));
        VJ_CHECK(find_for(o.f) == nullptr);
        VJ_CHECK(!describe(o.f, o.d, &o.err) && contains(o.err, "no blueprint for architecture '"));
        VJ_CHECK(o.d.mixer.empty() && o.d.tensors.empty() && o.d.blueprint.empty());
        VJ_CHECK(contains(refusal_of(p), "does not describe a supported architecture"));
        std::remove(p.c_str());
    }
    // No general.architecture at all.
    {
        const std::string p = emit([](vjtest::GgufWriter& w) { w.kv_u32("x.y", 1); }, {{"token_embd.weight", {64, 128}}, {"output.weight", {64, 128}}}, "fx_noarch");
        Opened o;
        VJ_CHECK(o.f.open(p));
        VJ_CHECK(find_for(o.f) == nullptr && !describe(o.f, o.d, &o.err) && contains(o.err, "no blueprint for architecture ''"));
        std::remove(p.c_str());
    }
    // Refused by name: deepseek base families and draft labels never reach a layout, whatever else the header says.
    for (const char* a : {"deepseek2", "deepseek3", "deepseek4", "deepseek41", "deepseek_v4"}) {
        const std::string p = emit([a](vjtest::GgufWriter& w) { q3moe_meta_n(w, 2, 0, a); }, q3moe_trunk(2), "fx_dsref");
        Opened o;
        VJ_CHECK(o.f.open(p) && !describe(o.f, o.d, &o.err));
        VJ_CHECK(contains(o.err, "DeepSeek base-model blueprint not written") && o.d.mixer.empty() && o.d.tensors.empty());
        VJ_CHECK(contains(refusal_of(p), "DeepSeek base-model blueprint not written"));
        std::remove(p.c_str());
    }
    for (const char* a : {"dflash", "dflash2", "dfly", "dfly2", "dspark"}) {
        const std::string p = emit([a](vjtest::GgufWriter& w) { q3moe_meta_n(w, 2, 0, a); }, q3moe_trunk(2), "fx_dfref");
        Opened o;
        VJ_CHECK(o.f.open(p) && !describe(o.f, o.d, &o.err));
        VJ_CHECK(contains(o.err, "draft model") && o.d.mixer.empty());
        std::remove(p.c_str());
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Misleading labels: the architecture key decides, nothing else; the tensor map and tokenizer gates then check the file
void fx_misleading_labels() {
    // (a) every other label says hy4 / MoE; general.architecture says dense qwen3. Dense wins, and the file is clean.
    {
        const std::string p = emit([](vjtest::GgufWriter& w) { dense_meta_n(w, 2, "hy_v4", "HY4-Flash-MoE-A13B"); }, dense_trunk(2), "fx_lbl_dense");
        Opened o;
        VJ_CHECK(describe_file(p, o));
        VJ_CHECK(o.d.blueprint == "qwen3.8-27b" && o.d.arch == "qwen3" && o.d.count(Mixer::Gqa) == 2 && o.d.count(Ffn::Dense) == 2);
        VJ_CHECK(o.d.count(Ffn::Moe) == 0 && o.d.count(Ffn::LatentMoe) == 0 && o.d.count(Mixer::Mla) == 0);
        VJ_CHECK(o.d.tokenizer_pre == "hy_v4");  // carried through verbatim, never used to pick the layout
        const TensorCheck c = check_tensors(o.f, o.d);
        VJ_CHECK(c.ok() && c.unexpected == 0 && c.checked == 3 + 11 * 2 && c.present == c.checked && c.missing_optional == 0);
        std::remove(p.c_str());
    }
    // (b) a qwen3moe label on a file that carries no MoE keys is refused naming the key, not guessed dense.
    {
        const std::string p = emit([](vjtest::GgufWriter& w) {
                                       common_meta(w, "qwen3moe", 2);
                                       w.kv_u32("qwen3moe.attention.head_count_kv", 2);
                                       w.kv_u32("qwen3moe.feed_forward_length", 160);
                                   }, dense_trunk(2), "fx_lbl_moe_nokeys");
        Opened o;
        VJ_CHECK(!describe_file(p, o) && contains(o.err, "qwen3moe.expert_count missing or invalid"));
        std::remove(p.c_str());
    }
    // (c) dense label, MoE tensors present: describe succeeds from metadata; the tensor map rejects exactly the strays.
    {
        std::vector<NT> t = dense_trunk(2);
        t.push_back({"blk.0.ffn_gate_inp.weight", {64, 8}});
        t.push_back({"blk.0.ffn_gate_exps.weight", {64, 32, 8}});
        t.push_back({"blk.0.ffn_up_exps.weight", {64, 32, 8}});
        t.push_back({"blk.0.ffn_down_exps.weight", {32, 64, 8}});
        const std::string p = emit([](vjtest::GgufWriter& w) { dense_meta_n(w, 2); }, t, "fx_lbl_dense_moe_tensors");
        Opened o;
        VJ_CHECK(describe_file(p, o) && o.d.count(Ffn::Dense) == 2);
        const TensorCheck c = check_tensors(o.f, o.d);
        VJ_CHECK(c.ok() && c.unexpected == 4 && c.missing_required == 0 && c.bad_shape == 0);
        const std::string r = refusal_of(p);
        VJ_CHECK(contains(r, "0 missing, 0 misshapen, 4 unexpected") && contains(r, "unexpected blk.0.ffn_gate_exps.weight") &&
                 contains(r, "qwen3.8-27b tensor map"));
        std::remove(p.c_str());
    }
    // (d) a MoE label with a dense file's tensors: every MoE tensor reported missing, dense ones reported unexpected.
    {
        const std::string p = emit([](vjtest::GgufWriter& w) { q3moe_meta_n(w, 2, 0); }, dense_trunk(2), "fx_lbl_moe_dense_tensors");
        Opened o;
        VJ_CHECK(describe_file(p, o) && o.d.count(Ffn::Moe) == 2 && o.d.blueprint == "qwen3-moe");
        const TensorCheck c = check_tensors(o.f, o.d);
        VJ_CHECK(c.missing_required == 2 * 4 && c.unexpected == 2 * 3 && c.bad_shape == 0 && !c.ok());
        const std::string r = refusal_of(p);
        VJ_CHECK(contains(r, "8 missing, 0 misshapen, 6 unexpected") && contains(r, "missing blk.0.ffn_gate_inp.weight"));
        std::remove(p.c_str());
    }
    // (e) forcing a blueprint by name over a file of another family is refused by that blueprint's own structural keys.
    {
        const std::string p = emit([](vjtest::GgufWriter& w) { q3moe_meta_n(w, 2, 0); }, q3moe_trunk(2), "fx_lbl_forced");
        Opened o;
        VJ_CHECK(describe_file(p, o) && o.d.blueprint == "qwen3-moe");
        for (const char* forced : {"qwen3.8-27b", "qwen3.8-flash-next", "hy4-flash", "qwen4exp", "flint"}) {
            Opened x;
            VJ_CHECK(x.f.open(p));
            VJ_CHECK(!describe(x.f, x.d, &x.err, find_by_name(forced)));
            VJ_CHECK(!x.err.empty() && x.d.mixer.empty() && x.d.tensors.empty());
            VJ_CHECK(x.d.blueprint == forced);  // the attempted name is recorded, nothing else of it survives
        }
        Opened x;
        VJ_CHECK(x.f.open(p) && !describe(x.f, x.d, &x.err, find_by_name("qwen3.8-27b")) &&
                 contains(x.err, "qwen3moe.feed_forward_length missing or invalid"));
        std::remove(p.c_str());
    }
    // (f) tokenizer.ggml.pre is not an architecture signal, and an unverified value is refused after the tensor gate.
    {
        const std::string p = emit([](vjtest::GgufWriter& w) { dense_meta_n(w, 2, "totally_bogus_pre"); }, dense_trunk(2), "fx_lbl_pre");
        Opened o;
        VJ_CHECK(describe_file(p, o) && o.d.blueprint == "qwen3.8-27b" && check_tensors(o.f, o.d).ok());
        VJ_CHECK(contains(refusal_of(p), "tokenizer.ggml.pre 'totally_bogus_pre' has no verified pre-tokenizer"));
        std::remove(p.c_str());
    }
    // (g) the draft reader refuses a file labelled as something else, and accepts a dflash label only when the file
    // carries the draft's own keys and a single routed-expert type.
    {
        const std::string p = emit([](vjtest::GgufWriter& w) { q3moe_meta_n(w, 2, 0); }, q3moe_trunk(2), "fx_lbl_notdraft");
        Opened o;
        VJ_CHECK(o.f.open(p));
        DraftDesc dd;
        std::string err;
        VJ_CHECK(!describe_draft(o.f, dd, &err) && contains(err, "'qwen3moe' is not a known draft architecture"));
        HostTableShard ts;
        VJ_CHECK(!describe_table_shard(o.f, ts, &err) && contains(err, "exactly one tensor"));
        std::remove(p.c_str());
    }
    const auto draft_meta = [](bool with_targets) {
        return [with_targets](vjtest::GgufWriter& w) {
            w.kv_str("general.architecture", "dflash");
            w.kv_u32("dflash.block_count", 2);
            w.kv_u32("dflash.embedding_length", 64);
            w.kv_u32("dflash.expert_count", 4);
            w.kv_u32("dflash.expert_used_count", 2);
            w.kv_u32("dflash.expert_feed_forward_length", 32);
            w.kv_u32("dflash.block_size", 8);
            if (with_targets) w.kv_arr_i32("dflash.target_layers", {1, 5, 9});
        };
    };
    {
        Opened o;
        const std::string p = emit(draft_meta(true), {{"blk.0.ffn_gate_exps.weight", {64, 32, 4}}, {"blk.1.ffn_up_exps.weight", {64, 32, 4}}, {"blk.0.attn_norm.weight", {64}}}, "fx_draft_ok");
        VJ_CHECK(o.f.open(p));
        DraftDesc dd;
        std::string err;
        VJ_CHECK(describe_draft(o.f, dd, &err));
        VJ_CHECK(dd.arch == "dflash" && dd.n_layers == 2 && dd.n_experts == 4 && dd.block_size == 8 && dd.expert_type == 0);
        VJ_CHECK(dd.target_layers == std::vector<uint32_t>({1, 5, 9}) && !dd.confidence_head);
        VJ_CHECK(dd.expert_bytes == 2ull * 64 * 32 * 4 * 4 && dd.total_bytes == dd.expert_bytes + 64 * 4);
        VJ_CHECK(!describe(o.f, o.d, &err) && contains(err, "draft model"));  // never runnable as a base model
        std::remove(p.c_str());
        const std::string q = emit(draft_meta(false), {{"blk.0.ffn_gate_exps.weight", {64, 32, 4}}}, "fx_draft_notargets");
        Opened o2;
        VJ_CHECK(o2.f.open(q) && !describe_draft(o2.f, dd, &err) && contains(err, "target_layers missing"));
        std::remove(q.c_str());
        const std::string r = emit(draft_meta(true), {{"blk.0.ffn_gate_exps.weight", {64, 32, 3}}}, "fx_draft_experts");
        Opened o3;
        VJ_CHECK(o3.f.open(r) && !describe_draft(o3.f, dd, &err) && contains(err, "is not a [in, out, 4] expert tensor"));
        std::remove(r.c_str());
        const std::string m = emit(draft_meta(true), {{"blk.0.attn_norm.weight", {64}}}, "fx_draft_noexp");
        Opened o4;
        VJ_CHECK(o4.f.open(m) && !describe_draft(o4.f, dd, &err) && contains(err, "no routed expert tensor found"));
        std::remove(m.c_str());
        // mixed expert types: F32 gate, F16 up
        vjtest::GgufWriter w;
        draft_meta(true)(w);
        w.tensor("blk.0.ffn_gate_exps.weight", {64, 32, 4}, 0, std::vector<uint8_t>(64 * 32 * 4 * 4));
        w.tensor("blk.1.ffn_up_exps.weight", {64, 32, 4}, 1, std::vector<uint8_t>(64 * 32 * 4 * 2));
        const std::string x = scratch_write(w.build(), "fx_draft_mixed");
        Opened o5;
        VJ_CHECK(o5.f.open(x) && !describe_draft(o5.f, dd, &err) && contains(err, "routed experts mix GGML types"));
        std::remove(x.c_str());
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Asymmetry: per-layer heads, masks, leading-dense blocks, irregular GDN/GQA stacks, per-layer table vocabularies
void fx_asymmetry() {
    std::string err;
    // (a) hy4 with every layer a different width: 2, 6, 3, 6 query heads.
    {
        Hy4 o;
        o.heads = {2, 6, 3, 6};
        const Meta m = [o](vjtest::GgufWriter& w) { hy4_header(w, o); };
        std::string path;
        const Description d = roundtrip(m, "fx_hy4_asym", path);
        VJ_CHECK(d.q_heads == std::vector<uint32_t>({2, 6, 3, 6}) && d.dims.n_q_heads == 6);
        // hand-computed: q_b = [q_lora 32, H * (nope 16 + rope 8)], k_b = [nope 16, kv_lora 16, H], v_b = [kv_lora 16, v 16, H]
        const uint64_t H[4] = {2, 6, 3, 6};
        for (int L = 0; L < 4; ++L) {
            const std::string p = "blk." + std::to_string(L) + ".";
            VJ_CHECK(one_shape(d, p + "attn_q_b.weight", {32, H[L] * 24}));
            VJ_CHECK(one_shape(d, p + "attn_k_b.weight", {16, 16, H[L]}));
            VJ_CHECK(one_shape(d, p + "attn_v_b.weight", {16, 16, H[L]}));
            VJ_CHECK(one_shape(d, p + "attn_output.weight", {H[L] * 16, 64}));
            VJ_CHECK(one_shape(d, p + "attn_gate.weight", {64, H[L] * 16}));
            VJ_CHECK(one_shape(d, p + "attn_sinks.weight", {H[L]}));
        }
        // lowering carries the per-layer widths and the planner takes the model on 1 and 3 ranks
        ops::ModelDesc md;
        std::vector<std::string> notes;
        VJ_CHECK(lower(d, md, notes, &err) && md.attn_q_heads == std::vector<uint32_t>({2, 6, 3, 6}) && md.attn.n_q_heads == 6);
        bool said = false;
        for (const auto& n : notes) said |= contains(n, "per-layer query heads");
        VJ_CHECK(said);
        plan_ok(md);
        // layer 2 written at layer 1's width: exactly one misshapen tensor family, reported with both shapes
        const std::string bad = write(m, d.tensors, "fx_hy4_asym_bad", nullptr, [](std::string& n, std::vector<uint64_t>& ne) {
            if (n == "blk.2.attn_q_b.weight") ne[1] = 6 * 24;
        });
        Opened x;
        VJ_CHECK(x.f.open(bad));
        const TensorCheck c = check_tensors(x.f, d);
        VJ_CHECK(!c.ok() && c.bad_shape == 1 && c.missing_required == 0 && c.unexpected == 0);
        VJ_CHECK(contains(c.problems.at(0), "shape blk.2.attn_q_b.weight expected [32,72] actual [32,144]"));
        std::remove(bad.c_str());
        std::remove(path.c_str());
    }
    // (b) the same per-layer array with equal entries is the symmetric model: no per-layer vector survives.
    {
        Hy4 o;
        o.heads = {4, 4, 4, 4};
        const std::string p = embeds_only([o](vjtest::GgufWriter& w) { hy4_header(w, o); }, "fx_hy4_sym");
        Opened x;
        VJ_CHECK(describe_file(p, x) && x.d.q_heads.empty() && x.d.dims.n_q_heads == 4);
        std::remove(p.c_str());
    }
    // (c) refusals of inconsistent per-layer data; the message names the key
    struct Bad { const char* what; std::function<void(Hy4&)> mut; const char* want; };
    const std::vector<Bad> bads = {
        {"zero head entry", [](Hy4& o) { o.heads = {4, 0, 8, 8}; }, "attention.head_count has a zero entry"},
        {"kv heads differ per layer", [](Hy4& o) { o.kv = {1, 1, 2, 1}; }, "attention.head_count_kv differs per layer"},
        {"heads differ and array short", [](Hy4& o) { o.heads = {4, 4, 8}; }, "attention.head_count differs per layer"},
        {"short sliding mask", [](Hy4& o) { o.sliding = {0, 1, 1}; }, "sliding_window_pattern has 3 entries for 4 layers"},
        {"table layer out of range", [](Hy4& o) { o.ple = {1, 4}; }, "ple.layers names layer 4 of 4"},
        {"vocab list of wrong length", [](Hy4& o) { o.sizes = {10, 11, 12, 13, 20}; }, "ple.head_vocab_sizes needs 4 or 8 entries"},
        {"ngram size 1", [](Hy4& o) { o.ngram = 1; }, "ple.ngram_size must be at least 2"},
        {"leading dense without width", [](Hy4& o) { o.leading_dense = 2; o.dense_ff = false; }, "feed_forward_length missing or invalid"},
        {"top_k below two kpools", [](Hy4& o) { o.top_k = 4; }, "top_k / kpool must be >= 2"},
    };
    for (const auto& b : bads) {
        Hy4 o;
        b.mut(o);
        const std::string p = embeds_only([o](vjtest::GgufWriter& w) { hy4_header(w, o); }, "fx_hy4_bad");
        Opened x;
        const bool ok = describe_file(p, x);
        if (ok || !contains(x.err, b.want)) std::fprintf(stderr, "  asymmetry refusal '%s': ok=%d err='%s'\n", b.what, int(ok), x.err.c_str());
        VJ_CHECK(!ok && contains(x.err, b.want));
        VJ_CHECK(contains(refusal_of(p), b.want));
        std::remove(p.c_str());
    }
    // (d) leading dense blocks and per-layer vocab lists change the stack and the table size by hand-computable amounts
    {
        Hy4 o;
        o.leading_dense = 2;
        o.sizes = {10, 11, 12, 13};  // one vocabulary per lookup, shared by both injecting layers: (10+11+12+13) * 2
        const Meta m = [o](vjtest::GgufWriter& w) { hy4_header(w, o); };
        std::string path;
        const Description d = roundtrip(m, "fx_hy4_dense2", path);
        VJ_CHECK(d.ffn == std::vector<Ffn>({Ffn::Dense, Ffn::Dense, Ffn::LatentMoe, Ffn::LatentMoe}));
        VJ_CHECK(d.dims.leading_dense == 2 && d.dims.dense_ff == 96);
        VJ_CHECK(one_shape(d, "blk.1.ffn_gate.weight", {64, 96}) && one_shape(d, "blk.1.ffn_down.weight", {96, 64}));
        VJ_CHECK(spec(d, "blk.2.ffn_gate.weight") == nullptr && spec(d, "blk.1.ffn_routed_down.weight") == nullptr);
        VJ_CHECK(one_shape(d, "blk.2.ffn_routed_down.weight", {64, 32}) && one_shape(d, "blk.3.ffn_routed_up.weight", {32, 64}));
        VJ_CHECK(one_shape(d, "blk.2.ffn_gate_exps.weight", {32, 32, 8}) && one_shape(d, "blk.2.ffn_down_exps.weight", {32, 32, 8}));
        VJ_CHECK(d.tables.size() == 1 && d.tables[0].rows == 92 && d.tables[0].row_elems == 8 && d.table_layers == std::vector<uint32_t>({1, 3}));
        VJ_CHECK(one_shape(d, "per_layer_token_embd.weight", {8, 92}));
        // table-reading layers (1, 3) carry the engram projections, the others none
        VJ_CHECK(spec(d, "blk.1.engram_gate.weight") && spec(d, "blk.3.engram_gate.weight"));
        VJ_CHECK(spec(d, "blk.0.engram_gate.weight") == nullptr && spec(d, "blk.2.engram_gate.weight") == nullptr);
        // indexer tensors exist only on the masked layers 0 and 3
        VJ_CHECK(spec(d, "blk.0.indexer.proj.weight") && spec(d, "blk.3.indexer.proj.weight"));
        VJ_CHECK(spec(d, "blk.1.indexer.proj.weight") == nullptr && spec(d, "blk.2.indexer.proj.weight") == nullptr);
        std::remove(path.c_str());
    }
    // (e) qwen3next with an irregular recurrent mask: layer kinds follow the mask, not the interval, and MTP layer is
    //     not part of the stack.
    {
        const Meta m = [](vjtest::GgufWriter& w) {
            flash_next_meta(w, false);
            w.kv_arr_i32("qwen3next.attention.recurrent_layers", {1, 1, 0, 1, 0, 0, 1, 1, 1});
        };
        std::string path;
        const Description d = roundtrip(m, "fx_fn_irregular", path);
        VJ_CHECK(d.mixer == std::vector<Mixer>({Mixer::Gdn, Mixer::Gdn, Mixer::Gqa, Mixer::Gdn, Mixer::Gqa, Mixer::Gqa, Mixer::Gdn, Mixer::Gdn}));
        VJ_CHECK(d.dims.n_layers == 8 && d.dims.nextn_layers == 1);
        // qkv width = 2 * groups 2 * k 16 + v_heads 4 * v_dim 16 = 128; v = 64
        for (int L : {0, 1, 3, 6, 7}) {
            const std::string p = "blk." + std::to_string(L) + ".";
            VJ_CHECK(one_shape(d, p + "attn_qkv.weight", {64, 128}) && one_shape(d, p + "ssm_out.weight", {64, 64}));
            VJ_CHECK(spec(d, p + "attn_q.weight") == nullptr);
        }
        for (int L : {2, 4, 5}) {
            const std::string p = "blk." + std::to_string(L) + ".";
            VJ_CHECK(accepts(d, p + "attn_q.weight", {64, 128}) && accepts(d, p + "attn_q.weight", {64, 64}));
            VJ_CHECK(spec(d, p + "attn_qkv.weight") == nullptr && spec(d, p + "ssm_a") == nullptr);
        }
        VJ_CHECK(spec(d, "blk.8.attn_norm.weight") == nullptr);  // no tensor of the MTP layer is classified by this blueprint
        std::remove(path.c_str());
        // present-but-unusable recurrent metadata is refused by key and never replaced by full_attention_interval
        struct BadMask { const char* what; std::function<void(vjtest::GgufWriter&)> put; const char* want; };
        const std::vector<BadMask> badmasks = {
            {"oversized scalar element", [](vjtest::GgufWriter& w) {
                w.kv_arr_u64("qwen3next.attention.recurrent_layers", {1, 1, 0, UINT64_MAX, 0, 0, 1, 1});
            }, "qwen3next.attention.recurrent_layers contains an out-of-range value"},
            {"short (7 for 8 layers)", [](vjtest::GgufWriter& w) { w.kv_arr_i32("qwen3next.attention.recurrent_layers", {1, 1, 0, 1, 0, 0, 1}); },
             "qwen3next.attention.recurrent_layers has 7 entries for 8 layers"},
            {"long (10 for 9 blocks)", [](vjtest::GgufWriter& w) { w.kv_arr_i32("qwen3next.attention.recurrent_layers", {1, 1, 0, 1, 0, 0, 1, 1, 1, 1}); },
             "qwen3next.attention.recurrent_layers has 10 entries for 8 layers"},
            {"scalar", [](vjtest::GgufWriter& w) { w.kv_u32("qwen3next.attention.recurrent_layers", 8); },
             "qwen3next.attention.recurrent_layers is not an integer array"},
            {"string array", [](vjtest::GgufWriter& w) { w.kv_arr_str("qwen3next.attention.recurrent_layers", {"1", "1", "0", "1", "0", "0", "1", "1"}); },
             "qwen3next.attention.recurrent_layers is not an integer array"},
            {"empty array", [](vjtest::GgufWriter& w) { w.kv_arr_i32("qwen3next.attention.recurrent_layers", {}); },
             "qwen3next.attention.recurrent_layers has 0 entries for 8 layers"},
        };
        for (const auto& b : badmasks) {
            for (bool with_interval : {true, false}) {
                const Meta bm = [&](vjtest::GgufWriter& w) { flash_next_meta(w, with_interval); b.put(w); };
                const std::string bp = embeds_only(bm, "fx_fn_badmask");
                Opened x;
                const bool ok = describe_file(bp, x);
                if (ok || !contains(x.err, b.want))
                    std::fprintf(stderr, "  recurrent mask '%s' interval=%d: ok=%d err='%s'\n", b.what, int(with_interval), int(ok), x.err.c_str());
                VJ_CHECK(!ok && contains(x.err, b.want));
                VJ_CHECK(contains(refusal_of(bp), b.want));
                std::remove(bp.c_str());
            }
        }
        // a valid trunk-only mask (n_layers entries) is accepted and used over the interval
        {
            const Meta tm = [](vjtest::GgufWriter& w) {
                flash_next_meta(w, true);
                w.kv_arr_i32("qwen3next.attention.recurrent_layers", {1, 1, 0, 1, 0, 0, 1, 1});
            };
            const std::string tp = embeds_only(tm, "fx_fn_trunkmask");
            Opened x;
            VJ_CHECK(describe_file(tp, x));
            VJ_CHECK(x.d.mixer == std::vector<Mixer>({Mixer::Gdn, Mixer::Gdn, Mixer::Gqa, Mixer::Gdn, Mixer::Gqa, Mixer::Gqa, Mixer::Gdn, Mixer::Gdn}));
            std::remove(tp.c_str());
        }
        // absent key: the interval alone decides the stack
        {
            const std::string ip = embeds_only([](vjtest::GgufWriter& w) { flash_next_meta(w, true); }, "fx_fn_interval");
            Opened x;
            VJ_CHECK(describe_file(ip, x));
            VJ_CHECK(x.d.mixer == std::vector<Mixer>({Mixer::Gdn, Mixer::Gdn, Mixer::Gdn, Mixer::Gqa, Mixer::Gdn, Mixer::Gdn, Mixer::Gdn, Mixer::Gqa}));
            std::remove(ip.c_str());
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. MTP / nextn layers: counted, excluded from the stack, and classified (optional) only where a blueprint maps them
void fx_mtp() {
    // qwen3moe has no MTP mapping: the nextn layer is excluded from the stack and any tensor of it is refused.
    {
        std::vector<NT> t = q3moe_trunk(2);
        t.push_back({"blk.2.nextn.eh_proj.weight", {128, 64}});
        t.push_back({"blk.2.attn_norm.weight", {64}});
        const std::string p = emit([](vjtest::GgufWriter& w) { q3moe_meta_n(w, 3, 1); }, t, "fx_mtp_q3moe");
        Opened o;
        VJ_CHECK(describe_file(p, o));
        VJ_CHECK(o.d.dims.n_layers == 2 && o.d.dims.nextn_layers == 1 && o.d.mixer.size() == 2 && o.d.ffn.size() == 2);
        bool noted = false;
        for (const auto& n : o.d.notes) noted |= contains(n, "1 MTP / nextn layer(s) excluded");
        VJ_CHECK(noted);
        const TensorCheck c = check_tensors(o.f, o.d);
        VJ_CHECK(c.missing_required == 0 && c.bad_shape == 0 && c.unexpected == 2);
        VJ_CHECK(contains(refusal_of(p), "unexpected blk.2.nextn.eh_proj.weight"));
        std::remove(p.c_str());
        // the same trunk without the MTP tensors, same metadata: clean
        const std::string q = emit([](vjtest::GgufWriter& w) { q3moe_meta_n(w, 3, 1); }, q3moe_trunk(2), "fx_mtp_q3moe_clean");
        Opened o2;
        VJ_CHECK(describe_file(q, o2) && check_tensors(o2.f, o2.d).ok() && check_tensors(o2.f, o2.d).unexpected == 0);
        std::remove(q.c_str());
    }
    // nextn_predict_layers can never consume the whole stack: at least one main layer remains. Ordered so the
    // fixture-specific assertions fail (rather than hang on an unsigned underflow) if the clamp is removed:
    // equal counts first (underflow-free), then the over-large request.
    {
        const std::string q = emit([](vjtest::GgufWriter& w) { q3moe_meta_n(w, 1, 1); }, q3moe_trunk(1), "fx_mtp_clamp1");
        Opened o2;
        VJ_CHECK(describe_file(q, o2));
        VJ_CHECK(o2.d.dims.nextn_layers == 0);  // clamp: blocks - 1 == 0, no MTP layer taken
        VJ_CHECK(o2.d.dims.n_layers == 1 && o2.d.mixer.size() == 1 && o2.d.ffn.size() == 1);
        std::remove(q.c_str());
        const std::string r = emit([](vjtest::GgufWriter& w) { q3moe_meta_n(w, 2, 2); }, q3moe_trunk(1), "fx_mtp_clamp2");
        Opened o3;
        VJ_CHECK(describe_file(r, o3));
        VJ_CHECK(o3.d.dims.nextn_layers == 1 && o3.d.dims.n_layers == 1 && o3.d.mixer.size() == 1);
        std::remove(r.c_str());
        const std::string p = emit([](vjtest::GgufWriter& w) { q3moe_meta_n(w, 2, 5); }, q3moe_trunk(1), "fx_mtp_clamp");
        Opened o;
        VJ_CHECK(describe_file(p, o));
        VJ_CHECK(o.d.dims.n_layers == 1 && o.d.dims.nextn_layers == 1 && o.d.mixer.size() == 1 && check_tensors(o.f, o.d).ok());
        std::remove(p.c_str());
    }
    // qwen4exp maps its NextN layer: all optional, so an MTP-less export is clean, a partial one is classified by name
    // and shape, and an unknown tensor in the MTP layer is still refused.
    {
        const Meta m = [](vjtest::GgufWriter& w) {
            qwen4exp_meta(w);
        };
        // 4 trunk blocks + 1 NextN block
        const Meta m5 = [](vjtest::GgufWriter& w) {
            const std::string a = "qwen4exp.";
            w.kv_str("general.architecture", "qwen4exp");
            w.kv_str("tokenizer.ggml.pre", "qwen35");
            w.kv_u32(a + "embedding_length", 64);
            w.kv_u32(a + "block_count", 5);
            w.kv_u32(a + "nextn_predict_layers", 1);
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
        };
        (void)m;
        const std::string p = embeds_only(m5, "fx_mtp_q4");
        Opened o;
        VJ_CHECK(describe_file(p, o) && o.d.dims.n_layers == 4 && o.d.dims.nextn_layers == 1);
        VJ_CHECK(o.d.mixer.size() == 4 && o.d.sparse_indexer.size() == 4);  // the NextN block is not a stack entry
        // classification of the MTP layer (block 4), by hand: every tensor of it is optional, none required
        uint32_t mtp_specs = 0;
        for (const auto& t : o.d.tensors)
            if (t.name.rfind("blk.4.", 0) == 0) {
                ++mtp_specs;
                if (t.required) std::fprintf(stderr, "required MTP tensor: %s\n", t.name.c_str());
                VJ_CHECK(!t.required);
            }
        VJ_CHECK(mtp_specs > 0);
        VJ_CHECK(accepts(o.d, "blk.4.nextn.eh_proj.weight", {128, 64}));
        VJ_CHECK(accepts(o.d, "blk.4.nextn.hnorm.weight", {64}) && accepts(o.d, "blk.4.nextn.hnorm.weight", {256}));
        VJ_CHECK(accepts(o.d, "blk.4.ffn_down_exps.weight", {32, 64, 8}));
        VJ_CHECK(spec(o.d, "blk.4.ssm_out.weight") == nullptr && spec(o.d, "blk.4.attn_qkv.weight") == nullptr);  // MTP layer is full attention
        std::remove(p.c_str());
        // write: full trunk (from the blueprint) + partial MTP block. One stray tensor in the MTP block must be refused,
        // a wrong-shaped one too.
        const std::string full = write(m5, o.d.tensors, "fx_mtp_q4_full", [](const std::string& n) { return n.rfind("blk.4.", 0) == 0; });
        Opened f;
        VJ_CHECK(f.f.open(full));
        const TensorCheck c0 = check_tensors(f.f, o.d);
        VJ_CHECK(c0.ok() && c0.unexpected == 0 && c0.missing_optional > 0 && c0.missing_required == 0);
        std::remove(full.c_str());
        std::vector<TensorSpec> extra = o.d.tensors;
        extra.push_back({"blk.4.nextn.rogue.weight", {{64}}, true});
        const std::string stray = write(m5, extra, "fx_mtp_q4_stray", [](const std::string& n) { return n.rfind("blk.4.", 0) == 0 && n != "blk.4.nextn.rogue.weight"; });
        Opened s;
        VJ_CHECK(s.f.open(stray));
        const TensorCheck c1 = check_tensors(s.f, o.d);
        VJ_CHECK(c1.ok() && c1.unexpected == 1 && contains(c1.problems.back(), "unexpected blk.4.nextn.rogue.weight"));
        VJ_CHECK(contains(refusal_of(stray), "1 unexpected"));
        std::remove(stray.c_str());
        const std::string reshaped = write(m5, o.d.tensors, "fx_mtp_q4_shape",
                                           [](const std::string& n) { return n.rfind("blk.4.", 0) == 0 && n != "blk.4.nextn.eh_proj.weight"; },
                                           [](std::string& n, std::vector<uint64_t>& ne) { if (n == "blk.4.nextn.eh_proj.weight") ne = {64, 128}; });
        Opened r;
        VJ_CHECK(r.f.open(reshaped));
        const TensorCheck c2 = check_tensors(r.f, o.d);
        VJ_CHECK(!c2.ok() && c2.bad_shape == 1 && contains(c2.problems.at(0), "shape blk.4.nextn.eh_proj.weight expected [128,64] actual [64,128]"));
        std::remove(reshaped.c_str());
    }
    // qwen3next: the MTP block is excluded and its tensors are not classified at all, so they are refused (not silently
    // lowered as a trunk layer).
    {
        std::string path;
        const Description d = roundtrip([](vjtest::GgufWriter& w) { flash_next_meta(w, true); }, "fx_mtp_fn", path);
        for (const auto& t : d.tensors) VJ_CHECK(t.name.rfind("blk.8.", 0) != 0);
        const std::string p2 = write([](vjtest::GgufWriter& w) { flash_next_meta(w, true); }, d.tensors, "fx_mtp_fn_extra");
        // append one MTP tensor by re-emitting through the writer: same file plus blk.8.nextn.eh_proj.weight
        std::vector<TensorSpec> more = d.tensors;
        more.push_back({"blk.8.nextn.eh_proj.weight", {{128, 64}}, true});
        const std::string p3 = write([](vjtest::GgufWriter& w) { flash_next_meta(w, true); }, more, "fx_mtp_fn_extra2");
        Opened o;
        VJ_CHECK(describe_file(p3, o));
        const TensorCheck c = check_tensors(o.f, d);
        VJ_CHECK(c.ok() && c.unexpected == 1 && contains(c.problems.back(), "unexpected blk.8.nextn.eh_proj.weight"));
        VJ_CHECK(contains(refusal_of(p3), "unexpected blk.8.nextn.eh_proj.weight"));
        remove_all({path, p2, p3});
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 5. Bounded refusal: counts exact, example lists and messages capped, malformed containers refused without a crash
void fx_bounded() {
    // 64 layers with nothing but the embeddings: 12 required tensors per layer + output_norm.
    {
        const std::string p = emit([](vjtest::GgufWriter& w) { q3moe_meta_n(w, 64, 0); }, {{"token_embd.weight", {64, 128}}, {"output.weight", {64, 128}}}, "fx_bound_missing");
        Opened o;
        VJ_CHECK(describe_file(p, o) && o.d.dims.n_layers == 64);
        const TensorCheck c = check_tensors(o.f, o.d);
        VJ_CHECK(c.missing_required == 12 * 64 + 1 && c.checked == 12 * 64 + 3 && c.present == 2 && c.bad_shape == 0 && c.unexpected == 0);
        VJ_CHECK(!c.problems.empty() && c.problems.size() <= 32);
        const std::string r = refusal_of(p);
        VJ_CHECK(contains(r, "769 missing, 0 misshapen, 0 unexpected") && r.size() < 4096);
        std::remove(p.c_str());
    }
    // 20 missing + 20 misshapen + 20 unexpected at once on a full 64-layer trunk: exact counts, bounded examples.
    {
        std::vector<NT> t = q3moe_trunk(64);
        std::vector<NT> kept;
        for (auto& x : t) {
            bool drop = false;
            for (int L = 0; L < 20; ++L) drop |= x.name == "blk." + std::to_string(L) + ".attn_norm.weight";
            for (int L = 20; L < 40; ++L)
                if (x.name == "blk." + std::to_string(L) + ".attn_k.weight") x.ne = {64, 31};
            if (!drop) kept.push_back(x);
        }
        for (int i = 0; i < 20; ++i) kept.push_back({"extra." + std::to_string(i) + ".weight", {1}});
        const std::string p = emit([](vjtest::GgufWriter& w) { q3moe_meta_n(w, 64, 0); }, kept, "fx_bound_mixed");
        Opened o;
        VJ_CHECK(describe_file(p, o));
        const TensorCheck c = check_tensors(o.f, o.d);
        VJ_CHECK(c.missing_required == 20 && c.bad_shape == 20 && c.unexpected == 20 && !c.ok());
        VJ_CHECK(c.problems.size() <= 32);
        uint32_t nm = 0, ns = 0, nu = 0;
        for (const auto& s : c.problems) { nm += s.rfind("missing ", 0) == 0; ns += s.rfind("shape ", 0) == 0; nu += s.rfind("unexpected ", 0) == 0; }
        VJ_CHECK(nm >= 1 && ns >= 1 && nu >= 1 && nm + ns + nu == c.problems.size());  // no category starved by another
        // fixture-specific caps: 20 of each kind exist, examples are capped at 11 missing / 11 misshapen / 10 unexpected
        VJ_CHECK(nm == 11 && ns == 11 && nu == 10 && c.problems.size() == 32);
        const std::string r = refusal_of(p);
        VJ_CHECK(contains(r, "20 missing, 20 misshapen, 20 unexpected") && r.size() < 8192);
        VJ_CHECK(c.problems == check_tensors(o.f, o.d).problems);  // deterministic
        std::remove(p.c_str());
    }
    // malformed or absent artifacts: refused with a reason, never a crash, never a partial executor
    {
        universal::ExecutorOptions o;
        std::string r;
        VJ_CHECK(!universal::open_executor(o, &r) && contains(r, "no artifact path"));
        const char* dir = std::getenv("TMPDIR");
        o.artifact = std::string(dir) + "/vj_bp_does_not_exist.bin";
        VJ_CHECK(!universal::open_executor(o, &r) && contains(r, "cannot read"));
        const std::string junk = scratch_write(std::vector<uint8_t>{'N', 'O', 'T', 'G', 'G', 'U', 'F', 0, 1, 2, 3}, "fx_junk");
        VJ_CHECK(contains(refusal_of(junk), "cannot read"));
        const std::string empty = scratch_write({}, "fx_empty");
        VJ_CHECK(contains(refusal_of(empty), "cannot read"));
        vjtest::RawGguf raw(1ull << 30, 0);  // claims a billion tensors in a 24-byte file
        raw.kv_str("general.architecture", "qwen3moe");
        const std::string lie = scratch_write(raw.build(), "fx_lie");
        VJ_CHECK(contains(refusal_of(lie), "cannot read"));
        vjtest::RawGguf past(1, 0);  // one tensor whose data offset is far past the end of the file
        past.kv_str("general.architecture", "qwen3moe");
        past.tensor("token_embd.weight", {64, 128}, 0, 1ull << 40);
        const std::string off = scratch_write(past.build(64), "fx_pastEOF");
        VJ_CHECK(contains(refusal_of(off), "cannot read"));
        remove_all({junk, empty, lie, off});
    }
    // host-resident table shard: named for what it is; two tensors in an arch-less file is not a shard
    {
        vjtest::GgufWriter w;
        w.kv_u32("split.no", 1);
        w.kv_u32("split.count", 3);
        w.tensor("engram_embd.weight", {32, 10}, 2, std::vector<uint8_t>(10 * 18));
        const std::string p = scratch_write(w.build(), "fx_shard");
        Opened o;
        VJ_CHECK(o.f.open(p));
        HostTableShard sh;
        std::string err;
        VJ_CHECK(describe_table_shard(o.f, sh, &err) && sh.tensor == "engram_embd.weight" && sh.rows == 10 && sh.row_elems == 32 && sh.bytes == 180);
        VJ_CHECK(sh.split_no == 1 && sh.split_count == 3 && sh.type == 2);
        // shard 2 of 3 handed over directly: the split-set opener refuses it before any blueprint sees it
        VJ_CHECK(contains(refusal_of(p), "is shard 2 of 3; open shard 1"));
        std::remove(p.c_str());
        // first shard of a set whose siblings cannot be found by name / are absent: refused, accounted by name
        vjtest::GgufWriter ws;
        ws.kv_u32("split.no", 0);
        ws.kv_u32("split.count", 3);
        ws.tensor("engram_embd.weight", {32, 10}, 2, std::vector<uint8_t>(10 * 18));
        const std::string ps = scratch_write(ws.build(), "fx_shard_noname");
        VJ_CHECK(contains(refusal_of(ps), "has no -NNNNN-of-NNNNN part"));
        std::remove(ps.c_str());
        const std::string dir = std::string(std::getenv("TMPDIR"));
        const std::string first = dir + "/vj_bp_fx_set-00001-of-00003.bin";
        {
            const std::string tmp = scratch_write(ws.build(), "fx_shard_first");
            VJ_CHECK(std::rename(tmp.c_str(), first.c_str()) == 0);
        }
        VJ_CHECK(contains(refusal_of(first), "shard 2 of 3: "));  // sibling 00002 does not exist
        {
            const std::string miscount = dir + "/vj_bp_fx_set-00001-of-00002.bin";
            VJ_CHECK(std::rename(first.c_str(), miscount.c_str()) == 0);
            VJ_CHECK(contains(refusal_of(miscount), "file name and split.count disagree"));
            std::remove(miscount.c_str());
        }
        // a lone table shard (no split metadata) is named for what it is
        vjtest::GgufWriter wl;
        wl.tensor("engram_embd.weight", {32, 10}, 2, std::vector<uint8_t>(10 * 18));
        const std::string pl = scratch_write(wl.build(), "fx_shard_lone");
        const std::string r = refusal_of(pl);
        VJ_CHECK(contains(r, "holds only the host n-gram table engram_embd.weight (180 B, shard 1 of 1)") && contains(r, "not run on its own"));
        std::remove(pl.c_str());
        vjtest::GgufWriter w2;
        w2.tensor("engram_embd.weight", {32, 10}, 2, std::vector<uint8_t>(10 * 18));
        w2.tensor("blk.0.attn_norm.weight", {64}, 0, std::vector<uint8_t>(64 * 4));
        const std::string p2 = scratch_write(w2.build(), "fx_shard2");
        Opened o2;
        VJ_CHECK(o2.f.open(p2) && !describe_table_shard(o2.f, sh, &err) && contains(err, "exactly one tensor"));
        VJ_CHECK(contains(refusal_of(p2), "no blueprint for architecture ''"));
        std::remove(p2.c_str());
        vjtest::GgufWriter w3;
        w3.tensor("token_embd.weight", {64, 128}, 0, std::vector<uint8_t>(64 * 128 * 4));
        const std::string p3 = scratch_write(w3.build(), "fx_shard3");
        Opened o3;
        VJ_CHECK(o3.f.open(p3) && !describe_table_shard(o3.f, sh, &err) && contains(err, "token_embd.weight is not an n-gram table tensor"));
        std::remove(p3.c_str());
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 6a. Empty ranks at the planner: a rank whose bandwidth share rounds to zero query heads must not own an output
// projection slice, every query head must be owned exactly once, and the AllReduce stays on all participating ranks.
// Asymmetric bandwidth ({880, 880, 8}) is the skewed case; equal ranks over-subscribe 6 heads on 8 GPUs.
void fx_empty_ranks() {
    std::string err;
    Hy4 o;
    o.heads = {2, 6, 3, 6};
    const Meta m = [o](vjtest::GgufWriter& w) { hy4_header(w, o); };
    std::string path;
    const Description d = roundtrip(m, "fx_hy4_empty", path);
    ops::ModelDesc md;
    std::vector<std::string> notes;
    VJ_CHECK(lower(d, md, notes, &err) && md.n_layers() == 4 && md.attn.n_q_heads == 6 && md.attn.head_dim > 0);
    const uint64_t total_k = uint64_t(md.attn.n_q_heads) * md.attn.head_dim;
    struct Row { std::vector<double> bw; std::vector<uint32_t> heads; };  // heads: pinned query heads per rank
    const std::vector<Row> rows = {
        {{880, 880, 880, 880, 880, 880, 880, 880}, {1, 1, 1, 1, 1, 1, 0, 0}},  // 6 heads, 8 equal ranks: 2 empty
        {{880, 880, 8}, {3, 3, 0}},                                          // skewed: the slow rank is empty
        {{880, 880, 880}, {2, 2, 2}},                                        // equal, no empty rank
    };
    for (const auto& r : rows) {
        ops::TpDesc tp;
        for (double b : r.bw) { tp.bw_gbs.push_back(b); tp.n_cu.push_back(60); }
        const uint32_t gpus = tp.n_gpus();
        ops::StepPlan sp;
        VJ_CHECK(ops::build_step_plan(md, tp, {1, false, 4096}, sp, &err));
        for (int32_t L = 0; L < 4; ++L) {
            const std::string out_t = "blk." + std::to_string(L) + ".attn_output";  // weight-free tag, as tname() emits
            std::vector<uint64_t> cols(gpus, 0);
            std::vector<unsigned> owners(gpus, 0);
            for (const auto& p : sp.ops)
                if (p.op.layer == L && p.op.tensor == out_t) {
                    VJ_CHECK(p.op.gpu < gpus);
                    ++owners[p.op.gpu];
                    cols[p.op.gpu] += p.op.k;
                }
            for (uint32_t g = 0; g < gpus; ++g) {
                // each rank's reduction slice is exactly its pinned heads; a zero-head rank owns no slice at all
                VJ_CHECK(owners[g] == (r.heads[g] ? 1u : 0u));
                VJ_CHECK(cols[g] == uint64_t(r.heads[g]) * md.attn.head_dim);
            }
            // every head exactly once across ranks
            uint64_t covered = 0;
            for (uint64_t c : cols) covered += c;
            VJ_CHECK(covered == total_k);
        }
        // AllReduce names every participating rank, in every row (empty ranks still reduce)
        unsigned ar = 0;
        for (const auto& p : sp.ops)
            if (p.op.kind == ops::OpKind::AllReduce) {
                ++ar;
                VJ_CHECK(gpus < 2 || p.op.gpu == (1u << gpus) - 1u);
            }
        VJ_CHECK(gpus < 2 ? ar == 0 : ar > 0);
    }
    std::remove(path.c_str());
}

// ---------------------------------------------------------------------------------------------------------------------
// 6. Lowering and planning across rank counts. Every row is a pinned outcome (plan with exact op / AllReduce counts, or
// refusal with the exact message); nothing is accepted merely because it is "a plan or a refusal".
void fx_ranks() {
    std::string err;
    struct Fix { const char* tag; Meta meta; uint32_t layers; };
    // Expected counts per rank count {1, 2, 3, 5, 8}: total ops, AllReduce ops. AllReduce is 0 on one rank and
    // rank-count independent beyond; q3moe/dense = 2 per layer (attention out, FFN out), hy4 = 12 over 4 layers (pinned
    // as observed; the >= 2 per layer floor is asserted independently below).
    struct Want { uint32_t gpus; size_t ops, ar; };
    struct Case { Fix fx; std::vector<Want> want; };
    const std::vector<Case> cases = {
        {{"fx_rank_q3moe", [](vjtest::GgufWriter& w) { q3moe_meta_n(w, 2, 0); }, 2},
         {{1, 21, 0}, {2, 44, 4}, {3, 63, 4}, {5, 90, 4}, {8, 114, 4}}},
        {{"fx_rank_dense", [](vjtest::GgufWriter& w) { dense_meta_n(w, 2); }, 2},
         {{1, 23, 0}, {2, 50, 4}, {3, 73, 4}, {5, 108, 4}, {8, 126, 4}}},
        {{"fx_rank_hy4", [](vjtest::GgufWriter& w) { Hy4 o; o.heads = {2, 6, 3, 6}; hy4_header(w, o); }, 4},
         {{1, 49, 0}, {2, 98, 12}, {3, 135, 12}, {5, 202, 12}, {8, 293, 12}}},
    };
    auto make_tp = [](uint32_t gpus) {
        ops::TpDesc tp;
        for (uint32_t g = 0; g < gpus; ++g) { tp.bw_gbs.push_back(880.0); tp.n_cu.push_back(60); }
        return tp;
    };
    ops::ModelDesc q3;  // kept for the refusal rows below
    for (const auto& c : cases) {
        const std::string p = embeds_only(c.fx.meta, c.fx.tag);
        Opened o;
        VJ_CHECK(describe_file(p, o));
        ops::ModelDesc m;
        std::vector<std::string> notes;
        VJ_CHECK(lower(o.d, m, notes, &err) && m.n_layers() == o.d.dims.n_layers && m.n_layers() == c.fx.layers);
        if (std::string(c.fx.tag) == "fx_rank_q3moe") q3 = m;
        size_t prev_ops = 0;
        for (const auto& w : c.want) {
            ops::StepPlan sp;
            std::string perr = "stale";
            const bool ok = ops::build_step_plan(m, make_tp(w.gpus), {1, false, 4096}, sp, &perr);
            std::printf("  %s on %u rank(s): %s ops=%zu\n", c.fx.tag, w.gpus, ok ? "planned" : "refused", sp.ops.size());
            VJ_CHECK(ok && sp.n_gpus == w.gpus);
            VJ_CHECK(sp.ops.size() == w.ops);
            VJ_CHECK(sp.count(ops::OpKind::AllReduce) == w.ar);
            VJ_CHECK(w.gpus == 1 ? w.ar == 0 : w.ar >= 2 * c.fx.layers);  // reduction iff more than one rank
            VJ_CHECK(sp.ops.size() > prev_ops);  // more ranks never shrink the plan (per-rank work items)
            prev_ops = sp.ops.size();
        }
        std::remove(p.c_str());
    }
    // Refusals on the q3moe lowering: exact messages, plan left empty. Unequal / degenerate rank tables never plan.
    VJ_CHECK(q3.n_layers() == 2);
    auto refuse = [&](const ops::TpDesc& tp, const ops::StepDesc& sd, const char* want) {
        ops::StepPlan sp;
        std::string perr;
        const bool ok = ops::build_step_plan(q3, tp, sd, sp, &perr);
        VJ_CHECK(!ok && perr == want && sp.ops.empty());
    };
    const ops::StepDesc one{1, false, 4096};
    refuse(ops::TpDesc{}, one, "TpDesc needs at least one GPU");                                  // zero ranks
    { ops::TpDesc t = make_tp(3); t.n_cu.pop_back(); refuse(t, one, "bw_gbs and n_cu differ in length"); }
    { ops::TpDesc t = make_tp(3); t.bw_gbs.push_back(880.0); refuse(t, one, "bw_gbs and n_cu differ in length"); }
    { ops::TpDesc t = make_tp(4); t.n_cu[2] = 0; refuse(t, one, "every GPU needs bw_gbs > 0 and n_cu > 0"); }   // empty middle rank
    { ops::TpDesc t = make_tp(4); t.bw_gbs[3] = 0.0; refuse(t, one, "every GPU needs bw_gbs > 0 and n_cu > 0"); }
    { ops::TpDesc t = make_tp(2); t.bw_gbs[0] = std::nan(""); refuse(t, one, "every GPU needs bw_gbs > 0 and n_cu > 0"); }
    { ops::TpDesc t = make_tp(2); t.bw_gbs[1] = -1.0; refuse(t, one, "every GPU needs bw_gbs > 0 and n_cu > 0"); }
    refuse(make_tp(32), one, "too many GPUs for the AllReduce rank mask");
    refuse(make_tp(2), {0, false, 4096}, "StepDesc needs m > 0 and ctx_tokens > 0");
    refuse(make_tp(2), {1, false, 0}, "StepDesc needs m > 0 and ctx_tokens > 0");
    {   // largest accepted rank count is 31 (the rank mask is 32 bits wide) and still reduces
        ops::StepPlan sp;
        std::string perr;
        VJ_CHECK(ops::build_step_plan(q3, make_tp(31), one, sp, &perr) && sp.n_gpus == 31 && sp.count(ops::OpKind::AllReduce) == 4);
    }
    {   // asymmetric ranks (unequal bandwidth / CU counts) plan and keep the reduction count of the symmetric plan
        ops::TpDesc t = make_tp(3);
        t.bw_gbs = {880.0, 440.0, 220.0};
        t.n_cu = {60, 30, 12};
        ops::StepPlan sp;
        std::string perr;
        VJ_CHECK(ops::build_step_plan(q3, t, one, sp, &perr) && sp.n_gpus == 3 && sp.count(ops::OpKind::AllReduce) == 4);
    }
    {   // model-level refusals reach the planner unchanged
        ops::ModelDesc bad = q3;
        bad.mixer.clear();
        bad.ffn.clear();
        ops::StepPlan sp;
        std::string perr;
        VJ_CHECK(!ops::build_step_plan(bad, make_tp(2), one, sp, &perr) && perr == "model has no layers" && sp.ops.empty());
        bad = q3;
        bad.ffn.pop_back();
        perr.clear();
        VJ_CHECK(!ops::build_step_plan(bad, make_tp(2), one, sp, &perr) && perr == "mixer and ffn layer lists differ in length");
    }
}

void fixture_suite() {
    fx_registry();
    fx_misleading_labels();
    fx_asymmetry();
    fx_mtp();
    fx_bounded();
    fx_ranks();
    fx_empty_ranks();
    std::printf("fixture suite: registry/ambiguity, misleading labels, asymmetry, MTP classification, bounded refusal, rank plans OK\n");
}

} // namespace

int main() {
    setenv("TMPDIR", "/tmp", 0);
    // explicit bound: a hang (e.g. unsigned underflow in a mutant) becomes a labelled abort, never an open-ended wait
    std::signal(SIGALRM, [](int) { static const char m[] = "test_model_blueprints: TIMEOUT (alarm 120 s)\n"; (void)!write(2, m, sizeof m - 1); _exit(124); });
    alarm(120);
    fixture_suite();  // first: fixture-specific assertions must kill mutants before any legacy check or long-running case
    VJ_CHECK(blueprints().size() == 12 && find_by_name("ling3") && find_by_name("hy4-flash") && find_by_name("qwen4exp") &&
             find_by_name("flint") && find_by_name("glm5-flash") && find_by_name("ernie5-flash") &&
             find_by_name("deepseek-v4-flash") && !find_by_name("nope"));
    std::string err;
    {
        Description d;
        for (int i = 0; i < 40; ++i) d.tensors.push_back({"missing." + std::to_string(i), {{1}}, true});
        d.tensors.push_back({"bad.weight", {{4, 0}, {8, 2}}, true});
        d.tensors.push_back({"wild.weight", {{4, 0}}, true});
        d.tensors.push_back({"alternate.weight", {{4, 0}, {8, 2}}, true});
        d.tensors.push_back({"optional.weight", {{1}}, false});
        const auto meta = [](vjtest::GgufWriter& w) { w.kv_str("general.architecture", "fixture"); };
        const auto path = write(meta, {{"bad.weight", {{5, 3}}, true}, {"wild.weight", {{4, 3}}, true},
                                       {"alternate.weight", {{8, 2}}, true}, {"extra.weight", {{1}}, true}}, "bp_bounded");
        GgufFile f;
        VJ_CHECK(f.open(path));
        const auto c = check_tensors(f, d);
        VJ_CHECK(c.checked == 44 && c.present == 3 && c.missing_required == 40 && c.missing_optional == 1);
        VJ_CHECK(c.bad_shape == 1 && c.unexpected == 1 && !c.ok() && c.problems.size() <= 32);
        bool missing = false, shape = false, unexpected = false;
        for (const auto& s : c.problems) {
            missing |= s.find("missing missing.") != std::string::npos;
            shape |= s.find("shape bad.weight") != std::string::npos && s.find("[4,0]") != std::string::npos &&
                     s.find("[8,2]") != std::string::npos && s.find("[5,3]") != std::string::npos;
            unexpected |= s.find("unexpected extra.weight") != std::string::npos;
        }
        VJ_CHECK(missing && shape && unexpected);
        VJ_CHECK(c.problems == check_tensors(f, d).problems);
        Description clean;
        clean.tensors = {{"wild.weight", {{4, 0}}, true}};
        const auto u = check_tensors(f, clean);
        VJ_CHECK(u.ok() && u.unexpected == 3);
        std::remove(path.c_str());
    }
    // ---- qwen3.8-flash-next
    {
        std::string path;
        const Description d = roundtrip([](vjtest::GgufWriter& w) { flash_next_meta(w, true); }, "bp_flashnext", path);
        VJ_CHECK(d.blueprint == "qwen3.8-flash-next" && d.dims.n_layers == 8 && d.dims.nextn_layers == 1);
        VJ_CHECK(d.count(Mixer::Gdn) == 6 && d.count(Mixer::Gqa) == 2 && d.mixer[3] == Mixer::Gqa && d.count(Ffn::Moe) == 8);
        VJ_CHECK(d.dims.gdn_v_dim == 16 && d.tables.size() == 1 && d.tables[0].row_elems == 8 * 8);
        // No rope key in this header: llama.cpp's defaults, every layer rotating.
        VJ_CHECK(d.dims.rope_base == 10000.0f && d.dims.rope_dims == 0 && d.dims.rope_scaling_type.empty() &&
                 d.dims.rope_scale == 1.0f && d.dims.rope_orig_ctx == 0 && d.no_rope.empty());
        VJ_CHECK(d.dims.rms_eps == 1e-6f);  // no layer_norm_rms_epsilon key: llama.cpp's 1e-6 default
        GgufFile f;
        VJ_CHECK(f.open(path));
        ops::ModelDesc m;
        std::vector<std::string> notes;
        VJ_CHECK(lower(d, m, notes, &err) && m.n_layers() == 8 && m.moe.shared_ff == 32);
        VJ_CHECK(notes.size() == 1);  // only the host-resident PLE table
        plan_ok(m);
        stream_table(path, f, d, "ple");
        // Mutations: a required GDN tensor missing, a reshaped expert tensor, an unknown extra tensor.
        const std::string p2 = write([](vjtest::GgufWriter& w) { flash_next_meta(w, true); }, d.tensors, "bp_fn_bad",
                                     [](const std::string& n) { return n == "blk.0.attn_qkv.weight"; },
                                     [](std::string& n, std::vector<uint64_t>& ne) {
                                         if (n == "blk.5.ffn_up_exps.weight") ne[1] = 33;
                                         if (n == "blk.7.ffn_down_shexp.weight") n = "blk.7.ffn_down_shared.weight";
                                     });
        GgufFile g;
        VJ_CHECK(g.open(p2));
        const TensorCheck c = check_tensors(g, d);
        VJ_CHECK(!c.ok() && c.missing_required == 2 && c.bad_shape == 1 && c.unexpected == 1);
        universal::ExecutorOptions invalid;
        invalid.artifact = p2;
        std::string refusal;
        VJ_CHECK(!universal::open_executor(invalid, &refusal));
        VJ_CHECK(refusal.find("missing blk.0.attn_qkv.weight") != std::string::npos &&
                 refusal.find("shape blk.5.ffn_up_exps.weight") != std::string::npos &&
                 refusal.find("unexpected blk.7.ffn_down_shared.weight") != std::string::npos);
        std::printf("  flash-next mutations caught: %s; %s; %s\n", c.problems[0].c_str(), c.problems[1].c_str(), c.problems[2].c_str());
        std::remove(p2.c_str());
        std::remove(path.c_str());
        // No pattern key -> error, never a guess.
        const std::string p3 = write([](vjtest::GgufWriter& w) { flash_next_meta(w, false); },
                                     {{"token_embd.weight", {{64, 128}}, true}}, "bp_fn_nopat");
        GgufFile h;
        VJ_CHECK(h.open(p3));
        Description dx;
        VJ_CHECK(!describe(h, dx, &err) && err.find("full_attention_interval") != std::string::npos);
        std::remove(p3.c_str());
    }
    // ---- hy4-flash (hy_v4_flash, the real HY4-Flash layout)
    {
        std::string path;
        const Description d = roundtrip([](vjtest::GgufWriter& w) { hy4_meta(w, true); }, "bp_hy4", path);
        VJ_CHECK(d.blueprint == "hy4-flash" && d.dims.n_layers == 4 && d.count(Mixer::Mla) == 4);
        VJ_CHECK(d.q_heads == std::vector<uint32_t>({4, 4, 8, 8}) && d.dims.n_q_heads == 8);
        VJ_CHECK(d.sliding == std::vector<bool>({false, true, true, false}));
        VJ_CHECK(d.sparse_indexer == std::vector<bool>({true, false, false, true}));
        VJ_CHECK(d.ffn[0] == Ffn::Dense && d.count(Ffn::LatentMoe) == 3 && d.dims.latent == 32 && d.dims.shared_ff == 32);
        VJ_CHECK(d.dims.qk_nope == 16 && d.tables.size() == 1 && d.tables[0].rows == 132 && d.tables[0].row_elems == 8);
        VJ_CHECK(d.tokenizer_pre == "hy_v4");
        // 8 rotary dims of the 24-wide MLA key (partial rotary), base from rope.freq_base, every layer rotating.
        VJ_CHECK(d.dims.rope_dims == 8 && d.dims.qk_rope == 8 && d.dims.rope_base == 10000000.0f &&
                 d.dims.rope_scaling_type.empty() && d.dims.rope_scale == 1.0f && d.no_rope.empty());
        for (const auto& n : d.notes) std::printf("  hy4-flash note: %s\n", n.c_str());
        GgufFile f;
        VJ_CHECK(f.open(path));
        ops::ModelDesc m;
        std::vector<std::string> notes;
        VJ_CHECK(lower(d, m, notes, &err));
        VJ_CHECK(m.attn_q_heads == std::vector<uint32_t>({4, 4, 8, 8}) && m.attn.n_q_heads == 8);
        for (const auto& n : notes) std::printf("  hy4-flash lowering note: %s\n", n.c_str());
        plan_ok(m);
        stream_table(path, f, d, "engram");
        std::remove(path.c_str());
        for (int variant = 0; variant < 2; ++variant) {
            const std::string p = write([variant](vjtest::GgufWriter& w) { hy4_meta(w, variant == 1, variant == 0); },
                                        {{"token_embd.weight", {{64, 128}}, true}, {"output.weight", {{64, 128}}, true}}, "bp_hy4_bad");
            GgufFile g;
            VJ_CHECK(g.open(p));
            Description dx;
            VJ_CHECK(!describe(g, dx, &err));
            VJ_CHECK(err.find(variant == 0 ? "sliding_window_pattern" : "head_vocab_sizes") != std::string::npos);
            std::remove(p.c_str());
        }
    }
    // ---- qwen4exp (the real Qwen3.8-Flash-Next layout)
    {
        std::string path;
        const Description d = roundtrip(qwen4exp_meta, "bp_q4exp", path);
        VJ_CHECK(d.blueprint == "qwen4exp" && d.count(Mixer::Gdn) == 3 && d.count(Mixer::Gqa) == 1 && d.mixer[3] == Mixer::Gqa);
        VJ_CHECK(d.sparse_indexer == std::vector<bool>({false, false, false, true}) && d.dims.hc_streams == 4);
        VJ_CHECK(d.tables.size() == 1 && d.tables[0].rows == 46 && d.table_layers == std::vector<uint32_t>({1}));
        VJ_CHECK(d.dims.rope_base == 10000.0f && d.dims.rope_dims == 0 && d.dims.rope_scaling_type.empty() &&
                 d.dims.yarn_beta_fast == 32.0f && d.dims.yarn_ext_factor == -1.0f && d.no_rope.empty());
        for (const auto& n : d.notes) std::printf("  qwen4exp note: %s\n", n.c_str());
        ops::ModelDesc m;
        std::vector<std::string> notes;
        VJ_CHECK(lower(d, m, notes, &err));
        plan_ok(m);
        std::remove(path.c_str());
    }
    // ---- qwen3moe (llama.cpp Qwen3-MoE)
    {
        std::string path;
        const Description d = roundtrip(qwen3moe_meta, "bp_q3moe", path);
        VJ_CHECK(d.blueprint == "qwen3-moe" && d.count(Mixer::Gqa) == 2 && d.count(Ffn::Moe) == 2 && d.dims.n_experts == 8);
        ops::ModelDesc m;
        std::vector<std::string> notes;
        VJ_CHECK(lower(d, m, notes, &err) && notes.empty());
        plan_ok(m);
        std::remove(path.c_str());
    }
    // ---- qwen3.8-27b dense
    {
        std::string path;
        const Description d = roundtrip(dense_meta, "bp_dense", path);
        VJ_CHECK(d.blueprint == "qwen3.8-27b" && d.count(Mixer::Gqa) == 6 && d.count(Ffn::Dense) == 6 && d.tables.empty());
        // No rope key at all: every llama.cpp default (10000, full rotary, no scaling, yarn 32 / 1 / -1 / 1).
        VJ_CHECK(d.dims.rope_base == 10000.0f && d.dims.rope_dims == 0 && d.dims.rope_scaling_type.empty() &&
                 d.dims.rope_scale == 1.0f && d.dims.rope_orig_ctx == 0 && d.dims.yarn_beta_fast == 32.0f &&
                 d.dims.yarn_beta_slow == 1.0f && d.dims.yarn_ext_factor == -1.0f && d.dims.yarn_attn_factor == 1.0f);
        ops::ModelDesc m;
        std::vector<std::string> notes;
        VJ_CHECK(lower(d, m, notes, &err) && notes.empty() && m.dense_ff == 160);  // lossless
        plan_ok(m);
        GgufFile f;
        VJ_CHECK(f.open(path));
        VJ_CHECK(find_for(f) == find_by_name("qwen3.8-27b"));
        Description forced;  // a blueprint can be forced by name regardless of general.architecture
        VJ_CHECK(!describe(f, forced, &err, find_by_name("hy4-flash")));
        std::remove(path.c_str());
    }
    // ---- RoPE metadata: every rope.* key llama.cpp reads, and the partial-rotary width
    {
        const std::vector<TensorSpec> embed = {{"token_embd.weight", {{64, 128}}, true},
                                               {"output.weight", {{64, 128}}, true}};
        const std::string p = write(dense_rope_meta, embed, "bp_rope");
        GgufFile f;
        VJ_CHECK(f.open(p));
        Description d;
        VJ_CHECK(describe(f, d, &err));
        VJ_CHECK(d.dims.rope_base == 1000000.0f && d.dims.rope_dims == 8 && d.dims.head_dim == 16);
        VJ_CHECK(d.dims.rms_eps == 1e-5f);  // GGUF attention.layer_norm_rms_epsilon, not the 1e-6 default
        VJ_CHECK(d.dims.rope_scaling_type == "yarn" && d.dims.rope_scale == 4.0f && d.dims.rope_orig_ctx == 8192);
        VJ_CHECK(d.dims.yarn_beta_fast == 16.0f && d.dims.yarn_beta_slow == 0.5f && d.dims.yarn_ext_factor == 1.0f);
        VJ_CHECK(std::fabs(d.dims.rope_attn_factor - 1.25f) < 1e-6f);
        VJ_CHECK(std::fabs(d.dims.yarn_attn_factor - 0.707f) < 1e-6f);
        std::printf("  rope metadata: base %.0f, %u of %u dims, %s x%.0f over %u tokens, yarn beta %.0f/%.1f ext %.0f"
                    " attn %.3f yarn_attn %.3f\n",
                    double(d.dims.rope_base), d.dims.rope_dims, d.dims.head_dim, d.dims.rope_scaling_type.c_str(),
                    double(d.dims.rope_scale), d.dims.rope_orig_ctx, double(d.dims.yarn_beta_fast),
                    double(d.dims.yarn_beta_slow), double(d.dims.yarn_ext_factor), double(d.dims.rope_attn_factor),
                    double(d.dims.yarn_attn_factor));
        std::remove(p.c_str());
    }
    // ---- per-layer masks stored as GGUF bool arrays, the encoding the real hy_v4_flash header uses
    {
        const std::string p = hy4_bool_mask_file();
        GgufFile f;
        VJ_CHECK(f.open(p));
        Description d;
        VJ_CHECK(describe(f, d, &err));
        VJ_CHECK(d.blueprint == "hy4-flash" && d.dims.n_layers == 4);
        VJ_CHECK(d.sliding == std::vector<bool>({false, true, true, false}));
        VJ_CHECK(d.sparse_indexer == std::vector<bool>({true, false, false, true}));
        VJ_CHECK(d.no_rope.empty());  // no attention.rope_pattern: every layer rotates
        std::printf("  bool-array masks: 2 sliding layers, 2 QSA indexer layers, same masks as the int32 encoding\n");
        std::remove(p.c_str());
    }
    {
        vjtest::GgufWriter w;
        w.kv_str("general.architecture", "unknownarch");
        w.tensor("token_embd.weight", {64, 128}, 0, std::vector<uint8_t>(64 * 128 * 4));
        const std::string p = scratch_write(w.build(), "bp_unknown");
        GgufFile f;
        VJ_CHECK(f.open(p));
        Description d;
        VJ_CHECK(!describe(f, d, &err) && err.find("no blueprint") != std::string::npos);
        std::remove(p.c_str());
    }
    std::printf("test_model_blueprints: flash-next / hy4-flash / qwen4exp / qwen3moe / 27b descriptors, tensor maps, mutations, lowering, "
                "planner, PLE + Engram row streaming, RoPE metadata, bool-array masks OK\nPASS\n");
    return 0;
}
