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

#include <fcntl.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>

using namespace vegajet;
using namespace vegajet::blueprint;

namespace {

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
    return vjtest::write_temp(w.build(), tag);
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
    return vjtest::write_temp(r.build(2 * row), "bp_hy4_boolmask");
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

} // namespace

int main() {
    VJ_CHECK(blueprints().size() == 11 && find_by_name("hy4-flash") && find_by_name("qwen4exp") &&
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
        const std::string p = vjtest::write_temp(w.build(), "bp_unknown");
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
