// SPDX-License-Identifier: AGPL-3.0-only
// Container-level coverage for the safetensors reader, its blockwise-quant geometry, the descriptor built
// from it, and the converted-pack manifest round trip. Everything is synthesised on disk here: the point is
// that the reader is driven by the container's own declarations, so a file written by this test is as valid
// an input as a published checkpoint.
#include "core/rig_planner.hpp"
#include "core/safetensors_reader.hpp"
#include "core/vjpack_manifest.hpp"
#include "tests/test_common.hpp"

#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

namespace fs = std::filesystem;

void put_u64(std::ofstream& f, uint64_t v) {
    for (int i = 0; i < 8; ++i) f.put(static_cast<char>((v >> (8 * i)) & 0xFF));
}

// Writes one shard: a header describing `entries`, then the payloads back to back.
void write_shard(const std::string& path, const std::string& header, const std::vector<std::string>& payloads) {
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    VJ_CHECK(f.good());
    put_u64(f, header.size());
    f.write(header.data(), static_cast<std::streamsize>(header.size()));
    for (const auto& p : payloads) f.write(p.data(), static_cast<std::streamsize>(p.size()));
    VJ_CHECK(f.good());
}

std::string tensor_json(const std::string& dtype, const std::string& shape, size_t begin, size_t end) {
    return "{\"dtype\":\"" + dtype + "\",\"shape\":" + shape + ",\"data_offsets\":[" + std::to_string(begin) +
           "," + std::to_string(end) + "]}";
}

void test_reader_and_descriptor() {
    const fs::path dir = fs::temp_directory_path() / "vj_safetensors_case";
    fs::remove_all(dir);
    fs::create_directories(dir);

    // Two tensors that look like a routed expert bank and its blockwise scale grid, plus a norm vector, split
    // over two shards so the index path is exercised rather than the single-file one.
    const size_t rows = 256, cols = 256;  // 256x256 weights, [128,128] blocks -> a 2x2 scale grid
    std::string w1(rows * cols, '\0');
    for (size_t i = 0; i < w1.size(); ++i) w1[i] = static_cast<char>(i % 251);
    std::string s1(2 * 2 * 4, '\0');
    {
        const float scale = 0.5f;
        std::memcpy(s1.data(), &scale, 4);
    }
    const std::string norm(4 * 2, '\0');  // BF16 vector of 4
    // A compressed-KV projection: 32 output rows, which is the narrow end of this layer's KV path.
    std::string kv(32 * 256, '\0');
    for (size_t i = 0; i < kv.size(); ++i) kv[i] = static_cast<char>(i % 7);

    std::string h0 = "{";
    h0 += "\"model.layers.3.block_sparse_moe.experts.0.w1.weight\":" + tensor_json("F8_E4M3", "[256,256]", 0, w1.size()) + ",";
    h0 += "\"model.layers.3.block_sparse_moe.experts.0.w1.weight_scale_inv\":" +
          tensor_json("F32", "[2,2]", w1.size(), w1.size() + s1.size()) + ",";
    h0 += "\"model.layers.3.self_attn.kv_a_proj_with_mqa.weight\":" +
          tensor_json("F8_E4M3", "[32,256]", w1.size() + s1.size(), w1.size() + s1.size() + kv.size());
    h0 += "}";
    std::string h1 = "{";
    h1 += "\"model.layers.3.input_layernorm.weight\":" + tensor_json("BF16", "[4]", 0, norm.size());
    h1 += "}";
    write_shard((dir / "model-00001-of-00002.safetensors").string(), h0, {w1, s1, kv});
    write_shard((dir / "model-00002-of-00002.safetensors").string(), h1, {norm});

    {
        std::ofstream idx(dir / "model.safetensors.index.json");
        idx << "{\"metadata\":{\"total_size\":1},\"weight_map\":{"
            << "\"model.layers.3.block_sparse_moe.experts.0.w1.weight\":\"model-00001-of-00002.safetensors\","
            << "\"model.layers.3.block_sparse_moe.experts.0.w1.weight_scale_inv\":\"model-00001-of-00002.safetensors\","
            << "\"model.layers.3.self_attn.kv_a_proj_with_mqa.weight\":\"model-00001-of-00002.safetensors\","
            << "\"model.layers.3.input_layernorm.weight\":\"model-00002-of-00002.safetensors\"}}";
    }
    {
        std::ofstream cfg(dir / "config.json");
        cfg << "{\"architectures\":[\"Tiny5_5_MoeForCausalLM\"],\"num_hidden_layers\":4,"
            << "\"hidden_size\":256,\"num_attention_heads\":4,\"num_key_value_heads\":1,"
            << "\"head_dim\":64,\"max_position_embeddings\":32768,\"n_routed_experts\":8,"
            << "\"num_experts_per_tok\":2,\"qk_rope_head_dim\":16,"
            << "\"compress_ratios\":[128,128,128,128],"
            << "\"quantization_config\":{\"fmt\":\"e4m3\",\"scale_fmt\":\"ue8m0\","
            << "\"quant_method\":\"fp8\",\"weight_block_size\":[128,128]}}";
    }

    vegajet::SafetensorsSet s;
    VJ_CHECK(s.open(dir.string()));
    VJ_CHECK(s.shards().size() == 2);
    VJ_CHECK(s.tensors().size() == 4);

    // Declared geometry is carried, not guessed.
    const vegajet::StTensor* w = s.tensor("model.layers.3.block_sparse_moe.experts.0.w1.weight");
    VJ_CHECK(w && w->dtype == "F8_E4M3" && w->n_dims == 2 && w->ne[0] == 256 && w->ne[1] == 256);
    VJ_CHECK(w->n_bytes == rows * cols);
    VJ_CHECK(w->disk_type == static_cast<uint32_t>(vegajet::GgmlType::F8_E4M3));

    const vegajet::StTensor* sc = s.scale_of(w->name);
    VJ_CHECK(sc && sc->dtype == "F32");

    VJ_CHECK(s.block_quant().present && s.block_quant().declared);
    VJ_CHECK(s.block_quant().fmt == "e4m3" && s.block_quant().scale_fmt == "ue8m0");
    VJ_CHECK(s.block_quant().block[0] == 128 && s.block_quant().block[1] == 128);

    uint64_t block[2] = {0, 0};
    VJ_CHECK(vegajet::SafetensorsSet::infer_block(*w, *sc, block));
    VJ_CHECK(block[0] == 128 && block[1] == 128);

    // Payload reads land on the right bytes: the last code of the weight is ours, the scale is the one written.
    std::vector<uint8_t> tail(1);
    VJ_CHECK(s.read_range(*w, w->n_bytes - 1, tail.data(), 1));
    VJ_CHECK(static_cast<uint8_t>(tail[0]) == static_cast<uint8_t>((w1.size() - 1) % 251));
    float scale = 0;
    VJ_CHECK(s.read(*sc, &scale));
    VJ_CHECK(scale == 0.5f);

    // Descriptor: architecture key normalised, roles from names/rank, KV from the declared compression list.
    vegajet::rig::ModelSummary m;
    std::string err;
    VJ_CHECK(vegajet::rig::summarize_safetensors(s, m, &err));
    VJ_CHECK(m.arch == "tiny5_5_moe");
    VJ_CHECK(m.n_layer == 4 && m.n_embd == 256 && m.n_ctx_train == 32768);
    VJ_CHECK(m.n_expert == 8 && m.n_expert_used == 2);
    VJ_CHECK(m.n_head_kv == 1);
    VJ_CHECK(m.n_kv_layers == 1);
    VJ_CHECK(m.n_compressed_kv_layers == 1);
    // One KV-bearing layer, 256-wide latent over 128 tokens plus the declared 16 rope elements, rounded up.
    VJ_CHECK(m.kv_elems_per_token == (32 + 16 + 127) / 128);
    VJ_CHECK(vegajet::rig::classify_tensor(w->name, 2) == vegajet::rig::Kind::RoutedExpert);
    VJ_CHECK(vegajet::rig::classify_tensor(sc->name, 2) == vegajet::rig::Kind::Norm);
    VJ_CHECK(vegajet::rig::classify_tensor("model.embed_tokens.weight", 2) == vegajet::rig::Kind::Embed);
    VJ_CHECK(vegajet::rig::classify_tensor("lm_head.weight", 2) == vegajet::rig::Kind::Output);
    VJ_CHECK(vegajet::rig::classify_tensor("model.layers.3.block_sparse_moe.gate.weight", 2) ==
             vegajet::rig::Kind::Router);

    fs::remove_all(dir);
}

void test_missing_shard_fails_closed() {
    const fs::path dir = fs::temp_directory_path() / "vj_safetensors_missing";
    fs::remove_all(dir);
    fs::create_directories(dir);
    {
        std::ofstream idx(dir / "model.safetensors.index.json");
        idx << "{\"weight_map\":{\"a.weight\":\"model-00001-of-00001.safetensors\"}}";
    }
    vegajet::SafetensorsSet s;
    VJ_CHECK(!s.open(dir.string()));
    VJ_CHECK(s.error().find("missing shard") != std::string::npos);
    fs::remove_all(dir);
}

void test_manifest_round_trip() {
    const fs::path dir = fs::temp_directory_path() / "vj_pack_manifest";
    fs::remove_all(dir);
    fs::create_directories(dir);

    vegajet::vjpack::manifest::Manifest in;
    in.arch = "tiny5_5_moe";
    in.source_dir = "source";
    in.source_shards = 2;
    in.source_tensors = 3;
    in.source_bytes = 1000;
    in.block_quant.present = true;
    in.block_quant.declared = true;
    in.block_quant.fmt = "e4m3";
    in.block_quant.scale_fmt = "ue8m0";
    in.block_quant.block[0] = in.block_quant.block[1] = 128;
    in.n_layer = 4;
    in.n_embd = 256;
    in.n_head = 4;
    in.n_head_kv = 1;
    in.head_dim = 64;
    in.n_ctx_train = 32768;
    in.n_expert = 8;
    in.n_expert_used = 2;
    in.kv_elems_per_token = 3;
    in.n_kv_layers = 1;
    in.data_shards = {"pack-0000.vjdata"};
    in.data_bytes = 4096;

    vegajet::vjpack::manifest::Pattern expert;
    expert.pattern = "model.layers.N.block_sparse_moe.experts.N.w1.weight";
    expert.role = "routed-expert";
    expert.src_dtype = "F8_E4M3";
    expert.format = "VJ_Q2_DOT8";
    expert.group = 128;
    expert.rows = 256;
    expert.cols = 256;
    expert.count = 8;
    expert.bytes_each = 1024;
    in.patterns.push_back(expert);
    vegajet::vjpack::manifest::Pattern drafter = expert;
    drafter.pattern = "drafter.weight";
    drafter.drafter = true;
    drafter.count = 2;
    in.patterns.push_back(drafter);
    in.formats.push_back({"VJ_Q2_DOT8", 128, 10, 10240});

    std::string err;
    VJ_CHECK(in.save(dir.string(), &err));

    vegajet::vjpack::manifest::Manifest out;
    VJ_CHECK(out.load(dir.string(), &err));
    VJ_CHECK(out.arch == in.arch && out.source_shards == 2 && out.source_tensors == 3);
    VJ_CHECK(out.block_quant.present && out.block_quant.block[1] == 128);
    VJ_CHECK(out.n_layer == 4 && out.n_expert == 8 && out.kv_elems_per_token == 3);
    VJ_CHECK(out.data_shards.size() == 1 && out.data_shards[0] == "pack-0000.vjdata");
    VJ_CHECK(out.patterns.size() == 2);
    VJ_CHECK(out.tensors() == 10);
    VJ_CHECK(out.weights_bytes() == 8 * 1024 + 2 * 1024);
    VJ_CHECK(out.drafter_tensors() == 2 && out.drafter_bytes() == 2 * 1024);
    VJ_CHECK(out.formats.size() == 1 && out.formats[0].group == 128);

    // A directory that is not a pack is refused rather than reported as an empty one.
    fs::remove(dir / "pack.json");
    vegajet::vjpack::manifest::Manifest none;
    VJ_CHECK(!none.load(dir.string()));
    fs::remove_all(dir);
}

}  // namespace

// Real DeepSeek-V4.1-1214 naming: "<stem>.weight" pairs with "<stem>.scale" (no ".weight" kept on the scale),
// plus the ".scale_inv" / "_scale" stem aliases. Three-tensor fixture per alias; a lookalike must not resolve.
void test_scale_of_stem_aliases() {
    const fs::path dir = fs::temp_directory_path() / "vj_scale_of_stem_case";
    fs::remove_all(dir);
    fs::create_directories(dir);
    const std::string w(16, '\0'), sc(4, '\0');
    std::string h = "{";
    h += "\"layers.0.ffn.experts.0.w1.weight\":" + tensor_json("I8", "[4,4]", 0, 16) + ",";
    h += "\"layers.0.ffn.experts.0.w1.scale\":" + tensor_json("F8_E8M0", "[2,2]", 16, 20) + ",";
    h += "\"layers.1.attn.wq_b.weight\":" + tensor_json("F8_E4M3", "[4,4]", 20, 36) + ",";
    h += "\"layers.1.attn.wq_b.scale_inv\":" + tensor_json("F8_E8M0", "[2,2]", 36, 40) + ",";
    h += "\"head.weight\":" + tensor_json("BF16", "[2,2]", 40, 48) + ",";  // no scale at all
    h += "\"mtp.0.proj.weight\":" + tensor_json("F8_E4M3", "[4,4]", 48, 64) + ",";
    h += "\"mtp.0.proj.scales\":" + tensor_json("F8_E8M0", "[2,2]", 64, 68) + ",";  // not an alias: must NOT resolve
    h += "\"layers.2.ffn.w2.weight\":" + tensor_json("F8_E4M3", "[4,4]", 68, 84) + ",";
    h += "\"layers.2.ffn.w2_scale\":" + tensor_json("F8_E8M0", "[2,2]", 84, 88);
    h += "}";
    write_shard((dir / "model.safetensors").string(), h, {w, sc, w, sc, std::string(8, '\0'), w, sc, w, sc});
    vegajet::SafetensorsSet s;
    VJ_CHECK(s.open(dir.string()));
    const auto* a = s.scale_of("layers.0.ffn.experts.0.w1.weight");
    VJ_CHECK(a && a->name == "layers.0.ffn.experts.0.w1.scale" && a->dtype == "F8_E8M0");
    const auto* b = s.scale_of("layers.1.attn.wq_b.weight");
    VJ_CHECK(b && b->name == "layers.1.attn.wq_b.scale_inv");
    VJ_CHECK(s.scale_of("head.weight") == nullptr);
    VJ_CHECK(s.scale_of("mtp.0.proj.weight") == nullptr);
    const auto* c = s.scale_of("layers.2.ffn.w2.weight");  // "<stem>_scale" alias
    VJ_CHECK(c && c->name == "layers.2.ffn.w2_scale");
    VJ_CHECK(s.scale_of("weight") == nullptr);
    fs::remove_all(dir);
}

int main() {
    test_reader_and_descriptor();
    test_scale_of_stem_aliases();
    test_missing_shard_fails_closed();
    test_manifest_round_trip();
    std::printf("test_safetensors_reader: ok\n");
    return 0;
}
