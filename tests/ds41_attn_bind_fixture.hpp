// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "core/ds41_bringup.hpp"
#include "core/vm_ds41_dispatch.hpp"
#include "tests/test_common.hpp"
#include <algorithm>
#include <cstdio>
#include <filesystem>
#include <string>
#include <vector>
#include <unistd.h>

namespace ds41_attn_test {
using namespace vegajet;
using namespace vmplan;
namespace mf = vjpack::manifest;
inline constexpr uint32_t kLayers = 2, kTp = 3, kCtx = 256;
inline constexpr uint64_t kArena = 61ull << 29;
inline constexpr auto kQ8 = quant::NativeFormat::VJ_Q8_DP4A;
inline constexpr auto kW4 = quant::NativeFormat::VJ_Q4_DOT8;

struct Fixture {
    std::string path;
    blueprint::Description desc;
    ops::ModelDesc model;
    std::vector<universal::TensorSpec> tensors;
    mf::Index index;

    Fixture() {
        char tmp[] = "ds41-attn-chain-XXXXXX";
        const char* dir = ::mkdtemp(tmp);
        VJ_CHECK(dir);
        path = dir;
        desc.blueprint = "vj-sub4-pack";
        desc.arch = "deepseek_v4";
        auto& d = desc.dims;
        d.n_layers = kLayers; d.d_model = 5120; d.vocab = 32;
        d.n_q_heads = 64; d.n_kv_heads = 1; d.swa_window = 128;
        d.head_dim = d.kv_lora = d.v_head_dim = 512; d.q_lora = 1280;
        d.qk_rope = d.rope_dims = 64; d.qk_nope = 448;
        d.hc_streams = 4; d.hc_rank = 24; d.rms_eps = 1e-20f;
        desc.mixer.assign(kLayers, blueprint::Mixer::Mla);
        desc.ffn.assign(kLayers, blueprint::Ffn::Moe);
        desc.sliding.assign(kLayers, true);
        desc.sparse_indexer = {true, false};
        model.arch = desc.arch; model.d_model = d.d_model; model.vocab = d.vocab;
        model.mixer.assign(kLayers, ops::MixerKind::Mla); model.ffn.assign(kLayers, ops::FfnKind::Moe);
        blueprint::TableSpec table;
        table.tensor = "token_embd.weight"; table.rows = d.vocab; table.row_elems = d.d_model; table.purpose = "embed";
        desc.tables.push_back(table);
        add(table.tensor, d.d_model, d.vocab);
        for (uint32_t l = 0; l < kLayers; ++l) {
            const std::string p = "blk." + std::to_string(l) + ".";
            add(p + "hc_attn_fn.weight", 20480, 24);
            add(p + "hc_attn_scale.weight", 3);
            add(p + "hc_attn_base.weight", 24);
            add(p + "attn_norm.weight", 5120);
            add(p + "attn_q_a.weight", 5120, 1280, int(kQ8));
            add(p + "attn_q_a_norm.weight", 1280);
            add(p + "attn_q_b.weight", 1280, 32768, int(kW4));
            add(p + "attn_kv.weight", 5120, 512, int(kQ8));
            add(p + "attn_kv_norm.weight", 512);
            add(p + "attn_sinks.weight", 64);
            add(p + "attn_o_a.weight", 4096, 8192, -1, true);
            add(p + "attn_o_b.weight", 8192, 5120, int(kW4));
        }
        add("blk.0.attn_comp_kv.weight", 5120, 512, int(kQ8));
        add("blk.0.attn_comp_gate.weight", 5120, 512, int(kQ8));
        add("blk.0.attn_comp_norm.weight", 512);
        add("blk.0.indexer.attn_q_b.weight", 1280, 4096, int(kQ8));
        add("blk.0.indexer.proj.weight", 5120, 32, int(kQ8));
        add("blk.0.indexer.attn_k.weight", 512, 128, int(kQ8));
        add("blk.0.indexer.k_norm.weight", 128);
        mf::Manifest man;
        man.arch = desc.arch; man.n_layer = kLayers; man.n_embd = d.d_model;
        man.data_shards = {"test.vjdata"}; man.data_bytes = index.data_bytes;
        mf::Pattern embedding;
        embedding.pattern = table.tensor; embedding.role = "embed"; embedding.src_dtype = embedding.format = "F32";
        embedding.rows = d.vocab; embedding.cols = d.d_model; embedding.count = 1;
        embedding.bytes_each = uint64_t(d.vocab) * d.d_model * 4;
        man.patterns.push_back(embedding);
        std::string why;
        VJ_CHECK(man.save(path, &why) && index.save(path, &why));
        // Dispatch only; the tiny pack uses sparse zero payloads and no source checkpoint.
        const auto file = path + "/test.vjdata";
        auto* payload = std::fopen(file.c_str(), "wb");
        VJ_CHECK(payload && std::fclose(payload) == 0);
        VJ_CHECK(::truncate(file.c_str(), static_cast<off_t>(index.data_bytes)) == 0);
    }
    ~Fixture() { std::filesystem::remove_all(path); }

    void add(const std::string& name, uint64_t cols, uint64_t rows = 0, int format = -1, bool woa = false) {
        universal::TensorSpec t;
        t.name = name; t.role = universal::classify_tensor(name); t.shape = {cols};
        t.disk_type = uint32_t(woa ? quant::DiskQuantType::F8_E4M3 : format == int(kQ8) ? quant::DiskQuantType::Q8_0
                                                                                          : quant::DiskQuantType::F32);
        if (rows) t.shape.push_back(rows);
        const auto insert = [&](mf::IndexEntry e) {
            e.offset = index.data_bytes;
            index.data_bytes += e.bytes;
            index.entries.push_back(std::move(e));
        };
        if (woa) {
            t.fp8_native_weight = true; t.scale_block_rows = t.scale_block_cols = 32;
            t.scale_name = name + ".scale";
            insert({t.scale_name, 0, rows / 32 * (cols / 32), rows / 32, cols / 32, 0,
                    mf::kIndexVerbatimFormat, 0});
        }
        const uint64_t n = cols * std::max<uint64_t>(rows, 1);
        const uint64_t bytes = woa ? n : (format == int(kW4) ? n / 2 + n / 16 : format == int(kQ8) ? n + n / 16 : n * 4);
        const bool converted = format == int(kW4);
        insert({name, 0, bytes, rows ? rows : cols, rows ? cols : 1, converted ? 32u : 0u,
                converted ? uint32_t(format) : mf::kIndexVerbatimFormat, t.disk_type, false, converted});
        tensors.push_back(t);
        blueprint::TensorSpec bt;
        bt.name = name; bt.shapes.push_back(t.shape); desc.tensors.push_back(std::move(bt));
    }
};

inline TokenPlan plan_of() {
    Ds41Spec s;
    s.toggles = ds41_toggles_from_env();
    s.toggles.trunk_gemv = s.toggles.hc_fused = s.toggles.fuse_rope_ring = true;
    s.cfg.n_layers = kLayers; s.cfg.kv_source_layers = {0}; s.cfg.index_source_layers = {0};
    s.cfg.rope_theta = 10000; s.cfg.compress_rope_theta = 160000; s.cfg.norm_eps = 1e-20;
    s.cfg.swiglu_limit = s.swiglu_limit = 10.0f; s.cfg.route_scale = s.route_scale = 1.5f;
    s.hidden = 5120; s.heads = 64; s.window = s.cfg.window_size = 128;
    s.head_dim = 512; s.rope = 64; s.q_lora = 1280; s.o_lora = 1024; s.o_groups = 8;
    s.hc = 4; s.hc_iters = 20; s.n_experts = 136; s.top_k = 6; s.norm_topk_prob = true;
    s.idx_heads = 32; s.idx_dim = 128; s.idx_topk = 512; s.vocab = 32;
    for (uint32_t l = 0; l < kLayers; ++l) {
        Ds41LayerSpec layer;
        layer.id = static_cast<int>(l); layer.ratio = 2;
        layer.t["attn_norm.weight"] = {};
        layer.kv_source = layer.index_source = l == 0;
        if (layer.kv_source) for (const char* role : {"attn_comp_kv.weight", "attn_comp_gate.weight", "indexer.attn_k.weight"})
            layer.t[role] = {};
        s.layers.push_back(layer);
        s.selection_backbone.push_back(layer.id);
    }
    TokenPlan plan = lower_ds41(s, Ds41Recipe::DTrunkW4, kTp);
    VJ_CHECK(plan.shard_attn_tp3 && plan.complete());
    // Keep each attention half through its real wo_b AllReduce. No mock packet
    // descriptors: only the FFN/head launches are omitted from this fixture.
    std::vector<Launch> attn;
    for (uint32_t l = 0; l < kLayers; ++l)
        for (const auto& launch : plan.launches) {
            if (launch.layer != static_cast<int32_t>(l)) continue;
            attn.push_back(launch);
            // Attention's pre coefficients are normally consumed by the FFN.
            // Preserve their allocation/ABI but mark them as fixture sinks.
            if (launch.tag == vmds41::kTagHcPreFused)
                for (auto& io : attn.back().io)
                    if (io.rfind("apre,", 0) == 0) io.replace(0, 4, "!apre" + std::to_string(l));
            if (launch.tag == vmds41::kTagHcPostArFused) break;
        }
    plan.launches = std::move(attn);
    plan.host_writes = {"$hc", "$premix0", "$fpre"};
    return plan;
}

}  // namespace ds41_attn_test
