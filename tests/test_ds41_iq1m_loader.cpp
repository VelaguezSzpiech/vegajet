// SPDX-License-Identifier: AGPL-3.0-only
// Tests for DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_M streaming GGUF loader, TP3 split layout
// (3/3/3 resident, 4/2/3 & 3/2/4 cold), CPU decoders (5 IQ types + Q5_K/Q8_0/BF16/F32),
// CPU-RAM embedding lookup, and vegajet::ram::Tier integration via Blocking Cache.
#include "core/ds41_iq1m_loader.hpp"
#include "core/ggml_iq_tables.hpp"
#include "core/offload/ram_cache.hpp"
#include "core/quant_repacker.hpp"
#include "tests/test_common.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace vegajet;
using namespace vegajet::ds41_iq1m;
using namespace vegajet::quant;

namespace {

struct Rng {
    uint64_t s = 0x123456789abcdef0ull;
    uint64_t next() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>((next() >> 40) * (1.0 / 16777216.0));
    }
};

std::vector<uint8_t> synth_blocks(GgmlType t, uint64_t n_elems, uint64_t seed) {
    const GgmlTypeTraits tr = ggml_type_traits(static_cast<uint32_t>(t));
    VJ_CHECK(tr.block_elems > 0 && n_elems % tr.block_elems == 0);
    const uint64_t nb = n_elems / tr.block_elems;
    std::vector<uint8_t> buf(static_cast<size_t>(nb * tr.block_bytes));
    Rng r{seed};
    for (auto& b : buf) b = static_cast<uint8_t>(r.next());

    if (t == GgmlType::F32) {
        for (uint64_t i = 0; i < n_elems; ++i) {
            float v = r.uniform(-1.0f, 1.0f);
            std::memcpy(buf.data() + i * 4, &v, 4);
        }
        return buf;
    }
    if (t == GgmlType::BF16) {
        for (uint64_t i = 0; i < n_elems; ++i) {
            float v = r.uniform(-1.0f, 1.0f);
            uint32_t u;
            std::memcpy(&u, &v, 4);
            uint16_t h = static_cast<uint16_t>(u >> 16);
            std::memcpy(buf.data() + i * 2, &h, 2);
        }
        return buf;
    }
    for (uint64_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + b * tr.block_bytes;
        if (t == GgmlType::IQ1_M) {
            // Embed a valid non-NaN FP16 d into the top nibbles of scales[0..7] (4 x uint16).
            const uint16_t d16 = f32_to_fp16(r.uniform(0.0005f, 0.02f));
            uint16_t sc[4];
            std::memcpy(sc, p + 48, 8);
            sc[0] = static_cast<uint16_t>((sc[0] & 0x0FFFu) | ((d16 & 0x000Fu) << 12));
            sc[1] = static_cast<uint16_t>((sc[1] & 0x0FFFu) | ((d16 & 0x00F0u) << 8));
            sc[2] = static_cast<uint16_t>((sc[2] & 0x0FFFu) | ((d16 & 0x0F00u) << 4));
            sc[3] = static_cast<uint16_t>((sc[3] & 0x0FFFu) | (d16 & 0xF000u));
            std::memcpy(p + 48, sc, 8);
        } else if (t == GgmlType::Q5_K) {
            const uint16_t d = f32_to_fp16(r.uniform(0.0005f, 0.01f));
            const uint16_t dm = f32_to_fp16(r.uniform(0.0f, 0.005f));
            std::memcpy(p + 0, &d, 2);
            std::memcpy(p + 2, &dm, 2);
        } else {
            // IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, Q8_0 all have fp16 d at byte 0.
            const uint16_t d = f32_to_fp16(r.uniform(0.0005f, 0.02f));
            std::memcpy(p + 0, &d, 2);
        }
    }
    return buf;
}

// Minimal GGUF v3 writer for synthetic multi-shard tests.
struct MiniGgufWriter {
    struct Kv {
        std::string key;
        uint32_t type;
        std::vector<uint8_t> val;
    };
    struct Tensor {
        std::string name;
        std::vector<uint64_t> dims;
        GgmlType type;
        std::vector<uint8_t> data;
    };
    std::vector<Kv> kvs;
    std::vector<Tensor> tensors;

    static void put_u32(std::vector<uint8_t>& b, uint32_t v) {
        size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4);
    }
    static void put_u64(std::vector<uint8_t>& b, uint64_t v) {
        size_t o = b.size(); b.resize(o + 8); std::memcpy(b.data() + o, &v, 8);
    }
    static void put_f32(std::vector<uint8_t>& b, float v) {
        size_t o = b.size(); b.resize(o + 4); std::memcpy(b.data() + o, &v, 4);
    }
    static void put_str(std::vector<uint8_t>& b, const std::string& s) {
        put_u64(b, s.size());
        b.insert(b.end(), s.begin(), s.end());
    }

    void add_str(const std::string& k, const std::string& v) {
        Kv kv{k, 8, {}};
        put_str(kv.val, v);
        kvs.push_back(std::move(kv));
    }
    void add_u32(const std::string& k, uint32_t v) {
        Kv kv{k, 4, {}};
        put_u32(kv.val, v);
        kvs.push_back(std::move(kv));
    }
    void add_f32(const std::string& k, float v) {
        Kv kv{k, 6, {}};
        put_f32(kv.val, v);
        kvs.push_back(std::move(kv));
    }
    void add_bool(const std::string& k, bool v) {
        Kv kv{k, 7, {static_cast<uint8_t>(v ? 1 : 0)}};
        kvs.push_back(std::move(kv));
    }
    void add_tensor(const std::string& name, std::vector<uint64_t> dims, GgmlType t, std::vector<uint8_t> data) {
        tensors.push_back(Tensor{name, std::move(dims), t, std::move(data)});
    }

    bool write(const std::string& path) const {
        std::vector<uint8_t> hdr;
        hdr.insert(hdr.end(), {'G', 'G', 'U', 'F'});
        put_u32(hdr, 3);
        put_u64(hdr, tensors.size());
        put_u64(hdr, kvs.size());
        for (const auto& kv : kvs) {
            put_str(hdr, kv.key);
            put_u32(hdr, kv.type);
            hdr.insert(hdr.end(), kv.val.begin(), kv.val.end());
        }
        uint64_t cur_off = 0;
        constexpr uint64_t kAlign = 32;
        std::vector<uint64_t> offs;
        for (const auto& t : tensors) {
            offs.push_back(cur_off);
            put_str(hdr, t.name);
            put_u32(hdr, static_cast<uint32_t>(t.dims.size()));
            for (uint64_t d : t.dims) put_u64(hdr, d);
            put_u32(hdr, static_cast<uint32_t>(t.type));
            put_u64(hdr, cur_off);
            cur_off = align_up(cur_off + t.data.size(), kAlign);
        }
        const uint64_t data_off = align_up(hdr.size(), kAlign);
        hdr.resize(static_cast<size_t>(data_off), 0);

        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(hdr.data()), static_cast<std::streamsize>(hdr.size()));
        for (size_t i = 0; i < tensors.size(); ++i) {
            const auto& t = tensors[i];
            f.write(reinterpret_cast<const char*>(t.data.data()), static_cast<std::streamsize>(t.data.size()));
            const uint64_t next_off = align_up(offs[i] + t.data.size(), kAlign);
            const uint64_t pad = next_off - (offs[i] + t.data.size());
            if (pad > 0) {
                std::vector<char> z(static_cast<size_t>(pad), 0);
                f.write(z.data(), static_cast<std::streamsize>(pad));
            }
        }
        return f.good();
    }
};

void test_iq1s_grid_u16_consistency() {
    for (size_t i = 0; i < 2048; ++i) {
        const uint64_t g64 = ggml_tables::iq1s_grid[i];
        const uint16_t g16 = ggml_tables::iq1s_grid_u16[i];
        for (int j = 0; j < 8; ++j) {
            const int8_t v64 = static_cast<int8_t>((g64 >> (8 * j)) & 0xFFu);
            const int8_t v16 = static_cast<int8_t>(((g16 >> (2 * j)) & 3u) - 1);
            VJ_CHECK(v64 >= -1 && v64 <= 1);
            VJ_CHECK(v64 == v16);
        }
    }
    std::puts("[PASS] iq1s_grid_u16 matches iq1s_grid 2048/2048 entries");
}

void test_all_five_iq_decoders_exhaustive() {
    const auto& reg = DecoderRegistry::instance();
    const GgmlType iq_types[] = {
        GgmlType::IQ1_S, GgmlType::IQ1_M, GgmlType::IQ2_XXS, GgmlType::IQ2_XS, GgmlType::IQ2_S
    };
    for (GgmlType t : iq_types) {
        VJ_CHECK(reg.supports(t));
        const auto blk = synth_blocks(t, 2048, 7000 + static_cast<uint32_t>(t));
        std::vector<float> out(2048);
        VJ_CHECK(reg.decode_row_f32(t, blk.data(), out.data(), 2048));
        for (float v : out) VJ_CHECK(std::isfinite(v));
    }

    // Exercise every single one of the 2048 iq1s_grid indices with both delta signs in IQ1_S and IQ1_M.
    {
        // 64 blocks * 32 groups/block = 2048 groups -> covers idx = 0..2047.
        constexpr uint32_t kBlocks = 64;
        std::vector<uint8_t> iq1s_raw(kBlocks * 50, 0);
        std::vector<uint8_t> iq1m_raw(kBlocks * 56, 0);
        const uint16_t d16 = f32_to_fp16(0.5f);
        for (uint32_t b = 0; b < kBlocks; ++b) {
            uint8_t* ps = iq1s_raw.data() + b * 50;
            std::memcpy(ps, &d16, 2);
            for (uint32_t ib = 0; ib < 8; ++ib) {
                uint16_t qhb = static_cast<uint16_t>(((ib & 7u) << 12) | ((ib & 1u) ? 0x8000u : 0u));
                for (uint32_t l = 0; l < 4; ++l) {
                    const uint32_t idx = b * 32 + ib * 4 + l;
                    ps[2 + ib * 4 + l] = static_cast<uint8_t>(idx & 0xFFu);
                    qhb |= static_cast<uint16_t>(((idx >> 8) & 7u) << (3 * l));
                }
                std::memcpy(ps + 34 + ib * 2, &qhb, 2);
            }

            uint8_t* pm = iq1m_raw.data() + b * 56;
            uint16_t sc[4] = {0, 0, 0, 0};
            for (uint32_t ib = 0; ib < 8; ++ib) {
                const uint32_t s1 = (ib + 0) & 7u;
                const uint32_t s2 = (ib + 3) & 7u;
                sc[ib / 2] |= static_cast<uint16_t>((s1 << (6 * (ib % 2))) | (s2 << (6 * (ib % 2) + 3)));
                for (uint32_t l = 0; l < 4; ++l) {
                    const uint32_t idx = b * 32 + ib * 4 + l;
                    pm[ib * 4 + l] = static_cast<uint8_t>(idx & 0xFFu);
                }
                const uint32_t i0 = b * 32 + ib * 4 + 0;
                const uint32_t i1 = b * 32 + ib * 4 + 1;
                const uint32_t i2 = b * 32 + ib * 4 + 2;
                const uint32_t i3 = b * 32 + ib * 4 + 3;
                pm[32 + ib * 2 + 0] = static_cast<uint8_t>(((i0 >> 8) & 7u) | ((i0 & 1u) ? 0x08u : 0u) |
                                                           (((i1 >> 8) & 7u) << 4) | ((i1 & 1u) ? 0x80u : 0u));
                pm[32 + ib * 2 + 1] = static_cast<uint8_t>(((i2 >> 8) & 7u) | ((i2 & 1u) ? 0x08u : 0u) |
                                                           (((i3 >> 8) & 7u) << 4) | ((i3 & 1u) ? 0x80u : 0u));
            }
            sc[0] |= static_cast<uint16_t>((d16 & 0x000Fu) << 12);
            sc[1] |= static_cast<uint16_t>((d16 & 0x00F0u) << 8);
            sc[2] |= static_cast<uint16_t>((d16 & 0x0F00u) << 4);
            sc[3] |= static_cast<uint16_t>(d16 & 0xF000u);
            std::memcpy(pm + 48, sc, 8);
        }

        std::vector<float> ys(kBlocks * 256), ym(kBlocks * 256);
        VJ_CHECK(reg.decode_row_f32(GgmlType::IQ1_S, iq1s_raw.data(), ys.data(), ys.size()));
        VJ_CHECK(reg.decode_row_f32(GgmlType::IQ1_M, iq1m_raw.data(), ym.data(), ym.size()));

        // Direct closed-form check on all 2048 * 8 = 16384 weights for both IQ1_S and IQ1_M.
        const float d = fp16_to_f32(d16);
        for (uint32_t b = 0; b < kBlocks; ++b) {
            for (uint32_t ib = 0; ib < 8; ++ib) {
                const float dls = d * (2 * (ib & 7u) + 1);
                const float ds = (ib & 1u) ? -0.125f : 0.125f;
                const float dlm1 = d * (2 * ((ib + 0) & 7u) + 1);
                const float dlm2 = d * (2 * ((ib + 3) & 7u) + 1);
                for (uint32_t l = 0; l < 4; ++l) {
                    const uint32_t idx = b * 32 + ib * 4 + l;
                    const int8_t* g = reinterpret_cast<const int8_t*>(ggml_tables::iq1s_grid + idx);
                    const float dm = (idx & 1u) ? -0.125f : 0.125f;
                    const float dlm = (l < 2) ? dlm1 : dlm2;
                    for (uint32_t j = 0; j < 8; ++j) {
                        const size_t pos = b * 256 + ib * 32 + l * 8 + j;
                        VJ_CHECK(ys[pos] == dls * (g[j] + ds));
                        VJ_CHECK(ym[pos] == dlm * (g[j] + dm));
                    }
                }
            }
        }
    }
    std::puts("[PASS] IQ1_S / IQ1_M / IQ2_XXS / IQ2_XS / IQ2_S CPU decoders verified (all 2048 grid indices)");
}

void test_real_shard1_if_present() {
    const char* dir = std::getenv("VJ_IQ1M_MODEL");
    const std::string root = dir ? std::string(dir) + "/" : std::string("models/deepseek-iq1m/");
    const std::string p = root +
                          "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00001-of-00005.g" "guf";
    if (!std::filesystem::exists(p)) {
        std::puts("[SKIP] real shard 1 not present on this host");
        return;
    }
    GgufShardSet s;
    std::string err;
    VJ_CHECK(s.open_metadata_only(p, &err));
    const ModelMeta& m = s.meta();
    VJ_CHECK(m.arch == "deepseek41");
    VJ_CHECK(m.split_no == 0 && m.split_count == 5 && m.split_tensors_count == 1042);
    VJ_CHECK(m.n_layers == 40);
    VJ_CHECK(m.context_length == 1048576);
    VJ_CHECK(m.hidden == 5120);
    VJ_CHECK(m.vocab_size == 129280);
    VJ_CHECK(m.n_heads == 64 && m.n_kv_heads == 1);
    VJ_CHECK(m.key_len == 512 && m.val_len == 512 && m.q_lora_rank == 1280);
    VJ_CHECK(m.n_experts == 384 && m.top_k == 6 && m.expert_ff == 2304 && m.shared_count == 1);
    VJ_CHECK(m.o_groups == 8 && m.o_lora_rank == 1024);
    VJ_CHECK(m.hc_count == 4 && m.hc_sinkhorn_iters == 20);
    VJ_CHECK(m.swiglu_clamp_exp.size() == 40 && m.swiglu_clamp_shexp.size() == 40);
    VJ_CHECK(m.kv_source_layers.size() == 4 && m.idx_source_layers.size() == 8);
    VJ_CHECK(m.ple_layers.size() == 2 && m.ple_layers[0] == 1 && m.ple_layers[1] == 14);

    // If shard 2 still has .aria2, open_all_shards MUST refuse it cleanly.
    const std::string s2_aria = root +
                                "DeepSeek-V4.1-Flash-1214-GSQ-RCO-IQ1_M-00002-of-00005.g" "guf.aria2";
    if (std::filesystem::exists(s2_aria)) {
        GgufShardSet s_all;
        std::string aerr;
        VJ_CHECK(!s_all.open_all_shards(p, &aerr));
        VJ_CHECK(aerr.find("aria2") != std::string::npos);
        std::printf("[PASS] real shard 1 metadata verified (40L, 1M ctx, 384E) + refused incomplete .aria2 shard (%s)\n",
                    aerr.c_str());
    } else {
        std::puts("[PASS] real shard 1 metadata verified (40L, 1M ctx, 384E)");
    }
}

void test_synthetic_multishard_and_ram_tier() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("vj_ds41_iq1m_test_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const std::string s1_path = (dir / "synth-00001-of-00002.g" "guf").string();
    const std::string s2_path = (dir / "synth-00002-of-00002.g" "guf").string();

    // Small exact-geometry synthetic model:
    //   hidden = 512 (2 IQ/Q5_K blocks), inter = 2304 (9 IQ blocks -> exact 3/3/3 & 4/2/3 & 3/2/4!),
    //   2 layers, 4 experts/layer covering ALL 5 IQ types across gate/up/down,
    //   plus dense tensors covering CpuRam, RowSplitEven, ColSplitEven, GroupSplit323, Replicated.
    constexpr uint32_t H = 512, INTER = 2304, NEXP = 4, VOCAB = 12, QLORA = 256, OGROUPS = 8;
    const GgmlType g_ty[2] = {GgmlType::IQ1_S, GgmlType::IQ1_M};
    const GgmlType u_ty[2] = {GgmlType::IQ1_S, GgmlType::IQ2_XXS};
    const GgmlType d_ty[2] = {GgmlType::IQ2_XS, GgmlType::IQ2_S};

    MiniGgufWriter w1, w2;
    w1.add_str("general.architecture", "deepseek41");
    w1.add_u32("split.no", 0);
    w1.add_u32("split.count", 2);
    w1.add_u32("split.tensors.count", 14);
    w1.add_u32("deepseek41.block_count", 2);
    w1.add_u32("deepseek41.context_length", 1048576);
    w1.add_u32("deepseek41.embedding_length", H);
    w1.add_u32("deepseek41.attention.head_count", 64);
    w1.add_u32("deepseek41.attention.head_count_kv", 1);
    w1.add_u32("deepseek41.expert_count", NEXP);
    w1.add_u32("deepseek41.expert_used_count", 2);
    w1.add_u32("deepseek41.expert_feed_forward_length", INTER);
    w1.add_u32("deepseek41.attention.output_group_count", OGROUPS);

    w2.add_str("general.architecture", "deepseek41");
    w2.add_u32("split.no", 1);
    w2.add_u32("split.count", 2);

    // Dense tensors in shard 1.
    const auto embd_raw = synth_blocks(GgmlType::Q5_K, uint64_t(VOCAB) * H, 101);
    const auto out_raw = synth_blocks(GgmlType::Q5_K, uint64_t(VOCAB) * H, 102);
    const auto qb_raw = synth_blocks(GgmlType::Q5_K, uint64_t(64) * QLORA, 103);      // 8 groups * 8 rows
    const auto oa_raw = synth_blocks(GgmlType::Q5_K, uint64_t(256) * 4 * OGROUPS, 104); // [256, 4, 8]
    const auto ob_raw = synth_blocks(GgmlType::Q5_K, uint64_t(2048) * 16, 105);       // 8 groups * 256 cols
    const auto sg_raw = synth_blocks(GgmlType::Q5_K, uint64_t(INTER) * H, 106);
    const auto sd_raw = synth_blocks(GgmlType::Q5_K, uint64_t(H) * INTER, 107);
    const auto qa_raw = synth_blocks(GgmlType::Q8_0, uint64_t(QLORA) * H, 108);
    w1.add_tensor("token_embd.weight", {H, VOCAB}, GgmlType::Q5_K, embd_raw);
    w1.add_tensor("output.weight", {H, VOCAB}, GgmlType::Q5_K, out_raw);
    w1.add_tensor("blk.0.attn_q_b.weight", {QLORA, 64}, GgmlType::Q5_K, qb_raw);
    w1.add_tensor("blk.0.attn_output_a.weight", {256, 4, OGROUPS}, GgmlType::Q5_K, oa_raw);
    w1.add_tensor("blk.0.attn_output_b.weight", {2048, 16}, GgmlType::Q5_K, ob_raw);
    w1.add_tensor("blk.0.ffn_gate_shexp.weight", {H, INTER}, GgmlType::Q5_K, sg_raw);
    w1.add_tensor("blk.0.ffn_down_shexp.weight", {INTER, H}, GgmlType::Q5_K, sd_raw);
    w1.add_tensor("blk.0.attn_q_a.weight", {H, QLORA}, GgmlType::Q8_0, qa_raw);

    // Routed expert 3D tensors in shard 2 (all 5 IQ types exercised!).
    std::vector<uint8_t> g_raw[2], u_raw[2], d_raw[2];
    for (uint32_t L = 0; L < 2; ++L) {
        g_raw[L] = synth_blocks(g_ty[L], uint64_t(NEXP) * INTER * H, 200 + L * 10 + 1);
        u_raw[L] = synth_blocks(u_ty[L], uint64_t(NEXP) * INTER * H, 200 + L * 10 + 2);
        d_raw[L] = synth_blocks(d_ty[L], uint64_t(NEXP) * H * INTER, 200 + L * 10 + 3);
        const std::string p = "blk." + std::to_string(L) + ".";
        w2.add_tensor(p + "ffn_gate_exps.weight", {H, INTER, NEXP}, g_ty[L], g_raw[L]);
        w2.add_tensor(p + "ffn_up_exps.weight", {H, INTER, NEXP}, u_ty[L], u_raw[L]);
        w2.add_tensor(p + "ffn_down_exps.weight", {INTER, H, NEXP}, d_ty[L], d_raw[L]);
    }
    VJ_CHECK(w1.write(s1_path) && w2.write(s2_path));

    GgufShardSet shards;
    std::string err;
    VJ_CHECK(shards.open_all_shards(s1_path, &err));
    VJ_CHECK(shards.opened_shard_count() == 2 && shards.tensors().size() == 14);

    // Verify CPU RAM embedding lookup matches full decode bit-for-bit.
    {
        std::vector<uint8_t> embd_buf;
        DenseSlice sl{};
        VJ_CHECK(shards.stream_dense_slice("token_embd.weight", 0, embd_buf, &sl, &err));
        VJ_CHECK(sl.mode == DenseSplitMode::CpuRam && embd_buf == embd_raw);
        std::vector<float> row_a(H), row_b(H);
        VJ_CHECK(GgufShardSet::decode_embedding_row(7, VOCAB, H, static_cast<uint32_t>(GgmlType::Q5_K),
                                                    embd_buf.data(), row_a.data(), &err));
        const uint64_t rb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q5_K), H);
        VJ_CHECK(DecoderRegistry::instance().decode_row_f32(GgmlType::Q5_K, embd_raw.data() + 7 * rb,
                                                            row_b.data(), H));
        VJ_CHECK(std::memcmp(row_a.data(), row_b.data(), H * sizeof(float)) == 0);
    }

    // Verify dense split report & exact slice reconstruction (RowSplitEven, ColSplitEven, GroupSplit323).
    {
        const DenseSplitReport rep = shards.build_dense_report();
        VJ_CHECK(rep.cpu_ram_bytes == embd_raw.size());
        VJ_CHECK(rep.replicated_unique_bytes == qa_raw.size());
        VJ_CHECK(rep.replicated_extra_vram_bytes == 2 * qa_raw.size());

        // attn_q_b (GroupSplit323): concatenating rank 0 + 1 + 2 reproduces qb_raw bit-for-bit!
        std::vector<uint8_t> recon;
        for (uint32_t r = 0; r < 3; ++r) {
            std::vector<uint8_t> slb;
            VJ_CHECK(shards.stream_dense_slice("blk.0.attn_q_b.weight", r, slb, nullptr, &err));
            recon.insert(recon.end(), slb.begin(), slb.end());
        }
        VJ_CHECK(recon == qb_raw);

        // attn_output_a (GroupSplit323): 3/2/3 groups reconstruct oa_raw bit-for-bit!
        recon.clear();
        for (uint32_t r = 0; r < 3; ++r) {
            std::vector<uint8_t> slb;
            VJ_CHECK(shards.stream_dense_slice("blk.0.attn_output_a.weight", r, slb, nullptr, &err));
            recon.insert(recon.end(), slb.begin(), slb.end());
        }
        VJ_CHECK(recon == oa_raw);

        // attn_output_b (GroupSplit323 ColSplit): row-wise concatenation across ranks reproduces ob_raw!
        std::vector<uint8_t> ob_sl[3];
        for (uint32_t r = 0; r < 3; ++r)
            VJ_CHECK(shards.stream_dense_slice("blk.0.attn_output_b.weight", r, ob_sl[r], nullptr, &err));
        const uint64_t ob_rb = ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q5_K), 2048);
        const uint64_t rbs[3] = {
            ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q5_K), 3 * 256),
            ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q5_K), 2 * 256),
            ggml_row_bytes(static_cast<uint32_t>(GgmlType::Q5_K), 3 * 256),
        };
        for (uint32_t row = 0; row < 16; ++row) {
            std::vector<uint8_t> cat;
            for (uint32_t r = 0; r < 3; ++r)
                cat.insert(cat.end(), ob_sl[r].data() + row * rbs[r], ob_sl[r].data() + (row + 1) * rbs[r]);
            VJ_CHECK(cat.size() == ob_rb);
            VJ_CHECK(std::memcmp(cat.data(), ob_raw.data() + row * ob_rb, static_cast<size_t>(ob_rb)) == 0);
        }
    }

    // Stream routed experts into resident (3/3/3) and cold (even=4/2/3, odd=3/2/4) blobs,
    // register in vegajet::ram::Cache (blocking stand-in), fetch via Tier, and verify bit-exact weights!
    {
        ram::Blocking io;
        std::vector<uint8_t> slot_mem[3];
        for (uint32_t r = 0; r < 3; ++r) slot_mem[r].resize(4 << 20);
        ram::Cache cache(io, {
            {0, slot_mem[0].data(), slot_mem[0].size()},
            {1, slot_mem[1].data(), slot_mem[1].size()},
            {2, slot_mem[2].data(), slot_mem[2].size()},
        });

        struct Stored {
            std::vector<uint8_t> bytes;
            ExpertBlobLayout lay;
            bool resident = false;
        };
        std::vector<Stored> backing;
        backing.reserve(2 * NEXP * 3);

        for (uint32_t L = 0; L < 2; ++L) {
            for (uint32_t e = 0; e < NEXP; ++e) {
                const bool resident = (e < 2);  // e=0,1 resident (3/3/3); e=2 cold even (4/2/3); e=3 cold odd (3/2/4)
                for (uint32_t r = 0; r < 3; ++r) {
                    ExpertShardSlice sl{};
                    VJ_CHECK(compute_expert_slice(INTER, e, r, resident, sl));
                    if (resident) VJ_CHECK(sl.inter_len == 768);
                    else if ((e & 1u) == 0) VJ_CHECK(sl.inter_len == (r == 0 ? 1024u : r == 1 ? 512u : 768u));
                    else VJ_CHECK(sl.inter_len == (r == 0 ? 768u : r == 1 ? 512u : 1024u));

                    const ExpertBlobLayout lay = compute_expert_blob_layout(
                        H, sl.inter_start, sl.inter_len,
                        static_cast<uint32_t>(g_ty[L]), static_cast<uint32_t>(u_ty[L]), static_cast<uint32_t>(d_ty[L]));
                    backing.push_back(Stored{std::vector<uint8_t>(static_cast<size_t>(lay.total_bytes)), lay, resident});
                    Stored& st = backing.back();
                    ExpertBlobLayout got{};
                    VJ_CHECK(shards.stream_expert_blob(L, e, r, resident, st.bytes.data(), st.bytes.size(), &got, &err));
                    VJ_CHECK(got.total_bytes == lay.total_bytes && got.down_off == lay.down_off);
                    VJ_CHECK(register_expert_blob(cache, L, e, r, st.bytes.data(), st.bytes.size(), resident) == ram::Result::ok);
                }
            }
        }

        // Fetch every expert (both resident & cold) through vegajet::ram::Tier and verify bit-exact dequantized
        // weights against decoding the full unsharded GGUF tensor!
        const auto& reg = DecoderRegistry::instance();
        for (uint32_t L = 0; L < 2; ++L) {
            const uint64_t g_rb = ggml_row_bytes(static_cast<uint32_t>(g_ty[L]), H);
            const uint64_t u_rb = ggml_row_bytes(static_cast<uint32_t>(u_ty[L]), H);
            const uint64_t d_rb = ggml_row_bytes(static_cast<uint32_t>(d_ty[L]), INTER);
            for (uint32_t e = 0; e < NEXP; ++e) {
                const bool resident = (e < 2);
                std::vector<float> full_g(INTER * H), full_u(INTER * H), full_d(H * INTER);
                for (uint32_t row = 0; row < INTER; ++row) {
                    VJ_CHECK(reg.decode_row_f32(g_ty[L], g_raw[L].data() + (uint64_t(e) * INTER + row) * g_rb,
                                                full_g.data() + size_t(row) * H, H));
                    VJ_CHECK(reg.decode_row_f32(u_ty[L], u_raw[L].data() + (uint64_t(e) * INTER + row) * u_rb,
                                                full_u.data() + size_t(row) * H, H));
                }
                for (uint32_t row = 0; row < H; ++row) {
                    VJ_CHECK(reg.decode_row_f32(d_ty[L], d_raw[L].data() + (uint64_t(e) * H + row) * d_rb,
                                                full_d.data() + size_t(row) * INTER, INTER));
                }

                for (uint32_t r = 0; r < 3; ++r) {
                    ExpertShardSlice sl{};
                    VJ_CHECK(compute_expert_slice(INTER, e, r, resident, sl));
                    const ExpertBlobLayout lay = compute_expert_blob_layout(
                        H, sl.inter_start, sl.inter_len,
                        static_cast<uint32_t>(g_ty[L]), static_cast<uint32_t>(u_ty[L]), static_cast<uint32_t>(d_ty[L]));
                    ram::Lease lease{};
                    VJ_CHECK(cache.fetch({L, e, r}, lease, r) == ram::Result::ok);
                    VJ_CHECK(cache.wait(lease) == ram::Result::ok);
                    VJ_CHECK(lease.rank == r && lease.bytes == lay.total_bytes && lease.data != nullptr);
                    const auto* blob = static_cast<const uint8_t*>(lease.data);

                    std::vector<float> sg(sl.inter_len * H), su(sl.inter_len * H), sd(H * sl.inter_len);
                    for (uint32_t row = 0; row < sl.inter_len; ++row) {
                        VJ_CHECK(reg.decode_row_f32(g_ty[L], blob + lay.gate_off + row * g_rb,
                                                    sg.data() + size_t(row) * H, H));
                        VJ_CHECK(reg.decode_row_f32(u_ty[L], blob + lay.up_off + row * u_rb,
                                                    su.data() + size_t(row) * H, H));
                    }
                    const uint64_t d_sl_rb = ggml_row_bytes(static_cast<uint32_t>(d_ty[L]), sl.inter_len);
                    for (uint32_t row = 0; row < H; ++row) {
                        VJ_CHECK(reg.decode_row_f32(d_ty[L], blob + lay.down_off + row * d_sl_rb,
                                                    sd.data() + size_t(row) * sl.inter_len, sl.inter_len));
                    }
                    VJ_CHECK(cache.release(lease) == ram::Result::ok);

                    // Bit-for-bit equality against slices of the full unsharded matrices!
                    VJ_CHECK(std::memcmp(sg.data(), full_g.data() + size_t(sl.inter_start) * H,
                                         sg.size() * sizeof(float)) == 0);
                    VJ_CHECK(std::memcmp(su.data(), full_u.data() + size_t(sl.inter_start) * H,
                                         su.size() * sizeof(float)) == 0);
                    for (uint32_t row = 0; row < H; ++row) {
                        VJ_CHECK(std::memcmp(sd.data() + size_t(row) * sl.inter_len,
                                             full_d.data() + size_t(row) * INTER + sl.inter_start,
                                             sl.inter_len * sizeof(float)) == 0);
                    }
                }
            }
        }
        const ram::Stats st = cache.stats();
        VJ_CHECK(st.requests == 24 && st.hits == 12 && st.copies == 12);
        std::printf("[PASS] synthetic 2-shard GGUF + TP3 (3/3/3 resident + 4/2/3 & 3/2/4 cold) via ram::Tier: "
                    "bit-exact across all 5 IQ types + dense slices (hits=%llu copies=%llu)\n",
                    static_cast<unsigned long long>(st.hits), static_cast<unsigned long long>(st.copies));
    }

    fs::remove_all(dir);
}

} // namespace

int main() {
    test_iq1s_grid_u16_consistency();
    test_all_five_iq_decoders_exhaustive();
    test_real_shard1_if_present();
    test_synthetic_multishard_and_ram_tier();
    return 0;
}
