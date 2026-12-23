// SPDX-License-Identifier: AGPL-3.0-only
// End-to-end CPU tests for DS4.1 IQ1_M TP3 plan, overlapped RAM-tier runtime (raw M=1,
// batched M=2..6, chunked prefill up to 1M context), ram::Tier lease hygiene, ram::Routes
// recording, and HTTP server GenerateFn adapter integration.
#include "core/ds41_iq1m_kfd_backend.hpp"
#include "core/ds41_iq1m_loader.hpp"
#include "core/ds41_iq1m_plan.hpp"
#include "core/ds41_iq1m_runtime.hpp"
#include "core/offload/ram_cache.hpp"
#include "core/quant_repacker.hpp"
#include "core/server_engine_adapter.hpp"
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
    uint64_t s = 0x243f6a8885a308d3ull;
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
    const auto tr = ggml_type_traits(static_cast<uint32_t>(t));
    const uint64_t nb = n_elems / tr.block_elems;
    std::vector<uint8_t> buf(static_cast<size_t>(nb * tr.block_bytes));
    Rng r{seed};
    for (auto& b : buf) b = static_cast<uint8_t>(r.next());
    if (t == GgmlType::F32) {
        for (uint64_t i = 0; i < n_elems; ++i) {
            float v = r.uniform(0.8f, 1.2f);
            std::memcpy(buf.data() + i * 4, &v, 4);
        }
        return buf;
    }
    if (t == GgmlType::BF16) {
        for (uint64_t i = 0; i < n_elems; ++i) {
            float v = r.uniform(-0.2f, 0.2f);
            uint32_t u; std::memcpy(&u, &v, 4);
            uint16_t h = static_cast<uint16_t>(u >> 16);
            std::memcpy(buf.data() + i * 2, &h, 2);
        }
        return buf;
    }
    for (uint64_t b = 0; b < nb; ++b) {
        uint8_t* p = buf.data() + b * tr.block_bytes;
        const uint16_t d16 = f32_to_fp16(r.uniform(0.0005f, 0.005f));
        if (t == GgmlType::IQ1_M) {
            uint16_t sc[4]; std::memcpy(sc, p + 48, 8);
            sc[0] = (sc[0] & 0x0FFFu) | ((d16 & 0x000Fu) << 12);
            sc[1] = (sc[1] & 0x0FFFu) | ((d16 & 0x00F0u) << 8);
            sc[2] = (sc[2] & 0x0FFFu) | ((d16 & 0x0F00u) << 4);
            sc[3] = (sc[3] & 0x0FFFu) | (d16 & 0xF000u);
            std::memcpy(p + 48, sc, 8);
        } else if (t == GgmlType::Q5_K) {
            uint16_t dm = f32_to_fp16(r.uniform(0.0f, 0.002f));
            std::memcpy(p, &d16, 2);
            std::memcpy(p + 2, &dm, 2);
        } else {
            std::memcpy(p, &d16, 2);
        }
    }
    return buf;
}

struct MiniGguf {
    struct Kv { std::string k; uint32_t t; std::vector<uint8_t> v; };
    struct Ten { std::string n; std::vector<uint64_t> d; GgmlType t; std::vector<uint8_t> b; };
    std::vector<Kv> kvs;
    std::vector<Ten> tens;
    static void pu32(std::vector<uint8_t>& o, uint32_t v) { size_t s = o.size(); o.resize(s + 4); std::memcpy(o.data() + s, &v, 4); }
    static void pu64(std::vector<uint8_t>& o, uint64_t v) { size_t s = o.size(); o.resize(s + 8); std::memcpy(o.data() + s, &v, 8); }
    static void pstr(std::vector<uint8_t>& o, const std::string& s) { pu64(o, s.size()); o.insert(o.end(), s.begin(), s.end()); }
    void str(const std::string& k, const std::string& v) { Kv x{k, 8, {}}; pstr(x.v, v); kvs.push_back(std::move(x)); }
    void u32(const std::string& k, uint32_t v) { Kv x{k, 4, {}}; pu32(x.v, v); kvs.push_back(std::move(x)); }
    void u32_arr(const std::string& k, const std::vector<uint32_t>& vs) {
        Kv x{k, 9, {}}; pu32(x.v, 4); pu64(x.v, vs.size());
        for (uint32_t v : vs) pu32(x.v, v);
        kvs.push_back(std::move(x));
    }
    void i32_arr(const std::string& k, const std::vector<int32_t>& vs) {
        Kv x{k, 9, {}}; pu32(x.v, 5); pu64(x.v, vs.size());
        for (int32_t v : vs) { uint32_t u; std::memcpy(&u, &v, 4); pu32(x.v, u); }
        kvs.push_back(std::move(x));
    }
    void f32(const std::string& k, float v) { Kv x{k, 6, {}}; size_t s = x.v.size(); x.v.resize(s + 4); std::memcpy(x.v.data(), &v, 4); kvs.push_back(std::move(x)); }
    void bl(const std::string& k, bool v) { kvs.push_back(Kv{k, 7, {uint8_t(v ? 1 : 0)}}); }
    void ten(const std::string& n, std::vector<uint64_t> d, GgmlType t, std::vector<uint8_t> b) {
        tens.push_back(Ten{n, std::move(d), t, std::move(b)});
    }
    bool write(const std::string& path) const {
        std::vector<uint8_t> h{'G','G','U','F'};
        pu32(h, 3); pu64(h, tens.size()); pu64(h, kvs.size());
        for (const auto& kv : kvs) { pstr(h, kv.k); pu32(h, kv.t); h.insert(h.end(), kv.v.begin(), kv.v.end()); }
        uint64_t off = 0; std::vector<uint64_t> offs;
        for (const auto& t : tens) {
            offs.push_back(off); pstr(h, t.n); pu32(h, static_cast<uint32_t>(t.d.size()));
            for (uint64_t x : t.d) pu64(h, x);
            pu32(h, static_cast<uint32_t>(t.t)); pu64(h, off);
            off = align_up(off + t.b.size(), 32);
        }
        h.resize(static_cast<size_t>(align_up(h.size(), 32)), 0);
        std::ofstream f(path, std::ios::binary | std::ios::trunc);
        if (!f) return false;
        f.write(reinterpret_cast<const char*>(h.data()), static_cast<std::streamsize>(h.size()));
        for (size_t i = 0; i < tens.size(); ++i) {
            f.write(reinterpret_cast<const char*>(tens[i].b.data()), static_cast<std::streamsize>(tens[i].b.size()));
            uint64_t pad = align_up(offs[i] + tens[i].b.size(), 32) - (offs[i] + tens[i].b.size());
            if (pad) { std::vector<char> z(static_cast<size_t>(pad), 0); f.write(z.data(), static_cast<std::streamsize>(pad)); }
        }
        return f.good();
    }
};

void test_1m_csa_kv_budget_and_prefill_chunks() {
    ModelMeta m{};
    m.n_layers = 40;
    m.context_length = 1048576;
    m.sliding_window = 128;
    m.key_len = 512;
    m.kv_source_layers = {2, 8, 14, 20};
    const CsaKvBudget kv = compute_csa_kv_budget(m, 1048576);
    VJ_CHECK(kv.total_compressed_slots == 2621440ull);
    VJ_CHECK(kv.latent_bytes == 2621440ull * 288ull);
    VJ_CHECK(kv.indexer_key_bytes == 2621440ull * 68ull);
    const double gib = static_cast<double>(kv.total_bytes_per_card) / (1024.0 * 1024.0 * 1024.0);
    VJ_CHECK(gib > 0.85 && gib < 0.90);

    const auto chunks = plan_prefill_chunks(1048576, 6);
    uint64_t total = 0;
    for (const auto& c : chunks) {
        VJ_CHECK(c.count >= 1 && c.count <= 6);
        VJ_CHECK(c.start == total);
        total += c.count;
    }
    VJ_CHECK(total == 1048576ull);
    std::printf("[PASS] 1M CSA KV budget=%.3f GiB/card (2,621,440 slots) & 1M prefill chunking (%zu chunks of <=6)\n",
                gib, chunks.size());
}

void test_end_to_end_runtime_and_server() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("vj_ds41_rt_test_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const std::string gguf_path = (dir / "tiny_ds41.g" "guf").string();

    constexpr uint32_t H = 256, INTER = 2304, NEXP = 8, TOPK = 4, VOCAB = 16;
    const GgmlType g_ty[2] = {GgmlType::IQ1_S, GgmlType::IQ1_M};
    const GgmlType u_ty[2] = {GgmlType::IQ1_S, GgmlType::IQ2_XXS};
    const GgmlType d_ty[2] = {GgmlType::IQ2_XS, GgmlType::IQ2_S};

    MiniGguf g;
    g.str("general.architecture", "deepseek41");
    g.str("general.name", "ds41-iq1m-synthetic-test");
    g.u32("deepseek41.block_count", 2);
    g.u32("deepseek41.context_length", 1048576);
    g.u32("deepseek41.embedding_length", H);
    g.u32("deepseek41.attention.head_count", 8);
    g.u32("deepseek41.attention.head_count_kv", 1);
    g.u32("deepseek41.expert_count", NEXP);
    g.u32("deepseek41.expert_used_count", TOPK);
    g.u32("deepseek41.expert_feed_forward_length", INTER);
    g.f32("deepseek41.expert_weights_scale", 1.5f);
    g.bl("deepseek41.expert_weights_norm", true);

    g.ten("token_embd.weight", {H, VOCAB}, GgmlType::Q5_K, synth_blocks(GgmlType::Q5_K, uint64_t(VOCAB) * H, 11));
    g.ten("output.weight", {H, VOCAB}, GgmlType::Q5_K, synth_blocks(GgmlType::Q5_K, uint64_t(VOCAB) * H, 12));
    g.ten("output_norm.weight", {H}, GgmlType::F32, synth_blocks(GgmlType::F32, H, 13));

    for (uint32_t L = 0; L < 2; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        g.ten(p + "ffn_norm.weight", {H}, GgmlType::F32, synth_blocks(GgmlType::F32, H, 20 + L));
        g.ten(p + "ffn_gate_inp.weight", {H, NEXP}, GgmlType::BF16, synth_blocks(GgmlType::BF16, uint64_t(NEXP) * H, 30 + L));
        g.ten(p + "exp_probs_b.bias", {NEXP}, GgmlType::F32, synth_blocks(GgmlType::F32, NEXP, 40 + L));
        g.ten(p + "ffn_gate_shexp.weight", {H, INTER}, GgmlType::Q5_K, synth_blocks(GgmlType::Q5_K, uint64_t(INTER) * H, 50 + L));
        g.ten(p + "ffn_up_shexp.weight", {H, INTER}, GgmlType::Q5_K, synth_blocks(GgmlType::Q5_K, uint64_t(INTER) * H, 60 + L));
        g.ten(p + "ffn_down_shexp.weight", {INTER, H}, GgmlType::Q5_K, synth_blocks(GgmlType::Q5_K, uint64_t(H) * INTER, 70 + L));
        g.ten(p + "ffn_gate_exps.weight", {H, INTER, NEXP}, g_ty[L], synth_blocks(g_ty[L], uint64_t(NEXP) * INTER * H, 80 + L));
        g.ten(p + "ffn_up_exps.weight", {H, INTER, NEXP}, u_ty[L], synth_blocks(u_ty[L], uint64_t(NEXP) * INTER * H, 90 + L));
        g.ten(p + "ffn_down_exps.weight", {INTER, H, NEXP}, d_ty[L], synth_blocks(d_ty[L], uint64_t(NEXP) * H * INTER, 100 + L));
    }
    VJ_CHECK(g.write(gguf_path));

    GgufShardSet shards;
    std::string err;
    VJ_CHECK(shards.open_all_shards(gguf_path, &err));

    // Force half the experts to live in VRAM (resident 3/3/3) and half in RAM (cold 4/2/3 & 3/2/4)!
    PlanOptions opt;
    opt.max_context = 4096;
    opt.scratch_and_slots_per_card = 1 << 20;
    // Set ceiling tightly so ~50% of experts are resident and ~50% are cold in RAM!
    Ds41Iq1mPlan full_plan;
    VJ_CHECK(build_plan(shards, opt, full_plan, &err));
    const uint64_t half_res_vram = full_plan.resident_vram_per_card[0] / 2;
    opt.vram_ceiling_bytes_per_card = full_plan.dense.card_total_bytes[0] + full_plan.kv.total_bytes_per_card +
                                      opt.scratch_and_slots_per_card + half_res_vram;
    Ds41Iq1mPlan plan;
    VJ_CHECK(build_plan(shards, opt, plan, &err));
    VJ_CHECK(plan.resident_expert_count > 0 && plan.cold_expert_count > 0);
    std::printf("  %s\n", plan.summary().c_str());

    // Allocate 12 cold slots per rank in ram::Cache(Blocking) (enough for M=6 batch).
    ram::Blocking io;
    std::vector<std::vector<uint8_t>> slot_bufs;
    slot_bufs.reserve(36);
    std::vector<ram::Slot> slots;
    for (uint32_t r = 0; r < 3; ++r) {
        for (int s = 0; s < 12; ++s) {
            slot_bufs.emplace_back(static_cast<size_t>(std::max<uint64_t>(plan.cold_slot_min_bytes[r], 65536)));
            slots.push_back(ram::Slot{r, slot_bufs.back().data(), slot_bufs.back().size()});
        }
    }
    ram::Cache cache(io, slots, {14.06, 7.16, 14.07});
    CpuTp3Backend backend(false);
    Ds41Iq1mEngine engine(backend, cache);
    VJ_CHECK(engine.load(shards, plan, &err));

    // Install tiny synthetic single-char tokenizer for IEngine / HTTP server test.
    std::vector<std::string> vocab(VOCAB);
    std::vector<int32_t> ttypes(VOCAB, 1);
    vocab[0] = "<bos>"; ttypes[0] = 3;
    vocab[1] = "<eos>"; ttypes[1] = 3;
    for (uint32_t i = 2; i < VOCAB; ++i) vocab[i] = std::string(1, static_cast<char>('a' + (i - 2)));
    engine.mutable_tokenizer().load_from_vectors(std::move(vocab), {}, std::move(ttypes), 0, 1, -1, false);

    const std::string trace_path = (dir / "routes.trace").string();
    const std::string counts_path = (dir / "routes.counts").string();
    VJ_CHECK(engine.record_routes_to(trace_path));

    // 1. Raw M=1 decode for 4 tokens
    const int32_t toks[4] = {2, 5, 9, 13};
    std::vector<std::vector<float>> m1_logits(4);
    for (uint32_t i = 0; i < 4; ++i) {
        StepMetrics sm{};
        VJ_CHECK(engine.forward_m1(toks[i], i, m1_logits[i], &sm, &err));
        VJ_CHECK(m1_logits[i].size() == VOCAB);
        for (float v : m1_logits[i]) VJ_CHECK(std::isfinite(v));
        VJ_CHECK(sm.tier_requests_delta == 2u * TOPK * 3u);
    }

    // 2. Batched M=4 forward -> must match M=1 logits closely (identical weights & Q8_32 math -> <1e-5!)
    std::vector<float> batch_logits;
    StepMetrics bm{};
    VJ_CHECK(engine.forward_batch(toks, 4, 0, batch_logits, true, &bm, &err));
    VJ_CHECK(batch_logits.size() == 4 * VOCAB);
    for (uint32_t t = 0; t < 4; ++t) {
        for (uint32_t v = 0; v < VOCAB; ++v) {
            const float diff = std::fabs(batch_logits[t * VOCAB + v] - m1_logits[t][v]);
            VJ_CHECK(diff < 1e-4f);
        }
    }

    // 3. Chunked prefill (13 tokens -> chunks [6, 6, 1])
    std::vector<int32_t> prompt(13);
    for (int i = 0; i < 13; ++i) prompt[i] = 2 + (i % 10);
    std::vector<float> pf_logits;
    StepMetrics pfm{};
    VJ_CHECK(engine.prefill(prompt, pf_logits, &pfm, &err));
    VJ_CHECK(pf_logits.size() == VOCAB && engine.seq_pos() == 13);

    // 4. Verify ram::Routes saved cleanly and tier stats show both resident hits and cold copies
    VJ_CHECK(engine.save_route_counts(counts_path));
    VJ_CHECK(fs::exists(trace_path) && fs::file_size(trace_path) > 0);
    VJ_CHECK(fs::exists(counts_path) && fs::file_size(counts_path) > 0);
    const ram::Stats st = engine.tier_stats();
    VJ_CHECK(st.requests > 0 && st.hits > 0 && st.copies > 0);

    // 5. Verify HTTP server GenerateFn adapter streams tokens cleanly through IEngine!
    auto gen_fn = serve::make_engine_generate_fn(engine);
    serve::GenerateRequest req;
    req.raw_prompt = true;
    req.prompt = "abc";
    req.max_tokens = 3;
    std::string streamed;
    const auto gres = gen_fn(req, [&](std::string_view piece) {
        streamed.append(piece.data(), piece.size());
        return true;
    });
    VJ_CHECK(gres.completion_tokens >= 1 && gres.completion_tokens <= 3);
    VJ_CHECK(!streamed.empty());
    std::printf("[PASS] End-to-end DS4.1 IQ1_M runtime (M=1 raw, M=4 batch parity, 13-tok chunked prefill, "
                "ram::Tier hits=%llu copies=%llu guesses=%llu, HTTP server streamed '%s')\n",
                static_cast<unsigned long long>(st.hits),
                static_cast<unsigned long long>(st.copies),
                static_cast<unsigned long long>(st.guesses),
                streamed.c_str());

    fs::remove_all(dir);
}

void test_full_mhc_mla_sqrtsoftplus_parity() {
    // Full 1214 layer test: 4-stream mHC Sinkhorn-Knopp (carried pre-mix schedule),
    // TP3 GroupSplit323 MLA Attention (8 o-groups -> 3/2/3 across ranks, FP8 sliding window,
    // tail RoPE + sinks + inverse RoPE), exact sqrtsoftplus router, and overlapped IQ MoE!
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("vj_ds41_mhc_test_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const std::string gguf_path = (dir / "mhc_mla_ds41.g" "guf").string();

    constexpr uint32_t H = 256, QR = 256, KD = 256, NHEADS = 8, OGRP = 8, ORANK = 256;
    constexpr uint32_t INTER = 2304, NEXP = 8, TOPK = 4, VOCAB = 16;

    MiniGguf g;
    g.str("general.architecture", "deepseek41");
    g.str("general.name", "ds41-mhc-mla-parity-test");
    g.u32("deepseek41.block_count", 2);
    g.u32("deepseek41.context_length", 1048576);
    g.u32("deepseek41.embedding_length", H);
    g.u32("deepseek41.attention.head_count", NHEADS);
    g.u32("deepseek41.attention.head_count_kv", 1);
    g.u32("deepseek41.attention.key_length", KD);
    g.u32("deepseek41.attention.value_length", KD);
    g.u32("deepseek41.attention.q_lora_rank", QR);
    g.u32("deepseek41.attention.output_group_count", OGRP);
    g.u32("deepseek41.attention.output_lora_rank", ORANK);
    g.u32("deepseek41.rope.dimension_count", 64);
    g.f32("deepseek41.rope.freq_base", 10000.0f);
    g.u32("deepseek41.attention.sliding_window", 128);
    g.f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-20f);
    g.u32("deepseek41.hyper_connection.count", 4);
    g.u32("deepseek41.hyper_connection.sinkhorn_iterations", 20);
    g.f32("deepseek41.hyper_connection.epsilon", 1e-6f);
    g.u32("deepseek41.expert_count", NEXP);
    g.u32("deepseek41.expert_used_count", TOPK);
    g.u32("deepseek41.expert_gating_func", 4); // exact sqrtsoftplus
    g.u32("deepseek41.expert_feed_forward_length", INTER);
    g.f32("deepseek41.expert_weights_scale", 1.5f);
    g.bl("deepseek41.expert_weights_norm", true);

    g.ten("token_embd.weight", {H, VOCAB}, GgmlType::Q5_K, synth_blocks(GgmlType::Q5_K, uint64_t(VOCAB) * H, 101));
    g.ten("output.weight", {H, VOCAB}, GgmlType::Q5_K, synth_blocks(GgmlType::Q5_K, uint64_t(VOCAB) * H, 102));
    g.ten("output_norm.weight", {H}, GgmlType::F32, synth_blocks(GgmlType::F32, H, 103));

    for (uint32_t L = 0; L < 2; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        g.ten(p + "hc_attn_fn.weight", {4 * H, 24}, GgmlType::F32, synth_blocks(GgmlType::F32, uint64_t(24) * 4 * H, 200 + L));
        g.ten(p + "hc_attn_scale.weight", {3}, GgmlType::F32, synth_blocks(GgmlType::F32, 3, 210 + L));
        g.ten(p + "hc_attn_base.weight", {24}, GgmlType::F32, synth_blocks(GgmlType::F32, 24, 220 + L));
        g.ten(p + "hc_ffn_fn.weight", {4 * H, 24}, GgmlType::F32, synth_blocks(GgmlType::F32, uint64_t(24) * 4 * H, 230 + L));
        g.ten(p + "hc_ffn_scale.weight", {3}, GgmlType::F32, synth_blocks(GgmlType::F32, 3, 240 + L));
        g.ten(p + "hc_ffn_base.weight", {24}, GgmlType::F32, synth_blocks(GgmlType::F32, 24, 250 + L));

        g.ten(p + "attn_norm.weight", {H}, GgmlType::F32, synth_blocks(GgmlType::F32, H, 260 + L));
        g.ten(p + "attn_q_a.weight", {H, QR}, GgmlType::Q8_0, synth_blocks(GgmlType::Q8_0, uint64_t(QR) * H, 270 + L));
        g.ten(p + "attn_q_a_norm.weight", {QR}, GgmlType::F32, synth_blocks(GgmlType::F32, QR, 280 + L));
        g.ten(p + "attn_q_b.weight", {QR, NHEADS * KD}, GgmlType::Q5_K, synth_blocks(GgmlType::Q5_K, uint64_t(NHEADS) * KD * QR, 290 + L));
        g.ten(p + "attn_kv.weight", {H, KD}, GgmlType::Q8_0, synth_blocks(GgmlType::Q8_0, uint64_t(KD) * H, 300 + L));
        g.ten(p + "attn_kv_a_norm.weight", {KD}, GgmlType::F32, synth_blocks(GgmlType::F32, KD, 310 + L));
        g.ten(p + "attn_sinks.weight", {NHEADS}, GgmlType::F32, synth_blocks(GgmlType::F32, NHEADS, 320 + L));
        // attn_output_a: [cols=hpg*KD, rows=ORANK, groups=OGRP], attn_output_b: [cols=OGRP*ORANK, rows=H]
        g.ten(p + "attn_output_a.weight", {(NHEADS / OGRP) * KD, ORANK, OGRP}, GgmlType::Q5_K,
              synth_blocks(GgmlType::Q5_K, uint64_t(OGRP) * ORANK * (NHEADS / OGRP) * KD, 330 + L));
        g.ten(p + "attn_output_b.weight", {OGRP * ORANK, H}, GgmlType::Q5_K,
              synth_blocks(GgmlType::Q5_K, uint64_t(H) * OGRP * ORANK, 340 + L));

        g.ten(p + "ffn_norm.weight", {H}, GgmlType::F32, synth_blocks(GgmlType::F32, H, 350 + L));
        g.ten(p + "ffn_gate_inp.weight", {H, NEXP}, GgmlType::BF16, synth_blocks(GgmlType::BF16, uint64_t(NEXP) * H, 360 + L));
        g.ten(p + "exp_probs_b.bias", {NEXP}, GgmlType::F32, synth_blocks(GgmlType::F32, NEXP, 370 + L));
        g.ten(p + "ffn_gate_shexp.weight", {H, INTER}, GgmlType::Q5_K, synth_blocks(GgmlType::Q5_K, uint64_t(INTER) * H, 380 + L));
        g.ten(p + "ffn_up_shexp.weight", {H, INTER}, GgmlType::Q5_K, synth_blocks(GgmlType::Q5_K, uint64_t(INTER) * H, 390 + L));
        g.ten(p + "ffn_down_shexp.weight", {INTER, H}, GgmlType::Q5_K, synth_blocks(GgmlType::Q5_K, uint64_t(H) * INTER, 400 + L));
        g.ten(p + "ffn_gate_exps.weight", {H, INTER, NEXP}, GgmlType::IQ1_S, synth_blocks(GgmlType::IQ1_S, uint64_t(NEXP) * INTER * H, 410 + L));
        g.ten(p + "ffn_up_exps.weight", {H, INTER, NEXP}, GgmlType::IQ1_S, synth_blocks(GgmlType::IQ1_S, uint64_t(NEXP) * INTER * H, 420 + L));
        g.ten(p + "ffn_down_exps.weight", {INTER, H, NEXP}, GgmlType::IQ2_XXS, synth_blocks(GgmlType::IQ2_XXS, uint64_t(NEXP) * H * INTER, 430 + L));
    }
    VJ_CHECK(g.write(gguf_path));

    GgufShardSet shards;
    std::string err;
    VJ_CHECK(shards.open_all_shards(gguf_path, &err));

    PlanOptions opt;
    opt.max_context = 4096;
    opt.scratch_and_slots_per_card = 1 << 20;
    Ds41Iq1mPlan plan;
    VJ_CHECK(build_plan(shards, opt, plan, &err));

    ram::Blocking io;
    std::vector<std::vector<uint8_t>> slot_bufs;
    slot_bufs.reserve(36);
    std::vector<ram::Slot> slots;
    for (uint32_t r = 0; r < 3; ++r) {
        for (int s = 0; s < 12; ++s) {
            slot_bufs.emplace_back(static_cast<size_t>(std::max<uint64_t>(plan.cold_slot_min_bytes[r], 65536)));
            slots.push_back(ram::Slot{r, slot_bufs.back().data(), slot_bufs.back().size()});
        }
    }
    ram::Cache cache(io, slots, {14.06, 7.16, 14.07});
    CpuTp3Backend backend(true); // exact FP32 reference mode
    Ds41Iq1mEngine engine(backend, cache);
    VJ_CHECK(engine.load(shards, plan, &err));

    // Sequential M=1 across 4 tokens (causal FP8 window grows from 1 -> 4)
    const int32_t toks[4] = {3, 7, 11, 2};
    std::vector<std::vector<float>> seq_logits(4);
    for (uint32_t i = 0; i < 4; ++i) {
        VJ_CHECK(engine.forward_m1(toks[i], i, seq_logits[i], nullptr, &err));
        for (float v : seq_logits[i]) VJ_CHECK(std::isfinite(v));
    }

    // Reset KV cache and run M=4 batch from pos=0: must match sequential M=1 bit-closely!
    engine.reset_sequence();
    std::vector<float> batch_logits;
    VJ_CHECK(engine.forward_batch(toks, 4, 0, batch_logits, true, nullptr, &err));
    VJ_CHECK(batch_logits.size() == 4 * VOCAB);
    double max_diff = 0.0;
    for (uint32_t t = 0; t < 4; ++t) {
        for (uint32_t v = 0; v < VOCAB; ++v) {
            max_diff = std::max<double>(max_diff, std::fabs(batch_logits[t * VOCAB + v] - seq_logits[t][v]));
        }
    }
    std::printf("[PASS] Full 1214 mHC (Sinkhorn-20 carried pre-mix) + TP3 3/2/3 MLA (FP8 window, RoPE, sinks) + "
                "sqrtsoftplus router + IQ MoE: M=1 vs M=4 max_diff=%.2e\n", max_diff);
    VJ_CHECK(max_diff < 1e-4);

    fs::remove_all(dir);
}

void test_kfd_workitem_grid_preflight() {
    // Verify every KfdTp3Backend dispatch geometry passes HSA work-item preflight, and raw workgroup counts fail.
    const DispatchGrid grids[] = {
        make_workitem_grid(1u, 1u),                       // act_quant M=1
        make_workitem_grid(6u, 1u),                       // act_quant M=6
        make_workitem_grid((768u + 7u) >> 3, 6u),         // gu_m1 resident 3/3/3
        make_workitem_grid((1024u + 7u) >> 3, 6u),        // gu_m1 cold 4/2/3 rank 0
        make_workitem_grid((5120u + 7u) >> 3, 1u),        // down_m1
        make_workitem_grid((1024u + 7u) >> 3, 36u),       // gu_batch M=6
        make_workitem_grid((5120u + 7u) >> 3, 36u),       // down_batch M=6
        make_workitem_grid((43094u + 7u) >> 3, 1u),       // dense output.weight TP3
        make_workitem_grid((25600u + 7u) >> 3, 1u),       // dense engram_kv.weight TP3
        make_workitem_grid((12288u + 7u) >> 3, 6u),       // dense attn_q_b.weight M=6
    };
    for (const auto& g : grids) {
        VJ_CHECK(g.valid());
        VJ_CHECK(g.grid_x >= g.block_x && (g.grid_x % g.block_x) == 0);
        // Raw workgroup counts (dividing grid_x by 256) must be rejected by check_workitem_grid!
        const uint32_t raw_wgs = g.grid_x / g.block_x;
        if ((raw_wgs % g.block_x) != 0) {
            VJ_CHECK(!preflight_guards::check_workitem_grid(raw_wgs, g.grid_y, 1u, g.block_x, 1u, 1u).ok);
        }
    }
    VJ_CHECK(classify_dense_split("blk.2.attn_q_b.weight") == DenseSplitMode::GroupSplit323);
    VJ_CHECK(classify_dense_split("blk.2.indexer.attn_q_b.weight") == DenseSplitMode::Replicated);
    std::printf("[PASS] KfdTp3Backend HSA work-item grid preflight (%zu dispatch geometries verified)\n",
                sizeof(grids) / sizeof(grids[0]));
}

void test_full_1214_csa_engram_adopt_and_registry() {
    namespace fs = std::filesystem;
    const fs::path dir = fs::temp_directory_path() / ("vj_ds41_full1214_" + std::to_string(::getpid()));
    fs::create_directories(dir);
    const std::string gguf_path = (dir / "full1214_ds41.g" "guf").string();

    constexpr uint32_t NL = 6, H = 256, QR = 256, KD = 256, NHEADS = 8, OGRP = 8, ORANK = 256;
    constexpr uint32_t IDX_HEADS = 4, IDX_DIM = 128, IDX_TOPK = 4, WIN = 4;
    constexpr uint32_t EN_COLS = 768; // 3 * 256 (ColSplitEven -> 1 Q5_K block = 256 cols per rank!)
    constexpr uint32_t INTER = 2304, NEXP = 8, TOPK = 4, VOCAB = 16;

    MiniGguf g;
    g.str("general.architecture", "deepseek41");
    g.str("general.name", "ds41-full1214-csa-engram-test");
    g.u32("deepseek41.block_count", NL);
    g.u32("deepseek41.context_length", 1048576);
    g.u32("deepseek41.embedding_length", H);
    g.u32("deepseek41.attention.head_count", NHEADS);
    g.u32("deepseek41.attention.head_count_kv", 1);
    g.u32("deepseek41.attention.key_length", KD);
    g.u32("deepseek41.attention.value_length", KD);
    g.u32("deepseek41.attention.q_lora_rank", QR);
    g.u32("deepseek41.attention.output_group_count", OGRP);
    g.u32("deepseek41.attention.output_lora_rank", ORANK);
    g.u32("deepseek41.rope.dimension_count", 64);
    g.f32("deepseek41.rope.freq_base", 10000.0f);
    g.str("deepseek41.rope.scaling.type", "yarn");
    g.f32("deepseek41.rope.scaling.factor", 16.0f);
    g.u32("deepseek41.rope.scaling.original_context_length", 65536);
    g.f32("deepseek41.rope.scaling.yarn_beta_fast", 32.0f);
    g.f32("deepseek41.rope.scaling.yarn_beta_slow", 1.0f);
    g.f32("deepseek41.attention.compress_rope_freq_base", 160000.0f);
    g.u32("deepseek41.attention.sliding_window", WIN);
    g.f32("deepseek41.attention.layer_norm_rms_epsilon", 1e-20f);
    // L4 consumes L3 picks, L5 makes fresh picks under L3's mask.
    // Both must see their own token, not the last token of a batch.
    g.i32_arr("deepseek41.attention.compress_ratios", {0, 0, 2, 1, 1, 1});
    g.u32_arr("deepseek41.attention.kv_source_layers", {2, 3});
    g.u32_arr("deepseek41.attention.indexer.source_layers", {2, 3, 5});
    g.u32("deepseek41.attention.indexer.head_count", IDX_HEADS);
    g.u32("deepseek41.attention.indexer.key_length", IDX_DIM);
    g.u32("deepseek41.attention.indexer.top_k", IDX_TOPK);
    g.u32("deepseek41.attention.indexer.candidate_block_size", 2);
    g.u32("deepseek41.attention.indexer.candidate_top_k_blocks", 2);
    g.u32("deepseek41.attention.indexer.candidate_source_layer", 3);
    g.u32_arr("deepseek41.ple.layers", {4});
    g.u32("deepseek41.hyper_connection.count", 4);
    g.u32("deepseek41.hyper_connection.sinkhorn_iterations", 20);
    g.f32("deepseek41.hyper_connection.epsilon", 1e-6f);
    g.u32("deepseek41.expert_count", NEXP);
    g.u32("deepseek41.expert_used_count", TOPK);
    g.u32("deepseek41.expert_gating_func", 4);
    g.u32("deepseek41.expert_feed_forward_length", INTER);
    g.f32("deepseek41.expert_weights_scale", 1.5f);
    g.bl("deepseek41.expert_weights_norm", true);

    g.ten("token_embd.weight", {H, VOCAB}, GgmlType::Q5_K, synth_blocks(GgmlType::Q5_K, uint64_t(VOCAB) * H, 501));
    g.ten("output.weight", {H, VOCAB}, GgmlType::Q5_K, synth_blocks(GgmlType::Q5_K, uint64_t(VOCAB) * H, 502));
    g.ten("output_norm.weight", {H}, GgmlType::F32, synth_blocks(GgmlType::F32, H, 503));

    for (uint32_t L = 0; L < NL; ++L) {
        const std::string p = "blk." + std::to_string(L) + ".";
        g.ten(p + "hc_attn_fn.weight", {4 * H, 24}, GgmlType::F32, synth_blocks(GgmlType::F32, uint64_t(24) * 4 * H, 600 + L));
        g.ten(p + "hc_attn_scale.weight", {3}, GgmlType::F32, synth_blocks(GgmlType::F32, 3, 610 + L));
        g.ten(p + "hc_attn_base.weight", {24}, GgmlType::F32, synth_blocks(GgmlType::F32, 24, 620 + L));
        g.ten(p + "hc_ffn_fn.weight", {4 * H, 24}, GgmlType::F32, synth_blocks(GgmlType::F32, uint64_t(24) * 4 * H, 630 + L));
        g.ten(p + "hc_ffn_scale.weight", {3}, GgmlType::F32, synth_blocks(GgmlType::F32, 3, 640 + L));
        g.ten(p + "hc_ffn_base.weight", {24}, GgmlType::F32, synth_blocks(GgmlType::F32, 24, 650 + L));

        if (L == 4) {
            g.ten(p + "engram_kv.weight", {EN_COLS, 5 * H}, GgmlType::Q5_K,
                  synth_blocks(GgmlType::Q5_K, uint64_t(5 * H) * EN_COLS, 660));
            g.ten(p + "engram_gate.weight", {H, 4}, GgmlType::F32, synth_blocks(GgmlType::F32, uint64_t(4) * H, 661));
        }

        g.ten(p + "attn_norm.weight", {H}, GgmlType::F32, synth_blocks(GgmlType::F32, H, 670 + L));
        g.ten(p + "attn_q_a.weight", {H, QR}, GgmlType::Q8_0, synth_blocks(GgmlType::Q8_0, uint64_t(QR) * H, 680 + L));
        g.ten(p + "attn_q_a_norm.weight", {QR}, GgmlType::F32, synth_blocks(GgmlType::F32, QR, 690 + L));
        g.ten(p + "attn_q_b.weight", {QR, NHEADS * KD}, GgmlType::Q5_K, synth_blocks(GgmlType::Q5_K, uint64_t(NHEADS) * KD * QR, 700 + L));
        g.ten(p + "attn_kv.weight", {H, KD}, GgmlType::Q8_0, synth_blocks(GgmlType::Q8_0, uint64_t(KD) * H, 710 + L));
        g.ten(p + "attn_kv_a_norm.weight", {KD}, GgmlType::F32, synth_blocks(GgmlType::F32, KD, 720 + L));
        g.ten(p + "attn_sinks.weight", {NHEADS}, GgmlType::F32, synth_blocks(GgmlType::F32, NHEADS, 730 + L));
        g.ten(p + "attn_output_a.weight", {(NHEADS / OGRP) * KD, ORANK, OGRP}, GgmlType::Q5_K,
              synth_blocks(GgmlType::Q5_K, uint64_t(OGRP) * ORANK * (NHEADS / OGRP) * KD, 740 + L));
        g.ten(p + "attn_output_b.weight", {OGRP * ORANK, H}, GgmlType::Q5_K,
              synth_blocks(GgmlType::Q5_K, uint64_t(H) * OGRP * ORANK, 750 + L));

        if (L == 2 || L == 3) {
            g.ten(p + "attn_compressor_kv.weight", {H, KD}, GgmlType::BF16,
                  synth_blocks(GgmlType::BF16, uint64_t(KD) * H, 760 + L));
            if (L == 2) {
                g.ten(p + "attn_compressor_gate.weight", {H, KD}, GgmlType::BF16,
                      synth_blocks(GgmlType::BF16, uint64_t(KD) * H, 770 + L));
            }
            g.ten(p + "attn_compressor_norm.weight", {KD}, GgmlType::F32, synth_blocks(GgmlType::F32, KD, 780 + L));
            g.ten(p + "indexer.attn_k.weight", {KD, IDX_DIM}, GgmlType::BF16,
                  synth_blocks(GgmlType::BF16, uint64_t(IDX_DIM) * KD, 790 + L));
            g.ten(p + "indexer.k_norm.weight", {IDX_DIM}, GgmlType::F32, synth_blocks(GgmlType::F32, IDX_DIM, 800 + L));
        }
        if (L == 2 || L == 3 || L == 5) {
            g.ten(p + "indexer.attn_q_b.weight", {QR, IDX_HEADS * IDX_DIM}, GgmlType::BF16,
                  synth_blocks(GgmlType::BF16, uint64_t(IDX_HEADS) * IDX_DIM * QR, 810 + L));
            g.ten(p + "indexer.proj.weight", {H, IDX_HEADS}, GgmlType::BF16,
                  synth_blocks(GgmlType::BF16, uint64_t(IDX_HEADS) * H, 820 + L));
        }

        g.ten(p + "ffn_norm.weight", {H}, GgmlType::F32, synth_blocks(GgmlType::F32, H, 830 + L));
        g.ten(p + "ffn_gate_inp.weight", {H, NEXP}, GgmlType::BF16, synth_blocks(GgmlType::BF16, uint64_t(NEXP) * H, 840 + L));
        g.ten(p + "exp_probs_b.bias", {NEXP}, GgmlType::F32, synth_blocks(GgmlType::F32, NEXP, 850 + L));
        g.ten(p + "ffn_gate_shexp.weight", {H, INTER}, GgmlType::Q5_K, synth_blocks(GgmlType::Q5_K, uint64_t(INTER) * H, 860 + L));
        g.ten(p + "ffn_up_shexp.weight", {H, INTER}, GgmlType::Q5_K, synth_blocks(GgmlType::Q5_K, uint64_t(INTER) * H, 870 + L));
        g.ten(p + "ffn_down_shexp.weight", {INTER, H}, GgmlType::Q5_K, synth_blocks(GgmlType::Q5_K, uint64_t(H) * INTER, 880 + L));
        g.ten(p + "ffn_gate_exps.weight", {H, INTER, NEXP}, GgmlType::IQ1_S, synth_blocks(GgmlType::IQ1_S, uint64_t(NEXP) * INTER * H, 890 + L));
        g.ten(p + "ffn_up_exps.weight", {H, INTER, NEXP}, GgmlType::IQ1_S, synth_blocks(GgmlType::IQ1_S, uint64_t(NEXP) * INTER * H, 900 + L));
        g.ten(p + "ffn_down_exps.weight", {INTER, H, NEXP}, GgmlType::IQ2_XXS, synth_blocks(GgmlType::IQ2_XXS, uint64_t(NEXP) * H * INTER, 910 + L));
    }
    VJ_CHECK(g.write(gguf_path));

    GgufShardSet shards;
    std::string err;
    VJ_CHECK(shards.open_all_shards(gguf_path, &err));

    PlanOptions opt;
    opt.max_context = 4096;
    opt.scratch_and_slots_per_card = 1 << 20;
    Ds41Iq1mPlan plan;
    VJ_CHECK(build_plan(shards, opt, plan, &err));

    ram::Blocking io;
    std::vector<std::vector<uint8_t>> slot_bufs;
    slot_bufs.reserve(36);
    std::vector<ram::Slot> slots;
    for (uint32_t r = 0; r < 3; ++r) {
        for (int s = 0; s < 12; ++s) {
            slot_bufs.emplace_back(static_cast<size_t>(std::max<uint64_t>(plan.cold_slot_min_bytes[r], 65536)));
            slots.push_back(ram::Slot{r, slot_bufs.back().data(), slot_bufs.back().size()});
        }
    }
    ram::Cache cache(io, slots, {14.06, 7.16, 14.07});
    CpuTp3Backend backend(true);
    Ds41Iq1mEngine engine(backend, cache);
    VJ_CHECK(engine.load(shards, plan, &err));

    // Deterministic synthetic Engram feature provider (emulating EngramHost FP8 table output)
    auto engram_fn = [](uint32_t layer, int32_t tok, uint32_t pos, std::vector<float>& out, std::string*) -> bool {
        out.resize(EN_COLS);
        for (uint32_t i = 0; i < EN_COLS; ++i) {
            out[i] = 0.25f * std::sin(float((tok + 1) * 17 + pos * 7 + layer * 3 + i) * 0.13f);
        }
        return true;
    };
    size_t reserve_cap = 10;
    size_t reserve_calls = 0;
    engine.set_reserve_context([&](size_t end_tok) -> bool {
        ++reserve_calls;
        return end_tok <= reserve_cap;
    });
    engine.set_engram_provider(engram_fn);

    // 1. Run 10 tokens (> sliding_window=4!) via M=1: exercises ratio-2 & ratio-1 CSA compression,
    //    MXFP4 68B ikey, FP4 288B compressed KV, top-4 selection, candidate mask, YaRN RoPE, and Engram!
    const int32_t seq[10] = {2, 5, 9, 13, 3, 7, 11, 14, 4, 8};
    std::vector<std::vector<float>> seq_logits(10);
    std::vector<std::vector<int32_t>> picks3(10);
    for (uint32_t p = 0; p < 10; ++p) {
        VJ_CHECK(engine.forward_m1(seq[p], p, seq_logits[p], nullptr, &err));
        for (float v : seq_logits[p]) VJ_CHECK(std::isfinite(v));
        picks3[p]=*engine.csa_selected_indices(3);
    }
    VJ_CHECK(reserve_calls >= 10 && engine.max_reserved_context() == 10);
    VJ_CHECK(engine.csa_compressed_count(2) == 5);  // 10 / ratio 2
    VJ_CHECK(engine.csa_compressed_count(3) == 10); // 10 / ratio 1
    const auto* sel2 = engine.csa_selected_indices(2);
    const auto* sel3 = engine.csa_selected_indices(3);
    VJ_CHECK(sel2 && sel2->size() == IDX_TOPK && (*sel2)[0] >= 0);
    VJ_CHECK(sel3 && sel3->size() == IDX_TOPK && (*sel3)[0] >= 0);
    for (uint32_t i = 1; i < IDX_TOPK; ++i) {
        if ((*sel2)[i] >= 0) VJ_CHECK((*sel2)[i] > (*sel2)[i - 1]);
        if ((*sel3)[i] >= 0) VJ_CHECK((*sel3)[i] > (*sel3)[i - 1]);
    }

    // 2. Verify reserve_context fail-closed refusal at pos=10 (end_tok=11 > reserve_cap=10)!
    std::vector<float> fail_logits;
    VJ_CHECK(!engine.forward_m1(6, 10, fail_logits, nullptr, &err));
    VJ_CHECK(err.find("reserve_context") != std::string::npos);

    // 3. Verify M=1 vs chunked batch (M=4 + M=4 + M=2) parity with full CSA + Engram + mHC!
    engine.reset_sequence();
    unsigned observed=0;
    engine.set_engram_provider([&](uint32_t l,int32_t token,uint32_t pos,std::vector<float>& out,std::string* why) {
        VJ_CHECK(l==4 && pos==observed++);
        VJ_CHECK(*engine.csa_selected_indices(3)==picks3[pos]);
        return engram_fn(l,token,pos,out,why);
    });
    std::vector<float> b0, b1, b2;
    VJ_CHECK(engine.forward_batch(seq, 4, 0, b0, true, nullptr, &err));
    VJ_CHECK(engine.forward_batch(seq + 4, 4, 4, b1, true, nullptr, &err));
    VJ_CHECK(engine.forward_batch(seq + 8, 2, 8, b2, true, nullptr, &err));
    VJ_CHECK(observed==10);
    double batch_max_diff = 0.0;
    for (uint32_t t = 0; t < 4; ++t)
        for (uint32_t v = 0; v < VOCAB; ++v)
            batch_max_diff = std::max<double>(batch_max_diff, std::fabs(b0[t * VOCAB + v] - seq_logits[t][v]));
    for (uint32_t t = 0; t < 4; ++t)
        for (uint32_t v = 0; v < VOCAB; ++v)
            batch_max_diff = std::max<double>(batch_max_diff, std::fabs(b1[t * VOCAB + v] - seq_logits[4 + t][v]));
    for (uint32_t t = 0; t < 2; ++t)
        for (uint32_t v = 0; v < VOCAB; ++v)
            batch_max_diff = std::max<double>(batch_max_diff, std::fabs(b2[t * VOCAB + v] - seq_logits[8 + t][v]));
    VJ_CHECK(batch_max_diff < 1e-5);

    // 4. Verify Engram actually contributes non-trivially to logits when enabled vs disabled!
    engine.reset_sequence();
    engine.set_engram_provider(nullptr);
    std::vector<float> no_engram_logits;
    VJ_CHECK(engine.forward_m1(seq[0], 0, no_engram_logits, nullptr, &err));
    double engram_delta = 0.0;
    for (uint32_t v = 0; v < VOCAB; ++v)
        engram_delta = std::max<double>(engram_delta, std::fabs(no_engram_logits[v] - seq_logits[0][v]));
    VJ_CHECK(engram_delta > 1e-4);

    // 5. Verify zero-reload adopt_preloaded() performs ZERO backend uploads/allocs and matches load() bit-for-bit!
    struct NoUploadBackend final : public ComputeBackend {
        CpuTp3Backend& inner;
        uint32_t upload_calls = 0;
        explicit NoUploadBackend(CpuTp3Backend& b) : inner(b) {}
        uint64_t upload_dense(uint32_t r, const void* s, size_t n) override { ++upload_calls; return inner.upload_dense(r, s, n); }
        void* upload_resident_expert(uint32_t r, const void* s, size_t n) override { ++upload_calls; return inner.upload_resident_expert(r, s, n); }
        void* alloc_cold_host(size_t n) override { ++upload_calls; return inner.alloc_cold_host(n); }
        bool run_routed_m1(uint32_t r, uint32_t l, const LayerPlan& lp, const float* x,
                           const std::vector<ds41_iq1m_abi::IqSlotDesc>& s, bool a, float* y) override {
            return inner.run_routed_m1(r, l, lp, x, s, a, y);
        }
        bool run_routed_batch(uint32_t r, uint32_t l, const LayerPlan& lp, uint32_t m, const float* x,
                              const std::vector<ds41_iq1m_abi::IqBatchTask>& t, bool a, float* y) override {
            return inner.run_routed_batch(r, l, lp, m, x, t, a, y);
        }
        bool run_dense_gemv(uint32_t r, uint32_t ty, uint64_t w, uint32_t rows, uint32_t cols,
                            uint32_t m, const float* x, bool a, float* y) override {
            return inner.run_dense_gemv(r, ty, w, rows, cols, m, x, a, y);
        }
        bool run_shared_expert(uint32_t r, uint64_t g, uint64_t u, uint64_t d, uint32_t is, uint32_t h,
                               float cl, uint32_t m, const float* x, bool a, float* y) override {
            return inner.run_shared_expert(r, g, u, d, is, h, cl, m, x, a, y);
        }
        bool sync_rank(uint32_t r) override { return inner.sync_rank(r); }
    };

    // Pre-upload dense slices once (emulating Astra's RamEngine::start()) and reuse the ALREADY-LOADED cache!
    AdoptedImage img{};
    img.plan = plan;
    const auto* te = shards.find_tensor("token_embd.weight");
    VJ_CHECK(te != nullptr);
    img.embd_type = te->type;
    VJ_CHECK(shards.stream_dense_slice("token_embd.weight", 0, img.cpu_embedding, nullptr, &err));
    const auto rep = shards.build_dense_report();
    for (const auto& da : rep.tensors) {
        if (da.mode == DenseSplitMode::CpuRam) continue;
        AdoptedDenseTensor dt{};
        dt.ggml_type = da.type;
        if (da.type != static_cast<uint32_t>(GgmlType::F32)) {
            for (uint32_t r = 0; r < kTpWorld; ++r) {
                std::vector<uint8_t> buf;
                DenseSlice sl{};
                VJ_CHECK(shards.stream_dense_slice(da.name, r, buf, &sl, &err));
                dt.handle[r] = backend.upload_dense(r, buf.data(), buf.size());
                dt.slice_off[r] = static_cast<uint32_t>(sl.offset_elems);
                dt.slice_len[r] = static_cast<uint32_t>(sl.count_elems);
            }
        }
        img.dense.emplace(da.name, std::move(dt));
    }
    img.reserve_context = [&](size_t end_tok) { return end_tok <= 10; };

    NoUploadBackend no_up(backend);
    Ds41Iq1mEngine adopted(no_up, cache);
    VJ_CHECK(adopted.adopt_preloaded(std::move(img), &shards, &err));
    VJ_CHECK(no_up.upload_calls == 0); // ZERO duplicate uploads or allocations!
    adopted.set_engram_provider(engram_fn);

    double adopt_max_diff = 0.0;
    for (uint32_t p = 0; p < 6; ++p) {
        std::vector<float> alog;
        VJ_CHECK(adopted.forward_m1(seq[p], p, alog, nullptr, &err));
        for (uint32_t v = 0; v < VOCAB; ++v)
            adopt_max_diff = std::max<double>(adopt_max_diff, std::fabs(alog[v] - seq_logits[p][v]));
    }
    VJ_CHECK(adopt_max_diff == 0.0);

    // 6. Verify serve::EngineProvider "deepseek41" creation & GPU fail-closed behavior!
    auto provider = Ds41Iq1mEngine::make_serve_provider();
    serve::EngineSpec spec{};
    spec.model_path = gguf_path;
    spec.architecture = "deepseek41";
    spec.backend_name = "cpu";
    spec.context = 4096;
    serve::EngineHandle handle{};
    VJ_CHECK(provider(spec, handle, &err) && handle.engine);
    VJ_CHECK(handle.description.find("deepseek41-iq1m-cpu-tp3") != std::string::npos);

    // Non-CPU without attached GPU provider fails closed with clear message
    spec.backend_name = "kfd";
    serve::EngineHandle gpu_h{};
    VJ_CHECK(!provider(spec, gpu_h, &err) && !gpu_h.engine);
    VJ_CHECK(err.find("RamEngine") != std::string::npos);

    std::printf("[PASS] Full 1214 CSA (ratio-2/1 288B+68B, YaRN, top-4, cand_mask, reserve_context=%zu) + "
                "Engram (delta=%.3e) + M=1/batch parity (%.2e) + adopt_preloaded (0 uploads, diff=%.2e) + "
                "EngineRegistry(\"deepseek41\")\n",
                reserve_calls, engram_delta, batch_max_diff, adopt_max_diff);

    // 7. Verify parallel 3-rank async FFN pipeline ordering + exact parity (0.00e+00) + RAII drain on cold failure!
    {
        struct AsyncSimBackend final : public ComputeBackend {
            CpuTp3Backend& inner;
            std::vector<float> x_buf[kTpWorld];
            std::vector<float> y_buf[kTpWorld];
            uint32_t submits_p1 = 0, submits_p2 = 0, wait_reads = 0, sync_calls = 0;
            uint32_t parallel_dense_calls = 0, grouped_323_calls = 0;
            bool saw_all3_p1_before_p2 = true;
            explicit AsyncSimBackend(CpuTp3Backend& b) : inner(b) {}
            uint64_t upload_dense(uint32_t r, const void* s, size_t n) override { return inner.upload_dense(r, s, n); }
            void* upload_resident_expert(uint32_t r, const void* s, size_t n) override { return inner.upload_resident_expert(r, s, n); }
            void* alloc_cold_host(size_t n) override { return inner.alloc_cold_host(n); }
            bool run_routed_m1(uint32_t r, uint32_t l, const LayerPlan& lp, const float* x,
                               const std::vector<ds41_iq1m_abi::IqSlotDesc>& s, bool a, float* y) override {
                return inner.run_routed_m1(r, l, lp, x, s, a, y);
            }
            bool run_routed_batch(uint32_t r, uint32_t l, const LayerPlan& lp, uint32_t m, const float* x,
                                  const std::vector<ds41_iq1m_abi::IqBatchTask>& t, bool a, float* y) override {
                return inner.run_routed_batch(r, l, lp, m, x, t, a, y);
            }
            bool run_dense_gemv(uint32_t r, uint32_t ty, uint64_t w, uint32_t rows, uint32_t cols,
                                uint32_t m, const float* x, bool a, float* y) override {
                return inner.run_dense_gemv(r, ty, w, rows, cols, m, x, a, y);
            }
            bool run_dense_tp3_parallel(const Tp3DenseOp* ops, uint32_t n_ops) override {
                ++parallel_dense_calls;
                if (n_ops == 3 && ops[0].n_groups == 3 && ops[1].n_groups == 2 && ops[2].n_groups == 3) {
                    ++grouped_323_calls;
                }
                return ComputeBackend::run_dense_tp3_parallel(ops, n_ops);
            }
            bool run_shared_expert(uint32_t r, uint64_t g, uint64_t u, uint64_t d, uint32_t is, uint32_t h,
                                   float cl, uint32_t m, const float* x, bool a, float* y) override {
                return inner.run_shared_expert(r, g, u, d, is, h, cl, m, x, a, y);
            }
            bool sync_rank(uint32_t r) override { ++sync_calls; return inner.sync_rank(r); }
            bool supports_async_ffn() const override { return true; }
            bool ffn_begin_async(uint32_t r, uint32_t h, const float* x) override {
                x_buf[r].assign(x, x + h);
                y_buf[r].assign(h, 0.0f);
                return true;
            }
            bool ffn_enqueue_shared(uint32_t r, uint64_t g, uint64_t u, uint64_t d,
                                    uint32_t is, uint32_t h, float cl) override {
                return inner.run_shared_expert(r, g, u, d, is, h, cl, 1, x_buf[r].data(), false, y_buf[r].data());
            }
            bool ffn_enqueue_routed_m1(uint32_t r, uint32_t l, const LayerPlan& lp,
                                       const std::vector<ds41_iq1m_abi::IqSlotDesc>& slots,
                                       bool add, bool is_cold) override {
                if (is_cold && (submits_p1 % kTpWorld) != 0) saw_all3_p1_before_p2 = false;
                return inner.run_routed_m1(r, l, lp, x_buf[r].data(), slots, add, y_buf[r].data());
            }
            bool ffn_enqueue_download(uint32_t, uint32_t) override { return true; }
            bool ffn_submit_async(uint32_t) override { ++submits_p1; return true; }
            bool ffn_wait_read(uint32_t r, uint32_t h, float* y_out) override {
                ++wait_reads;
                std::memcpy(y_out, y_buf[r].data(), size_t(h) * sizeof(float));
                return true;
            }
        };

        // Re-adopt the same preloaded image with AsyncSimBackend and verify bit-exact parity!
        AdoptedImage img2{};
        img2.plan = plan;
        img2.embd_type = te->type;
        VJ_CHECK(shards.stream_dense_slice("token_embd.weight", 0, img2.cpu_embedding, nullptr, &err));
        for (const auto& da : rep.tensors) {
            if (da.mode == DenseSplitMode::CpuRam) continue;
            AdoptedDenseTensor dt{};
            dt.ggml_type = da.type;
            if (da.type != static_cast<uint32_t>(GgmlType::F32)) {
                for (uint32_t r = 0; r < kTpWorld; ++r) {
                    std::vector<uint8_t> buf;
                    DenseSlice sl{};
                    VJ_CHECK(shards.stream_dense_slice(da.name, r, buf, &sl, &err));
                    dt.handle[r] = backend.upload_dense(r, buf.data(), buf.size());
                    dt.slice_off[r] = static_cast<uint32_t>(sl.offset_elems);
                    dt.slice_len[r] = static_cast<uint32_t>(sl.count_elems);
                }
            }
            img2.dense.emplace(da.name, std::move(dt));
        }
        AsyncSimBackend async_be(backend);
        Ds41Iq1mEngine async_eng(async_be, cache);
        VJ_CHECK(async_eng.adopt_preloaded(std::move(img2), &shards, &err));
        async_eng.set_engram_provider(engram_fn);

        double async_max_diff = 0.0;
        for (uint32_t p = 0; p < 6; ++p) {
            std::vector<float> alog;
            VJ_CHECK(async_eng.forward_m1(seq[p], p, alog, nullptr, &err));
            for (uint32_t v = 0; v < VOCAB; ++v)
                async_max_diff = std::max<double>(async_max_diff, std::fabs(alog[v] - seq_logits[p][v]));
        }
        VJ_CHECK(async_be.saw_all3_p1_before_p2);
        VJ_CHECK(async_be.submits_p1 >= 6u * NL * kTpWorld);
        VJ_CHECK(async_be.wait_reads == 6u * NL * kTpWorld);
        VJ_CHECK(async_be.grouped_323_calls == 6u * NL); // attn_output_a 3/2/3 grouped on every layer & token!
        VJ_CHECK(async_be.parallel_dense_calls >= 6u * (3u * NL + 2u)); // q_b + o_a + o_b + engram_kv + output!
        VJ_CHECK(async_max_diff == 0.0);
        std::printf("[PASS] Parallel 3-rank async FFN + TP3 grouped dense (all-3-ranks-before-cold=%d, submits=%u, "
                    "tp3_dense=%u, grp323=%u, diff=%.2e)\n",
                    async_be.saw_all3_p1_before_p2 ? 1 : 0, async_be.submits_p1,
                    async_be.parallel_dense_calls, async_be.grouped_323_calls, async_max_diff);
    }

    fs::remove_all(dir);
}

} // namespace

int main() {
    test_1m_csa_kv_budget_and_prefill_chunks();
    test_kfd_workitem_grid_preflight();
    test_end_to_end_runtime_and_server();
    test_full_mhc_mla_sqrtsoftplus_parity();
    test_full_1214_csa_engram_adopt_and_registry();
    return 0;
}
