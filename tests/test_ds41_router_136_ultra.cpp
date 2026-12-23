// SPDX-License-Identifier: AGPL-3.0-only
// Offline parity + lowering gate for VJ_DS41_ROUTER_136_ULTRA=1.
//
// Covers:
//   * 100 random + adversarial near-tie logit vectors: Top-6 expert ids 100% match and
//     weights max_abs_err <= 1e-6 vs the vj_router_sqrtsf_topp_r3k6 reference math;
//   * full CPU replay of the fused 136-row logits + Wave64 DPP Top-6 kernel: bit-exact
//     logits vs vj_ds41_router_logits for bf16 / fp32-fast / fp32-serial orders, plus
//     exact ids/weights and k_eff == 6;
//   * multi-WG arrival-order simulation of the disjoint self-resetting counter protocol;
//   * dispatch packer contract and default-off plan invariance (VJ_DS41_ROUTER_136_ULTRA=0
//     leaves tags / launches byte-identical and only the opt-in emits the new tag).
#include "core/vm_ds41_dispatch.hpp"
#include "core/vm_lower_ds41.hpp"
#include "ops/kernels/vj_ds41_router_136_ultra.hip"
#include "ops/kernels/vj_ds41_router_gemv.hip"
#include "ops/kernels/vj_router_math.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <unistd.h>
#include <vector>

using namespace vegajet;
using namespace vegajet::vmplan;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 32);
    }
    float uniform(float lo, float hi) {
        return lo + (hi - lo) * static_cast<float>(next() & 0xFFFFFFu) / static_cast<float>(0xFFFFFFu);
    }
};

constexpr uint32_t kDim = 5120u;
constexpr uint32_t kRows = 136u;

template <typename T>
T at(const vmling::Dispatch& d, size_t off) {
    T v;
    std::memcpy(&v, d.args.data() + off, sizeof v);
    return v;
}

void compare_selection(const float* lg, const float* bias, float gate_temp, float route_scale,
                       const char* label) {
    int32_t got_ids[6] = {}, ref_ids[6] = {};
    float got_w[6] = {}, ref_w[6] = {};
    int32_t keff = -1;
    CHECK(vj_ds41_router_136_ultra_select_cpu(lg, bias, kRows, gate_temp, route_scale, got_ids, got_w, &keff) == 1);
    CHECK(keff == 6);
    const int ke = vj_router_wave_host<3, 6>(lg, bias, static_cast<int>(kRows), 6, gate_temp, route_scale,
                                             0.0f, 1, 0, ref_ids, ref_w);
    CHECK(ke == 6);
    bool ids_ok = true;
    float max_abs = 0.0f;
    for (int j = 0; j < 6; ++j) {
        if (got_ids[j] != ref_ids[j]) ids_ok = false;
        const float d = std::fabs(got_w[j] - ref_w[j]);
        if (d > max_abs) max_abs = d;
    }
    if (!ids_ok || max_abs > 1e-6f) {
        std::printf("FAIL selection %s: ids_ok=%d max_abs=%.3e\n", label, int(ids_ok), max_abs);
        for (int j = 0; j < 6; ++j)
            std::printf("  rank %d got id=%d w=%a ref id=%d w=%a\n", j, got_ids[j], got_w[j], ref_ids[j], ref_w[j]);
        ++fails;
    }
}

void test_selector_vectors() {
    Rng rng(0x1360236u);
    std::vector<float> lg(kRows), bias(kRows);
    // 100 random vectors.
    for (int c = 0; c < 100; ++c) {
        for (uint32_t i = 0; i < kRows; ++i) {
            lg[i] = rng.uniform(-4.0f, 4.0f);
            bias[i] = rng.uniform(-0.25f, 0.25f);
        }
        compare_selection(lg.data(), bias.data(), (c & 1) ? 0.875f : 1.0f, 1.5f, "random");
    }
    // Adversarial / near-tie vectors.
    for (int pat = 0; pat < 12; ++pat) {
        for (uint32_t i = 0; i < kRows; ++i) {
            switch (pat) {
                case 0:  // all equal logits and bias: lowest ids must win
                    lg[i] = 0.0f; bias[i] = 0.0f; break;
                case 1:  // all equal logits, many equal biases
                    lg[i] = 0.0f; bias[i] = (i % 3 == 0) ? 0.5f : 0.0f; break;
                case 2:  // best experts in the partial third candidate band (lanes 0..7)
                    lg[i] = (i >= 128 && i < 134) ? 10.0f : 0.0f; bias[i] = 0.0f; break;
                case 3:  // near ties at 1-ulp separation
                    lg[i] = static_cast<float>((i % 2) ? 1.0f : std::nextafter(1.0f, 2.0f)); bias[i] = 0.0f; break;
                case 4:  // exact duplicate blocks
                    lg[i] = static_cast<float>((i / 4) % 7) * 0.125f; bias[i] = (i / 4) % 7 == 3 ? 1.0f : 0.0f; break;
                case 5:  // softplus threshold boundary
                    lg[i] = (i % 5 == 0) ? 20.0f : (i % 5 == 1 ? 19.999998f : -20.0f); bias[i] = 0.0f; break;
                case 6:  // -inf competitors plus finite ties
                    lg[i] = (i < 130) ? 0.0f : -INFINITY; bias[i] = 0.0f; break;
                case 7:  // negative / zero / positive symmetries
                    lg[i] = static_cast<float>(static_cast<int>(i % 9) - 4); bias[i] = 0.0f; break;
                case 8:  // bias steers selection opposite to unbiased weights
                    lg[i] = (i == 7) ? -1.0f : 1.0f;
                    bias[i] = (i == 7 || i == 64 || i == 135) ? 3.0f : ((i % 13 == 0) ? 1.0f : 0.0f); break;
                case 9:  // ascending logits: top experts at the tail band
                    lg[i] = static_cast<float>(i) * 0.001f; bias[i] = 0.0f; break;
                case 10:  // descending logits
                    lg[i] = static_cast<float>(kRows - i) * 0.001f; bias[i] = 0.0f; break;
                default:  // near-tie pairs with tiny bias jitter
                    lg[i] = (i < 12) ? 2.0f + (i & 1) * 0.00000095367431640625f : rng.uniform(-3.0f, 1.0f);
                    bias[i] = (i < 12) ? ((i % 3) * 0.000000476837158203125f) : rng.uniform(-0.01f, 0.01f);
                    break;
            }
        }
        compare_selection(lg.data(), bias.data(), (pat & 1) ? 0.875f : 1.0f, 1.5f, "adversarial");
    }
    std::puts("selector vectors: 100 random + 12 adversarial patterns vs r3k6 reference");
}

void fill_args(vjds41spec::RouterLogitsR3K6Args& a, const std::vector<float>& x, const std::vector<uint8_t>& wimg,
               bool bf16, bool fast, const std::vector<float>& bias, std::vector<float>& lg,
               int32_t* ids, float* wt, int32_t* keff, uint32_t* count, float route_scale) {
    std::memset(&a, 0, sizeof a);
    a.logits.x = reinterpret_cast<uint64_t>(x.data());
    a.logits.w = reinterpret_cast<uint64_t>(wimg.data());
    a.logits.y = reinterpret_cast<uint64_t>(lg.data());
    a.logits.dim = static_cast<uint32_t>(x.size());
    a.logits.rows = kRows;
    a.logits.w_fmt = bf16 ? 1u : 0u;
    a.logits.flags = fast ? 1u : 0u;
    a.bias = reinterpret_cast<uint64_t>(bias.data());
    a.ids = reinterpret_cast<uint64_t>(ids);
    a.wt = reinterpret_cast<uint64_t>(wt);
    a.k_eff = reinterpret_cast<uint64_t>(keff);
    a.count = reinterpret_cast<uint64_t>(count);
    a.gate_temp = 1.0f;
    a.route_scale = route_scale;
    a.top_p = 0.0f;
    a.top_k = 6;
    a.min_k = 1;
    a.renorm_after_top_p = 0;
}

void test_cpu_kernel_cases() {
    for (uint32_t dim : {224u, 256u, kDim}) {
        for (int mode = 0; mode < 3; ++mode) {
            const bool bf16 = (mode == 0);
            const bool fast = (mode == 1);
            Rng rx(0x9001u + dim * 7u + mode), rw(0x1234u + dim * 3u + mode), rb(0x7777u + dim + mode);
            std::vector<float> x(dim), bias(kRows);
            for (float& v : x) v = rx.uniform(-2.0f, 2.0f);
            for (float& v : bias) v = rb.uniform(-0.2f, 0.2f);
            std::vector<float> wdec(static_cast<size_t>(kRows) * dim);
            std::vector<uint8_t> wimg(static_cast<size_t>(kRows) * dim * (bf16 ? 2u : 4u));
            uint16_t* w16 = reinterpret_cast<uint16_t*>(wimg.data());
            float* w32 = reinterpret_cast<float*>(wimg.data());
            for (size_t i = 0; i < wdec.size(); ++i) {
                const float v = rw.uniform(-1.0f, 1.0f);
                if (bf16) {
                    uint32_t u;
                    std::memcpy(&u, &v, 4);
                    const uint16_t h = static_cast<uint16_t>(u >> 16);
                    w16[i] = h;
                    const uint32_t bits = static_cast<uint32_t>(h) << 16;
                    std::memcpy(&wdec[i], &bits, 4);
                } else {
                    w32[i] = v;
                    wdec[i] = v;
                }
            }
            std::vector<float> lg_new(kRows, -777.0f), lg_ref(kRows, -777.0f);
            int32_t ids[6] = {}, ref_ids[6] = {};
            float wt[6] = {}, ref_w[6] = {};
            int32_t keff = -1;
            uint32_t count = 0;
            vjds41spec::RouterLogitsR3K6Args a{};
            fill_args(a, x, wimg, bf16, fast, bias, lg_new, ids, wt, &keff, &count, 1.5f);
            CHECK(vj_ds41_router_136_ultra_cpu_run(a) == 0);
            // Reference logits from the legacy 240-WG kernel replay.
            vjds41spec::RouterLogitsArgs ra{};
            ra.x = a.logits.x; ra.w = a.logits.w; ra.y = reinterpret_cast<uint64_t>(lg_ref.data());
            ra.status = 0xc000;
            ra.dim = dim; ra.rows = kRows; ra.w_fmt = a.logits.w_fmt; ra.flags = a.logits.flags;
            CHECK(vj_ds41_router_logits_cpu_run(ra, 240u, lg_ref.data()) == 1);
            const bool logits_exact = std::memcmp(lg_new.data(), lg_ref.data(), kRows * sizeof(float)) == 0;
            if (!logits_exact) {
                std::printf("FAIL logits not bit-exact dim=%u mode=%d\n", dim, mode);
                ++fails;
            }
            const int ke = vj_router_wave_host<3, 6>(lg_ref.data(), bias.data(), static_cast<int>(kRows), 6, 1.0f,
                                                     1.5f, 0.0f, 1, 0, ref_ids, ref_w);
            CHECK(ke == 6 && keff == 6);
            float max_abs = 0.0f;
            for (int j = 0; j < 6; ++j) {
                CHECK(ids[j] == ref_ids[j]);
                const float d = std::fabs(wt[j] - ref_w[j]);
                if (d > max_abs) max_abs = d;
            }
            CHECK(max_abs <= 1e-6f);
            if (!(max_abs <= 1e-6f)) std::printf("FAIL weights dim=%u mode=%d max_abs=%.3e\n", dim, mode, max_abs);
        }
    }
    std::puts("cpu kernel replay: logits bit-exact, ids/weights exact vs r3k6 (bf16/f32 fast/serial, dim 224/256/5120)");
}

void test_arrival_simulation() {
    Rng rx(0x55AAu), rw(0xAA55u), rb(0x123u);
    std::vector<float> x(kDim), bias(kRows);
    for (float& v : x) v = rx.uniform(-2.0f, 2.0f);
    for (float& v : bias) v = rb.uniform(-0.2f, 0.2f);
    std::vector<uint8_t> wimg(static_cast<size_t>(kRows) * kDim * 2u);
    uint16_t* w16 = reinterpret_cast<uint16_t*>(wimg.data());
    for (size_t i = 0; i < static_cast<size_t>(kRows) * kDim; ++i) {
        const float v = rw.uniform(-1.0f, 1.0f);
        uint32_t u;
        std::memcpy(&u, &v, 4);
        w16[i] = static_cast<uint16_t>(u >> 16);
    }
    std::vector<float> ref_lg(kRows);
    int32_t ref_ids[6] = {};
    float ref_w[6] = {};
    {
        int32_t keff = 0;
        uint32_t count = 0;
        vjds41spec::RouterLogitsR3K6Args a{};
        fill_args(a, x, wimg, true, false, bias, ref_lg, ref_ids, ref_w, &keff, &count, 1.5f);
        vjds41spec::RouterLogitsArgs ra{};
        ra.x = a.logits.x; ra.w = a.logits.w; ra.y = a.logits.y; ra.status = 0;
        ra.dim = kDim; ra.rows = kRows; ra.w_fmt = 1; ra.flags = 0;
        CHECK(vj_ds41_router_logits_cpu_run(ra, 240u, ref_lg.data()) == 1);
        const int ke_ref = vj_router_wave_host<3, 6>(ref_lg.data(), bias.data(), static_cast<int>(kRows), 6, 1.0f,
                                                     1.5f, 0.0f, 1, 0, ref_ids, ref_w);
        CHECK(ke_ref == 6);
    }
    // Reuse one self-resetting counter across launches and rotate completion orders.
    uint32_t count = 0;
    std::vector<uint32_t> order(kRows);
    for (uint32_t i = 0; i < kRows; ++i) order[i] = i;
    Rng ro(0xC0FFEEu);
    for (int launch = 0; launch < 12; ++launch) {
        if (launch == 0) {
            // natural order
        } else if (launch == 1) {
            std::reverse(order.begin(), order.end());
        } else {
            for (uint32_t i = kRows - 1; i > 0; --i) {
                const uint32_t j = ro.next() % (i + 1u);
                std::swap(order[i], order[j]);
            }
        }
        std::vector<float> lg2(kRows, -999.0f);
        int32_t ids[6] = {};
        float wt[6] = {};
        int32_t keff = -1;
        uint32_t cnt = count;
        vjds41spec::RouterLogitsR3K6Args a{};
        fill_args(a, x, wimg, true, false, bias, lg2, ids, wt, &keff, &cnt, 1.5f);
        int32_t winner = -1;
        CHECK(vj_ds41_router_136_ultra_arrival_cpu_run(a, order.data(), kRows, &cnt, &winner) == 0);
        CHECK(cnt == 0u);
        CHECK(winner == static_cast<int32_t>(order.back()));
        CHECK(keff == 6);
        for (int j = 0; j < 6; ++j) {
            CHECK(ids[j] == ref_ids[j]);
            CHECK(std::fabs(wt[j] - ref_w[j]) == 0.0f);
        }
        for (uint32_t i = 0; i < kRows; ++i)
            CHECK(std::memcmp(&lg2[i], &ref_lg[i], sizeof(float)) == 0);
        count = cnt;
    }
    std::puts("arrival simulation: 12 launch orders, last-arrival selection + counter self-reset ok");
}

void test_toggle_and_dispatch() {
    static const char* shim_name = nullptr;
    static const char* shim_val = nullptr;
    const auto gv = [](const char* q) -> const char* {
        return (shim_name && std::strcmp(q, shim_name) == 0) ? shim_val : nullptr;
    };
    shim_name = nullptr; shim_val = nullptr;
    CHECK(!ds41_toggles_from_env(gv).router_136_ultra);
    shim_name = "VJ_DS41_ROUTER_136_ULTRA";
    for (const char* off : {"0", "off", "false", "no", ""}) {
        shim_val = off;
        CHECK(!ds41_toggles_from_env(gv).router_136_ultra);
    }
    for (const char* on : {"1", "on", "true", "yes"}) {
        shim_val = on;
        CHECK(ds41_toggles_from_env(gv).router_136_ultra);
    }
    shim_name = nullptr; shim_val = nullptr;

    vmds41::RouterLogitsIn in;
    in.x = 0x11000; in.w = 0x13000; in.y = 0x15000; in.status = 0x16000;
    in.x_bytes = kDim * 4; in.w_bytes = static_cast<uint64_t>(kRows) * kDim * 2; in.y_bytes = kRows * 4;
    in.dim = kDim; in.rows = kRows; in.w_bf16 = true; in.fast = false;
    vmds41::RouterIn r;
    r.logits = in.y; r.logits_bytes = in.y_bytes; r.bias = 0x17000;
    r.ids = 0x18000; r.weights = 0x19000; r.k_eff = 0x1a004;
    r.ids_bytes = r.weights_bytes = 24; r.n_experts = kRows; r.top_k = 6;
    r.top_p = 0.0f; r.min_k = 1; r.max_experts = 0; r.gate_temp = 1.0f; r.route_scale = 1.5f;
    vmling::Dispatch d;
    std::string why;
    CHECK(vmds41::pack_router_logits_136_ultra(in, r, 0x1a000, &d, &why));
    CHECK(d.symbol == "vj_ds41_router_136_ultra" && d.object == "vj_ds41_router_136_ultra.hsaco");
    CHECK(d.kernarg_bytes == sizeof(vjds41spec::RouterLogitsR3K6Args));
    CHECK(d.wg_x == 64 && d.grid_x == 136u * 64u && d.grid_y == 1u);
    CHECK(at<uint64_t>(d, 0) == in.x && at<uint64_t>(d, 8) == in.w && at<uint64_t>(d, 16) == in.y);
    CHECK(at<uint64_t>(d, 48) == r.bias && at<uint64_t>(d, 56) == r.ids &&
          at<uint64_t>(d, 64) == r.weights && at<uint64_t>(d, 72) == r.k_eff &&
          at<uint64_t>(d, 80) == 0x1a000);
    CHECK(at<uint32_t>(d, 32) == kDim && at<uint32_t>(d, 36) == kRows &&
          at<uint32_t>(d, 40) == 1u && at<uint32_t>(d, 44) == 0u);
    CHECK(at<float>(d, 88) == 1.0f && at<float>(d, 92) == 1.5f && at<float>(d, 96) == 0.0f);
    CHECK(at<int32_t>(d, 100) == 6 && at<int32_t>(d, 104) == 1 && at<int32_t>(d, 108) == 0);
    vmds41::RouterLogitsIn in32 = in;
    in32.w_bf16 = false; in32.w_bytes = static_cast<uint64_t>(kRows) * kDim * 4; in32.fast = true;
    CHECK(vmds41::pack_router_logits_136_ultra(in32, r, 0x1a000, &d, &why));
    CHECK(d.wg_x == 256 && d.grid_x == 136u * 256u);
    // Shape / cap / nucleus refusals.
    vmds41::RouterIn bad = r; bad.top_p = 0.92f; bad.min_k = 4; bad.renorm_after_top_p = 1;
    CHECK(!vmds41::pack_router_logits_136_ultra(in, bad, 0x1a000, &d, &why));
    bad = r; bad.max_experts = 5;
    CHECK(!vmds41::pack_router_logits_136_ultra(in, bad, 0x1a000, &d, &why));
    bad = r; bad.n_experts = 128;
    CHECK(!vmds41::pack_router_logits_136_ultra(in, bad, 0x1a000, &d, &why));
    bad = r; bad.top_k = 5;
    CHECK(!vmds41::pack_router_logits_136_ultra(in, bad, 0x1a000, &d, &why));
    bad = r; bad.dpp = true;
    CHECK(!vmds41::pack_router_logits_136_ultra(in, bad, 0x1a000, &d, &why));
    vmds41::RouterLogitsIn badin = in; badin.rows = 135;
    CHECK(!vmds41::pack_router_logits_136_ultra(badin, r, 0x1a000, &d, &why));
    CHECK(!vmds41::pack_router_logits_136_ultra(in, r, 0, &d, &why));

    // Default-off existing dispatch packers stay unchanged.
    vmds41::RouterLogitsIn old = in;
    CHECK(vmds41::pack_router_logits(old, &d, &why));
    CHECK(d.symbol == "vj_ds41_router_logits" && d.object == "vj_ds41_router_gemv.hsaco" &&
          d.wg_x == 256 && d.grid_x == 240u * 256u);
    vmds41::RouterIn r3 = r; r3.top_p = 0.82f; r3.min_k = 4; r3.max_experts = 5; r3.renorm_after_top_p = 1;
    CHECK(vmds41::pack_router_logits_r3k6(in, r3, 0x1a000, &d, &why));
    CHECK(d.symbol == "vj_ds41_router_logits_r3k6" && d.object == "vj_ds41_router_logits_r3k6.hsaco");
    std::puts("dispatch packer: 136-ultra contract + existing default packers unchanged");
}

void write_shard(const std::string& dir) {
    const std::string hdr =
        "{\"layers.0.attn_norm.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[0,16]},"
        "\"layers.1.attn_norm.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[16,32]},"
        "\"mtp.0.attn_norm.weight\":{\"dtype\":\"F32\",\"shape\":[4],\"data_offsets\":[32,48]}}";
    std::ofstream f(dir + "/model-00001-of-00001.safetensors", std::ios::binary);
    uint64_t n = hdr.size();
    unsigned char le[8];
    for (int i = 0; i < 8; ++i) le[i] = static_cast<unsigned char>(n >> (8 * i));
    f.write(reinterpret_cast<const char*>(le), 8);
    f << hdr;
    const char zeros[48] = {};
    f.write(zeros, 48);
}

std::string plan_fingerprint(const TokenPlan& p) {
    std::string s;
    for (const auto& l : p.launches) {
        s += std::to_string(int(l.kernel)) + "|" + l.tag + "|";
        for (uint32_t o : l.ops) s += std::to_string(o) + ",";
        s += "|";
        for (const auto& kv : l.attrs) {
            char buf[64];
            std::snprintf(buf, sizeof buf, "%s=%.17g;", kv.first.c_str(), kv.second);
            s += buf;
        }
        s += "\n";
    }
    return s;
}

void test_lowering_default_off() {
    char tmpl[] = "/tmp/vj_ds41_r136_XXXXXX";
    const char* d = mkdtemp(tmpl);
    CHECK(d != nullptr);
    if (!d) return;
    const std::string dir = d;
    write_shard(dir);
    const char* cfg =
        "{\"text_config\":{\"vocab_size\":129280,\"hidden_size\":5120,\"moe_intermediate_size\":2304,\"num_hidden_layers\":2,"
        "\"num_attention_heads\":64,\"head_dim\":512,\"qk_rope_head_dim\":64,\"q_lora_rank\":1280,\"o_lora_rank\":1024,\"o_groups\":8,"
        "\"swiglu_limit\":10.0,\"rms_norm_eps\":1e-20,\"rope_theta\":10000,\"rope_scaling\":{\"factor\":16,\"beta_fast\":32,\"beta_slow\":1,"
        "\"original_max_position_embeddings\":65536},\"n_routed_experts\":136,\"num_experts_per_tok\":6,\"scoring_func\":\"sqrtsoftplus\","
        "\"norm_topk_prob\":true,\"routed_scaling_factor\":1.5,\"sliding_window\":128,\"compress_ratios\":[0,0,0],\"compress_rope_theta\":160000,"
        "\"kv_source_layer_ids\":[1],\"index_source_layer_ids\":[1],\"candidate_source_layer_id\":1,\"candidate_topk_blocks\":2048,"
        "\"candidate_block_size\":8,\"hc_mult\":4,\"hc_sinkhorn_iters\":20,\"hc_eps\":1e-06,\"engram_layer_ids\":[],\"engram_max_ngram_size\":4,"
        "\"engram_n_heads\":8,\"engram_head_dim\":256,\"num_nextn_predict_layers\":1,\"dspark_block_size\":5,\"dspark_n_routed_experts\":128,"
        "\"dspark_num_experts_per_tok\":3,\"index_n_heads\":32,\"index_head_dim\":128,\"index_topk\":512}}";
    std::ofstream(dir + "/config.json") << cfg;
    SafetensorsSet set;
    CHECK(set.open(dir));

    ::setenv("VJ_DS41_ZERO_VM_BLOCKS", "1", 1);
    ::setenv("VJ_DS41_K7_MOE", "1", 1);
    ::setenv("VJ_DS41_HC_FUSED", "1", 1);
    ::setenv("VJ_DS41_DSPARK", "0", 1);
    ::unsetenv("VJ_DS41_ROUTER_136_ULTRA");
    ::unsetenv("VJ_DS41_FUSE_ATTN_PRE");
    ::unsetenv("VJ_DS41_ROUTER_FUSED");
    ::unsetenv("VJ_DS41_ROUTER_GEMV");
    ::unsetenv("VEGAJET_DS41_TOPP");
    ::unsetenv("VEGAJET_DS41_MAX_EXPERTS");

    Ds41Spec s_off;
    std::string err;
    CHECK(load_ds41_spec(set, "all", "none", s_off, &err));
    CHECK(!s_off.toggles.router_136_ultra);
    const TokenPlan p_off = lower_ds41(s_off, Ds41Recipe::DTrunkW4, 3);
    CHECK(p_off.missing.empty() && p_off.complete());

    ::setenv("VJ_DS41_ROUTER_136_ULTRA", "0", 1);
    Ds41Spec s_zero;
    CHECK(load_ds41_spec(set, "all", "none", s_zero, &err));
    CHECK(!s_zero.toggles.router_136_ultra);
    const TokenPlan p_zero = lower_ds41(s_zero, Ds41Recipe::DTrunkW4, 3);
    CHECK(plan_fingerprint(p_off) == plan_fingerprint(p_zero));

    uint32_t n_rl = 0, n_rt = 0, n_ultra = 0;
    for (const auto& l : p_off.launches) {
        if (l.tag == vmds41::kTagRouterLogits) ++n_rl;
        if (l.tag == vmds41::kTagRouter) ++n_rt;
        if (l.tag == vmds41::kTagRouterLogits136Ultra) ++n_ultra;
    }
    CHECK(n_rl == 2u && n_rt == 2u && n_ultra == 0u);

    ::setenv("VJ_DS41_ROUTER_136_ULTRA", "1", 1);
    Ds41Spec s_on;
    CHECK(load_ds41_spec(set, "all", "none", s_on, &err));
    CHECK(s_on.toggles.router_136_ultra);
    const TokenPlan p_on = lower_ds41(s_on, Ds41Recipe::DTrunkW4, 3);
    CHECK(p_on.missing.empty() && p_on.complete());
    uint32_t on_rl = 0, on_rt = 0, on_ultra = 0;
    for (const auto& l : p_on.launches) {
        if (l.tag == vmds41::kTagRouterLogits) ++on_rl;
        if (l.tag == vmds41::kTagRouter) ++on_rt;
        if (l.tag == vmds41::kTagRouterLogits136Ultra) {
            ++on_ultra;
            CHECK(l.kernel == Kernel::Ds41Router && l.ops.size() == 3u &&
                  l.ops[0] == vm::GemvF32 && l.ops[1] == vm::GridBarrier &&
                  l.ops[2] == vm::MoeRouterTopK);
            CHECK(l.attrs.at("n_experts") == 136.0 && l.attrs.at("top_k") == 6.0 &&
                  l.attrs.at("dim") == 5120.0 && l.attrs.at("route_scale") == 1.5);
        }
    }
    CHECK(on_rl == 0u && on_rt == 0u && on_ultra == 2u);

    // Nucleus / expert-cap paths stay on the untouched fallback even with the toggle armed.
    ::setenv("VEGAJET_DS41_TOPP", "0.92", 1);
    Ds41Spec s_topp;
    CHECK(load_ds41_spec(set, "all", "none", s_topp, &err));
    const TokenPlan p_topp = lower_ds41(s_topp, Ds41Recipe::DTrunkW4, 3);
    uint32_t topp_ultra = 0;
    for (const auto& l : p_topp.launches) topp_ultra += (l.tag == vmds41::kTagRouterLogits136Ultra);
    CHECK(topp_ultra == 0u);
    ::unsetenv("VEGAJET_DS41_TOPP");
    ::setenv("VEGAJET_DS41_MAX_EXPERTS", "5", 1);
    Ds41Spec s_cap;
    CHECK(load_ds41_spec(set, "all", "none", s_cap, &err));
    const TokenPlan p_cap = lower_ds41(s_cap, Ds41Recipe::DTrunkW4, 3);
    uint32_t cap_ultra = 0;
    for (const auto& l : p_cap.launches) cap_ultra += (l.tag == vmds41::kTagRouterLogits136Ultra);
    CHECK(cap_ultra == 0u);
    ::unsetenv("VEGAJET_DS41_MAX_EXPERTS");
    ::unsetenv("VJ_DS41_ROUTER_136_ULTRA");
    ::unsetenv("VJ_DS41_HC_FUSED");
    ::unsetenv("VJ_DS41_K7_MOE");
    ::unsetenv("VJ_DS41_ZERO_VM_BLOCKS");
    std::puts("lowering: default/off plan invariant; opt-in emits 2 fused 136-ultra launches; topp/cap fallback intact");
}

}  // namespace

int main() {
    test_selector_vectors();
    test_cpu_kernel_cases();
    test_arrival_simulation();
    test_toggle_and_dispatch();
    test_lowering_default_off();
    if (fails) {
        std::printf("test_ds41_router_136_ultra: FAIL (%d)\n", fails);
        return 1;
    }
    std::puts("test_ds41_router_136_ultra: PASS");
    return 0;
}
