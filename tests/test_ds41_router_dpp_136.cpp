// SPDX-License-Identifier: AGPL-3.0-only
// Offline parity + dispatch gate for the opt-in 136-expert Wave64 DPP Top-6 router
// (vj_ds41_router_top6_136_kernel, VJ_DS41_ROUTER_DPP_136=1).
//
// Covers:
//   * CPU replay of the exact device schedule for 136 experts / top-6: bit-exact Top-6
//     expert ids and weights (max_abs_err <= 1e-6) against the vj_router_sqrtsf_topp_r3k6
//     reference math across 200 random + adversarial tie-breaking vectors;
//   * per-token row stride (n_tokens > 1) on contiguous [tokens][136] logits;
//   * default-off dispatch invariance: VJ_DS41_ROUTER_DPP_136 unset / 0 / off / false / no
//     leaves router_dpp_supported and pack_router byte-compatible with the existing shapes,
//     while =1 emits the 136-expert DPP symbol with the exact 48-byte DPP ABI and refuses
//     top-p, max_experts caps, bad strides and undersized values.
#define VJ_DS41_ROUTER_CPU_EMU
#include "ops/kernels/vj_ds41_router_dpp.hip"

#include "core/vm_ds41_dispatch.hpp"
#include "ops/kernels/vj_router_math.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace vegajet;

static int fails = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d  %s\n", __FILE__, __LINE__, #c); ++fails; } } while (0)

namespace {

constexpr uint32_t kRows = 136u;
constexpr uint32_t kTopK = 6u;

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

template <typename T>
T at(const vmling::Dispatch& d, size_t off) {
    T v;
    std::memcpy(&v, d.args.data() + off, sizeof v);
    return v;
}

void compare_vector(const float* logits, const float* bias, float gate_temp, float route_scale, const char* label) {
    int32_t got_ids[kTopK] = {}, ref_ids[kTopK] = {};
    float got_w[kTopK] = {}, ref_w[kTopK] = {};
    CHECK(vj_ds41_router_dpp_cpu_run(static_cast<int>(kRows), static_cast<int>(kTopK), logits, bias, 1,
                                     static_cast<int>(kTopK), gate_temp, route_scale, got_ids, got_w) == 0);
    const int ke = vj_router_wave_host<3, 6>(logits, bias, static_cast<int>(kRows), static_cast<int>(kTopK),
                                             gate_temp, route_scale, 0.0f, 1, 0, ref_ids, ref_w);
    CHECK(ke == static_cast<int>(kTopK));
    bool ids_ok = true;
    float max_abs = 0.0f;
    for (uint32_t j = 0; j < kTopK; ++j) {
        if (got_ids[j] != ref_ids[j]) ids_ok = false;
        const float d = std::fabs(got_w[j] - ref_w[j]);
        if (d > max_abs) max_abs = d;
    }
    if (!ids_ok || max_abs > 1e-6f) {
        std::printf("FAIL vector %s: ids_ok=%d max_abs=%.3e\n", label, int(ids_ok), max_abs);
        for (uint32_t j = 0; j < kTopK; ++j)
            std::printf("  rank %u got id=%d w=%a ref id=%d w=%a\n", j, got_ids[j], got_w[j], ref_ids[j], ref_w[j]);
        ++fails;
    }
}

void test_vectors() {
    Rng rng(0x1360236u);
    std::vector<float> lg(kRows), bias(kRows);
    for (int c = 0; c < 200; ++c) {
        for (uint32_t i = 0; i < kRows; ++i) {
            lg[i] = rng.uniform(-4.0f, 4.0f);
            bias[i] = rng.uniform(-0.25f, 0.25f);
        }
        compare_vector(lg.data(), bias.data(), (c & 1) ? 0.875f : 1.0f, 1.5f, "random");
    }
    // Adversarial / near-tie patterns.
    for (int pat = 0; pat < 16; ++pat) {
        for (uint32_t i = 0; i < kRows; ++i) {
            switch (pat) {
                case 0:  // all equal: lowest expert ids must win
                    lg[i] = 0.0f; bias[i] = 0.0f; break;
                case 1:  // equal logits, repeated equal biases
                    lg[i] = 0.0f; bias[i] = (i % 3 == 0) ? 0.5f : 0.0f; break;
                case 2:  // best experts in the partial third band (lanes 0..7)
                    lg[i] = (i >= 128 && i < 134) ? 10.0f : 0.0f; bias[i] = 0.0f; break;
                case 3:  // near ties at 1-ulp separation
                    lg[i] = static_cast<float>((i % 2) ? 1.0f : std::nextafter(1.0f, 2.0f)); bias[i] = 0.0f; break;
                case 4:  // exact duplicate blocks
                    lg[i] = static_cast<float>((i / 4) % 7) * 0.125f;
                    bias[i] = ((i / 4) % 7 == 3) ? 1.0f : 0.0f; break;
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
                case 11:  // -0 / +0 canonicalisation tie
                    lg[i] = (i & 1) ? -0.0f : 0.0f; bias[i] = 0.0f; break;
                case 12:  // all -inf after six finite entries
                    lg[i] = (i < 6) ? -INFINITY : 0.0f; bias[i] = (i < 6) ? 0.0f : -INFINITY; break;
                case 13:  // best entries split across the 64-expert bands
                    lg[i] = (i == 0 || i == 63 || i == 64 || i == 127 || i == 128 || i == 135) ? 8.0f : -2.0f;
                    bias[i] = 0.0f; break;
                case 14:  // near-tie pairs with tiny bias jitter
                    lg[i] = (i < 12) ? 2.0f + (i & 1) * 0.00000095367431640625f : rng.uniform(-3.0f, 1.0f);
                    bias[i] = (i < 12) ? ((i % 3) * 0.000000476837158203125f) : rng.uniform(-0.01f, 0.01f);
                    break;
                default:  // pipeline of descending ties in the partial band 128..135
                    lg[i] = (i >= 128) ? static_cast<float>(8 - (i - 128)) * 0.375f : rng.uniform(-4.0f, -3.0f);
                    bias[i] = 0.0f;
                    break;
            }
        }
        compare_vector(lg.data(), bias.data(), (pat & 1) ? 0.875f : 1.0f, 1.5f, "adversarial");
    }
    std::puts("vectors: 200 random + 16 adversarial patterns, ids bit-exact, weights max_abs_err <= 1e-6 vs r3k6 reference");
}

void test_multi_token_stride() {
    Rng rng(0xBEEF136u);
    constexpr int ntok = 3;
    std::vector<float> lg(ntok * kRows), bias(kRows);
    for (float& v : bias) v = rng.uniform(-0.2f, 0.2f);
    for (float& v : lg) v = rng.uniform(-3.0f, 3.0f);
    std::vector<int32_t> got_ids(ntok * kTopK), ref_ids(ntok * kTopK);
    std::vector<float> got_w(ntok * kTopK), ref_w(ntok * kTopK);
    CHECK(vj_ds41_router_dpp_cpu_run(static_cast<int>(kRows), static_cast<int>(kTopK), lg.data(), bias.data(), ntok,
                                     static_cast<int>(kTopK), 1.0f, 1.5f, got_ids.data(), got_w.data()) == 0);
    for (int t = 0; t < ntok; ++t) {
        vj_router_wave_host<3, 6>(lg.data() + t * kRows, bias.data(), static_cast<int>(kRows),
                                  static_cast<int>(kTopK), 1.0f, 1.5f, 0.0f, 1, 0,
                                  ref_ids.data() + t * kTopK, ref_w.data() + t * kTopK);
        for (uint32_t j = 0; j < kTopK; ++j) {
            CHECK(got_ids[t * kTopK + j] == ref_ids[t * kTopK + j]);
            CHECK(std::fabs(got_w[t * kTopK + j] - ref_w[t * kTopK + j]) <= 1e-6f);
        }
    }
    std::puts("multi-token: 3 contiguous [136] rows match per-token reference");
}

void test_dispatch_default_off_and_opt_in() {
    std::string why;
    ::unsetenv("VJ_DS41_ROUTER_DPP_136");

    // Default off: existing DPP shapes supported; 136 is not (100% untouched).
    CHECK(vmds41::router_dpp_supported(384, 6));
    CHECK(vmds41::router_dpp_supported(128, 3));
    CHECK(!vmds41::router_dpp_supported(136, 6));
    CHECK(!vmds41::router_dpp_supported(256, 6));
    CHECK(!vmds41::router_dpp_supported(384, 3));
    CHECK(!vmds41::router_dpp_supported(128, 6));

    vmds41::RouterIn in;
    in.logits = 0x1000; in.bias = 0x2000; in.ids = 0x3000; in.weights = 0x4000;
    in.n_experts = 136; in.top_k = 6; in.top_p = 0.0f; in.max_experts = 0;
    in.logits_bytes = kRows * 4; in.ids_bytes = kTopK * 4; in.weights_bytes = kTopK * 4;
    in.route_scale = 1.5f; in.gate_temp = 1.0f; in.dpp = true;
    vmling::Dispatch d;
    // Also cover a 384-float configured-capacity logits value (Recipe D ZERO_VM): default off still
    // rejects 136 for DPP (the general router remains the fallback).
    for (uint64_t bytes : {uint64_t(kRows) * 4u, uint64_t(384u) * 4u}) {
        in.logits_bytes = bytes;
        CHECK(!vmds41::pack_router(in, &d, &why));
        CHECK(why.find("384") != std::string::npos);
    }
    in.logits_bytes = kRows * 4;

    for (const char* off : {"0", "off", "false", "no", ""}) {
        ::setenv("VJ_DS41_ROUTER_DPP_136", off, 1);
        CHECK(!vmds41::router_dpp_supported(136, 6));
        CHECK(!vmds41::pack_router(in, &d, &why));
    }
    // Existing 384/6 and 128/3 remain byte-compatible with the env off.
    for (const char* off : {"0", "off", "false", "no", ""}) {
        ::setenv("VJ_DS41_ROUTER_DPP_136", off, 1);
        vmds41::RouterIn r = in;
        r.n_experts = 384; r.logits_bytes = 384 * 4;
        CHECK(vmds41::router_dpp_supported(384, 6));
        CHECK(vmds41::pack_router(r, &d, &why));
        CHECK(d.symbol == "vj_ds41_router_top6_kernel" && d.object == "vj_ds41_router_dpp.hsaco");
        CHECK(d.kernarg_bytes == 48 && d.wg_x == 64 && d.grid_x == 64);
        CHECK(at<uint64_t>(d, 0) == 0x1000 && at<uint64_t>(d, 8) == 0x2000 &&
              at<uint64_t>(d, 16) == 0x3000 && at<uint64_t>(d, 24) == 0x4000);
        CHECK(at<int32_t>(d, 32) == 1 && at<int32_t>(d, 36) == 6 &&
              at<float>(d, 40) == 1.0f && at<float>(d, 44) == 1.5f);
        r.n_experts = 128; r.top_k = 3; r.logits_bytes = 128 * 4; r.ids_bytes = r.weights_bytes = 3 * 4;
        CHECK(vmds41::pack_router(r, &d, &why) && d.symbol == "vj_ds41_router_top3_kernel");
    }
    ::unsetenv("VJ_DS41_ROUTER_DPP_136");

    // Opt-in = 1: 136/6 emits the new symbol with the exact same 48-byte DPP ABI.
    for (const char* on : {"1", "on", "true", "yes"}) {
        ::setenv("VJ_DS41_ROUTER_DPP_136", on, 1);
        CHECK(vmds41::router_dpp_supported(136, 6));
        CHECK(!vmds41::router_dpp_supported(384, 3));
        in.n_tokens = 1; in.slot_stride = 0; in.top_p = 0.0f; in.max_experts = 0;
        in.logits_bytes = kRows * 4; in.ids_bytes = kTopK * 4; in.weights_bytes = kTopK * 4;
        CHECK(vmds41::pack_router(in, &d, &why));
        CHECK(d.symbol == "vj_ds41_router_top6_136_kernel");
        CHECK(d.object == "vj_ds41_router_dpp.hsaco" && d.wg_x == 64 && d.grid_x == 64 && d.grid_y == 1);
        CHECK(d.kernarg_bytes == 48 && d.args.size() == 48);
        CHECK(at<uint64_t>(d, 0) == 0x1000 && at<uint64_t>(d, 8) == 0x2000 &&
              at<uint64_t>(d, 16) == 0x3000 && at<uint64_t>(d, 24) == 0x4000);
        CHECK(at<int32_t>(d, 32) == 1 && at<int32_t>(d, 36) == 6 &&
              at<float>(d, 40) == 1.0f && at<float>(d, 44) == 1.5f);
        CHECK(vmds41::router_workgroups(d.symbol, 13) == 13);
    }
    ::setenv("VJ_DS41_ROUTER_DPP_136", "1", 1);

    // Multi-token and wider stride fields.
    in.n_tokens = 4; in.slot_stride = 8;
    in.logits_bytes = 4 * 384 * 4;  // configured-capacity row on Recipe D ZERO_VM
    in.ids_bytes = in.weights_bytes = 4 * 8 * 4;
    CHECK(vmds41::pack_router(in, &d, &why));
    CHECK(d.symbol == "vj_ds41_router_top6_136_kernel" && d.wg_x == 64 && d.grid_x == 4 * 64);
    CHECK(at<int32_t>(d, 32) == 4 && at<int32_t>(d, 36) == 8);

    // Refusals: nucleus top-p, any max_experts cap, bad shapes, unbound/undersized values.
    vmds41::RouterIn bad = in;
    bad.n_tokens = 1; bad.slot_stride = 0; bad.logits_bytes = kRows * 4; bad.ids_bytes = bad.weights_bytes = kTopK * 4;
    bad.top_p = 0.92f; bad.min_k = 4; bad.renorm_after_top_p = 1;
    CHECK(!vmds41::pack_router(bad, &d, &why));
    for (uint32_t cap : {1u, 4u, 5u, 6u, 7u}) {
        bad = in;
        bad.n_tokens = 1; bad.slot_stride = 0; bad.logits_bytes = kRows * 4; bad.ids_bytes = bad.weights_bytes = kTopK * 4;
        bad.max_experts = cap;
        CHECK(!vmds41::pack_router(bad, &d, &why));
    }
    bad = in; bad.n_tokens = 1; bad.slot_stride = 0; bad.logits_bytes = kRows * 4; bad.ids_bytes = bad.weights_bytes = kTopK * 4;
    bad.top_k = 5;
    CHECK(!vmds41::pack_router(bad, &d, &why));
    bad = in; bad.n_tokens = 1; bad.slot_stride = 0; bad.logits_bytes = kRows * 4; bad.ids_bytes = bad.weights_bytes = kTopK * 4;
    bad.n_experts = 135;
    CHECK(!vmds41::pack_router(bad, &d, &why));
    bad = in; bad.n_tokens = 1; bad.slot_stride = 0; bad.logits_bytes = kRows * 4; bad.ids_bytes = bad.weights_bytes = kTopK * 4;
    bad.slot_stride = 5;
    CHECK(!vmds41::pack_router(bad, &d, &why));
    bad = in; bad.n_tokens = 1; bad.slot_stride = 0; bad.logits_bytes = kRows * 4 - 4;
    bad.ids_bytes = bad.weights_bytes = kTopK * 4;
    CHECK(!vmds41::pack_router(bad, &d, &why));
    bad = in; bad.n_tokens = 1; bad.slot_stride = 0; bad.logits_bytes = kRows * 4; bad.ids_bytes = kTopK * 4 - 4;
    bad.weights_bytes = kTopK * 4;
    CHECK(!vmds41::pack_router(bad, &d, &why));
    bad = in; bad.n_tokens = 1; bad.slot_stride = 0; bad.logits_bytes = kRows * 4; bad.ids_bytes = bad.weights_bytes = kTopK * 4;
    bad.bias = 0;
    CHECK(!vmds41::pack_router(bad, &d, &why));
    bad = in; bad.n_tokens = 1; bad.slot_stride = 0; bad.logits_bytes = kRows * 4; bad.ids_bytes = bad.weights_bytes = kTopK * 4;
    bad.top_p = -1.0f;  // top_p <= 0 is accepted (tail-skip disabled)
    CHECK(vmds41::pack_router(bad, &d, &why));

    // Opt-in only adds 136/6; the existing shapes keep their original symbols and ABI.
    vmds41::RouterIn r = in;
    r.n_tokens = 1; r.slot_stride = 0; r.logits_bytes = 384 * 4; r.ids_bytes = r.weights_bytes = kTopK * 4;
    r.n_experts = 384; r.top_k = 6;
    CHECK(vmds41::pack_router(r, &d, &why) && d.symbol == "vj_ds41_router_top6_kernel");
    r.n_experts = 128; r.top_k = 3; r.logits_bytes = 128 * 4; r.ids_bytes = r.weights_bytes = 3 * 4;
    CHECK(vmds41::pack_router(r, &d, &why) && d.symbol == "vj_ds41_router_top3_kernel");

    ::unsetenv("VJ_DS41_ROUTER_DPP_136");
    std::puts("dispatch: default-off invariant (unset/0/off/false/no); opt-in 136/6 DPP ABI + fail-closed refusals");
}

}  // namespace

int main() {
    test_vectors();
    test_multi_token_stride();
    test_dispatch_default_off_and_opt_in();
    if (fails) {
        std::printf("test_ds41_router_dpp_136: FAIL (%d)\n", fails);
        return 1;
    }
    std::puts("test_ds41_router_dpp_136: PASS");
    return 0;
}
