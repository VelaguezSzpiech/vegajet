// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only: run under the rig queue on the leased card, masked as HIP device 0.
#include "vj_bench_raw_common_w40a.hpp"
#include "ops/kernels/vj_ds41_router_super.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include "ops/kernels/vj_router_r3k6.h"
#include <cstring>
#include <random>

namespace {
using namespace vjrawbench;
using namespace vjds41super;
struct Top6 {
    uint64_t logits, bias, ids, weights, k_eff;
    int32_t tokens, experts, top_k, stride;
    float temp, scale, top_p;
    int32_t min_k, renorm;
};
static_assert(offsetof(Top6, renorm) == 72);
constexpr unsigned kWStride = kRows * kDim * sizeof(uint16_t);
constexpr unsigned kXStride = kDim * sizeof(float), kBStride = kRows * sizeof(float);
constexpr unsigned kO = 768, kIds = 576, kWeights = 608;
}

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: %s <hsaco-directory>\n", argv[0]); return 2; }
    using namespace vjrawbench;
    using namespace vjds41super;
    check(hipSetDevice(0));
    const std::string dir = std::string(argv[1]) + '/';
    Kernel logits(dir + "vj_ds41_router_gemv.hsaco", "vj_ds41_router_logits", 240, 256);
    Kernel r3k6(dir + "vj_router_r3k6.hsaco", vj_r3k6::kSymbol, 1, vj_r3k6::kThreads);
    Kernel super(dir + kObject, kSymbol, kGroups, kThreads);
    Buffer x(kLayers * kXStride), w(kLayers * kWStride), bias(kLayers * kBStride);
    Buffer out(kLayers * kO), control(64 * kLayers);
    std::mt19937 rng(614);
    const auto sample = [&] { return float(int32_t(rng() % 65536) - 32768) / 131072; };
    std::vector<uint16_t> bf(kLayers * kWStride / 2);
    std::vector<float> act(kLayers * kDim), b(kLayers * kRows);
    for (auto& i : bf) {
        const float f = sample();
        uint32_t bits;
        std::memcpy(&bits, &f, sizeof bits);
        i = uint16_t(bits >> 16);
    }
    for (auto& i : act) i = sample();
    for (auto& i : b) i = sample();
    x.upload(act.data(), kLayers * kXStride);
    w.upload(bf.data(), kLayers * kWStride);
    bias.upload(b.data(), kLayers * kBStride);
    const auto arm = [&](bool fused, int poison) {
        check(hipMemset(out.ptr, poison, kLayers * kO));
        check(hipMemset(control.ptr, 0, 64 * kLayers));
        return measure([&](unsigned) {
            for (unsigned l = 0; l < kLayers; ++l) {
                const uint64_t o = out + l * kO, c = control + l * 64;
                vjds41spec::RouterLogitsArgs g{x + l * kXStride, w + l * kWStride, o, c + 8, kDim, kRows, 1, 0};
                Args a{g.x, g.w, o, bias + l * kBStride, o + kIds, o + kWeights, c, 1.f, 1.5f};
                if (fused) super(a);
                else {
                    Top6 t{o, a.bias, a.ids, a.weights, c + 4, 1, kRows, kTopK, kTopK, a.gate_temp, a.route_scale, 0.f, 1, 0};
                    logits(g);
                    r3k6(t, offsetof(Top6, renorm) + sizeof(t.renorm));
                }
            }
        });
    };
    const double base_ms = arm(false, 0x55);
    const auto ref = out.download(kLayers * kO);
    const auto ref_control = control.download(64 * kLayers);
    const double test_ms = arm(true, 0xaa);
    const auto got = out.download(kLayers * kO);
    const auto test_control = control.download(64 * kLayers);
    unsigned id_flips = 0, logit_bytes = 0, weight_bytes = 0, bad_status = 0;
    for (unsigned l = 0; l < kLayers; ++l) {
        const unsigned o = l * kO;
        logit_bytes += std::memcmp(&ref[o], &got[o], kBStride) != 0;
        weight_bytes += std::memcmp(&ref[o + kWeights], &got[o + kWeights], 4 * kTopK) != 0;
        for (unsigned i = 0; i < kTopK; ++i)
            id_flips += std::memcmp(&ref[o + kIds + 4*i], &got[o + kIds + 4*i], 4) != 0;
        uint32_t ke, status, count;
        std::memcpy(&ke, &ref_control[64*l + 4], 4);
        std::memcpy(&status, &ref_control[64*l + 8], 4);
        std::memcpy(&count, &test_control[64*l], 4);
        bad_status += ke != kTopK || status != 0 || count != 0;
    }
    print("logits + r3k6", base_ms);
    print("router super", test_ms);
    std::printf("id_flips=%u logit_bit_mismatch_layers=%u weight_bit_mismatch_layers=%u bad_status_layers=%u\n",
                id_flips, logit_bytes, weight_bytes, bad_status);
    return id_flips || logit_bytes || weight_bytes || bad_status;
}
