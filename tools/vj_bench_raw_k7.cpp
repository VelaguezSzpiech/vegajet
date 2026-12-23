// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only: run under the rig queue on one leased card. No peer access.
#include "tools/vj_bench_raw_common.hpp"
#include "ops/kernels/vj_ds41_k7_v3.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include <array>
#include <random>

namespace {
using namespace vjrawbench;
using namespace vjds41k7v3;
constexpr unsigned dim = 5120, inter = 768, experts = 6;
constexpr unsigned qgu = (dim / 32) * 14, wgu = (dim / 32) * 18;
constexpr unsigned qdn = (inter / 32) * 14, wdn = (inter / 32) * 18;
constexpr unsigned gu_plane = experts * inter * qgu, gu_shared = inter * wgu;
constexpr unsigned dn_plane = experts * dim * qdn, dn_shared = dim * wdn;
constexpr unsigned layer_bytes = 2 * (gu_plane + gu_shared) + dn_plane + dn_shared;
constexpr unsigned codes = 7 * inter, meta = codes / 8, act_bytes = codes + 2 * meta;

void image(std::vector<uint8_t>& v, unsigned off, unsigned rows, unsigned blocks, bool w4, std::mt19937& rng) {
    const unsigned code_bytes = blocks * (w4 ? 16u : 12u), stride = code_bytes + 2 * blocks;
    for (unsigned r = 0; r < rows; ++r) {
        auto* p = v.data() + off + r * stride;
        for (unsigned j = 0; j < code_bytes; j += 4) {
            const uint32_t bits = rng();
            std::memcpy(p + j, &bits, sizeof bits);
        }
        for (unsigned j = 0; j < blocks; ++j) {
            const uint16_t half = !w4 && (j & 1u) ? 0x4300u : uint16_t(0x1c00u + rng() % 256u);
            std::memcpy(p + code_bytes + j * 2, &half, sizeof half);
        }
    }
}
}

int main(int argc, char** argv) try {
    if (argc != 2) { std::fprintf(stderr, "usage: vj_bench_raw_k7 HSACO_DIR\n"); return 2; }
    check(hipSetDevice(0));
    const char* bench = "vj_ds41_k7_compute_bench.hsaco";
    const char* env = std::getenv("VJ_DS41_RAW_650GBS");
    const bool raw = env && !std::strcmp(env, "1");
    Kernel gu0(argv[1], "vj_ds41_k7_moe.hsaco", "vj_ds41_k7_gu_fused");
    Kernel gu1(argv[1], raw ? kRawObject : kV2Object, raw ? kRawGuSymbol : kGuV2Symbol);
    Kernel dn0(argv[1], bench, kDownComputeSymbol);
    Kernel dn1(argv[1], raw ? kRawObject : bench, raw ? kRawComputeSymbol : kDownV2ComputeSymbol);
    Buffer weights(size_t(layers) * layer_bytes), x(layers * dim * 4), ids(experts * 4), route(experts * 4);
    Buffer act0(layers * act_bytes), act1(layers * act_bytes), y0(layers * dim * 4), y1(layers * dim * 4), status(4);
    std::mt19937 rng(408);
    std::vector<uint8_t> v(layer_bytes);
    for (unsigned l = 0; l < layers; ++l) {
        image(v, 0, experts * inter, dim / 32, false, rng);
        image(v, gu_plane, experts * inter, dim / 32, false, rng);
        image(v, 2 * gu_plane, 2 * inter, dim / 32, true, rng);
        image(v, 2 * (gu_plane + gu_shared), experts * dim, inter / 32, false, rng);
        image(v, 2 * (gu_plane + gu_shared) + dn_plane, dim, inter / 32, true, rng);
        weights.upload(v, size_t(l) * layer_bytes);
    }
    std::vector<float> f(layers * dim);
    for (auto& a : f) a = (int(rng() % 2048) - 1024) * (1.f / 2048.f);
    x.upload(f);
    ids.upload(std::vector<int32_t>{0,1,2,3,4,5});
    route.upload(std::vector<float>{0.21f,0.19f,0.17f,0.16f,0.14f,0.13f});
    status.fill(0);
    act0.fill(0x36); act1.fill(0x53); y0.fill(0x36); y1.fill(0x53);
    auto gu = [&](bool v2, unsigned l) {
        vjds41spec::K7GuFusedArgs a{};
        a.gate_img = weights + uint64_t(l) * layer_bytes;
        a.up_img = a.gate_img + gu_plane; a.expert_stride = inter * qgu;
        a.sh_gate_img = a.up_img + gu_plane; a.sh_up_img = a.sh_gate_img + gu_shared;
        a.x = x + uint64_t(l) * dim * 4; a.idx = ids;
        a.eaq = (v2 ? act1 : act0) + uint64_t(l) * act_bytes; a.eas = a.eaq + codes; a.easum = a.eas + meta;
        a.dim = dim; a.inter = inter; a.q3_stride = qgu; a.w4_stride = wgu;
        a.experts = experts; a.swiglu_limit = 10.0f; a.status = status;
        (v2 ? gu1 : gu0).launch(a, 7 * inter / 32, 512);
    };
    auto down = [&](bool v2, unsigned l) {
        vjds41spec::K7DownArgs a{};
        a.down_img = weights + uint64_t(l) * layer_bytes + 2 * (gu_plane + gu_shared);
        a.sh_down_img = a.down_img + dn_plane; a.expert_stride = dim * qdn;
        a.eaq = act0 + uint64_t(l) * act_bytes; a.eas = a.eaq + codes; a.easum = a.eas + meta;
        a.idx = ids; a.w = route; a.status = status;
        a.inter = inter; a.q3_stride = qdn; a.w4_stride = wdn; a.experts = experts;
        a.ar.rows = dim; a.ar.tile_rows = v2 ? v2_tile_rows(dim) : 88;
        a.ar.out = (v2 ? y1 : y0) + uint64_t(l) * dim * 4;
        const unsigned tiles = (dim + a.ar.tile_rows - 1) / a.ar.tile_rows;
        (v2 ? dn1 : dn0).launch(a, tiles * (raw && v2 ? 3 : 1), v2 ? 512 : 1024);
    };
    for (unsigned l = 0; l < layers; ++l) { gu(false,l); gu(true,l); down(false,l); down(true,l); }
    exact(act0, act1, "GU Q8 codes/scales/sums");
    exact(y0, y1, "compute-only down FP32");
    status_ok(status);
    const double g0 = time([&](unsigned l) { gu(false,l); }, 0.45);
    const double g1 = time([&](unsigned l) { gu(true,l); }, 0.45);
    const double d0 = time([&](unsigned l) { down(false,l); }, 0.45);
    const double d1 = time([&](unsigned l) { down(true,l); }, 0.45);
    status_ok(status);
    result("GU", g0, g1); result("down compute (no BAR0/HC)", d0, d1);
    const double gu_mb = 2.0 * (gu_plane + gu_shared) * layers / 1e6;
    const double dn_mb = double(dn_plane + dn_shared) * layers / 1e6;
    std::printf("%s GU %.1f -> %.1f GB/s (%.3fx), down %.1f -> %.1f GB/s (%.3fx), combined %.3fx\n",
                raw ? "raw" : "v2", gu_mb/g0, gu_mb/g1, g0/g1, dn_mb/d0, dn_mb/d1, d0/d1, (g0+d0)/(g1+d1));
    return 0;
} catch (const std::exception& e) { std::fprintf(stderr, "%s\n", e.what()); return 1; }
