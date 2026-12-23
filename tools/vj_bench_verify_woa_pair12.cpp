// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only, serialized Card-0 lease. Pass the gated HSACO directory.
// Time only WoA compute: four 125 ms ABBA windows, rounded up to whole sweeps.
#include "ops/kernels/vj_ds41_verify_gu_woa_v3.hpp"
#include "ops/kernels/vj_ds41_verify_woa_pair12.hpp"
#include "vj_bench_raw_common.hpp"
#include <random>

int main(int argc, char** argv) try {
    using namespace vjrawbench;
    namespace v3 = vjverify::v3;
    namespace p = vjverify::pair12;
    if (argc != 2) throw std::runtime_error("expected HSACO directory");
    check(hipSetDevice(0));
    Kernel base(argv[1], "vj_ds41_verify_woa_v3_m12.hsaco", vjburst::woa);
    Kernel pair(argv[1], p::kObject, p::kSymbol);
    constexpr unsigned groups = 3, rows = 1024, dg = 4096, m = 12, images = 8;
    constexpr unsigned blocks = groups * rows * (dg / 32), weight_bytes = blocks * 18;
    constexpr unsigned out_bytes = m * groups * rows * sizeof(float);
    constexpr unsigned nx = groups * m * (dg / 32);
    Buffer w(images * weight_bytes), x(images * nx * sizeof(v3::Q8Block)), o(m * groups * dg * 2);
    Buffer a(layers * out_bytes), b(layers * out_bytes);
    std::vector<uint16_t> weights(weight_bytes / 2);
    std::vector<v3::Q8Block> q(nx);
    std::mt19937 rng(906);
    for (unsigned j = 0; j < images; ++j) {
        for (unsigned i = 0; i < weights.size(); ++i)
            weights[i] = uint16_t(i < blocks * 8 ? rng() : 0x2000 + rng() % 4096);
        for (auto& v : q) {
            v.scale = float(rng() % 1000) * 1.e-5f;
            v.sum = 0;
            for (auto& c : v.q) { c = uint8_t(rng() % 255 - 127); v.sum += 8 * int8_t(c); }
        }
        w.upload(weights, j * weight_bytes);
        x.upload(q, j * nx * sizeof(v3::Q8Block));
    }
    auto run = [&](bool use_pair, unsigned l) {
        const unsigned j = l % images;
        v3::WoAArgs args{{o, w + j * weight_bytes, (use_pair ? b : a) + l * out_bytes, m, rows,
                          dg, groups * dg, groups * rows, 2}, x + j * nx * sizeof(v3::Q8Block)};
        size_t bytes = sizeof(args);
        void* extra[] = {HIP_LAUNCH_PARAM_BUFFER_POINTER, &args, HIP_LAUNCH_PARAM_BUFFER_SIZE, &bytes, HIP_LAUNCH_PARAM_END};
        const unsigned wg = use_pair ? p::kThreads : v3::kThreads;
        const unsigned gx = rows / (use_pair ? p::kRows : v3::kWoARowsPerWG);
        check(hipModuleLaunchKernel((use_pair ? pair : base).fn, gx, groups, 1, wg, 1, 1, 0, nullptr, nullptr, extra));
    };
    a.fill(0x55);
    b.fill(0xaa);
    for (unsigned l = 0; l < layers; ++l) { run(false, l); run(true, l); }
    exact(a, b, "warm-up");
    double ms[2]{};
    for (bool arm : {false, true, true, false})
        ms[arm] += vjrawbench::time([&](unsigned l) { run(arm, l); }, 0.125) / 2;
    exact(a, b, "timed");
    result("WoA v3_m12 -> pair12", ms[0], ms[1]);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
