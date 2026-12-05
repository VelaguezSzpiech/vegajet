// SPDX-License-Identifier: AGPL-3.0-only
// Compile-only GPU parity harness for the eight entry points of ops/kernels/vj_sub4_dot8.hip
// (vj_sub4_q{2,3}_gem{v,m} and their _xor twins).
//
// This is NOT a test: it opens /dev/kfd through the repo KFD runtime, so it is never registered with
// add_test() and it refuses to start unless VJ_ALLOW_GPU=1 is exported.
//
// Inputs mirror the CPU oracle in tests/test_sub4_dot8.cpp: the same LCG, the same weight draw
// (random_weights over [-0.75, 0.9]), the same int4 activation draw (next() % 16 - 8) and the same
// per-block32 activation scales drawn from [0.01, 0.2]. The reference is quant::gemv_vj_sub4 -- the
// integer dot plus the affine epilogue the kernel implements -- and the comparison uses the oracle's
// own tolerance, 2e-4 * (1 + |ref|).
//
// The _xor cases upload the swizzled code plane together with the expanded metadata plane (one word
// per 32 weights) that the xor kernels index with block ^ (row & 15); they are still compared against
// the plain packed tensor, because the swizzle moves blocks and never codes.
//
// The activation metadata plane is the float2 pair the kernel consumes per block32:
//   .x = scale[block]                       .y = scale[block] * sum(int4 act in block)
// which is what the file header documents as dequant = scale * (code - zero) folded into the epilogue.
#include "core/kfd_runtime.hpp"
#include "core/quant_repacker.hpp"
#include "ops/sub4_launch.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

using vegajet::quant::NativeFormat;
using vegajet::quant::PackedVjSub4;

constexpr uint32_t kRows = 9;    // 16-block XOR tiles: nb = 16, complete tile per row
constexpr uint32_t kCols = 512;  // the oracle's arithmetic geometry; cols % 512 == 0 for _xor
constexpr uint32_t kGroup = 64;
constexpr uint32_t kGemmM = 8;   // the kernel refuses M > 8; the gemm entries run the whole range
constexpr uint32_t kMaxM = kGemmM;
constexpr uint32_t kLanes = 64;  // wave64, __launch_bounds__(64)
constexpr double kRelTol = 2e-4; // tests/test_sub4_dot8.cpp: gemv_vj_sub4 integer core tolerance

// Byte-identical to the oracle's generator: no clock, no device entropy, so a failure reproduces.
struct Lcg {
    uint64_t s;
    explicit Lcg(uint64_t seed) : s(seed) {}
    uint32_t next() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return static_cast<uint32_t>(s >> 33);
    }
    float uniform(float lo, float hi) { return lo + (hi - lo) * float(next() & 0xFFFFFF) / float(0xFFFFFF); }
};

std::vector<float> random_weights(uint32_t rows, uint32_t cols, uint64_t seed) {
    Lcg g(seed);
    std::vector<float> w(size_t(rows) * cols);
    for (auto& v : w) v = g.uniform(-0.75f, 0.9f);
    return w;
}

struct Case {
    const char* kernel;
    NativeFormat format;
    bool xor_layout;
    uint32_t M;
};

const Case kCases[] = {
    {"vj_sub4_q2_gemv", NativeFormat::VJ_Q2_DOT8, false, 1},
    {"vj_sub4_q3_gemv", NativeFormat::VJ_Q3_DOT8, false, 1},
    {"vj_sub4_q2_gemm", NativeFormat::VJ_Q2_DOT8, false, kGemmM},
    {"vj_sub4_q3_gemm", NativeFormat::VJ_Q3_DOT8, false, kGemmM},
    {"vj_sub4_q2_gemv_xor", NativeFormat::VJ_Q2_DOT8, true, 1},
    {"vj_sub4_q3_gemv_xor", NativeFormat::VJ_Q3_DOT8, true, 1},
    {"vj_sub4_q2_gemm_xor", NativeFormat::VJ_Q2_DOT8, true, kGemmM},
    {"vj_sub4_q3_gemm_xor", NativeFormat::VJ_Q3_DOT8, true, kGemmM},
};

struct Formats {
    NativeFormat format = NativeFormat::VJ_Q2_DOT8;
    PackedVjSub4 plain;     // cpu oracle layout: dm is [rows, cols/group]
    PackedVjSub4 swizzled;  // xor layout: blocks permuted, dm expanded to [rows, cols/32]
};

int run() {
    static_assert(sizeof(vegajet::sub4::Kernarg) == 56, "kernarg ABI is pinned by ops/sub4_launch.hpp");

    std::vector<Formats> formats;
    formats.reserve(2);
    for (NativeFormat f : {NativeFormat::VJ_Q2_DOT8, NativeFormat::VJ_Q3_DOT8}) {
        const uint32_t tag = (f == NativeFormat::VJ_Q2_DOT8) ? 0u : 1u;
        const std::vector<float> w = random_weights(kRows, kCols, 0xA11CE000u + kGroup + tag);
        Formats entry;
        entry.format = f;
        entry.plain = vegajet::quant::pack_f32_to_vj_sub4(w.data(), kRows, kCols, f, kGroup);
        entry.swizzled = vegajet::quant::repack_tcc_xor(entry.plain);
        formats.push_back(std::move(entry));
    }

    // Activations: one draw of each plane, exactly as the oracle draws them (codes first, then scales).
    Lcg g(0xD07000u + kGroup);
    std::vector<int8_t> xa(size_t(kMaxM) * kCols);
    std::vector<float> sc(size_t(kMaxM) * kCols / 32);
    for (auto& v : xa) v = int8_t(int(g.next() % 16) - 8);
    for (auto& v : sc) v = g.uniform(0.01f, 0.2f);

    // Packed int4 activation plane: two codes per byte, low nibble first, exactly what the kernel loads.
    std::vector<uint32_t> xp((size_t(kMaxM) * kCols) / 8, 0u);
    for (size_t i = 0; i < xa.size(); ++i)
        xp[i / 8] |= uint32_t(uint8_t(xa[i]) & 0x0Fu) << (4 * (i % 8));

    // Affine epilogue plane, float2 per block32: { scale, scale * sum(act) }.
    std::vector<float> ds(size_t(kMaxM) * kCols / 16, 0.0f);
    for (uint32_t m = 0; m < kMaxM; ++m)
        for (uint32_t b = 0; b < kCols / 32; ++b) {
            int sum = 0;
            for (uint32_t j = 0; j < 32; ++j) sum += int(xa[size_t(m) * kCols + size_t(b) * 32 + j]);
            const size_t at = (size_t(m) * (kCols / 32) + b) * 2;
            ds[at + 0] = sc[size_t(m) * (kCols / 32) + b];
            ds[at + 1] = sc[size_t(m) * (kCols / 32) + b] * float(sum);
        }

    vegajet::kfd::Runtime rt;
    std::string err;
    if (!rt.init(0.5, 16, &err)) throw std::runtime_error("kfd init: " + err);
    const std::string dir = vegajet::kfd::resolve_hsaco_dir();
    // upload_to_vram / download_from_vram dispatch kfd_memcpy_u32 from the base code object
    if (!rt.load_hsaco(0, dir + "/vj_kfd_base.hsaco", &err))
        throw std::runtime_error("load_hsaco " + dir + "/vj_kfd_base.hsaco: " + err);
    if (!rt.load_hsaco(0, dir + "/vj_sub4_dot8.hsaco", &err))
        throw std::runtime_error("load_hsaco " + dir + "/vj_sub4_dot8.hsaco: " + err);

    auto& arena = rt.vram_arena(0);
    auto upload = [&](const void* data, size_t bytes) -> uint64_t {
        const uint64_t va = arena.alloc(bytes, 256);
        if (va == 0) throw std::runtime_error("vram_arena alloc failed");
        if (!rt.upload_to_vram(0, va, data, bytes)) throw std::runtime_error("upload_to_vram failed");
        return va;
    };

    const uint64_t xv = upload(xp.data(), xp.size() * sizeof(uint32_t));
    const uint64_t dv = upload(ds.data(), ds.size() * sizeof(float));
    const size_t out_bytes = size_t(kMaxM) * kRows * sizeof(float);
    std::vector<float> output(size_t(kMaxM) * kRows, 0.0f);
    const uint64_t yv = upload(output.data(), out_bytes);

    std::vector<float> ref(size_t(kMaxM) * kRows, 0.0f);
    int failures = 0;

    for (const Case& c : kCases) {
        const Formats* entry = nullptr;
        for (const Formats& f : formats)
            if (f.format == c.format) entry = &f;
        if (entry == nullptr) throw std::runtime_error("no packed tensor for this format");

        const PackedVjSub4& layout = c.xor_layout ? entry->swizzled : entry->plain;
        std::fill(ref.begin(), ref.end(), 0.0f);  // rows >= c.M must not keep the previous case's results
        vegajet::quant::gemv_vj_sub4(entry->plain, xa.data(), sc.data(), ref.data(), c.M);

        const vegajet::kfd::LoadedKernel* kernel = rt.get_kernel(0, c.kernel);
        if (kernel == nullptr) {
            std::printf("FAIL %-20s M=%u  kernel symbol missing from vj_sub4_dot8.hsaco\n", c.kernel, c.M);
            ++failures;
            continue;
        }

        const uint64_t wv = upload(layout.qs.data(), layout.qs.size() * sizeof(uint32_t));
        const uint64_t mv = upload(layout.dm.data(), layout.dm.size() * sizeof(uint32_t));
        std::vector<float> zeros(size_t(kMaxM) * kRows, 0.0f);
        if (!rt.upload_to_vram(0, yv, zeros.data(), out_bytes)) throw std::runtime_error("output clear failed");

        const vegajet::sub4::Kernarg a{wv, mv, xv, dv, yv, kRows, kCols, kGroup, c.M};
        // AQL grid sizes count work-items: kRows workgroups of kLanes along x, M along y
        if (!rt.enqueue_kernel(0, *kernel, kRows * kLanes, c.M, 1, kLanes, 1, 1, &a, sizeof(a)))
            throw std::runtime_error(std::string("enqueue_kernel ") + c.kernel);
        if (!rt.submit_batch(0)) throw std::runtime_error(std::string("submit_batch ") + c.kernel);
        if (!rt.wait_idle(0)) throw std::runtime_error(std::string("wait_idle ") + c.kernel);
        if (!rt.download_from_vram(0, output.data(), yv, out_bytes))
            throw std::runtime_error(std::string("download_from_vram ") + c.kernel);

        uint32_t mismatches = 0, nonfinite = 0, exact = 0;
        double max_abs = 0.0, max_rel = 0.0;
        size_t first = 0;
        const size_t compared = size_t(c.M) * kRows;  // only the rows this case computes
        for (size_t i = 0; i < compared; ++i) {
            const double got = double(output[i]), want = double(ref[i]);
            if (!std::isfinite(got)) { ++nonfinite; continue; }
            const double abs_err = std::fabs(got - want);
            const double rel_err = abs_err / (1.0 + std::fabs(want));
            if (abs_err == 0.0) ++exact;
            if (rel_err > max_rel) { max_rel = rel_err; max_abs = abs_err; }
            if (!(rel_err <= kRelTol)) { if (mismatches++ == 0) first = i; }
        }

        if (mismatches == 0 && nonfinite == 0) {
            std::printf("PASS %-20s M=%u rows=%u cols=%u bit_exact=%zu/%zu max_abs=%.3e max_rel=%.3e\n",
                        c.kernel, c.M, kRows, kCols, size_t(exact), compared, max_abs, max_rel);
        } else {
            const uint32_t m = uint32_t(first / kRows), r = uint32_t(first % kRows);
            std::printf("FAIL %-20s M=%u mismatches=%u/%zu nonfinite=%u first=[m=%u r=%u] "
                        "got=%.9g ref=%.9g max_abs=%.3e max_rel=%.3e\n",
                        c.kernel, c.M, mismatches, compared, nonfinite, m, r,
                        first < output.size() ? double(output[first]) : 0.0, double(ref[first]),
                        max_abs, max_rel);
            ++failures;
        }
    }

    if (failures != 0) {
        std::printf("vj_sub4_parity: %d of %zu kernels disagree with the CPU oracle\n",
                    failures, sizeof(kCases) / sizeof(kCases[0]));
        return 1;
    }
    std::printf("vj_sub4_parity: all %zu kernels match the CPU oracle (rel tol %.0e)\n",
                sizeof(kCases) / sizeof(kCases[0]), kRelTol);
    return 0;
}

}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    const char* allow = std::getenv("VJ_ALLOW_GPU");
    if (allow == nullptr || std::string(allow) != "1") {
        std::fprintf(stderr,
                     "vj_sub4_parity: refusing to run. This harness opens /dev/kfd; export VJ_ALLOW_GPU=1 "
                     "(and VEGAJET_HSACO_DIR) to run it deliberately on a free gfx906 card.\n");
        return 2;
    }
    if (!vegajet::kfd::Device::compiled_with_gpu()) {
        std::fprintf(stderr, "vj_sub4_parity: this build carries no /dev/kfd runtime (VEGAJET_CPU_ONLY).\n");
        return 2;
    }
    try {
        return run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "vj_sub4_parity: %s\n", e.what());
        return 1;
    }
}
