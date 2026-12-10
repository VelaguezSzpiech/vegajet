// SPDX-License-Identifier: AGPL-3.0-only
#include "tests/bench_op_common.hpp"
#include <array>
#include <limits>

namespace {
using namespace vjbench;
using vegajet::kfd::Device;

struct Shape { uint32_t n, k; unsigned distribution; bool hidden; };
struct Args { uint64_t weights, scales, input, input_scales, output; uint32_t n, k; };
static_assert(sizeof(Args) == 48);

// Generate exactly representable packed weights directly. The oracle uses the
// original logical signed/affine coefficients, not the device's bit unpacker.
void run_shape(Device& dev, const vegajet::kfd::LoadedKernel& kernel, Shape s, unsigned bits,
               const char* format, double peak, Summary& summary) {
    const bool affine = bits < 4;
    const uint32_t group = affine ? 64 : 32;
    const int zero = affine ? (1 << (bits - 1)) - 1 : (1 << (bits - 1));
    const size_t count = size_t(s.n) * s.k;
    std::vector<uint32_t> weights(count * bits / 32), dm(affine ? count / group : 0);
    std::vector<uint16_t> scales(affine ? 0 : count / group);
    std::vector<int8_t> logical(count);
    std::vector<float> gain(count / group);
    const std::array<float, 3> gains{0.00390625f, 0.125f, 16.0f};
    const std::array<uint16_t, 3> half_gains{0x1c00, 0x3000, 0x4c00};
    for (uint32_t r = 0; r < s.n; ++r) {
        const uint32_t row = s.distribution == 1 ? 0 : r;
        for (uint32_t c = 0; c < s.k; ++c) {
            const size_t i = size_t(r) * s.k + c;
            const unsigned exponent = s.distribution == 2 ? 0 : (row + c / group) % gains.size();
            if (!(c % group)) {
                gain[i / group] = gains[exponent];
                if (affine) dm[i / group] = half_gains[exponent] | (uint32_t(zero == 1 ? 0x3c00 : 0x4200) << 16);
                else scales[i / group] = half_gains[exponent];
            }
            const unsigned q = s.distribution == 2 ? zero + (c == 0) :
                ((row * 211u + (c ^ (c >> 5)) * 29u + (row ^ (c >> 6)) * 17u) & ((1u << bits) - 1));
            logical[i] = static_cast<int8_t>(int(q) - zero);
            if (affine) {
                const unsigned lane = c % 32, shift = 4 * ((lane % 16) / 2);
                const size_t b = (i / 32) * bits;
                weights[b + lane / 16] |= (q & 3) << (shift + 2 * (lane % 2));
                if (bits == 3) weights[b + 2] |= (q >> 2) << (shift + 2 * (lane / 16) + lane % 2);
            } else {
                weights[i / (32 / bits)] |= (uint32_t(logical[i]) & ((1u << bits) - 1)) << ((i % (32 / bits)) * bits);
            }
        }
    }

    auto& arena = dev.vram_arena(0);
    arena.reset();
    const size_t weights_bytes = weights.size() * sizeof(weights[0]);
    const size_t scales_bytes = affine ? dm.size() * sizeof(dm[0]) : scales.size() * sizeof(scales[0]);
    const size_t x_bytes = bits == 4 ? s.k / 2 : s.k, ds_bytes = s.k / 32 * (affine ? 8 : 4);
    const Args args{arena.alloc(weights_bytes), arena.alloc(scales_bytes), arena.alloc(x_bytes),
                    arena.alloc(ds_bytes), arena.alloc(s.n * sizeof(float)), s.n, s.k};
    put(dev, 0, args.weights, weights);
    if (affine) put(dev, 0, args.scales, dm); else put(dev, 0, args.scales, scales);

    bool mutated = false;
    std::vector<int8_t> x(s.k);
    const auto set_input = [&] {
        std::vector<uint32_t> x4(s.k / 8);
        std::vector<float> ds(s.k / 32 * (affine ? 2 : 1));
        for (uint32_t c = 0; c < s.k; ++c) {
            x[c] = int8_t(mutated ? (c == 0 ? 6 : 0) : 1 + (c % 6));
            x4[c / 8] |= uint32_t(x[c]) << ((c % 8) * 4);
            if (affine) ds[c / 32 * 2 + 1] += x[c] * 0.125f;
            ds[c / 32 * (affine ? 2 : 1)] = 0.125f;
        }
        if (bits == 4) put(dev, 0, args.input, x4); else put(dev, 0, args.input, x);
        put(dev, 0, args.input_scales, ds);
    };
    set_input();
    const auto oracle = [&] {
        std::vector<float> expected(s.n);
        for (uint32_t r = 0; r < s.n; ++r) {
            const size_t start = size_t(r) * s.k;
            for (uint32_t c = 0; c < s.k; c += group) {
                int dot = 0;
                for (uint32_t j = 0; j < group; ++j) dot += logical[start + c + j] * x[c + j];
                expected[r] += float(dot) * (gain[(start + c) / group] * 0.125f);
            }
        }
        return expected;
    };
    const auto eq = [](float a, float b) { return std::isfinite(a) && std::abs(a - b) <= 1e-4f + 2e-6f * std::abs(b); };
    const auto poison = [&] { put(dev, 0, args.output, std::vector<float>(s.n, std::numeric_limits<float>::quiet_NaN())); };
    const auto read = [&] { return get<float>(dev, 0, args.output, s.n); };
    const auto enqueue = [&] {
        check(dev.enqueue_kernel(0, kernel, affine ? s.n * 64 : ((s.n + 3) / 4) * 256, 1, 1,
                                 affine ? 64 : 256, 1, 1, &args, sizeof(args)) && dev.submit_batch(0), "GEMV submit failed");
    };
    const auto wait = [&] { check(dev.wait_idle(0), "GEMV wait failed"); };
    auto flags = verify(poison, [&] { enqueue(); wait(); }, read, [&] { mutated = true; set_input(); }, oracle, eq);
    mutated = false;
    set_input();
    const auto expected = oracle();
    const double us = measure(poison, enqueue, wait, [&] {
        const auto output = read();
        return std::equal(output.begin(), output.end(), expected.begin(), expected.end(), eq);
    }, flags);
    summary.flags.combine(flags);
    summary.sample("{\"format\":\"" + std::string(format) + "\",\"n\":" + std::to_string(s.n) +
                   ",\"k\":" + std::to_string(s.k) + ",\"hidden\":" + (s.hidden ? "true}" : "false}"),
                   us, weights_bytes + scales_bytes, peak);
}
} // namespace

int main(int argc, char** argv) try {
    const auto dir = code_path(argc, argv);
    Device dev;
    std::string why;
    check(dev.init(0.125, 16, &why), why);
    const auto quant = dir + "/vj_quant_ops.hsaco", sub4 = dir + "/vj_sub4_dot8_gemv.hsaco";
    load(dev, dir + "/vj_kfd_base.hsaco", 0);
    load(dev, quant, 0);
    load(dev, sub4, 0);
    const double peak = peak_gbs(dev.devices().at(0));
    Summary summary;
    for (const auto& f : {std::pair{8u, "VJ_Q8_DP4A"}, {4u, "VJ_Q4_DOT8"}, {2u, "VJ_Q2_DOT8"}, {3u, "VJ_Q3_DOT8"}}) {
        const auto bits = f.first;
        const auto name = bits >= 4 ? (bits == 8 ? "vj_gemv_q8_dp4a_kernel" : "vj_gemv_q4_dot8_kernel") :
            (bits == 2 ? "vj_sub4_q2_dot8_gemv" : "vj_sub4_q3_dot8_gemv");
        const auto k = kernel(dev, 0, bits >= 4 ? quant : sub4, name, summary, 40);
        for (Shape s : {Shape{2048, 512, 0, false}, {3072, 1024, 0, false}, {4096, 1024, 0, false},
                        {160, 2048, 0, true}, {160, 3072, 1, true}, {192, 4096, 2, true}, {173, 704, 0, true}})
            run_shape(dev, k, s, bits, f.second, peak, summary);
    }
    return summary.print("gemv");
} catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 4; }
