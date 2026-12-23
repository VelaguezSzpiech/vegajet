// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only: one leased card, masked as HIP device 0, no BAR0 mappings.
#include "vj_bench_raw_common_w40a.hpp"
#include "ops/kernels/vj_ds41_hc_boundary_v3.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include <array>
#include <cstring>
#include <random>

namespace {
using namespace vjrawbench;
namespace mg = vjhcmega;
namespace v3 = vjhcboundaryv3;
using vjds41spec::HcBoundaryArgs;
constexpr unsigned D = mg::kDim;
constexpr unsigned kRx = 2 * mg::kTp * D * sizeof(uint16_t);
constexpr unsigned kFlagWords = 3 * 64 * 16;  // 3 senders, 64 tiles, isolated 64 B flag lines
struct alignas(64) Input {
    float partial[D], fn[24 * 4 * D], gamma[D];
    float ar_post[4], ar_comb[16], pin[4], scale[3], base[24];
};
struct alignas(64) Output {
    float h[4 * D], y[D], qs[D / 32];
    float pre[4], post[4], comb[16];
    uint16_t bf16[D];
    int8_t q[D];
    uint16_t q1[D / 32 * 18];
    uint32_t status[13];  // IoBlock-compatible timeout forensics at word 11.
};
}

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: %s <hsaco-directory>\n", argv[0]); return 2; }
    check(hipSetDevice(0));
    const std::string dir = std::string(argv[1]) + '/';
    Kernel base(dir + "vj_ds41_hc_boundary_mega.hsaco", "vj_ds41_hc_boundary_mega", mg::kBlocks, mg::kThreads);
    Kernel v3k(dir + v3::kObject, v3::kSymbol, mg::kBlocks, mg::kThreads);
    Buffer input(sizeof(Input) * kLayers), output(sizeof(Output) * kLayers);
    Buffer rx(3 * kRx), flags(3 * kFlagWords * sizeof(uint32_t)), scratch(v3::kScratchBytes);
    std::vector<Input> inputs(kLayers);
    std::vector<Output> initial(kLayers);
    std::mt19937 rng(614);
    const auto sample = [&] { return float(int32_t(rng() % 65536) - 32768) / 131072; };
    for (unsigned l = 0; l < kLayers; ++l) {
        auto& i = inputs[l];
        for (auto& f : i.partial) f = sample();
        for (auto& f : i.fn) f = sample();
        for (auto& f : i.gamma) f = 1.f + sample();
        for (auto& f : i.ar_post) f = 0.25f + sample() * 0.5f;
        for (auto& f : i.ar_comb) f = 0.125f + sample() * 0.125f;
        for (auto& f : i.pin) f = 0.25f + sample() * 0.5f;
        for (auto& f : i.scale) f = 0.5f;
        for (auto& f : i.base) f = sample();
        for (auto& f : initial[l].h) f = sample();
    }
    input.upload(inputs.data(), sizeof(Input) * kLayers);
    const auto arm = [&](const Kernel& variant, int poison, std::vector<uint8_t>& parity) {
        auto init = initial;
        for (auto& o : init) {
            // Vary the sentinel on every output image while preserving input H.
            std::memset(reinterpret_cast<uint8_t*>(&o) + offsetof(Output, y), poison,
                        sizeof(Output) - offsetof(Output, y));
            std::memset(o.status, 0, sizeof o.status);
        }
        output.upload(init.data(), sizeof(Output) * kLayers);
        check(hipMemset(scratch.ptr, 0, v3::kScratchBytes));
        check(hipMemset(rx.ptr, 0, 3 * kRx));
        std::array<uint32_t, 3 * kFlagWords> flag_image{};
        // Rank zero pushes to ordinary VRAM; peers 1 and 2 have permanent
        // zero payloads and synthesized ready flags. No peer mapping or second queue.
        for (unsigned f = 64 * 16; f < kFlagWords; ++f) flag_image[f] = kLayers * (1 + kWarmup + kRepeats);
        flags.upload(flag_image.data(), sizeof flag_image);
        const auto dispatch = [&](unsigned sweep, bool all_outputs) {
            for (unsigned l = 0; l < kLayers; ++l) {
                const uint64_t in = input + l * sizeof(Input), out = output + l * sizeof(Output);
                HcBoundaryArgs a{};
                a.partial = in + offsetof(Input, partial);
                a.rx = rx; a.flag = flags;
                for (unsigned r = 0; r < 3; ++r) {
                    a.peer_rx[r] = rx + r * kRx;
                    a.peer_flag[r] = flags + r * kFlagWords * sizeof(uint32_t);
                }
                a.ar_post = in + offsetof(Input, ar_post); a.ar_comb = in + offsetof(Input, ar_comb);
                a.hc = out + offsetof(Output, h); a.hc_fn = in + offsetof(Input, fn);
                a.hc_scale = in + offsetof(Input, scale); a.hc_base = in + offsetof(Input, base);
                a.pre_in = in + offsetof(Input, pin); a.norm_w = (l & 1u) ? in + offsetof(Input, gamma) : 0;
                a.pre_out = out + offsetof(Output, pre); a.post_out = out + offsetof(Output, post);
                a.comb_out = out + offsetof(Output, comb); a.y = out + offsetof(Output, y);
                a.status = out + offsetof(Output, status);
                a.scratch = scratch;
                a.flags = vjds41spec::kHcBoundaryOutF32;
                if (all_outputs) {
                    a.ybf16 = out + offsetof(Output, bf16); a.yq8 = out + offsetof(Output, q);
                    a.yq8s = out + offsetof(Output, qs); a.yq1 = out + offsetof(Output, q1);
                    a.flags |= vjds41spec::kHcBoundaryOutBf16 | vjds41spec::kHcBoundaryOutQ8 | vjds41spec::kHcBoundaryOutQ8_1;
                }
                a.epoch = 1 + sweep * kLayers + l; a.dim = D; a.tile_rows = mg::kTile; a.nranks = mg::kTp;
                a.iters = mg::kIters; a.hc_eps = 1e-6f; a.norm_eps = 1e-20f;
                variant(a);
            }
        };
        dispatch(0, true);  // Compare all images before repeated updates converge.
        parity = output.download(sizeof(Output) * kLayers);
        const double ms = measure([&](unsigned sweep) { dispatch(sweep + 1, false); });
        const auto timed = output.download(sizeof(Output) * kLayers);
        for (unsigned l = 0; l < kLayers; ++l) {
            uint32_t status;
            std::memcpy(&status, &timed[l * sizeof(Output) + offsetof(Output, status)], sizeof status);
            if (status) { std::fprintf(stderr, "boundary layer %u: status 0x%x\n", l, status); std::exit(1); }
        }
        return ms;
    };
    std::vector<uint8_t> ref, got;
    const double base_ms = arm(base, 0x55, ref);
    const double v3_ms = arm(v3k, 0xaa, got);
    unsigned mismatch = 0, error = 0;
    for (unsigned l = 0; l < kLayers; ++l) {
        const size_t off = l * sizeof(Output);
        mismatch += std::memcmp(&ref[off], &got[off], offsetof(Output, status)) != 0;
        uint32_t base_status, v3_status;
        std::memcpy(&base_status, &ref[off + offsetof(Output, status)], sizeof base_status);
        std::memcpy(&v3_status, &got[off + offsetof(Output, status)], sizeof v3_status);
        error += (base_status | v3_status) != 0;
    }
    print("boundary mega (loopback)", base_ms);
    print("boundary v3 (loopback)", v3_ms);
    std::printf("bit_mismatch_layers=%u bad_status_layers=%u\n", mismatch, error);
    return mismatch || error;
}
