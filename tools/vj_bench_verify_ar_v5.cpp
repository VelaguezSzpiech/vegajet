// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only, under the rig queue: vj_bench_verify_ar_v5 [hsaco-directory]
// Two seconds of HIP event time in total. Local VRAM loopback, not a P2P test.
#include "tools/vj_bench_raw_common_w40a.hpp"
#include "ops/kernels/vj_bar0_direct_push.hiph"
#include "ops/kernels/vj_ds41_fused_math.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_split.hpp"
#include <algorithm>
#include <cstring>
#include <random>

namespace {
using namespace vjrawbench;
namespace sp = vjds41split;
namespace b = vjds41batch;
constexpr size_t MiB = 1u << 20, flag_stride = 4 * vegajet::vmar::kPeerFlagU32Stride;
constexpr unsigned D = b::kDim, T = b::kTp;
constexpr double arm_ms = 2000.0 / (4 * 2 * 2); // widths, modes, implementations
static_assert(b::kTiles == 40 && flag_stride >= b::kTiles * 64);

// Physically disjoint partial, HC, outputs and all three peer destinations.
// Size the rotation from bytes actually read, excluding inactive banks/padding.
struct Case {
    unsigned M, moe, n, slots;
    size_t bytes = 0;
    size_t reserve(size_t count) {
        const size_t off = bytes;
        bytes += (count + 255) & ~size_t(255);
        return off;
    }
    const size_t partial = reserve(4*n), hc = reserve(16*n), post = reserve(16*M), comb = reserve(64*M);
    const size_t result = reserve(moe ? 4*n : sizeof(sp::Scratch));
    const size_t bank_bytes = 2*T*n, rx = reserve(T * 2 * bank_bytes);
    const size_t flag = reserve(T * flag_stride), status = reserve(4);
    Buffer pool;
    std::vector<uint8_t> images;

    Case(unsigned m, unsigned write_out) : M(m), moe(write_out), n(M * D),
        slots(std::max(8u, unsigned(32 * MiB / (20*n) + 1))), pool(slots * bytes), images(slots * bytes) {
        std::mt19937 rng(8237 + M*7 + moe);
        std::vector<float> p(n), h(4*n), pw(4*M), cb(16*M);
        for (auto& x : p) x = float(rng() >> 8) * 0x1p-22f - 2.f;
        for (auto& x : h) x = float(rng() >> 8) * 0x1p-22f - 2.f;
        for (auto& x : pw) x = float(rng() >> 8) * 0x1p-24f;
        for (auto& x : cb) x = float(rng() >> 8) * 0x1p-26f; // contractive across sweeps
        p[0] = -0.f; p[1] = 0x1p-24f; p[2] = 1.f + 0x1p-11f;
        auto base = images.data();
        memcpy(base + partial, p.data(), 4*n);
        memcpy(base + hc, h.data(), 16*n);
        memcpy(base + post, pw.data(), 16*M);
        memcpy(base + comb, cb.data(), 64*M);
        memset(base + result, 0x5a, moe ? 4*n : sizeof(sp::Scratch));
        // Rank zero must overwrite its own slot. Prepopulate only the incoming
        // stripes with different data for every source and epoch bank.
        std::vector<uint16_t> wire(2*T*n, 0x7e00u);
        for (unsigned bank = 0; bank < 2; ++bank)
            for (unsigned r = 1; r < T; ++r)
                for (unsigned i = 0; i < n; ++i)
                    wire[(bank*T+r)*n+i] = i ? vjf::f2h(p[(i+113*r+83*bank)%n]) : 0x8000u;
        memcpy(base + rx, wire.data(), 2*bank_bytes);
        for (unsigned s = 1; s < slots; ++s) memcpy(base + s*bytes, base, bytes);
    }
    void launch(const Kernel& kernel, unsigned slot, unsigned epoch) const {
        const uint64_t base = uint64_t(pool) + slot*bytes;
        sp::ArArgs a{};
        a.M = M; a.write_out = moe; a.me = 0; a.epoch = epoch;
        a.partial = base + partial; a.hc = base + hc; a.post = base + post; a.comb = base + comb;
        a.rx = base + rx; a.flag = base + flag; a.status = base + status;
        if (moe) a.out = base + result; else a.scratch = base + result;
        for (unsigned r = 0; r < T; ++r) {
            a.peer_rx[r] = a.rx + r * 2 * bank_bytes;
            // me=0 publishes into the three incoming stripes, synthesizing peers.
            a.peer_flag[r] = a.flag + r * flag_stride;
        }
        kernel(a);
    }
    void validate(const uint8_t* image, unsigned epoch) const {
        const auto word = [&](size_t off) { uint32_t v; memcpy(&v, image + off, 4); return v; };
        if (word(status)) { std::fprintf(stderr, "AR status=%u\n", word(status)); std::exit(1); }
        for (unsigned t = 0; t < b::kTiles; ++t) {
            for (unsigned r = 0; r < T; ++r)
                if (word(flag + r*flag_stride + 64*t) != epoch) {
                    std::fprintf(stderr, "bad flag rank=%u tile=%u epoch=%u\n", r, t, epoch); std::exit(1);
                }
            if (!moe && word(result + 4*t)) { std::fprintf(stderr, "failed tile %u\n", t); std::exit(1); }
        }
    }
    void parity(const Kernel& ref, const Kernel& v5) {
        for (unsigned epoch : {1u, 2u}) {
            // Exercise payload-preserving Mega widening and native MoE
            // conversion without poisoning the contractive timing sweeps.
            std::vector<uint8_t> input(images.begin(), images.begin() + bytes);
            const uint16_t exceptional[] = {0x7c01u, 0xfe55u, 0x7c00u, 0xfc00u};
            memcpy(input.data() + rx + (epoch & 1u)*bank_bytes + 2*(n+4), exceptional, sizeof exceptional);
            const auto run = [&](const Kernel& kernel) {
                pool.upload(input.data(), bytes);
                launch(kernel, 0, epoch);
                auto image = pool.download(bytes);
                validate(image.data(), epoch);
                return image;
            };
            const auto a = run(ref), z = run(v5);
            // Includes guards, both RX banks at every destination, status,
            // verdicts, flags, full FP32 HC and (for MoE) the reduced output.
            auto diff = std::mismatch(a.begin(), a.end(), z.begin());
            if (diff.first != a.end()) {
                std::fprintf(stderr, "M=%u write_out=%u epoch=%u byte %zu: %02x != %02x\n",
                             M, moe, epoch, size_t(diff.first - a.begin()), *diff.first, *diff.second);
                std::exit(1);
            }
        }
    }
    double time_us(const Kernel& kernel) {
        pool.upload(images.data(), images.size());
        hipEvent_t start{}, stop{};
        check(hipEventCreate(&start)); check(hipEventCreate(&stop));
        const auto sweep = [&](unsigned epoch) {
            for (unsigned s = 0; s < slots; ++s) launch(kernel, s, epoch);
        };
        sweep(1); sweep(2);
        double elapsed = 0;
        unsigned rounds = 0;
        do {
            check(hipEventRecord(start));
            sweep(3 + rounds++);
            check(hipEventRecord(stop)); check(hipEventSynchronize(stop));
            float ms;
            check(hipEventElapsedTime(&ms, start, stop));
            if (!(ms > 0)) { std::fprintf(stderr, "invalid HIP timer sample\n"); std::exit(1); }
            elapsed += ms;
        } while (elapsed < arm_ms);
        check(hipEventDestroy(start)); check(hipEventDestroy(stop));
        const auto final = pool.download(images.size());
        for (unsigned s = 0; s < slots; ++s) validate(final.data() + s*bytes, 2 + rounds);
        return 1000 * elapsed / (slots * rounds);
    }
};
} // namespace

int main(int argc, char** argv) {
    if (argc > 2) { std::fprintf(stderr, "usage: %s [hsaco-directory]\n", argv[0]); return 2; }
    check(hipSetDevice(0));
    const std::string dir = std::string(argc == 2 ? argv[1] : VJ_HSACO_DIR) + "/";
    Kernel ref(dir + sp::kObjects[0], sp::kArKernel, b::kTiles, sp::kArThreads);
    Kernel v5(dir + sp::kArV5Object, sp::kArV5Kernel, b::kTiles, sp::kArV5Threads);
    for (unsigned M : {2u, 4u, 6u, 12u}) {
        for (unsigned moe : {0u, 1u}) {
            Case c(M, moe);
            c.parity(ref, v5);
            const double us = c.time_us(ref), v5_us = c.time_us(v5);
            std::printf("card0 loopback M=%u write_out=%u parity=exact slots=%u inputs=%.2f MiB "
                        "ar_post_m=%.3f us v5=%.3f us speedup=%.3fx\n",
                        M, moe, c.slots, 20.0*c.n*c.slots/MiB, us, v5_us, us/v5_us);
        }
    }
}
