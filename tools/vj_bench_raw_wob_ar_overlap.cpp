// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only, one leased device. All three destinations live in local
// VRAM; this screens compute, packing and parity, NOT peer-link latency.
#include "tools/vj_bench_raw_common.hpp"
#include "ops/kernels/vj_ds41_raw_wob_ar_overlap.hpp"
#include "ops/kernels/vj_ds41_router_super.hpp"
#include "ops/kernels/vj_ds41_raw_sol.hpp"
#include "ops/kernels/vj_vm_ar.hpp"
#include <algorithm>
#include <numeric>
#include <random>

namespace {
using namespace vjrawbench;
using namespace vjwob;
constexpr unsigned images = 16, fn_bytes = 24 * 4 * dim * 4, router_bytes = experts * dim * 2;
constexpr unsigned rx_bytes = 2 * 3 * dim * 2, flag_words = 3 * vegajet::vmar::kPeerFlagU32Stride;
constexpr unsigned out_bytes = dim * 20 + 96 + experts * 4 + 48;
constexpr unsigned max_epoch = 4096 * layers + 2 * images + 2;
struct alignas(16) Projection {
    uint64_t w, ws, x, xs, y;
    unsigned rows, cols, format, flags;
    uint64_t reserved;
};
static_assert(sizeof(Projection) == 64 && out_bytes % 16 == 0);
std::mt19937 rng(52);
void floats(Buffer& b, float center = 0, float width = .25f) {
    std::vector<float> data(b.bytes / 4);
    for (auto& f : data) f = center + width * (int(rng() % 2048) - 1024) / 1024.f;
    b.upload(data);
}
void check_bytes(const char* what, const std::vector<uint8_t>& ref, const Buffer& got) {
    const auto v = got.read();
    const auto diff = std::mismatch(ref.begin(), ref.end(), v.begin());
    if (diff.first != ref.end()) {
        std::fprintf(stderr, "%s byte %zu: expected %02x got %02x\n", what, size_t(diff.first - ref.begin()),
                     unsigned(*diff.first), unsigned(*diff.second));
        throw std::runtime_error("byte parity failed");
    }
}
void run(const std::string& dir) {
    Kernel old_a(dir, "vj_ds41_raw_strip.hsaco", "vj_ds41_raw_wob"),
           old_b(dir, "vj_ds41_sol_mega.hsaco", "vj_ds41_sol_mega"),
           push(dir, "vj_ds41_raw_wob_bar0.hsaco", "vj_ds41_raw_wob_bar0"),
           push4(dir, "vj_ds41_raw_wob_bar0.hsaco", "vj_ds41_raw_wob_bar0_w4"),
           fused(dir, "vj_ds41_raw_mega_recv.hsaco", "vj_ds41_raw_mega_recv"),
           recv(dir, "vj_ds41_raw_ar_hc_recv.hsaco", "vj_ds41_raw_ar_hc_recv"),
           router(dir, "vj_ds41_raw_ar_hc_recv.hsaco", "vj_ds41_raw_router_272");
    constexpr unsigned cols = 3072, plane = dim * cols / 2;
    static_assert(images * plane > 32 * 1024 * 1024);
    Buffer w(images * plane), ws(images * plane / 8), x(images * cols * 4), fn(images * fn_bytes),
           gate(images * router_bytes), bias(experts * 4), sc(12), base(96), pin(16), comb(64), gamma(dim * 4),
           partial(images * dim * 4), out(images * out_bytes), initial(images * dim * 16),
           scratch(vjsol::kMegaBytes), status(64), count(4), tables(images * sizeof(vjds41super::Args)),
           epochs(max_epoch * 4), rx(images * 3 * rx_bytes), flag(images * 3 * flag_words * 4);
    {
        std::vector<unsigned> codes(w.bytes / 4);
        for (auto& c : codes) c = rng();
        w.upload(codes);
    }
    std::vector<uint16_t> scales(ws.bytes / 2), bf(gate.bytes / 2), payload(rx.bytes / 2);
    for (auto& s : scales) s = 0x2000 + rng() % 512;
    for (auto& b : bf) b = (rng() & 0x8000) | (0x3b00 + rng() % 384);
    for (auto& b : payload) b = (rng() & 0x8000) | (0x2800 + rng() % 1536);
    ws.upload(scales); gate.upload(bf);
    floats(x); floats(fn, 0, .01f); floats(bias); floats(base); floats(sc, .3f);
    floats(pin, .25f, .125f); floats(comb, .125f, .05f); floats(gamma, 1); floats(initial);
    std::vector<unsigned> values(max_epoch);
    std::iota(values.begin(), values.end(), 0);
    epochs.upload(values);
    const auto hc0 = initial.read();
    std::vector<vjds41super::Args> routes;
    for (unsigned i = 0; i < images; ++i) {
        const uint64_t y = out + i * out_bytes + 16 * dim, lg = y + 4 * dim + 96;
        routes.push_back({y, gate + i * router_bytes, lg, bias, lg + experts * 4, lg + experts * 4 + 24, count, 1, 1.5f});
    }
    tables.upload(routes);
    // No shared flags, HC, payloads or output bytes between reference and
    // candidate runs. Ranks 1 and 2 have nonzero data and already-ready flags.
    std::vector<unsigned> flags(flag.bytes / 4, 1u << 24);
    for (unsigned i = 0; i < images * 3; ++i)
        std::fill_n(flags.begin() + i * flag_words, flag_words / 3, 0u);
    const auto reset = [&](unsigned poison) {
        // Poison the retired FP32 partial too. A receiver accidentally
        // reading a prior arm's projection must not pass byte validation.
        partial.fill(0xff); out.fill(poison); scratch.fill(0); count.fill(0); status.fill(0);
        rx.upload(payload); flag.upload(flags);
        for (unsigned i = 0; i < images; ++i)
            check(hipMemcpy(static_cast<char*>(out.ptr) + i * out_bytes, hc0.data() + i * dim * 16,
                            dim * 16, hipMemcpyHostToDevice));
    };
    const auto launch = [&](unsigned arm, unsigned i, unsigned epoch, bool only_b) {
        const Projection p{w + i * plane, ws + i * plane / 8, x + i * cols * 4, 0, partial + i * dim * 4,
                           dim, cols, 0, 1, 0};
        Recv b{};
        b.router = tables + i * sizeof(vjds41super::Args);
        auto& h = b.hc;
        h.partial = p.y; h.rx = rx + i * 3 * rx_bytes; h.flag = flag + i * 3 * flag_words * 4;
        Push a{};
        a.w = p.w; a.ws = p.ws; a.x = p.x; a.cols = cols; a.epoch_va = epochs + 4 * epoch; a.status = status;
        for (unsigned c = 0; c < 3; ++c) {
            a.rx[c] = h.peer_rx[c] = h.rx + c * rx_bytes;
            a.flag[c] = h.peer_flag[c] = h.flag + c * flag_words * 4;
        }
        h.ar_post = pin; h.ar_comb = comb; h.hc = out + i * out_bytes; h.hc_fn = fn + i * fn_bytes;
        h.hc_scale = sc; h.hc_base = base; h.norm_w = (i & 1) ? uint64_t(gamma) : 0; h.pre_in = pin;
        h.y = routes[i].x; h.pre_out = h.y + dim * 4; h.post_out = h.pre_out + 16; h.comb_out = h.post_out + 16;
        h.scratch = scratch; h.status = status; h.dim = dim; h.tile_rows = rows; h.nranks = 3; h.iters = 20;
        h.epoch = epoch; h.flags = vjds41spec::kHcBoundaryOutF32; h.hc_eps = 1e-6f; h.norm_eps = 1e-20f;
        if (!arm) {
            if (!only_b) old_a.launch(p, vjsol::kProjection, 256);
            old_b.launch(b, vjsol::kMegaGrid, 256);
        } else {
            if (!only_b) (arm & 1 ? push : push4).launch(a, tiles, arm & 1 ? 512 : 256);
            if (arm <= 2) fused.launch(b, tiles, threads);
            else {
                recv.launch(b, tiles, 256);
                router.launch(b, experts / 2, 256);
            }
        }
    };
    const char* labels[] = {"raw_wob + sol_mega", "8w + fused", "4w + fused", "8w + split", "4w + split"};
    std::vector<uint8_t> expected[2][3];
    double full[5]{}, consumer[5]{};
    for (unsigned arm = 0; arm < 5; ++arm) {
        reset(arm ? 0x53 : 0x35);
        for (unsigned round = 0; round < 2; ++round) {
            for (unsigned i = 0; i < images; ++i) launch(arm, i, 1 + i + round * (images + 1), false);
            status_ok(status); status_ok(count);
            if (!arm) {
                expected[round][0] = out.read(); expected[round][1] = rx.read(); expected[round][2] = flag.read();
            } else {
                check_bytes("HC/y/mixes/logits/IDs/weights", expected[round][0], out);
                check_bytes("RX", expected[round][1], rx);
                check_bytes("flags", expected[round][2], flag);
                check_bytes("retired partial", std::vector<uint8_t>(partial.bytes, 0xff), partial);
            }
        }
        const auto measure = [&](bool only_b) {
            // Start beyond the last release sense. Consumer-only runs use
            // prepublished banks; the SOL control still performs its push.
            if (only_b) flag.upload(std::vector<unsigned>(flags.size(), 1u << 24));
            unsigned epoch = 2 * images + 1;
            const double us = time([&](unsigned) {
                ++epoch;
                launch(arm, epoch % images, epoch, only_b);
            }, .24) * 1000 / layers;
            status_ok(status); status_ok(count);
            return us;
        };
        full[arm] = measure(false);
        if (!arm || (arm & 1)) consumer[arm] = measure(true);
        else consumer[arm] = consumer[arm - 1];
        std::printf("%-20s 16 cold images exact | pair %.2f us %.2fx | B %.2f us %.2fx\n", labels[arm],
                    full[arm], full[0] / full[arm], consumer[arm], consumer[0] / consumer[arm]);
    }
    std::printf("split B >=2x screen: %s (local loopback only)\n", consumer[0] >= 2 * consumer[3] ? "YES" : "NO");
}
} // namespace
int main(int argc, char** argv) try {
    if (argc != 2) throw std::runtime_error("usage: vj_bench_raw_wob_ar_overlap HSACO_DIR");
    check(hipSetDevice(0));
    run(argv[1]);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
