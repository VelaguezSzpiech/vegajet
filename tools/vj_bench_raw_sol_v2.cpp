// SPDX-License-Identifier: AGPL-3.0-only
// Coordinator only, one leased logical device. No peer mappings. Timing
// budget = 10 x 190 ms + 80 ms WO-B control + final sweeps; setup and validation are untimed.
#include "tools/vj_bench_raw_common.hpp"
#include "ops/kernels/vj_ds41_raw_sol.hpp"
#include "ops/kernels/vj_ds41_hc_pre_v2.hpp"
#include "ops/kernels/vj_ds41_dual_qkv_rms.hpp"
#include "ops/kernels/vj_ds41_router_super.hpp"
#include "ops/kernels/vj_ds41_k7_v3.hpp"
#include "ops/kernels/vj_ds41_spec_abi.hpp"
#include <algorithm>
#include <array>
#include <random>

namespace {
using namespace vjrawbench;
using namespace vjds41spec;
using namespace vjds41trunk_b;
constexpr unsigned N = 8, D = 5120, fnbytes = 24 * 4 * D * 4;
std::mt19937 rng(44);
void floats(Buffer& b, float center = 0, float amplitude = .25f) {
    std::vector<float> v(b.bytes / 4);
    for (auto& f : v)
        f = center + amplitude * (int(rng() % 2048) - 1024) / 1024.f;
    b.upload(v);
}
void codes(Buffer& b) {
    std::vector<unsigned> v(b.bytes / 4);
    for (auto& f : v)
        f = rng();
    b.upload(v);
}
struct W4 {
    unsigned bytes;
    Buffer w, ws;
    W4(unsigned rows, unsigned k) : bytes(rows * k / 2), w(N * bytes), ws(N * bytes / 8) {
        if (w.bytes + ws.bytes <= 32u * 1024 * 1024) throw std::runtime_error("small W4 rotation");
        codes(w);
        std::vector<uint16_t> scales(ws.bytes / 2);
        for (auto& s : scales)
            s = 0x2000 + rng() % 512;
        ws.upload(scales);
    }
    uint64_t plane(unsigned i) const { return w + i * bytes; }
    uint64_t scale(unsigned i) const { return ws + i * bytes / 8; }
    unsigned traffic() const { return bytes + bytes / 8; }
};
// All image indices advance between sweeps. Time the draw itself, not
// upload or validation. The active CSA working set is Q + visible KV.
template <class Launch>
void compare(const char* label, unsigned bytes, unsigned images, Launch launch, const Buffer& ref, const Buffer& got,
             const Buffer& status) {
    if (images < 4 || uint64_t(bytes) * images <= 32u * 1024 * 1024) throw std::runtime_error("small rotation");
    for (unsigned i = 0; i < images; ++i) {
        launch(false, i);
        launch(true, i);
    }
    const auto expected = ref.read(), actual = got.read();
    const auto diff = std::mismatch(expected.begin(), expected.end(), actual.begin());
    if (diff.first != expected.end()) {
        const size_t offset = diff.first - expected.begin(), stride = ref.bytes / images;
        std::fprintf(stderr, "%s: image %zu byte %zu: baseline=%02x SOL=%02x\n", label, offset / stride,
                     offset % stride, unsigned(*diff.first), unsigned(*diff.second));
        throw std::runtime_error(std::string("byte parity failed: ") + label);
    }
    status_ok(status);
    double us[2];
    for (unsigned arm = 0; arm < 2; ++arm) {
        unsigned n = 0;
        us[arm] = time([&](unsigned) { launch(arm, (n++) % images); }, .19) * 1000 / layers;
        status_ok(status);
    }
    std::printf("%-40s %3u images  exact  baseline %7.2f us %6.1f GB/s  SOL_V2 %7.2f us %6.1f GB/s  %.2fx\n", label,
                images, us[0], bytes / (us[0] * 1000), us[1], bytes / (us[1] * 1000), us[0] / us[1]);
}
struct HC {
    Buffer fn{N * fnbytes}, x{N * D * 16}, sc{12}, base{96}, pin{16}, gamma{D * 4}, status{64};
    HC() {
        floats(fn, 0, .01f);
        floats(x);
        floats(sc, .3f);
        floats(base);
        floats(pin, .25f, .125f);
        floats(gamma, 1);
        status.fill(0);
    }
};
void dual(const std::string& dir) {
    constexpr unsigned q = 1280, kv = 512, rows = q + kv, bytes = 96 + D + D / 8 + rows * 8 + q / 2 + q / 4;
    HC h;
    W4 mat(rows, D);
    Kernel pre(dir, "vj_ds41_hc_pre_v2.hsaco", "vj_ds41_hc_pre_v2"), old(dir, kDualQkvRmsV2Object, kDualQkvRmsV2Symbol);
    Kernel sol(dir, "vj_ds41_sol_dual.hsaco", "vj_ds41_sol_dual");
    Buffer scratch(24576), counters(kDualRmsScratchBytes), desc(N * sizeof(vjhcv2::VjDs41HcPreV2Args));
    Buffer ref(N * bytes), got(N * bytes);
    scratch.fill(0);
    counters.fill(0);
    ref.fill(0x35);
    got.fill(0x53);
    const auto hc = [&](bool opt, unsigned i) {
        vjhcv2::VjDs41HcPreV2Args p{};
        p.x = h.x + i * 16 * D;
        p.hc_fn = h.fn + i * fnbytes;
        p.hc_scale = h.sc;
        p.hc_base = h.base;
        p.pre_in = h.pin;
        p.norm_w = (i & 1) ? uint64_t(h.gamma) : 0;
        p.status = h.status;
        p.scratch = scratch;
        p.pre = (opt ? got : ref) + i * bytes;
        p.post = p.pre + 16;
        p.comb = p.pre + 32;
        p.yq8 = p.pre + 96;
        p.yq8s = p.yq8 + D;
        p.n = 1;
        p.dim = D;
        p.iters = 20;
        p.flags = 4;
        p.norm_eps = 1e-20f;
        p.hc_eps = 1e-6f;
        return p;
    };
    std::vector<vjhcv2::VjDs41HcPreV2Args> v;
    for (unsigned i = 0; i < N; i++)
        v.push_back(hc(true, i));
    desc.upload(v);
    auto launch = [&](bool opt, unsigned i) {
        const auto p = hc(opt, i);
        if (!opt) pre.launch(p, 44, 256);
        DualQkvRmsArgs a{};
        auto& g = a.gemv;
        g.w_a = mat.plane(i);
        g.w_b = g.w_a + q * D / 2;
        g.ws_a = mat.scale(i);
        g.ws_b = g.ws_a + q * D / 16;
        g.x = p.yq8;
        g.xs = p.yq8s;
        g.y_a = g.xs + D / 8;
        g.y_b = g.y_a + 4 * q;
        g.rows_a = q;
        g.rows_b = kv;
        g.cols = D;
        g.grid_a = q / (opt ? vjsol::kDualRows : 4);
        g.grid_b = kv / (opt ? vjsol::kDualRows : 4);
        g.flags = 2;
        if (opt) g.reserved = desc + i * sizeof p;
        a.q_gamma = h.gamma;
        a.kv_gamma = h.gamma + 4 * q;
        a.qn = g.y_b + 4 * kv;
        a.kvn = a.qn + 4 * q;
        a.qq = a.kvn + 4 * kv;
        a.qs = a.qq + q / 2;
        a.counters = counters;
        a.eps = 1e-20f;
        a.q_mode = 0;
        (opt ? sol : old).launch(a, opt ? vjsol::kDualGrid : g.grid_a + g.grid_b, opt ? vjsol::kDualThreads : 128);
    };
    compare("hc_pre_v2 + dual_qkv_rms_v2", mat.traffic() + fnbytes, N, launch, ref, got, h.status);
    status_ok(counters);
}
void chain(const std::string& dir) {
    constexpr unsigned cols = 1280, rows = 22 * 512, kv_offset = rows * 4 + 128 * 528, bytes = kv_offset + 512 * 4;
    W4 mat(rows, cols);
    Kernel old(dir, "vj_ds41_attn_chain.hsaco", "vj_ds41_attn_chain"),
        sol(dir, "vj_ds41_sol_chain.hsaco", "vj_ds41_sol_chain");
    Buffer ref(N * bytes), got(N * bytes), x(cols / 2), xs(cols / 4), kv(512 * 4), rope(128), status(4);
    ref.fill(0x35);
    got.fill(0x35);
    for (unsigned i = 0; i < N; ++i)
        check(hipMemset(static_cast<char*>(got.ptr) + i * bytes, 0x53, rows * 4 + 528));
    codes(x);
    floats(xs, .01f, .005f);
    floats(kv);
    // rope_ring_load writes the rotated tail back in place. Give each arm
    // and image its own copy and include that writeback in byte parity.
    const auto initial = kv.read();
    for (unsigned i = 0; i < N; ++i) {
        ref.upload(initial, i * bytes + kv_offset);
        got.upload(initial, i * bytes + kv_offset);
    }
    floats(rope);
    status.fill(0);
    auto launch = [&](bool opt, unsigned i) {
        AttnChainArgs a{};
        a.w = mat.plane(i);
        a.ws = mat.scale(i);
        a.x = x;
        a.xs = xs;
        a.qh = (opt ? got : ref) + i * bytes;
        a.rows = rows;
        a.cols = cols;
        auto& r = a.ring;
        r.m = 1;
        r.D = 512;
        r.start_pos = 128;
        r.fmt = 1;
        r.ring_slots = 128;
        r.ring_dst = a.qh + 4 * rows;
        r.rope.n = 1;
        r.rope.x[0] = a.qh + kv_offset;
        r.rope.table[0] = rope;
        r.rope.rows[0] = 1;
        r.rope.dim[0] = 512;
        r.rope.pos[0] = 128;
        r.rope.sign[0] = 1;
        (opt ? sol : old).launch(a, 361, 256);
    };
    compare("attn_chain + KV ring", mat.traffic(), N, launch, ref, got, status);
}
void csa(const std::string& dir) {
    constexpr unsigned images = 640, heads = 22, query = heads * 512 * 4, window = 128 * 528, compressed = 5 * 288,
                       bytes = 64 * 512 * 2;
    Kernel old(dir, "vj_ds41_csa_fast.hsaco", "vj_ds41_csa_fast"), sol(dir, "vj_ds41_sol_csa.hsaco", "vj_ds41_sol_csa");
    Buffer q(images * query), win(images * window), cmp(images * compressed), sink(64 * 4), rope(128), sel(20),
        status(4);
    Buffer ref(images * bytes), got(images * bytes), ws(vjsol::kCsaBytes);
    ref.fill(0x35);
    got.fill(0x35);
    status.fill(0);
    ws.fill(0);
    for (unsigned i = 0; i < images; ++i)
        check(hipMemset(static_cast<char*>(got.ptr) + i * bytes, 0x53, heads * 512 * 2));
    floats(q);
    floats(sink);
    floats(rope);
    sel.upload(std::vector<int>{3, 2, 1, -1, 4});
    std::vector<uint8_t> v(win.bytes), u(cmp.bytes);
    for (unsigned j = 0; j < v.size(); ++j)
        v[j] = j % 528 < 512 ? rng() % 110 : 122 + rng() % 4;
    for (unsigned j = 0; j < u.size(); ++j)
        u[j] = j % 288 < 256 ? rng() : 12 + rng() % 6;
    win.upload(v);
    cmp.upload(u);
    auto launch = [&](bool opt, unsigned i) {
        MlaLatentArgs a{};
        a.qh = q + i * query;
        a.win = win + i * window;
        a.cmp = cmp + i * compressed;
        a.sel = sel;
        a.sink = sink;
        a.rope = rope;
        a.oq = (opt ? got : ref) + i * bytes;
        a.os = ws;
        a.status = status;
        a.pos = 20;
        a.heads = 64;
        a.lat = 512;
        a.rope_dim = 64;
        a.win_slots = a.window = 128;
        a.n_sel = 5;
        a.win_stride = 528;
        a.cmp_stride = 288;
        a.flags = 1 | (heads << 16);
        a.pad = 4;
        a.softmax_scale = .044194174f;
        (opt ? sol : old).launch(a, heads * (opt ? 4 : 1), 256);
    };
    compare("csa_fast pos=20 (unique Q+KV)", query + 21 * 528 + 4 * 288, images, launch, ref, got, status);
    // All four planes may contain arbitrary FP32 data, but every head's
    // arrival word must be reset before the next dispatch reuses it.
    const auto workspace = ws.read();
    if (std::any_of(workspace.begin() + vjsol::kCsaCount, workspace.end(), [](uint8_t v) { return v != 0; }))
        throw std::runtime_error("CSA arrival counters not reset");
}
void mega(const std::string& dir) {
    struct Projection {
        uint64_t w, ws, x, xs, y;
        unsigned rows, cols, fmt, flags;
        uint64_t reserved;
    };
    struct Table {
        Projection p;
        vjds41super::Args router;
    };
    struct Args {
        HcBoundaryArgs h;
        uint64_t table, reserved;
    };
    static_assert(sizeof(Table) == 128 && sizeof(Args) == 272);
    constexpr unsigned k = 3072, router = 136 * D * 2, rxbytes = 2 * 3 * D * 2, flags = 3 * 64 * 16;
    constexpr unsigned bytes = D * 20 + 96 + 136 * 4 + 48;
    Kernel old(dir, "vj_ds41_raw_mega.hsaco", "vj_ds41_raw_mega"),
        sol(dir, "vj_ds41_sol_mega.hsaco", "vj_ds41_sol_mega");
    Kernel wob(dir, "vj_ds41_raw_strip.hsaco", "vj_ds41_raw_wob");
    HC h;
    W4 mat(D, k);
    Buffer x(k * 4), w(N * router), bias(136 * 4), ar_comb(64), ref(N * bytes), got(N * bytes),
        table(2 * N * sizeof(Table));
    Buffer scratch(vjsol::kMegaBytes), count(4), rx(3 * rxbytes), flag(3 * flags * 4), partial(D * 4);
    floats(x);
    floats(bias);
    floats(ar_comb, .125f, .05f);
    scratch.fill(0);
    count.fill(0);
    rx.fill(0);
    // Synthetic ranks 1 and 2 have permanent zero payloads and ready flags;
    // every destination lives in distinct local VRAM. Not a TP3 latency test.
    std::vector<unsigned> f(3 * flags, 1u << 24);
    std::fill_n(f.begin(), 1024, 0u);
    flag.upload(f);
    std::vector<uint16_t> bf(w.bytes / 2);
    for (auto& b : bf)
        b = (rng() & 0x8000) | (0x3b00 + rng() % 384);
    w.upload(bf);
    ref.fill(0x35);
    got.fill(0x53);
    const auto initial = h.x.read();
    std::vector<Table> tables;
    for (unsigned arm = 0; arm < 2; arm++)
        for (unsigned i = 0; i < N; i++) {
            Buffer& out = arm ? got : ref;
            check(hipMemcpy(static_cast<char*>(out.ptr) + i * bytes, initial.data() + i * 16 * D, 16 * D,
                            hipMemcpyHostToDevice));
            const uint64_t y = out + i * bytes + D * 16, lg = y + 4 * D + 96;
            tables.push_back({{mat.plane(i), mat.scale(i), x, 0, partial, D, k, 0, 1, 0},
                              {y, w + i * router, lg, bias, lg + 544, lg + 568, count, 1.f, 1.5f}});
        }
    table.upload(tables);
    // Same cold weights, but no HC/AR. This is a control, not a way to
    // subtract the AR cost from a kernel with a different projection grid.
    const double us = time([&](unsigned i) { wob.launch(tables[i % N].p, 320, 256); }, .08) * 1000 / layers;
    std::printf("raw_wob standalone control: %.2f us %.1f GB/s\n", us, mat.traffic() / (1000 * us));
    unsigned epoch = 0;
    auto launch = [&](bool opt, unsigned i) {
        Args args{};
        const unsigned image = opt * N + i;
        args.table = table + image * sizeof(Table);
        if (opt) {
            // Include the ordered projection in both parity and timing.
            wob.launch(tables[image].p, vjsol::kProjection, 256);
            args.table += offsetof(Table, router);
        }
        auto& a = args.h;
        a.partial = partial;
        a.rx = rx;
        a.flag = flag;
        for (int j = 0; j < 3; ++j) {
            a.peer_rx[j] = rx + j * rxbytes;
            a.peer_flag[j] = flag + j * flags * 4;
        }
        a.ar_post = h.pin;
        a.ar_comb = ar_comb;
        a.hc = (opt ? got : ref) + i * bytes;
        a.hc_fn = h.fn + i * fnbytes;
        a.hc_scale = h.sc;
        a.hc_base = h.base;
        a.norm_w = h.gamma;
        a.pre_in = h.pin;
        a.y = a.hc + D * 16;
        a.pre_out = a.y + 4 * D;
        a.post_out = a.pre_out + 16;
        a.comb_out = a.post_out + 16;
        a.scratch = scratch;
        a.status = h.status;
        a.dim = D;
        a.tile_rows = 128;
        a.nranks = 3;
        a.iters = 20;
        a.epoch = ++epoch;
        a.flags = kHcBoundaryOutF32;
        a.hc_eps = 1e-6f;
        a.norm_eps = 1e-20f;
        (opt ? sol : old).launch(args, opt ? vjsol::kMegaGrid : 49, 256);
    };
    compare("raw_mega (local loopback)", mat.traffic() + fnbytes + router, N, launch, ref, got, h.status);
    status_ok(count);
}
void down(const std::string& dir) {
    using namespace vjds41k7v3;
    constexpr unsigned inter = 768, blocks = inter / 32, q3 = blocks * 14, w4 = blocks * 18, bytes = D * (6 * q3 + w4);
    Kernel old(dir, kRawObject, kRawComputeSymbol), sol(dir, "vj_ds41_k7_compute_bench.hsaco", kDownComputeSymbol);
    Buffer w(N * bytes), x(inter * 7), s(inter * 7 / 8), sum(s.bytes), ids(24), wt(24), status(64), ref(N * D * 4),
        got(N * D * 4);
    codes(x);
    floats(s, .003f, .001f);
    ids.upload(std::vector<int>{0, 1, 2, 3, 4, 5});
    floats(wt, .16f, .03f);
    const auto act = x.read();
    std::vector<int> sums(7 * blocks);
    for (unsigned j = 0; j < act.size(); j++)
        sums[j / 32] += int8_t(act[j]);
    sum.upload(sums);
    status.fill(0);
    ref.fill(0x35);
    got.fill(0x53);
    std::vector<uint8_t> v(bytes);
    for (unsigned i = 0; i < N; i++) {
        for (unsigned r = 0; r < 7 * D; r++) {
            const bool shared = r >= 6 * D;
            const unsigned off = shared ? 6 * D * q3 + (r - 6 * D) * w4 : r * q3;
            const unsigned n = blocks * (shared ? 16 : 12);
            for (unsigned j = 0; j < n; j += 4) {
                const unsigned b = rng();
                std::memcpy(&v[off + j], &b, 4);
            }
            for (unsigned j = 0; j < blocks; j++) {
                const uint16_t b = !shared && (j & 1) ? 0x4300 : 0x1c00 + rng() % 256;
                std::memcpy(&v[off + n + j * 2], &b, 2);
            }
        }
        w.upload(v, i * bytes);
    }
    auto launch = [&](bool opt, unsigned i) {
        K7DownArgs a{};
        a.down_img = w + i * bytes;
        a.sh_down_img = a.down_img + 6 * D * q3;
        a.expert_stride = D * q3;
        a.eaq = x;
        a.eas = s;
        a.easum = sum;
        a.idx = ids;
        a.w = wt;
        a.status = status;
        a.inter = inter;
        a.q3_stride = q3;
        a.w4_stride = w4;
        a.experts = 6;
        a.ar.rows = D;
        a.ar.tile_rows = opt ? 88 : v2_tile_rows(D);
        a.ar.out = (opt ? got : ref) + i * D * 4;
        const unsigned tiles = (D + a.ar.tile_rows - 1) / a.ar.tile_rows;
        (opt ? sol : old).launch(a, opt ? tiles : tiles * 3, opt ? 1024 : 512);
    };
    compare("raw_down -> k7_down (compute only)", bytes, N, launch, ref, got, status);
}
} // namespace
int main(int argc, char** argv) try {
    if (argc != 2) {
        std::fprintf(stderr, "usage: vj_bench_raw_sol_v2 HSACO_DIR\n");
        return 2;
    }
    check(hipSetDevice(0));
    mega(argv[1]);
    dual(argv[1]);
    chain(argv[1]);
    csa(argv[1]);
    down(argv[1]);
    return 0;
} catch (const std::exception& e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
