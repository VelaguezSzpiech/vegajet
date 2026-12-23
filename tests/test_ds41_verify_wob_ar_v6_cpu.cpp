// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_VERIFY_AR_V6 (fused verify wo_b + attention BAR0 AR), offline:
//   1. ABI / selection / default-off.
//   2. TP=3 data-path parity: for M = 2..12, both RX banks, HC on/off, the fused kernel's host-replayed
//      push (from the WG's FP32 tile image) + the unchanged AR_OPT finish give byte-identical receive banks,
//      HC planes, FP32 partial image and tile verdicts on all three ranks versus the two-kernel reference
//      (dense_v5 writes partial -> ar_post_v5_opt push_opt/finish_opt), including FP16 rounding ties,
//      subnormals, overflow, -0 and NaN; plus the timeout / missing-peer path.
//   3. Dense row ownership: every (row, lane) of the 128-row tiles issues the same block sequence as
//      dense_v5's 24-row tiles.
//   4. Host fusion pass on real BatchDispatch packets: rewrite, collective metadata, template-patch remap,
//      BAR0 preflight, and every decline (wrong width, codecs, fused-quant, patched dense, aliasing, ...).
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#include "ops/kernels/vj_ds41_verify_wob_ar_v6.hip"
#include "core/ds41_dispatch_hot.hpp"
#include "core/ds41_verify_wob_ar_v6.hpp"
#include "core/ds41_verify_mega_fuse.hpp"
#include "core/ds41_verify_wob_moe.hpp"
#include "core/vm_engine.hpp"
#include "tests/test_common.hpp"
#include <algorithm>
#include <array>
#include <memory>
#include <random>

namespace {
namespace sp = vjds41split;
namespace v5 = sp::v5;
namespace b = vjds41batch;
namespace w6 = vjwar6;
using vegajet::vmengine::BatchDispatch;
using Patch = vegajet::vmengine::Ds41VerifyTemplateCache::Patch;
constexpr uint32_t D = b::kDim, T = b::kTp;
using Floats = std::vector<float>;
using Words = std::vector<uint32_t>;

void abi_and_selection() {
    unsetenv("VJ_DS41_VERIFY_AR_V7");
    VJ_CHECK(!vjwar7::env_on());
    VJ_CHECK(sizeof(w6::Args) == 232 && offsetof(w6::Args, ar) + offsetof(sp::ArArgs, epoch) == 120);
    VJ_CHECK(w6::kTiles == 40 && w6::kThreads == 1024 && w6::kRows == 128);
    for (uint32_t M = 0; M <= 13; ++M) {
        const char* s = w6::symbol(M);
        if (!M || M > 12) VJ_CHECK(s == nullptr);
        else if (M > 6) VJ_CHECK(!strcmp(s, "vj_ds41_verify_wob_ar_v6_m12"));
        else if (M == 1) VJ_CHECK(!strcmp(s, "vj_ds41_verify_wob_ar_v6_m1"));
        else VJ_CHECK(!strcmp(s, M <= 4 ? "vj_ds41_verify_wob_ar_v6_m4" : "vj_ds41_verify_wob_ar_v6_m6"));
    }
    unsetenv("VJ_DS41_VERIFY_AR_V6");
    VJ_CHECK(!w6::env_on());
    for (const char* v : {"0", "on", "true", ""}) {
        setenv("VJ_DS41_VERIFY_AR_V6", v, 1);
        VJ_CHECK(!w6::env_on());
    }
    setenv("VJ_DS41_VERIFY_AR_V6", "1", 1);
    VJ_CHECK(w6::env_on());
    unsetenv("VJ_DS41_VERIFY_AR_V6");
}

// ---------------------------------------------------------------------------------------- TP=3 parity
struct Rank {
    Floats y, h;                                   // this rank's wo_b FP32 output [M][D] and HC planes
    std::vector<v5::F4> hc_ref, hc_new;            // in-place HC state per path
    Floats part_ref, part_new;                     // FP32 partial image written by each path
    std::unique_ptr<sp::Scratch> scr_ref, scr_new; // Mega tile verdicts
    uint32_t status_ref = 0, status_new = 0;
};

void tp3_parity(uint32_t M, bool hc, uint32_t epoch, bool missing_peer) {
    const uint32_t n = M * D, pitch = n / 2;
    std::mt19937 rng(6060 + 97 * M + epoch + (hc ? 1000 : 0));
    auto fill = [&](Floats& v, float scale) { for (auto& x : v) x = (float(rng() >> 8) * 0x1p-23f - 1.f) * scale; };
    Floats post(4 * M), comb(16 * M);
    fill(post, 2.f); fill(comb, 2.f);
    std::array<Rank, T> rk;
    for (uint32_t r = 0; r < T; ++r) {
        auto& R = rk[r];
        R.y.resize(n); R.h.resize(4 * n);
        fill(R.y, 3.f); fill(R.h, 4.f);
        // FP16 edge cases on every rank (different columns per rank so sums stay interesting).
        const uint32_t o = 8 * r;
        R.y[o + 0] = -0.f; R.y[o + 1] = 0x1p-24f; R.y[o + 2] = 1.f + 0x1p-11f; R.y[o + 3] = 1.f + 3 * 0x1p-11f;
        R.y[o + 4] = 70000.f; R.y[o + 5] = -0x1p-25f; R.y[o + 6] = 6.1e-5f; R.y[o + 7] = 65519.f;
        if (r == 2) R.y[n - 1] = vjf::as_f32(0x7fc00001u);  // one NaN: exercises the NaN-preserving reduce
        R.hc_ref.resize(n); R.hc_new.resize(n);
        memcpy(R.hc_ref.data(), R.h.data(), 4 * n * sizeof(float));
        memcpy(R.hc_new.data(), R.h.data(), 4 * n * sizeof(float));
        R.part_ref.assign(n, -11.f); R.part_new.assign(n, -11.f);
        R.scr_ref = std::make_unique<sp::Scratch>(); R.scr_new = std::make_unique<sp::Scratch>();
        std::fill_n(R.scr_ref->failed, std::size(R.scr_ref->failed), 0xfeedu);
        std::fill_n(R.scr_new->failed, std::size(R.scr_new->failed), 0xfeedu);
    }
    // Each rank owns a receive bank [2][T][M][D] FP16; peers write into it.
    const Words poison(2 * T * pitch, 0xdeadbeefu);
    std::array<Words, T> rx_ref{poison, poison, poison}, rx_new{poison, poison, poison};
    auto args = [&](uint32_t r, bool fused) {
        auto& R = rk[r];
        sp::ArArgs a{};
        a.M = M; a.me = r; a.epoch = epoch; a.write_out = 0;
        a.partial = uintptr_t(fused ? R.part_new.data() : R.part_ref.data());
        a.hc = hc ? uintptr_t(fused ? R.hc_new.data() : R.hc_ref.data()) : 0;
        a.post = uintptr_t(post.data()); a.comb = uintptr_t(comb.data());
        a.status = uintptr_t(fused ? &R.status_new : &R.status_ref);
        a.scratch = uintptr_t(fused ? R.scr_new.get() : R.scr_ref.get());
        auto& banks = fused ? rx_new : rx_ref;
        for (uint32_t p = 0; p < T; ++p) a.peer_rx[p] = uintptr_t(banks[p].data());
        a.rx = a.peer_rx[r];
        return a;
    };
    uint32_t flags[T][b::kTiles]{};
    // Produce: reference = dense_v5 partial store + push_opt; fused = tile image + partial store + push_rows.
    for (uint32_t r = 0; r < T; ++r) {
        auto& R = rk[r];
        const sp::ArArgs ar = args(r, false), an = args(r, true);
        VJ_CHECK(sp::ar_v5_supported(ar) && sp::ar_v5_supported(an));
        memcpy(R.part_ref.data(), R.y.data(), n * sizeof(float));
        for (uint32_t tile = 0; tile < b::kTiles; ++tile)
            for (uint32_t task = 0; task < M * v5::quads; ++task) v5::push_opt(ar, tile, task);
        for (uint32_t tile = 0; tile < b::kTiles; ++tile) {
            float ybuf[w6::kMaxM * w6::kRows];
            std::fill(std::begin(ybuf), std::end(ybuf), vjf::as_f32(0x7f800001u));  // stale LDS is never read
            for (uint32_t row = 0; row < w6::kRows; ++row)          // octet leader of row r
                for (uint32_t m = 0; m < M; ++m) {
                    const float y = R.y[m * D + tile * w6::kRows + row];
                    R.part_new[m * D + tile * w6::kRows + row] = y;  // tb_store_f32(d.y_a, ...)
                    ybuf[m * w6::kRows + row] = y;
                }
            for (uint32_t task = 0; task < M * v5::pushes; ++task) w6::push_rows(an, tile, task, ybuf);
            flags[r][tile] = missing_peer && r == 1 ? epoch - 1 : epoch;
        }
    }
    for (uint32_t r = 0; r < T; ++r) VJ_CHECK(rx_ref[r] == rx_new[r]);
    // Every bank also matches the scalar FP16 wire definition.
    for (uint32_t r = 0; r < T; ++r)
        for (uint32_t s = 0; s < T; ++s)
            for (uint32_t i = 0; i < n; i += 2)
                VJ_CHECK(rx_new[r][((epoch & 1u) * T + s) * pitch + i / 2] ==
                         (vjf::f2h(rk[s].y[i]) | (uint32_t(vjf::f2h(rk[s].y[i + 1])) << 16)));
    // Consume on every rank (identical finish for both paths).
    for (bool fused : {false, true})
        for (uint32_t r = 0; r < T; ++r) {
            const sp::ArArgs a = args(r, fused);
            v5::Weights mix[4 * sp::kArV5MaxM];
            if (hc)
                for (uint32_t mk = 0; mk < 4 * M; ++mk) mix[mk] = v5::weights(comb.data(), post.data(), mk);
            for (uint32_t tile = 0; tile < b::kTiles; ++tile) {
                bool ok = epoch != 0;
                for (auto& src : flags) ok &= vegajet::bar0::epoch_reached(src[tile], epoch);
                if (!ok) *reinterpret_cast<uint32_t*>(a.status) = 2;
                for (uint32_t tid = 0; tid < (fused ? w6::kThreads : sp::kArV5Threads); ++tid) {
                    if (fused) v5::finish_opt_t<false, w6::kThreads>(a, tile, tid, ok, mix);
                    else v5::finish_opt(a, tile, tid, ok, mix);
                }
            }
        }
    for (uint32_t r = 0; r < T; ++r) {
        auto& R = rk[r];
        VJ_CHECK(!memcmp(R.part_ref.data(), R.part_new.data(), n * sizeof(float)));
        VJ_CHECK(!memcmp(R.hc_ref.data(), R.hc_new.data(), n * sizeof(v5::F4)));
        VJ_CHECK(!memcmp(R.scr_ref->failed, R.scr_new->failed, sizeof(R.scr_ref->failed)));
        VJ_CHECK(R.status_ref == R.status_new && R.status_ref == (missing_peer ? 2u : 0u));
        for (uint32_t t = 0; t < std::size(R.scr_new->failed); ++t)
            VJ_CHECK(R.scr_new->failed[t] == (t < b::kTiles ? uint32_t(missing_peer) : 0xfeedu));
        // HC really moved (guards against a vacuous comparison).
        if (hc && !missing_peer) VJ_CHECK(memcmp(R.h.data(), R.hc_new.data(), 4 * n * sizeof(float)) != 0);
    }
    // Negative control: one flipped FP16 bit in source 1's wire word for (tile 0, token 0, cols 0..1)
    // must change tile 0 / task 0's HC result when replayed on the original HC planes.
    if (hc && !missing_peer) {
        sp::ArArgs a = args(0, true);
        std::vector<v5::F4> fresh(n);
        memcpy(fresh.data(), rk[0].h.data(), 4 * n * sizeof(float));
        a.hc = uintptr_t(fresh.data());
        v5::Weights mix[4 * sp::kArV5MaxM];
        for (uint32_t mk = 0; mk < 4 * M; ++mk) mix[mk] = v5::weights(comb.data(), post.data(), mk);
        const size_t word = size_t((epoch & 1u) * T + 1) * pitch;
        rx_new[0][word] ^= 0x0400u;
        v5::consume(a, 0, 0, mix);
        rx_new[0][word] ^= 0x0400u;
        bool differs = false;
        for (uint32_t k = 0; k < 4; ++k)
            differs |= memcmp(&fresh[k * (D / 4)], &rk[0].hc_ref[k * (D / 4)], sizeof(v5::F4)) != 0;
        VJ_CHECK(differs);
        // And the unflipped replay reproduces the reference exactly.
        memcpy(fresh.data(), rk[0].h.data(), 4 * n * sizeof(float));
        v5::consume(a, 0, 0, mix);
        for (uint32_t k = 0; k < 4; ++k)
            VJ_CHECK(!memcmp(&fresh[k * (D / 4)], &rk[0].hc_ref[k * (D / 4)], sizeof(v5::F4)));
    }
}

// ------------------------------------------------------------------------- dense row ownership
// Independent signed-nibble oracle, walking the two octets per vjburst slice.
// Compare a complete 128-row tile, including inactive token padding at M=7..11.
void wide_dense(uint32_t M, uint32_t cols) {
    constexpr unsigned F = vjdensev3::kW4A4;
    const unsigned blocks = cols / 32;
    std::mt19937 rng(M * cols);
    Words w(w6::kRows * blocks * 4), x(M * blocks * 4);
    std::vector<uint16_t> ws(w6::kRows * blocks);
    Floats xs(M * blocks * 2);
    for (auto& i : w) i = rng();
    for (auto& i : x) i = rng();
    for (auto& i : ws) i = 0x2000 + rng() % 6000;
    for (auto& i : xs) i = float(rng() >> 8) * 0x1p-24f;
    vjsol::DualArgs a{};
    a.M = M; a.cols = cols; a.x = uintptr_t(x.data()); a.xs = uintptr_t(xs.data());
    a.x_tok_bytes = blocks * 16; a.xs_tok_bytes = blocks * 8;
    const auto weights = vjsol::tb_make_srd(uintptr_t(w.data())), scales = vjsol::tb_make_srd(uintptr_t(ws.data()));
    float acc[w6::kThreads][12]{};
    for (unsigned base = 0; base < blocks; base += 32) {
        vjsol::Tile<12, F> tile{};
        for (unsigned t = 0; t < w6::kThreads; ++t) vjsol::stage(tile, a, t, base);
        for (unsigned t = 0; t < w6::kThreads; ++t)
            vjsol::product_wide(tile, weights, scales, t / 8 * blocks + base + t % 8, t % 8, acc[t]);
    }
    auto nibble = [](const Words& data, unsigned block, unsigned i) {
        return int(((data[block * 4 + i / 8] >> (4 * (i % 8))) & 15u) ^ 8u) - 8;
    };
    for (unsigned r = 0; r < w6::kRows; ++r)
        for (unsigned m = 0; m < 12; ++m) {
            float ref[8]{};
            for (unsigned b = 0; b < blocks; ++b) {
                unsigned wi = r * blocks + b, xi = (m < M ? m : 0) * blocks + b;
                int dot = 0;
                for (unsigned i = 0; i < 32; ++i) dot += nibble(w, wi, i) * nibble(x, xi, i);
                ref[b % 8] = fmaf(float(dot), vjsol::tb_f16(ws[wi]) * xs[2 * xi], ref[b % 8]);
            }
            auto* lanes = acc + 8 * r;
            for (unsigned l = 0; l < 8; ++l)
                VJ_CHECK(!memcmp(&ref[l], &lanes[l][m], sizeof(float)));
            for (unsigned d = 4; d; d /= 2)
                for (unsigned l = 0; l < d; ++l) {
                    ref[l] += ref[l + d];
                    lanes[l][m] += lanes[l + d][m];
                }
            VJ_CHECK(!memcmp(ref, &lanes[0][m], sizeof(float)));
        }
}

void dense_mapping() {
    for (unsigned M = 7; M <= 12; ++M)
        for (unsigned cols : {2048u, 3072u}) wide_dense(M, cols);
    for (uint32_t cols : {2048u, 3072u, 4096u, uint32_t(vjdensev3::kMaxCols)}) {
        const uint32_t blocks = cols / 32;
        VJ_CHECK(blocks % w6::kSliceBlocks == 0 && uint64_t(D) * blocks < (1ull << 32));
        for (uint32_t row = 0; row < D; ++row)
            for (uint32_t lane = 0; lane < 8; ++lane) {
                // dense_v5: bx = row / 24, tid = (row % 24) * 8 + lane, row = bx * 24 + tid / 8.
                const uint32_t bx = row / vjsol::rows, t5 = (row % vjsol::rows) * 8 + lane;
                const uint32_t ref = (bx * vjsol::rows + t5 / 8) * blocks + lane;
                // v6: tile = row / 128, tid = (row % 128) * 8 + lane, rb = __umul24(tile*128 + tid/8, blocks) + tid%8.
                const uint32_t tile = row / w6::kRows, t6 = (row % w6::kRows) * 8 + lane;
                const uint32_t rb = (tile * w6::kRows + t6 / 8) * blocks + t6 % 8;
                VJ_CHECK(ref == rb && t5 % 8 == t6 % 8 && tile < w6::kTiles);
                for (uint32_t base = 0; base < blocks; base += w6::kSliceBlocks)
                    VJ_CHECK(blocks - base >= 32u);  // every slice full: product_full == product
            }
    }
    // Token staging is independent of the WG: tid / 32 selects the token for tid < M * 32 in both grids.
    for (uint32_t M = 2; M <= 6; ++M) VJ_CHECK(M * 32u <= vjsol::threads && M * 32u <= w6::kThreads);
}

// ------------------------------------------------------------------------- host fusion pass
constexpr uint64_t kDense4 = 0x1100, kDense6 = 0x1200, kAr = 0x2000, kArOpt = 0x2100, kF4 = 0x3100, kF6 = 0x3200;
constexpr uint64_t kOther = 0x9900, kDense12 = 0x1300, kF12 = 0x3300;
std::map<std::string, uint64_t> kernel_map(bool with_fused = true) {
    std::map<std::string, uint64_t> km{{vjsol::dense[0][0], kDense4}, {vjsol::dense[1][0], kDense6},
                                       {vjsol::dense[0][2], 0x1400}, {sp::kArV5Kernel, kAr},
                                       {sp::kArV5OptKernel, kArOpt}};
    km[vjburst::dense[0]] = kDense12;
    if (with_fused) { km[w6::kSymbols[0]] = kF4; km[w6::kSymbols[1]] = kF6; km[w6::kSymbols[2]] = kF12; }
    return km;
}
struct Layer {
    vjsol::DualArgs d{};
    sp::ArArgs a{};
};
Layer layer(uint32_t M, uint64_t base, uint32_t cols = 3072) {
    Layer L;
    auto& d = L.d;
    d.w_a = base + 0x10000000; d.ws_a = base + 0x18000000;
    d.x = base + 0x20000000; d.xs = base + 0x21000000;
    d.y_a = base + 0x30000000;
    d.rows_a = D; d.cols = cols; d.format = vjdensev3::kW4A4; d.flags = 0; d.M = M;
    d.x_tok_bytes = cols / 2; d.xs_tok_bytes = cols / 32 * 8; d.y_a_tok_bytes = D * 4;
    auto& a = L.a;
    a.partial = d.y_a; a.hc = base + 0x40000000; a.post = base + 0x50000000; a.comb = base + 0x50001000;
    a.rx = 0x60000000; a.flag = 0x70000000; a.status = 0x71000000; a.scratch = 0x72000000;
    for (uint32_t p = 0; p < T; ++p) { a.peer_rx[p] = 0x60000000 + p * 0x1000000; a.peer_flag[p] = 0x70000000 + p * 0x100000; }
    a.M = M; a.me = 1; a.epoch = 0; a.write_out = 0;
    return L;
}
BatchDispatch dense_packet(uint32_t M, const vjsol::DualArgs& d) {
    BatchDispatch p;
    p.kernel_object = M > 6 ? kDense12 : M > 4 ? kDense6 : kDense4;
    p.wg_x = vjsol::threads; p.grid_x = vjsol::grid(d) * vjsol::threads;
    p.kernarg_bytes = sizeof d;
    memcpy(p.kernarg, &d, sizeof d);
    return p;
}
BatchDispatch ar_packet(const sp::ArArgs& a, uint32_t epoch, bool opt = true) {
    BatchDispatch p;
    p.kernel_object = opt ? kArOpt : kAr;
    p.wg_x = sp::kArV5Threads; p.grid_x = b::kTiles * sp::kArV5Threads;
    sp::ArArgs e = a;
    e.epoch = epoch;
    p.kernarg_bytes = sizeof e;
    memcpy(p.kernarg, &e, sizeof e);
    p.system_collective = p.bar0_collective = 1; p.bar0_uc = 1;
    p.bar0_tiles = b::kTiles; p.bar0_epoch = epoch; p.bar0_va = a.partial;
    return p;
}
BatchDispatch other(uint32_t tag) {
    BatchDispatch p;
    p.kernel_object = kOther + tag; p.grid_x = 256; p.kernarg_bytes = 8;
    return p;
}
bool is_coprune(const Patch& p) { return p.kind == Patch::Coprune; }
bool same(const BatchDispatch& x, const BatchDispatch& y) {
    return x.kernel_object == y.kernel_object && x.grid_x == y.grid_x && x.wg_x == y.wg_x &&
           x.kernarg_bytes == y.kernarg_bytes && !memcmp(x.kernarg, y.kernarg, sizeof x.kernarg) &&
           x.barrier == y.barrier && x.system_collective == y.system_collective &&
           x.bar0_collective == y.bar0_collective && x.bar0_epoch == y.bar0_epoch && x.bar0_tiles == y.bar0_tiles;
}

void fusion_pass() {
    auto km = kernel_map();
    km[vjsol::prep] = 0x6000;
    setenv("VJ_DS41_VERIFY_M2_ULTRA", "1", 1);
    for (uint32_t m : {1u, 2u, 3u}) {
        km[m == 1 ? vjsol::dense_m1[0] : m == 2 ? vjsol::dense_m2[0] : vjultra::dense3[0]] = 0x4000 + m;
        km[m == 1 ? w6::kM1Symbol : vjultra::ar[m - 2]] = 0x5000 + m;
        const auto k = w6::kernels(km, m);
        const auto l = layer(m, 0);
        std::vector<BatchDispatch> ds{dense_packet(m, l.d), ar_packet(l.a, 7)};
        std::vector<Patch> ps{{Patch::Bar0, 1, offsetof(sp::ArArgs, epoch)}};
        VJ_CHECK(!w6::fuse_run(ds, 0, &ps, k, m, is_coprune)); // reject padded object
        ds.front().kernel_object = 0x4000 + m;
        VJ_CHECK(w6::fuse_run(ds, 0, &ps, k, m, is_coprune) == 1);
        VJ_CHECK(ds.size() == 1 && ds.front().kernel_object == 0x5000 + m && ps.front().packet == 0);
        for (unsigned mode : {0u, 1u, 2u, 3u}) {
            auto d = l.d;
            d.x = mode == 1 ? l.a.hc : 0x80000000u;
            d.x_tok_bytes = d.cols * 4;
            auto q = vjsol::prepare(d, l.d.x);
            if (mode == 2) q.scale += 16;
            BatchDispatch prep;
            prep.kernel_object = k.prep;
            prep.wg_x = vjsol::quant_threads;
            prep.grid_x = vjsol::quant_grid(q).x * prep.wg_x;
            prep.grid_y = m;
            prep.kernarg_bytes = sizeof q;
            std::memcpy(prep.kernarg, &q, sizeof q);
            ds = {prep, dense_packet(m, d), ar_packet(l.a, 7)};
            ds[1].kernel_object = k.dense;
            ps = {{Patch::Bar0, 2, offsetof(sp::ArArgs, epoch)}};
            if (mode == 3) ps.push_back({Patch::Position, 0, 0});
            VJ_CHECK(w6::fuse_run(ds, 0, &ps, k, m, is_coprune) == (mode ? 1u : 2u));
            VJ_CHECK(ds.size() == (mode ? 2u : 1u) && ps.front().packet == ds.size() - 1);
            w6::Args f;
            std::memcpy(&f, ds.back().kernarg, sizeof f);
            VJ_CHECK(w6::supported(f, m, !mode));
            VJ_CHECK(f.d.x == (mode ? d.x : q.src) && f.ar.epoch == 7);
        }
    }
    unsetenv("VJ_DS41_VERIFY_M2_ULTRA");
    // Exercise both rewrites in engine order, including the second epoch remap.
    km[vjverify::v3::kWoASymbol] = 0x8100;
    km[vjmega::kM1Symbol] = 0x8200;
    for (uint32_t groups : {2u, 3u}) {
        auto l = layer(1, 0, groups * 1024);
        const auto scratch = l.d.x;
        l.d.x = 0x80000000;
        l.d.x_tok_bytes = 4 * l.d.cols;
        auto q = vjsol::prepare(l.d, scratch);
        vjverify::v3::WoAArgs w{};
        w.scratch = scratch;
        w.base = {0x10, 0x90000000, q.src, 1, 1024, 4096, groups * 4096, q.cols, 2};
        BatchDispatch woa, prep;
        woa.kernel_object = 0x8100; woa.wg_x = 256; woa.grid_x = 128 * 256; woa.grid_y = groups;
        woa.kernarg_bytes = sizeof w; std::memcpy(woa.kernarg, &w, sizeof w);
        auto k = w6::kernels(km, 1);
        prep.kernel_object = k.prep; prep.wg_x = vjsol::quant_threads;
        prep.grid_x = vjsol::quant_grid(q).x * prep.wg_x;
        prep.kernarg_bytes = sizeof q; std::memcpy(prep.kernarg, &q, sizeof q);
        const auto mega = vjmega::kernels(km, 1, scratch, 32768);
        VJ_CHECK(mega.any());
        k.prep = 0;
        auto dense = dense_packet(1, l.d);
        dense.kernel_object = k.dense;
        std::vector<BatchDispatch> ds;
        std::vector<Patch> ps;
        for (unsigned i = 0; i < 40; ++i) {
            ds.insert(ds.end(), {woa, prep, dense, ar_packet(l.a, 1 + i)});
            ps.push_back({Patch::Bar0, 4*i + 3, offsetof(sp::ArArgs, epoch)});
        }
        VJ_CHECK(w6::fuse_run(ds, 0, &ps, k, 1, is_coprune) == 40);
        VJ_CHECK(vjmega::fuse_run(ds, 0, &ps, mega, 1, is_coprune) == 40 && ds.size() == 80);
        for (unsigned i = 0; i < 40; ++i) {
            VJ_CHECK(ps[i].packet == 2*i + 1 && ps[i].offset == 120);
            w6::Args f;
            std::memcpy(&f, ds[ps[i].packet].kernarg, sizeof f);
            VJ_CHECK(w6::supported(f, 1) && f.ar.epoch == i + 1 && f.d.x > scratch);
        }
    }
    for (uint32_t M = 2; M <= 12; ++M) {
        const auto k = w6::kernels(km, M);
        VJ_CHECK(k.any() && k.fused == (M <= 4 ? kF4 : M <= 6 ? kF6 : kF12) &&
                 k.dense == (M <= 4 ? kDense4 : M <= 6 ? kDense6 : kDense12));
        // Two layers in one run: [x] [quant] [dense] [ar] [tail] [quant] [dense] [ar_legacy] [tail].
        const Layer L0 = layer(M, 0), L1 = layer(M, 0x100000000ull, 2048);
        std::vector<BatchDispatch> ds{other(0), other(1), dense_packet(M, L0.d), ar_packet(L0.a, 7), other(2),
                                      other(3), dense_packet(M, L1.d), ar_packet(L1.a, 9, false), other(4)};
        const size_t begin = 1;
        std::vector<Patch> ps;
        Patch p0{Patch::Bar0, 2, offsetof(sp::ArArgs, epoch)}; p0.mirror_epoch = true;
        Patch p1{Patch::Position, 3, 0}; Patch p2{Patch::Bar0, 6, offsetof(sp::ArArgs, epoch)};
        Patch p3{Patch::Coprune, 7, 0}; p3.down_packet = 7;
        ps = {p0, p1, p2, p3};
        const auto before = ds;
        VJ_CHECK(w6::fuse_run(ds, begin, &ps, k, M, is_coprune) == 2 && ds.size() == before.size() - 2);
        VJ_CHECK(same(ds[0], before[0]) && same(ds[1], before[1]) && same(ds[3], before[4]) &&
                 same(ds[4], before[5]) && same(ds[6], before[8]));
        for (size_t f : {size_t(2), size_t(5)}) {
            const auto& fd = ds[f];
            const auto& ar = before[f == 2 ? 3 : 7];
            const auto& dn = before[f == 2 ? 2 : 6];
            VJ_CHECK(fd.kernel_object == k.fused && fd.wg_x == 1024 && fd.grid_x == 40 * 1024 && fd.grid_y == 1 &&
                     fd.kernarg_bytes == 232);
            VJ_CHECK(!memcmp(fd.kernarg, ar.kernarg, sizeof(sp::ArArgs)) &&
                     !memcmp(fd.kernarg + sizeof(sp::ArArgs), dn.kernarg, sizeof(vjsol::DualArgs)));
            VJ_CHECK(std::all_of(fd.kernarg + 232, fd.kernarg + sizeof fd.kernarg, [](uint8_t c) { return !c; }));
            VJ_CHECK(fd.barrier && fd.system_collective && fd.bar0_collective && !fd.bar0_tropical && fd.bar0_uc &&
                     fd.bar0_tiles == 40 && fd.bar0_epoch == ar.bar0_epoch && fd.bar0_va == ar.bar0_va);
            uint32_t e = 0;
            memcpy(&e, fd.kernarg + 120, 4);
            VJ_CHECK(e == ar.bar0_epoch);
            w6::Args fa;
            memcpy(&fa, fd.kernarg, sizeof fa);
            VJ_CHECK(w6::supported(fa, M <= 4 ? 4 : M <= 6 ? 6 : 12));
        }
        // Patches: relative to begin, remapped onto the fused packet / shifted successors.
        VJ_CHECK(ps[0].packet == 1 && ps[1].packet == 2 && ps[2].packet == 4 && ps[3].packet == 5 && ps[3].down_packet == 5);
        // The rewritten list still passes the engine's BAR0 batch preflight (monotonic epochs, SYSTEM scope).
        std::string why;
        VJ_CHECK(vegajet::vmengine::bar0_batch_preflight(ds, ds.size(), &why, 0, 0));
        // Idempotent: nothing left to fuse.
        VJ_CHECK(w6::fuse_run(ds, begin, &ps, k, M, is_coprune) == 0);
    }
    // V7 is opt-in even when both sets of symbols are present. Only exact
    // widths switch; the Mega peephole must still see the new consumer.
    for (const char* flag : {"0", "true", "1"}) {
        setenv("VJ_DS41_VERIFY_AR_V7", flag, 1);
        auto both = km;
        for (unsigned j = 0; j < 3; ++j) both[vjwar7::symbols[j]] = 0x9000 + j;
        for (unsigned m = 2; m <= 12; ++m) {
            auto k = w6::kernels(both, m);
            const unsigned j = m <= 4 ? 0 : m <= 6 ? 1 : 2;
            const bool v7 = flag[0] == '1' && (m == 4 || m == 6 || m == 12);
            const auto v6 = w6::kernels(km, m).fused;
            VJ_CHECK(v6 == km.at(w6::kSymbols[j]) && k.fused == (v7 ? 0x9000+j : v6));
            if (m <= 6) VJ_CHECK(vjmega::kernels(both,m,0x1000,32768).wobar == k.fused);
            std::vector<BatchDispatch> ds;
            std::vector<Patch> ps;
            for (unsigned i = 0; i < 40; ++i) {
                auto l = layer(m, 0, (i & 1) ? 2048 : 3072);
                ds.push_back(dense_packet(m, l.d));
                ds.push_back(ar_packet(l.a, i+1));
                ps.push_back({Patch::Bar0, 2*i+1, offsetof(sp::ArArgs, epoch)});
            }
            VJ_CHECK(w6::fuse_run(ds, 0, &ps, k, m, is_coprune) == 40 && ds.size() == 40);
            for (unsigned i = 0; i < 40; ++i)
                VJ_CHECK(ds[i].kernel_object == k.fused && ds[i].bar0_epoch == i+1 &&
                         ds[i].wg_x == 1024 && ds[i].grid_x == 40960 && ds[i].kernarg_bytes == 232 &&
                         ps[i].packet == i && ps[i].offset == 120);
            std::string why;
            VJ_CHECK(vegajet::vmengine::bar0_batch_preflight(ds, ds.size(), &why, 0, 0));
        }
    }
    unsetenv("VJ_DS41_VERIFY_AR_V7");
    // Full wide run: one collective per layer and no lost epoch patches.
    for (unsigned m = 7; m <= 12; ++m) {
        std::vector<BatchDispatch> ds;
        std::vector<Patch> ps;
        for (unsigned i = 0; i < 40; ++i) {
            auto l = layer(m, 0);
            ds.push_back(dense_packet(m, l.d));
            ds.push_back(ar_packet(l.a, i + 1));
            ps.push_back({Patch::Bar0, 2 * i + 1, offsetof(sp::ArArgs, epoch)});
        }
        VJ_CHECK(w6::fuse_run(ds, 0, &ps, w6::kernels(km, m), m, is_coprune) == 40 && ds.size() == 40);
        for (unsigned i = 0; i < 40; ++i)
            VJ_CHECK(ds[i].kernel_object == kF12 && ds[i].bar0_epoch == i + 1 && ps[i].packet == i);
    }
    // ---- declines: each leaves the run byte-identical ----
    const uint32_t M = 6;
    const auto k = w6::kernels(km, M);
    auto declines = [&](std::vector<BatchDispatch> ds, std::vector<Patch> ps, const w6::Kernels& kk, uint32_t m) {
        const auto before = ds;
        const auto pbefore = ps;
        const uint32_t removed = w6::fuse_run(ds, 0, &ps, kk, m, is_coprune);
        bool ok = removed == 0 && ds.size() == before.size();
        for (size_t i = 0; ok && i < ds.size(); ++i) ok = same(ds[i], before[i]);
        for (size_t i = 0; ok && i < ps.size(); ++i) ok = ps[i].packet == pbefore[i].packet;
        return ok;
    };
    const Layer L = layer(M, 0);
    auto pair = [&](const Layer& l, uint32_t m = 6) {
        return std::vector<BatchDispatch>{dense_packet(m, l.d), ar_packet(l.a, 5)};
    };
    VJ_CHECK(!declines(pair(L), {}, k, M));                           // control: this one fuses
    VJ_CHECK(declines(pair(L), {Patch{Patch::Position, 0, 0}}, k, M)); // patch on the dense packet
    VJ_CHECK(declines(pair(L), {}, w6::Kernels{}, M));                // flag off / symbols missing
    VJ_CHECK(declines(pair(L), {}, w6::kernels(kernel_map(false), M), M));
    VJ_CHECK(!w6::kernels(km, 13).any() && !w6::kernels(kernel_map(false), 7).any() && w6::kernels(km, 1).any() && !w6::kernels(kernel_map(), 1).any());
    {   // M = 12 / 7: never match the narrow kernel table.
        Layer l12 = layer(12, 0);
        VJ_CHECK(declines(pair(l12, 12), {}, k, 12) && declines(pair(layer(7, 0), 7), {}, k, 7));
    }
    auto mutate = [&](auto f) { Layer l = layer(M, 0); f(l); return declines(pair(l), {}, k, M); };
    VJ_CHECK(mutate([](Layer& l) { l.a.write_out = 1; l.a.out = l.a.partial; }));   // MoE combine AR
    VJ_CHECK(mutate([](Layer& l) { l.a.partial += 64; }));                            // partial != y_a
    VJ_CHECK(mutate([](Layer& l) { l.d.cols = 1280; l.d.x_tok_bytes = 640; }));       // K not whole slices
    VJ_CHECK(mutate([](Layer& l) { l.d.cols = vjdensev3::kMaxCols + 1024; l.d.x_tok_bytes = l.d.cols / 2; }));  // > kMaxCols
    VJ_CHECK(mutate([](Layer& l) { l.d.format = vjdensev3::kW4A8; }));                 // codec
    VJ_CHECK(mutate([](Layer& l) { l.d.flags = vjdensev3::kFuseQ; }));                 // fused-quant dense
    VJ_CHECK(mutate([](Layer& l) { l.d.rows_b = 24; l.d.w_b = l.d.w_a; }));            // paired dense
    VJ_CHECK(mutate([](Layer& l) { l.d.rows_a = 4096; }));                            // not a full D projection
    VJ_CHECK(mutate([](Layer& l) { l.d.y_a_tok_bytes = D * 4 + 64; }));               // partial pitch
    VJ_CHECK(mutate([](Layer& l) { l.d.M = 5; }));                                    // token count mismatch
    VJ_CHECK(mutate([](Layer& l) { l.a.hc = l.d.x; }));                                // HC aliases dense input
    VJ_CHECK(mutate([](Layer& l) { l.a.hc = l.d.ws_a + 64; }));                        // HC aliases weights
    VJ_CHECK(mutate([](Layer& l) { l.a.rx = l.d.xs; }));                               // RX aliases dense input
    VJ_CHECK(mutate([](Layer& l) { l.a.hc = l.a.partial + 16; }));                     // HC aliases partial
    VJ_CHECK(mutate([](Layer& l) { l.a.peer_rx[2] = 0; }));                            // missing peer bank
    VJ_CHECK(mutate([](Layer& l) { l.a.hc += 8; }));                                   // misaligned HC
    {   // AR packet shape / collective metadata.
        auto ds = pair(L); ds[1].bar0_collective = 0; VJ_CHECK(declines(ds, {}, k, M));
        ds = pair(L); ds[1].system_collective = 0; VJ_CHECK(declines(ds, {}, k, M));
        ds = pair(L); ds[1].bar0_tiles = 64; VJ_CHECK(declines(ds, {}, k, M));
        ds = pair(L); ds[1].grid_x = 60 * 256; VJ_CHECK(declines(ds, {}, k, M));
        ds = pair(L); ds[1].kernel_object = kOther; VJ_CHECK(declines(ds, {}, k, M));
        ds = pair(L); ds[0].kernel_object = kDense4; VJ_CHECK(declines(ds, {}, k, M));  // wrong width object
        ds = pair(L); ds[0].grid_x += 192; VJ_CHECK(declines(ds, {}, k, M));
        ds = pair(L); ds.insert(ds.begin() + 1, other(7)); VJ_CHECK(declines(ds, {}, k, M));  // not adjacent
        ds = pair(L); std::swap(ds[0], ds[1]); VJ_CHECK(declines(ds, {}, k, M));             // wrong order
    }
}

void wob_moe_pass() {
    for (unsigned m = 2; m <= 12; ++m) {
        auto km = kernel_map();
        km[vjpmc::hc(m)] = 0x8100;
        km[vjwmo::names[m <= 4 ? 0 : m <= 6 ? 1 : 2]] = 0x8200;
        auto l = layer(m, 0);
        auto d = ar_packet(l.a, 7);
        d.kernel_object = km[w6::symbol(m)];
        if (m <= 3) {
            d.kernel_object = km[vjultra::ar[m-2]] = 0x8300;
            l.d.flags = vjdensev3::kFuseQ;
            l.d.xs = l.d.xs_tok_bytes = 0;
            l.d.x_tok_bytes = 4*l.d.cols;
        }
        l.a.epoch = 7;
        const w6::Args f{l.a, l.d};
        d.wg_x = 1024; d.grid_x = 40*1024; d.kernarg_bytes = sizeof f;
        memcpy(d.kernarg, &f, sizeof f);
        sp::CombinedArgs c{{l.a.hc, 0x90000000, 0x91000000, 0x92000000, 0x93000000, 0x94000000,
                           0x95000000, 0x96000000, 0x97000000, 0x98000000, 0, 0, 0, 0,
                           l.a.status, l.a.scratch, 1e-6f, 1e-5f, m, 1}, 0x99000000};
        BatchDispatch p;
        p.kernel_object = 0x8100; p.kernarg_bytes = sizeof c;
        p.grid_x = (m <= 6 ? sp::kPmcBlocks : sp::kSuperBlocks)*256; p.grid_y = m;
        memcpy(p.kernarg, &c, sizeof c);
        std::vector<BatchDispatch> ds{other(1)};
        std::vector<Patch> ps;
        for (unsigned i = 0; i < 40; ++i) {
            ds.insert(ds.end(), {d, p, other(2), other(3)});
            ps.push_back({Patch::Bar0, i*4u, 120});
            ps.push_back({Patch::Coprune, i*4u+2}); ps.back().down_packet = i*4u+3;
        }
        VJ_CHECK(vjwmo::fold(ds, 1, ps, km, m, c.arrivals) == 40 && ds.size() == 121);
        for (unsigned i = 0; i < 40; ++i) {
            const auto& pkt = ds[1+i*3];
            VJ_CHECK(pkt.kernel_object == 0x8200 && pkt.kernarg_bytes == sizeof(vjwmo::Args));
            VJ_CHECK(pkt.system_collective && pkt.bar0_collective && pkt.bar0_uc && pkt.bar0_tiles == 40);
            VJ_CHECK(ps[2*i].packet == i*3 && ps[2*i].offset == 120);
            VJ_CHECK(ps[2*i+1].packet == i*3+1 && ps[2*i+1].down_packet == i*3+2);
            vjwmo::Args a;
            memcpy(&a, pkt.kernarg, sizeof a);
            auto orig = a.wob(); auto hc = a.hc();
            VJ_CHECK(!memcmp(&orig, &f, sizeof f) && !memcmp(&hc, &c.hc, sizeof hc));
        }
        ds = {d,p}; ps = {{Patch::Position,1}};
        VJ_CHECK(!vjwmo::fold(ds, 0, ps, km, m, c.arrivals));
        ps.clear(); ds[1].kernel_object = 0xdead;
        VJ_CHECK(!vjwmo::fold(ds, 0, ps, km, m, c.arrivals));
        ds[1] = p; ds[0].bar0_tiles = 41;
        VJ_CHECK(!vjwmo::fold(ds, 0, ps, km, m, c.arrivals));
    }
}
} // namespace

int main() {
    wob_moe_pass();
    abi_and_selection();
    uint32_t replays = 0;
    for (uint32_t M = 1; M <= 12; ++M)
        for (bool hc : {false, true}) {
            for (uint32_t epoch : {1u, 2u, 0x7fffffffu, 0xffffffffu}) {
                tp3_parity(M, hc, epoch, false);
                ++replays;
            }
            tp3_parity(M, hc, 3u, true);
            ++replays;
        }
    dense_mapping();
    fusion_pass();
    std::printf("AR_V6: %u TP=3 fused-vs-two-kernel replays (M=1..12, both banks, HC on/off, timeout) bit-exact; "
                "wide W4A4 oracle, row map, 40-layer fusion and declines passed\n", replays);
    return 0;
}
