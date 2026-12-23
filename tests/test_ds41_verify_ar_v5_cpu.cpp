// SPDX-License-Identifier: AGPL-3.0-only
// Replay the V5 device lane bodies on host memory. Only the barrier and UC
// flag wait are simulated; the oracle follows ar_post_m's scalar ordering.
#include "core/vm_ds41_dispatch.hpp"
#include "core/ds41_dispatch_hot.hpp"
#include "ops/kernels/vj_ds41_verify_ar_post_v5.hpp"
#include "tests/test_common.hpp"
#include <algorithm>
#include <array>
#include <memory>
#include <random>

namespace {
namespace sp = vjds41split;
namespace v5 = sp::v5;
namespace b = vjds41batch;
namespace dispatch = vegajet::vmds41;
constexpr uint32_t D = b::kDim, T = b::kTp;
using Floats = std::vector<float>;
using Words = std::vector<uint32_t>;

void selection() {
    for (const char* key : {"VJ_DS41_VERIFY_AR_POST_V2", "VJ_DS41_VERIFY_AR_POST_V3", "VJ_DS41_VERIFY_AR_V4",
                            "VJ_DS41_VERIFY_AR_V5"}) unsetenv(key);
    VJ_CHECK(dispatch::verify_ar_from_env().version == dispatch::VerifyAr::V1);
    setenv("VJ_DS41_VERIFY_AR_V5", "on", 1);
    VJ_CHECK(dispatch::verify_ar_from_env().version == dispatch::VerifyAr::V1);
    setenv("VJ_DS41_VERIFY_AR_V5", "1", 1);
    const auto v = dispatch::verify_ar_from_env();
    VJ_CHECK(v.version == dispatch::VerifyAr::V5 && v.tiles == 40 && v.threads == 256);
    VJ_CHECK(!strcmp(dispatch::verify_ar_symbol(), sp::kArV5Kernel));
    VJ_CHECK(!strcmp(dispatch::verify_split_objects(true)[0], sp::kArV5Object));
    sp::ArArgs a{};
    a.rx = a.partial = a.out = 16;
    a.write_out = 1;
    for (auto& peer : a.peer_rx) peer = 32;
    for (a.M = 1; a.M <= 13; ++a.M) VJ_CHECK(sp::ar_v5_supported(a) == (a.M >= 1 && a.M <= 12));
    a.M = 6;
    for (auto p : {&a.rx, &a.partial, &a.out, &a.hc, &a.peer_rx[2]}) {
        *p += 8;
        VJ_CHECK(!sp::ar_v5_supported(a));
        *p -= 8;
    }
    // AR_OPT is opt-in, default OFF, and drives both quad-mapped V5 kernels.
    unsetenv("VJ_DS41_VERIFY_AR_OPT");
    VJ_CHECK(!vegajet::vmengine::ds41hot::ds41_verify_ar_opt_on());
    setenv("VJ_DS41_VERIFY_AR_OPT", "0", 1);
    VJ_CHECK(!vegajet::vmengine::ds41hot::ds41_verify_ar_opt_on());
    setenv("VJ_DS41_VERIFY_AR_OPT", "1", 1);
    VJ_CHECK(vegajet::vmengine::ds41hot::ds41_verify_ar_opt_on());
    VJ_CHECK(!strcmp(sp::kArV5OptKernel, "vj_ds41_verify_ar_post_v5_opt"));
    unsetenv("VJ_DS41_VERIFY_AR_OPT");
}

// v1: even/odd FP16 words, serial tokens and four scalar HC snapshots.
void scalar(const Words& rx, uint32_t M, uint32_t epoch, bool moe, bool hc,
            const Floats& post, const Floats& comb, Floats& h, Floats& out) {
    const uint32_t pitch = M * D / 2;
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t col = 0; col < D; ++col) {
            const uint32_t i = m * D + col, j = 4 * m * D + col;
            float f = 0;
            for (uint32_t r = 0; r < T; ++r) {
                const uint32_t word = rx.at(((epoch & 1u) * T + r) * pitch + i / 2);
                const float val = vjf::h2f(uint16_t(word >> (16 * (col & 1u))));
                f = moe && !r ? val : f + val;
            }
            if (moe) out[i] = f;
            if (!hc) continue;
            const float q[] = {h[j], h[j+D], h[j+2*D], h[j+3*D]};
            for (uint32_t k = 0; k < 4; ++k) {
                const auto c = comb.data() + 16 * m + k;
                // gfx906 ar_post_m rounds the second product first for MoE.
                float s = moe ? fmaf(c[0], q[0], c[4] * q[1]) : fmaf(c[4], q[1], fmaf(c[0], q[0], 0.f));
                s = fmaf(c[8], q[2], s);
                s = fmaf(c[12], q[3], s);
                h[j + k * D] = fmaf(post[4 * m + k], f, s);
            }
        }
    }
}

void parity(uint32_t M, bool moe, bool hc, uint32_t epoch, uint32_t initial_status, bool missing_peer = false) {
    const uint32_t n = M * D, pitch = n / 2;
    std::mt19937 rng(914 + M);
    auto fill = [&](Floats& v) { for (auto& x : v) x = float(rng() >> 8) * 0x1p-22f - 2.f; };
    Floats partial(n), h(4*n), out(n, -37.f), post(4*M), comb(16*M);
    fill(h); fill(post); fill(comb);
    std::vector<v5::F4> got_h(n), got_out(n/4);
    memcpy(got_h.data(), h.data(), h.size() * sizeof(float));
    memcpy(got_out.data(), out.data(), out.size() * sizeof(float));
    Words expected(2*T*pitch, 0xdeadbeefu);
    std::array<Words, T> rx{expected, expected, expected};
    sp::ArArgs a{};
    a.M = M; a.write_out = moe; a.epoch = epoch;
    a.partial = uintptr_t(partial.data());
    a.hc = hc ? uintptr_t(got_h.data()) : 0;
    a.post = uintptr_t(post.data()); a.comb = uintptr_t(comb.data());
    auto scratch = std::make_unique<sp::Scratch>();
    auto& failed = scratch->failed;
    std::fill_n(failed, std::size(failed), 0xfeedu);
    uint32_t status = initial_status;
    a.status = uintptr_t(&status);
    if (moe) a.out = uintptr_t(got_out.data());
    else a.scratch = uintptr_t(scratch.get());
    for (uint32_t p = 0; p < T; ++p) a.peer_rx[p] = uintptr_t(rx[p].data());
    a.rx = a.peer_rx[0];
    VJ_CHECK(sp::ar_v5_supported(a));
    const bool abort_down = v5::reject_partial(a);
    VJ_CHECK(abort_down == (moe && initial_status));
    uint32_t flags[T][b::kTiles]{};
    for (uint32_t r = 0; r < T; ++r) {
        fill(partial);
        partial[0] = -0.f; partial[1] = 0x1p-24f; partial[2] = 1.f + 0x1p-11f;
        partial[3] = 1.f + 3 * 0x1p-11f; partial[4] = vjf::as_f32(0xffc00000u);
        if (abort_down) continue; // reject before publication
        a.me = r;
        for (uint32_t tile = 0; tile < b::kTiles; ++tile) {
            for (uint32_t tid = 0; tid < M * v5::pushes; ++tid) v5::push(a, tile, tid);
            flags[r][tile] = missing_peer && r == 1 ? epoch - 1 : epoch;
        }
        for (uint32_t i = 0; i < n; i += 2)
            expected[((epoch & 1u) * T + r) * pitch + i/2] =
                vjf::f2h(partial[i]) | (uint32_t(vjf::f2h(partial[i+1])) << 16);
    }
    for (const auto& peer : rx) VJ_CHECK(peer == expected); // both banks, all peers and columns

    v5::Weights mix[4*sp::kArV5MaxM];
    if (hc && !abort_down)
        for (uint32_t mk = 0; mk < M*4; ++mk) mix[mk] = v5::weights(comb.data(), post.data(), mk);
    for (uint32_t tile = 0; tile < b::kTiles && !abort_down; ++tile) {
        // Epoch zero publishes but fails leader_wait; 2 tests successful bank zero.
        bool ok = epoch != 0;
        for (auto& rank : flags) ok &= vegajet::bar0::epoch_reached(rank[tile], epoch);
        if (!ok) status = 2;
        for (uint32_t tid = 0; tid < sp::kArV5Threads; ++tid) v5::finish(a, tile, tid, ok, mix);
    }
    const bool timeout = epoch == 0 || missing_peer;
    VJ_CHECK(status == (abort_down ? initial_status : timeout ? 2 : initial_status));
    for (uint32_t t = 0; t < std::size(failed); ++t)
        VJ_CHECK(failed[t] == (!moe && t < 40 ? uint32_t(timeout) : 0xfeedu));
    if (!abort_down && !timeout) scalar(expected, M, epoch, moe, hc, post, comb, h, out);
    VJ_CHECK(!memcmp(h.data(), got_h.data(), 4*n*sizeof(float)));
    VJ_CHECK(!memcmp(out.data(), got_out.data(), n*sizeof(float)));
    if (moe && !timeout && !abort_down) {
        VJ_CHECK(vjf::as_u32(out[0]) == 0x80000000u);
        // Negative control: corrupt rank 2 in the live bank and replay one quad.
        rx[0][((epoch & 1u) * T + 2) * pitch] ^= 0x3c00u;
        v5::consume(a, 0, 0, mix);
        VJ_CHECK(memcmp(out.data(), got_out.data(), sizeof(v5::F4)) != 0);
    }
}

// Replay the AR_OPT quad-mapped push/finish on host memory.  Every wire byte, output
// float, HC float and verdict must match the scalar V5 oracle across all TP=3 ranks.
void opt_parity(uint32_t M, bool moe, bool hc, uint32_t epoch, uint32_t initial_status, bool missing_peer = false) {
    const uint32_t n = M * D, pitch = n / 2;
    std::mt19937 rng(1914 + M);
    auto fill = [&](Floats& v) { for (auto& x : v) x = float(rng() >> 8) * 0x1p-22f - 2.f; };
    Floats partial(n), h(4*n), out(n, -37.f), post(4*M), comb(16*M);
    fill(h); fill(post); fill(comb);
    std::vector<v5::F4> got_h(n), got_out(n/4);
    memcpy(got_h.data(), h.data(), h.size() * sizeof(float));
    memcpy(got_out.data(), out.data(), out.size() * sizeof(float));
    Words expected(2*T*pitch, 0xdeadbeefu);
    std::array<Words, T> rx{expected, expected, expected};
    sp::ArArgs a{};
    a.M = M; a.write_out = moe; a.epoch = epoch;
    a.partial = uintptr_t(partial.data());
    a.hc = hc ? uintptr_t(got_h.data()) : 0;
    a.post = uintptr_t(post.data()); a.comb = uintptr_t(comb.data());
    auto scratch = std::make_unique<sp::Scratch>();
    auto& failed = scratch->failed;
    std::fill_n(failed, std::size(failed), 0xfeedu);
    uint32_t status = initial_status;
    a.status = uintptr_t(&status);
    if (moe) a.out = uintptr_t(got_out.data());
    else a.scratch = uintptr_t(scratch.get());
    for (uint32_t p = 0; p < T; ++p) a.peer_rx[p] = uintptr_t(rx[p].data());
    a.rx = a.peer_rx[0];
    VJ_CHECK(sp::ar_v5_supported(a));
    const bool abort_down = v5::reject_partial(a);
    VJ_CHECK(abort_down == (moe && initial_status));
    uint32_t flags[T][b::kTiles]{};
    for (uint32_t r = 0; r < T; ++r) {
        fill(partial);
        partial[0] = -0.f; partial[1] = 0x1p-24f; partial[2] = 1.f + 0x1p-11f;
        partial[3] = 1.f + 3 * 0x1p-11f; partial[4] = vjf::as_f32(0xffc00000u);
        if (abort_down) continue;
        a.me = r;
        for (uint32_t tile = 0; tile < b::kTiles; ++tile) {
            // The kernel loops task = tid; task < M * quads; task += 256; every task runs once.
            for (uint32_t task = 0; task < M * v5::quads; ++task) v5::push_opt(a, tile, task);
            flags[r][tile] = missing_peer && r == 1 ? epoch - 1 : epoch;
        }
        for (uint32_t i = 0; i < n; i += 2)
            expected[((epoch & 1u) * T + r) * pitch + i/2] =
                vjf::f2h(partial[i]) | (uint32_t(vjf::f2h(partial[i+1])) << 16);
    }
    for (const auto& peer : rx) VJ_CHECK(peer == expected);
    v5::Weights mix[4*sp::kArV5MaxM];
    if (hc && !abort_down)
        for (uint32_t mk = 0; mk < M*4; ++mk) mix[mk] = v5::weights(comb.data(), post.data(), mk);
    for (uint32_t tile = 0; tile < b::kTiles && !abort_down; ++tile) {
        bool ok = epoch != 0;
        for (auto& rank : flags) ok &= vegajet::bar0::epoch_reached(rank[tile], epoch);
        if (!ok) status = 2;
        for (uint32_t tid = 0; tid < sp::kArV5Threads; ++tid) v5::finish_opt(a, tile, tid, ok, mix);
    }
    const bool timeout = epoch == 0 || missing_peer;
    VJ_CHECK(status == (abort_down ? initial_status : timeout ? 2 : initial_status));
    for (uint32_t t = 0; t < std::size(failed); ++t)
        VJ_CHECK(failed[t] == (!moe && t < 40 ? uint32_t(timeout) : 0xfeedu));
    if (!abort_down && !timeout) scalar(expected, M, epoch, moe, hc, post, comb, h, out);
    VJ_CHECK(!memcmp(h.data(), got_h.data(), 4*n*sizeof(float)));
    VJ_CHECK(!memcmp(out.data(), got_out.data(), n*sizeof(float)));
    if (moe && !timeout && !abort_down) {
        VJ_CHECK(vjf::as_u32(out[0]) == 0x80000000u);
        rx[0][((epoch & 1u) * T + 2) * pitch] ^= 0x3c00u;
        v5::consume(a, 0, 0, mix);
        VJ_CHECK(memcmp(out.data(), got_out.data(), sizeof(v5::F4)) != 0);
    }
}
} // namespace

int main() {
    selection();
    for (uint32_t h = 0; h <= 0xffffu; ++h) {
        const bool nan = (h & 0x7fffu) > 0x7c00u;
        VJ_CHECK((v5::nan_bits(h) & 0x80008000u) == (nan ? 0x8000u : 0u));
        VJ_CHECK((v5::nan_bits(h << 16) & 0x80008000u) == (nan ? 0x80000000u : 0u));
        VJ_CHECK(vjf::as_u32(v5::widen<true>(uint16_t(h))) == vjf::as_u32(vjf::h2f(uint16_t(h))));
    }
    for (uint32_t M = 1; M <= 12; ++M)
        for (bool moe : {false, true})
            for (bool hc : {false, true}) {
                for (uint32_t epoch : {0u, 1u, 2u})
                    for (uint32_t status : {0u, 1u}) {
                        parity(M, moe, hc, epoch, status);
                        opt_parity(M, moe, hc, epoch, status);
                    }
                parity(M, moe, hc, 3, 0, true);
                opt_parity(M, moe, hc, 3, 0, true);
            }
    std::puts("V5 + AR_OPT: 672 scalar/vector AR replays, both RX banks, abort/timeout and negative controls passed");
}
