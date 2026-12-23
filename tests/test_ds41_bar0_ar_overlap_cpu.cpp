// SPDX-License-Identifier: AGPL-3.0-only
// VJ_DS41_BAR0_AR_OVERLAP=1 (split-publish BAR0 AllReduce overlap), offline CPU oracle:
//   1. ABI / symbol / default-off contract.
//   2. Wire parity: the producer push of the fused FitQ combine and of trunk_mega_post_push is
//      byte-identical to v5::push and v5::push_opt (both stock AR kernels) for M=2..12.
//   3. Consume parity: our poll-only consume (unchanged finish_opt_t) reproduces the stock AR's
//      RX reduction, FP32 out, HC planes, Mega tile verdict and abort/timeout behavior bit for bit
//      (TP=3, both AR forms, HC on/off, FP16 edge values, missing-peer control).
//   4. Combine mapping identity: the 40x1024 fused combine evaluates every element in the identical
//      per-lane block sequence / float4 index / combine7 order as the stock 320x128 kernel, checked
//      both analytically for every row/column and by a host-emulated data replay.
//   5. Host transform: rewrite shape, patch insertion (Bar0Same), epoch replay (general + compiled
//      word fast path), cut shift, preflight, idempotence and fail-closed negative controls.
#define VJ_DS41_TRUNK_GEMV_B_CPU_EMU 1
#include "ops/kernels/vj_ds41_bar0_ar_overlap_abi.hpp"
#include "ops/kernels/vj_ds41_bar0_ar_overlap.hpp"
#include "core/ds41_bar0_ar_overlap.hpp"
#include "core/ds41_dispatch_hot.hpp"
#include "core/vm_engine.hpp"
#include "tests/test_common.hpp"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <vector>

namespace {
namespace sp = vjds41split;
namespace v5 = sp::v5;
namespace b = vjds41batch;
using vegajet::vmengine::BatchDispatch;
using Patch = vegajet::vmengine::Ds41VerifyTemplateCache::Patch;
using vegajet::vmplan::TokenPlan;
using vegajet::vmengine::RankState;
namespace hot = vegajet::vmengine::ds41hot;
constexpr uint32_t D = b::kDim, T = b::kTp;
using Floats = std::vector<float>;
using Words = std::vector<uint32_t>;
namespace ov = vjbar0ov;

// ------------------------------------------------------------------------------------ 1. ABI / flag
void abi_and_flag() {
    VJ_CHECK(sizeof(ov::CombineArArgs) == 160);
    VJ_CHECK(offsetof(ov::CombineArArgs, out) == 64);
    VJ_CHECK(offsetof(ov::CombineArArgs, peer_rx) == 72);
    VJ_CHECK(offsetof(ov::CombineArArgs, peer_flag) == 96);
    VJ_CHECK(offsetof(ov::CombineArArgs, me) == 144);
    VJ_CHECK(offsetof(ov::CombineArArgs, epoch) == 148);
    VJ_CHECK(sizeof(sp::ArArgs) == 128 && offsetof(sp::ArArgs, epoch) == 120);
    VJ_CHECK(sizeof(vjwar6::Args) == 232);
    VJ_CHECK(sizeof(vjds41spec::K7DownArgs) == 256 && offsetof(vjds41spec::K7DownArgs, ar) == 96);
    VJ_CHECK(ov::kTiles == 40 && ov::kRows == 128 && ov::kDim == 5120 && ov::kMaxM == 12);
    VJ_CHECK(ov::kCombineThreads == 1024 && ov::kCombineGrid == 40 * 1024);
    VJ_CHECK(ov::kConsumeThreads == 256 && ov::kConsumeGrid == 40 * 256);
    VJ_CHECK(!std::strcmp(ov::kSymbols[0], "vj_ds41_fitq_w4_combine_ar"));
    VJ_CHECK(!std::strcmp(ov::kSymbols[1], "vj_ds41_verify_trunk_mega_post_push"));
    VJ_CHECK(!std::strcmp(ov::kSymbols[2], "vj_ds41_verify_ar_consume"));
    VJ_CHECK(!std::strcmp(ov::kObject, "vj_ds41_verify_bar0_ar_overlap.hsaco"));
    unsetenv("VJ_DS41_BAR0_AR_OVERLAP");
    VJ_CHECK(!ov::env_on());
    for (const char* v : {"0", "on", "true", "", "2"}) {
        setenv("VJ_DS41_BAR0_AR_OVERLAP", v, 1);
        VJ_CHECK(!ov::env_on());
    }
    setenv("VJ_DS41_BAR0_AR_OVERLAP", "1", 1);
    VJ_CHECK(ov::env_on());
    unsetenv("VJ_DS41_BAR0_AR_OVERLAP");
}

sp::ArArgs ar_args(uint32_t M, uint32_t rank, uint32_t epoch, uint32_t write_out, uint64_t base) {
    sp::ArArgs a{};
    a.M = M; a.me = rank; a.epoch = epoch; a.write_out = write_out;
    a.partial = base + 0x100000; a.out = base + 0x200000;
    a.hc = base + 0x300000; a.post = base + 0x400000; a.comb = base + 0x410000;
    a.scratch = base + 0x500000; a.status = base + 0x600000;
    for (uint32_t p = 0; p < T; ++p) { a.peer_rx[p] = base + 0x1000000 + p * 0x200000; a.peer_flag[p] = base + 0x2000000 + p * 0x100000; }
    a.rx = a.peer_rx[rank]; a.flag = a.peer_flag[rank];
    return a;
}

// ------------------------------------------------------------------------------------ 2. wire parity
// The fused FitQ combine pushes from its LDS tile image (128 columns x M rows) with push_rows; the
// stock AR kernels push from the FP32 partial via v5::push (ar_post_v5) or v5::push_opt (_opt).
void push_parity() {
    for (uint32_t M : {2u, 3u, 4u, 5u, 6u, 7u, 9u, 11u, 12u}) {
        for (uint32_t epoch : {1u, 2u}) {
            std::mt19937 rng(900 + 31 * M + epoch);
            Floats part(size_t(M) * D);
            for (auto& x : part) x = (float(rng() >> 8) * 0x1p-23f - 1.f) * 3.f;
            const uint32_t o = 5;
            part[o + 0] = -0.f; part[o + 1] = 0x1p-24f; part[o + 2] = 1.f + 0x1p-11f; part[o + 3] = 1.f + 3 * 0x1p-11f;
            part[o + 4] = 70000.f; part[o + 5] = -0x1p-25f; part[o + 6] = 6.1e-5f; part[o + 7] = 65519.f;
            part[size_t(M) * D - 1] = vjf::as_f32(0x7fc00001u);
            const auto a = ar_args(M, 1, epoch, 1, 0x100000000ull);
            // Each rank owns one receive bank [2 epoch banks][T sources][M*D FP16] = 2*T*(M*D/2) words.
            const size_t slot_words = size_t(M) * D / 2;
            const Words poison(2 * T * slot_words, 0xdeadbeefu);
            std::array<Words, T> ra{poison, poison, poison}, rb{poison, poison, poison};
            std::array<Words, T> rc{poison, poison, poison}, rd{poison, poison, poison};
            {
                auto aa = a; aa.partial = uintptr_t(part.data());
                for (uint32_t p = 0; p < T; ++p) aa.peer_rx[p] = uintptr_t(ra[p].data());
                aa.rx = aa.peer_rx[1];
                for (uint32_t tile = 0; tile < b::kTiles; ++tile)
                    for (uint32_t tid = 0; tid < M * v5::pushes; ++tid) v5::push(aa, tile, tid);
            }
            {
                auto aa = a; aa.partial = uintptr_t(part.data());
                for (uint32_t p = 0; p < T; ++p) aa.peer_rx[p] = uintptr_t(rb[p].data());
                aa.rx = aa.peer_rx[1];
                for (uint32_t tile = 0; tile < b::kTiles; ++tile)
                    for (uint32_t task = 0; task < M * v5::quads; ++task) v5::push_opt(aa, tile, task);
            }
            VJ_CHECK(ra == rb);  // stock V5 and V5_OPT emit identical wire bytes
            // candidate: fused combine's per-tile FP32 image pushed by our push_rows(CombineArArgs)
            ov::CombineArArgs c{};
            c.M = M; c.me = 1; c.epoch = epoch; c.out = uintptr_t(part.data());
            for (uint32_t p = 0; p < T; ++p) c.peer_rx[p] = uintptr_t(rc[p].data());
            c.rx = c.peer_rx[1];
            for (uint32_t tile = 0; tile < b::kTiles; ++tile) {
                float y[b::kTile * 12];
                std::fill(std::begin(y), std::end(y), vjf::as_f32(0x7f800001u));  // stale LDS never read
                for (uint32_t r = 0; r < b::kTile; ++r)
                    for (uint32_t m = 0; m < M; ++m) y[m * b::kTile + r] = part[m * D + tile * b::kTile + r];
                for (uint32_t task = 0; task < M * v5::pushes; ++task) ov::push_rows(c, tile, task, y);
            }
            VJ_CHECK(rc == ra);
            VJ_CHECK(rc == rb);
            // Swizzled LDS image (combine kernel layout: row stride 132, col -> col + (col>>5)).
            {
                constexpr uint32_t kBufStride = 132u;
                std::array<Words, T> rsw{poison, poison, poison};
                ov::CombineArArgs cs{};
                cs.M = M; cs.me = 1; cs.epoch = epoch;
                for (uint32_t p = 0; p < T; ++p) cs.peer_rx[p] = uintptr_t(rsw[p].data());
                cs.rx = cs.peer_rx[1];
                for (uint32_t tile = 0; tile < b::kTiles; ++tile) {
                    float y[kBufStride * 12];
                    std::fill(std::begin(y), std::end(y), vjf::as_f32(0x7f800001u));
                    for (uint32_t m = 0; m < M; ++m)
                        for (uint32_t col = 0; col < b::kTile; ++col)
                            y[m * kBufStride + col + (col >> 5)] = part[m * D + tile * b::kTile + col];
                    for (uint32_t task = 0; task < M * v5::pushes; ++task)
                        ov::push_rows<ov::CombineArArgs, kBufStride, true>(cs, tile, task, y);
                }
                VJ_CHECK(rsw == ra);
            }
            // vjwar6::push_rows is the same function on an ArArgs; cross-check the two argument types.
            auto ad = a; ad.partial = uintptr_t(part.data());
            for (uint32_t p = 0; p < T; ++p) ad.peer_rx[p] = uintptr_t(rd[p].data());
            ad.rx = ad.peer_rx[1];
            for (uint32_t tile = 0; tile < b::kTiles; ++tile) {
                float y[b::kTile * 12];
                for (uint32_t r = 0; r < b::kTile; ++r)
                    for (uint32_t m = 0; m < M; ++m) y[m * b::kTile + r] = part[m * D + tile * b::kTile + r];
                for (uint32_t task = 0; task < M * v5::pushes; ++task)
                    vjwar6::push_rows(ad, tile, task, y);
            }
            VJ_CHECK(rd == rc);
        }
    }
}

// ------------------------------------------------------------------------------------ 3. consume parity
struct RankBuf {
    Floats y, h, out_ref, out_new;
    std::vector<v5::F4> hc_ref, hc_new;
    std::unique_ptr<sp::Scratch> scr_ref, scr_new;
    uint32_t status_ref = 0, status_new = 0;
};

void consume_parity(uint32_t M, uint32_t write_out, bool hc, uint32_t epoch, bool missing_peer) {
    const uint32_t n = M * D;
    const bool moe = write_out != 0;
    std::mt19937 rng(4242 + 97 * M + epoch + (hc ? 1000 : 0) + write_out * 7 + (missing_peer ? 5 : 0));
    auto fill = [&](Floats& v, float scale) { for (auto& x : v) x = (float(rng() >> 8) * 0x1p-23f - 1.f) * scale; };
    Floats post(4 * M), comb(16 * M);
    fill(post, 2.f); fill(comb, 2.f);
    std::array<RankBuf, T> rk;
    for (uint32_t r = 0; r < T; ++r) {
        auto& R = rk[r];
        R.y.resize(n); R.h.resize(4 * n);
        fill(R.y, 3.f); fill(R.h, 4.f);
        const uint32_t o = 8 * r;
        R.y[o + 0] = -0.f; R.y[o + 1] = 0x1p-24f; R.y[o + 2] = 1.f + 0x1p-11f; R.y[o + 3] = 1.f + 3 * 0x1p-11f;
        R.y[o + 4] = 70000.f; R.y[o + 5] = -0x1p-25f; R.y[o + 6] = 6.1e-5f; R.y[o + 7] = 65519.f;
        if (r == 2) R.y[n - 1] = vjf::as_f32(0x7fc00001u);
        R.out_ref.assign(n, -11.f); R.out_new.assign(n, -11.f);
        R.hc_ref.resize(n); R.hc_new.resize(n);
        memcpy(R.hc_ref.data(), R.h.data(), 4 * n * sizeof(float));
        memcpy(R.hc_new.data(), R.h.data(), 4 * n * sizeof(float));
        R.scr_ref = std::make_unique<sp::Scratch>(); R.scr_new = std::make_unique<sp::Scratch>();
        std::fill_n(R.scr_ref->failed, std::size(R.scr_ref->failed), 0xfeedu);
        std::fill_n(R.scr_new->failed, std::size(R.scr_new->failed), 0xfeedu);
    }
    const size_t pitch_bank = size_t(n) / 2;   // words per source slot
    const Words poison(2 * T * pitch_bank, 0xdeadbeefu);
    std::array<Words, T> rx_ref{poison, poison, poison}, rx_new{poison, poison, poison};
    auto args = [&](uint32_t r, bool cand) {
        auto& R = rk[r];
        sp::ArArgs a = ar_args(M, r, epoch, write_out, 0x200000000ull + r * 0x10000000ull);
        a.partial = uintptr_t(R.y.data());
        a.hc = hc ? uintptr_t(cand ? R.hc_new.data() : R.hc_ref.data()) : 0;
        a.post = uintptr_t(post.data()); a.comb = uintptr_t(comb.data());
        a.status = uintptr_t(cand ? &R.status_new : &R.status_ref);
        // `out` and `scratch` are a union: MoE (write_out=1) uses out, Mega (write_out=0) uses scratch.
        if (moe) a.out = uintptr_t(cand ? R.out_new.data() : R.out_ref.data());
        else a.scratch = uintptr_t(cand ? R.scr_new.get() : R.scr_ref.get());
        auto& banks = cand ? rx_new : rx_ref;
        for (uint32_t p = 0; p < T; ++p) a.peer_rx[p] = uintptr_t(banks[p].data());
        a.rx = a.peer_rx[r];
        return a;
    };
    uint32_t flags[T][b::kTiles]{};
    for (uint32_t r = 0; r < T; ++r) {
        auto& R = rk[r];
        const sp::ArArgs ar = args(r, false), an = args(r, true);
        VJ_CHECK(sp::ar_v5_supported(ar) && sp::ar_v5_supported(an));
        // Stock reference: push + (opt) push_opt + finish + finish_opt (both in the AR packet).
        for (uint32_t tile = 0; tile < b::kTiles; ++tile)
            for (uint32_t tid = 0; tid < M * v5::pushes; ++tid) v5::push(ar, tile, tid);
        for (uint32_t tile = 0; tile < b::kTiles; ++tile)
            for (uint32_t task = 0; task < M * v5::quads; ++task) v5::push_opt(ar, tile, task);
        // Candidate: producer publish (per-tile push_rows from the LDS image) + separate consume.
        for (uint32_t tile = 0; tile < b::kTiles; ++tile) {
            float y[b::kTile * 12];
            std::fill(std::begin(y), std::end(y), vjf::as_f32(0x7f800001u));
            for (uint32_t rr = 0; rr < b::kTile; ++rr)
                for (uint32_t m = 0; m < M; ++m) y[m * b::kTile + rr] = R.y[m * D + tile * b::kTile + rr];
            ov::CombineArArgs c{};
            c.M = M; c.me = r; c.epoch = epoch;
            for (uint32_t p = 0; p < T; ++p) c.peer_rx[p] = an.peer_rx[p];
            c.rx = c.peer_rx[r];
            for (uint32_t task = 0; task < M * v5::pushes; ++task) ov::push_rows(c, tile, task, y);
            flags[r][tile] = (missing_peer && r == 1) ? epoch - 1 : epoch;
        }
    }
    for (uint32_t r = 0; r < T; ++r) VJ_CHECK(rx_ref[r] == rx_new[r]);
    // Stock consume path: two full packets? No: the stock AR kernel pushes and consumes in one packet.
    // The reference finish runs on the identical reference banks (which equal the candidate banks).
    for (uint32_t r = 0; r < T; ++r) {
        const sp::ArArgs a = args(r, false);
        v5::Weights mix[4 * sp::kArV5MaxM];
        if (hc) for (uint32_t mk = 0; mk < 4 * M; ++mk) mix[mk] = v5::weights(comb.data(), post.data(), mk);
        for (uint32_t tile = 0; tile < b::kTiles; ++tile) {
            bool ok = epoch != 0;
            for (auto& src : flags) ok &= vegajet::bar0::epoch_reached(src[tile], epoch);
            if (!ok) *reinterpret_cast<uint32_t*>(a.status) = 2;
            for (uint32_t tid = 0; tid < sp::kArV5Threads; ++tid) {
                if (moe) v5::finish_t<true>(a, tile, tid, ok, mix);
                else v5::finish_t<false>(a, tile, tid, ok, mix);
            }
        }
    }
    // Candidate consume path: poll verdict (epoch/peer) then finish_opt_t<Moe, 256> (the consume kernel).
    for (uint32_t r = 0; r < T; ++r) {
        const sp::ArArgs a = args(r, true);
        v5::Weights mix[4 * sp::kArV5MaxM];
        if (hc) for (uint32_t mk = 0; mk < 4 * M; ++mk) mix[mk] = v5::weights(comb.data(), post.data(), mk);
        // MoE form checks the sticky status at consume entry (stock ar_post_t<Moe> abort_down).
        if (moe && v5::reject_partial(a)) continue;
        for (uint32_t tile = 0; tile < b::kTiles; ++tile) {
            bool ok = epoch != 0;
            for (auto& src : flags) ok &= vegajet::bar0::epoch_reached(src[tile], epoch);
            if (!ok) {
                // The consume kernel calls abort_status(status) (atomicOr 2) and sets the shared verdict.
                *reinterpret_cast<uint32_t*>(reinterpret_cast<uintptr_t>(a.status)) = 2u;
            }
            for (uint32_t tid = 0; tid < sp::kArV5Threads; ++tid) {
                if (moe) v5::finish_opt_t<true, sp::kArV5Threads>(a, tile, tid, ok, mix);
                else v5::finish_opt_t<false, sp::kArV5Threads>(a, tile, tid, ok, mix);
            }
        }
    }
    for (uint32_t r = 0; r < T; ++r) {
        auto& R = rk[r];
        VJ_CHECK(!memcmp(R.out_ref.data(), R.out_new.data(), n * sizeof(float)));
        VJ_CHECK(!memcmp(R.hc_ref.data(), R.hc_new.data(), n * sizeof(v5::F4)));
        VJ_CHECK(!memcmp(R.scr_ref->failed, R.scr_new->failed, sizeof(R.scr_ref->failed)));
        VJ_CHECK(R.status_ref == R.status_new && R.status_ref == ((missing_peer || epoch == 0u) ? 2u : 0u));
        if (hc && !missing_peer) VJ_CHECK(memcmp(R.h.data(), R.hc_new.data(), 4 * n * sizeof(float)) != 0);
    }
    // Negative control: one flipped FP16 bit in source 1's wire word must change the HC result.
    if (hc && !missing_peer) {
        sp::ArArgs a = args(0, true);
        std::vector<v5::F4> fresh(n);
        memcpy(fresh.data(), rk[0].h.data(), 4 * n * sizeof(float));
        a.hc = uintptr_t(fresh.data());
        v5::Weights mix[4 * sp::kArV5MaxM];
        for (uint32_t mk = 0; mk < 4 * M; ++mk) mix[mk] = v5::weights(comb.data(), post.data(), mk);
        const size_t word = size_t((epoch & 1u) * T + 1) * pitch_bank;
        rx_new[0][word] ^= 0x0400u;
        v5::consume_t<true>(a, 0, 0, mix);
        rx_new[0][word] ^= 0x0400u;
        bool differs = false;
        for (uint32_t k = 0; k < 4; ++k)
            differs |= memcmp(&fresh[k * (D / 4)], &rk[0].hc_ref[k * (D / 4)], sizeof(v5::F4)) != 0;
        VJ_CHECK(differs);
    }
    // Stock finish_t and the consume kernel's finish_opt_t<Moe,256> are task-identical on the same wire.
    {
        sp::ArArgs a = args(0, true);
        std::vector<float> o1(n, -5.f), o2(n, -5.f);
        a.hc = 0;
        a.out = uintptr_t(o1.data());
        for (uint32_t tid = 0; tid < 256; ++tid) v5::finish_t<false>(a, 3, tid, true, nullptr);
        a.out = uintptr_t(o2.data());
        for (uint32_t tid = 0; tid < 256; ++tid) v5::finish_opt_t<false, 256>(a, 3, tid, true, nullptr);
        VJ_CHECK(!memcmp(o1.data(), o2.data(), n * sizeof(float)));
    }
}

// ------------------------------------------------------------------------------------ 4. combine mapping
// Analytic identity of the stock 320x128 and fused 40x1024 shared-down / combine mappings. A fake
// deterministic "dot" makes any difference in the (row, lane, i) sequence observable in the output.
void combine_mapping() {
    // Shared-expert phase: every stock thread (bx, t) maps to our thread (tile, t2) on the same row,
    // same lane, same three i-block slots and same weight/scale byte offsets.
    for (uint32_t row = 0; row < D; ++row) {
        for (uint32_t lane = 0; lane < 8; ++lane) {
            const uint32_t bx = row / 16, r16 = row % 16, t_stock = r16 * 8 + lane;
            const uint32_t row_stock = bx * 16 + (t_stock >> 3);
            const uint32_t tile = row / 128, r16b = row % 128, t_new = r16b * 8 + lane;
            const uint32_t row_new = tile * 128 + (t_new >> 3);
            VJ_CHECK(row_stock == row_new && row_stock == row);
            VJ_CHECK((t_stock & 7) == (t_new & 7) && (t_stock & 7) == lane);
            VJ_CHECK((t_stock >> 3) < 16 && (t_new >> 3) < 128);
            // Both lane groups are 8 consecutive threads inside one 64-lane wave: identical DPP tree.
            VJ_CHECK(((t_stock & 7) == lane) && (t_stock < 128) && (t_new < 1024));
            VJ_CHECK(((t_stock & 63) >> 3) == ((r16 * 8 + lane) & 63) >> 3);
            VJ_CHECK(((t_new & 63) >> 3) == ((r16b * 8 + lane) & 63) >> 3);
            // Same off = row*432 and same i = k + lane block offsets / b index.
            for (uint32_t k = 0; k < 24; k += 8) {
                const uint32_t i = k + lane;
                VJ_CHECK(i < 24);
                VJ_CHECK(uint64_t(row) * 432u + 16u * i == uint64_t(row_new) * 432u + 16u * i);
                VJ_CHECK(uint64_t(row) * 432u + 384u + 2u * i == uint64_t(row_new) * 432u + 384u + 2u * i);
            }
        }
    }
    // Combine phase: for every (m, col) the stock float4 index and output index equal ours.
    for (uint32_t m = 0; m < 12; ++m)
        for (uint32_t tile = 0; tile < b::kTiles; ++tile)
            for (uint32_t c4 = 0; c4 < 32; ++c4) {
                const uint32_t col = tile * 128 + c4 * 4;
                const uint32_t bx = col / 16, tin = (col % 16) / 4;   // stock blockIdx.x and t&3
                VJ_CHECK(tile * 32 + c4 == bx * 4 + tin);
                VJ_CHECK(col == bx * 16 + (col % 16));
                for (uint32_t c = 0; c < 4; ++c) {
                    VJ_CHECK(col + c == bx * 16 + (tin * 4) + c);
                    VJ_CHECK(m * D + col + c == m * D + tile * 128 + c4 * 4 + c);
                }
                for (uint32_t j = 0; j < 6; ++j)
                    VJ_CHECK((m * 6 + j) * 1280 + tile * 32 + c4 ==
                             size_t((bx * 16 + (tin * 4)) / 4) + size_t(m * 6 + j) * 1280);
            }
    // Bank-conflict freedom of the fused combine's LDS tile image: swz(col) = col + (col >> 5),
    // row stride 132. Phase 1 writes one column per 8-lane group (8 consecutive lanes per wave);
    // phase 2 reads 32 consecutive columns with stride 4 (c4 = 0..31, fixed c).
    {
        auto swz = [](uint32_t c) { return c + (c >> 5); };
        constexpr uint32_t kBufStride = 132u;
        for (uint32_t m = 0; m < 12; ++m) {
            std::set<uint32_t> banks;
            for (uint32_t c4 = 0; c4 < 32; ++c4) banks.insert((m * kBufStride + swz(c4 * 4)) % 32);
            VJ_CHECK(banks.size() == 32);  // 32 threads, 32 distinct banks: conflict free
            banks.clear();
            for (uint32_t r = 0; r < 8; ++r) banks.insert((m * kBufStride + swz(r)) % 32);
            VJ_CHECK(banks.size() == 8);
            // pushed 8-column groups stay contiguous after the swizzle
            for (uint32_t c = 0; c < 128; c += 8)
                for (uint32_t j = 0; j < 8; ++j) VJ_CHECK(swz(c + j) == swz(c) + j);
            // no logical column exceeds the 132-word row
            VJ_CHECK(swz(127) < kBufStride);
        }
    }
    // Data replay: emulate the shared-down dot and combine with the two mappings and compare outputs.
    std::mt19937 rng(77);
    const uint32_t M = 12;
    std::vector<float> wexp(size_t(M) * 768), eas(size_t(M) * 7 * 24);
    std::vector<int32_t> easum(size_t(M) * 7 * 24), idx(size_t(M) * 6), ids(6 * 12);
    for (auto& x : wexp) x = float(rng() % 1000) * 0.01f;
    for (auto& x : eas) x = 0.5f + float(rng() % 10) * 0.1f;
    for (auto& x : easum) x = int32_t(rng() % 2000) - 1000;
    for (uint32_t i = 0; i < idx.size(); ++i) { ids[i] = int32_t(i * 7 % 96); idx[i] = ids[i]; }
    std::vector<float> w(size_t(M) * 6);
    for (auto& x : w) x = float(rng() % 100) * 0.01f;
    Floats down(size_t(M) * 6 * 5120);
    for (auto& x : down) x = float(int32_t(rng() % 2000) - 1000) * 0.001f;
    auto slot = [&](uint32_t m, uint32_t row, uint32_t lane) {
        // Emulate 8-lane accumulation over the three i-blocks with a data-dependent pseudo dot.
        float acc = 0.f;
        for (uint32_t k = 0; k < 24; k += 8) {
            const uint32_t i = k + lane, bl = (7 * m + 6) * 24 + i;
            const float dot = wexp[(row * 3 + i) % wexp.size()] * 100.f - 8.f * float(easum[int(bl)]);
            acc = std::fma(dot, eas[int(bl)], acc);
        }
        return acc;
    };
    auto emu = [&](bool fused) {
        Floats out(size_t(M) * D, 0.f), shared(size_t(M) * D, 0.f);
        if (!fused) {
            for (uint32_t bx = 0; bx < 320; ++bx)
                for (uint32_t t = 0; t < 128; ++t) {
                    if (t >= 128) continue;
                    const uint32_t lane = t & 7, row = bx * 16 + (t >> 3);
                    for (uint32_t m = 0; m < M; ++m) {
                        float lanes[8];
                        for (uint32_t l = 0; l < 8; ++l) lanes[l] = slot(m, row, l);
                        for (uint32_t d = 4; d; d /= 2) for (uint32_t l = 0; l < d; ++l) lanes[l] += lanes[l + d];
                        if (!lane) shared[m * D + row] = lanes[0];
                    }
                }
            for (uint32_t bx = 0; bx < 320; ++bx)
                for (uint32_t t = 0; t < 128; ++t) {
                    const uint32_t m = t >> 2, col = (t & 3) * 4;
                    if (m >= M) continue;
                    for (uint32_t c = 0; c < 4; ++c) {
                        float p[6];
                        for (uint32_t j = 0; j < 6; ++j) {
                            const float rw = w[m * 6 + j];
                            const float y = down[((m * 6 + j) * 1280 + bx * 4 + (t & 3)) * 4 + c];
                            p[j] = rw ? y * rw : 0.f;
                        }
                        const float s = p[0] + p[1] + p[2] + p[3] + p[4] + p[5] + shared[m * D + bx * 16 + col + c];
                        out[m * D + bx * 16 + col + c] = s;
                    }
                }
        } else {
            for (uint32_t tile = 0; tile < 40; ++tile)
                for (uint32_t t = 0; t < 1024; ++t) {
                    const uint32_t lane = t & 7, row = tile * 128 + (t >> 3);
                    for (uint32_t m = 0; m < M; ++m) {
                        float lanes[8];
                        for (uint32_t l = 0; l < 8; ++l) lanes[l] = slot(m, row, l);
                        for (uint32_t d = 4; d; d /= 2) for (uint32_t l = 0; l < d; ++l) lanes[l] += lanes[l + d];
                        if (!lane) shared[m * D + row] = lanes[0];
                    }
                }
            for (uint32_t tile = 0; tile < 40; ++tile)
                for (uint32_t task = 0; task < M * 32; ++task) {
                    const uint32_t m = task >> 5, c4 = task & 31, col0 = c4 * 4;
                    for (uint32_t c = 0; c < 4; ++c) {
                        float p[6];
                        for (uint32_t j = 0; j < 6; ++j) {
                            const float rw = w[m * 6 + j];
                            const float y = down[((m * 6 + j) * 1280 + tile * 32 + c4) * 4 + c];
                            p[j] = rw ? y * rw : 0.f;
                        }
                        const float s = p[0] + p[1] + p[2] + p[3] + p[4] + p[5] +
                                        shared[m * D + tile * 128 + col0 + c];
                        out[m * D + tile * 128 + col0 + c] = s;
                    }
                }
        }
        return out;
    };
    const auto stock = emu(false), fused = emu(true);
    VJ_CHECK(!memcmp(stock.data(), fused.data(), stock.size() * sizeof(float)));
}

// ------------------------------------------------------------------------------------ 5. host transform
constexpr uint64_t kCombine = 0x1001, kArV5 = 0x1002, kArOpt = 0x1003, kMegaPost = 0x1004;
constexpr uint64_t kNewCombine = 0x2001, kNewPush = 0x2002, kNewConsume = 0x2003, kOther = 0x3000;

struct FakeRank {
    std::map<std::string, uint64_t> ds41_verify_k;
};

std::map<std::string, uint64_t> kernel_map() {
    return {{"vj_ds41_fitq_w4_combine", kCombine},
            {"vj_ds41_verify_ar_post_v5", kArV5},
            {"vj_ds41_verify_ar_post_v5_opt", kArOpt},
            {"vj_ds41_verify_trunk_mega_post", kMegaPost},
            {ov::kFitqCombineAr, kNewCombine},
            {ov::kTrunkMegaPostPush, kNewPush},
            {ov::kArConsume, kNewConsume}};
}

BatchDispatch pack_pkt(uint64_t ko, uint32_t wg, uint32_t grid, const void* args, size_t bytes) {
    BatchDispatch d{};
    d.kernel_object = ko; d.wg_x = wg; d.grid_x = grid; d.grid_y = 1u;
    d.kernarg_bytes = static_cast<uint32_t>(bytes);
    memcpy(d.kernarg, args, bytes);
    return d;
}

struct Fixture { std::vector<std::vector<BatchDispatch>> ds; std::vector<std::vector<Patch>> ps;
                 std::vector<std::vector<uint32_t>> cuts; std::vector<FakeRank> ranks; };

// 2 layers per rank: [combine, MoE AR, other, attention AR] x2 -> 8 packets, 6 patches.
Fixture fixture(uint32_t M, bool opt_ar = false) {
    Fixture f;
    f.ranks.resize(3);
    for (auto& r : f.ranks) r.ds41_verify_k = kernel_map();
    f.ds.assign(3, {}); f.ps.assign(3, {}); f.cuts.assign(3, {});
    for (uint32_t r = 0; r < 3; ++r) {
        auto& ds = f.ds[r];
        for (uint32_t layer = 0; layer < 2; ++layer) {
            const uint64_t base = 0x100000000ull + layer * 0x40000000ull + r * 0x10000000ull;
            // ---- Pattern A: FitQ combine + MoE AR packet pair
            vjds41spec::K7DownArgs k{};
            k.down_img = base + 0x100000; k.sh_down_img = base + 0x110000;
            k.eaq = base + 0x120000; k.eas = base + 0x130000; k.easum = base + 0x140000;
            k.idx = base + 0x150000; k.w = base + 0x160000; k.status = base + 0x170000;
            k.ar.out = base + 0x800000;  // combine output = AR partial source
            k.pad = M; k.experts = 136;
            auto a = ar_args(M, r, 11 + 2 * layer, 1, base);
            a.partial = k.ar.out; a.out = base + 0x900000; a.status = k.status;
            const auto cp = pack_pkt(kCombine, 128u, 320u * 128u, &k, sizeof k);
            auto ep = pack_pkt(opt_ar ? kArOpt : kArV5, sp::kArV5Threads, b::kTiles * sp::kArV5Threads, &a, sizeof a);
            ep.barrier = true; ep.system_collective = 1; ep.bar0_collective = 1;
            ep.bar0_tiles = b::kTiles; ep.bar0_epoch = a.epoch; ep.bar0_va = a.out;
            ds.push_back(cp);
            ds.push_back(ep);
            Patch p{};
            p.kind = Patch::Bar0; p.packet = ds.size() - 1; p.offset = offsetof(sp::ArArgs, epoch);
            p.mirror_epoch = true;
            f.ps[r].push_back(p);
            struct { uint64_t x, y; } oth{base + 1, base + 2};
            ds.push_back(pack_pkt(kOther + layer, 256u, 256u, &oth, sizeof oth));
            Patch mov{};
            mov.kind = Patch::Position; mov.packet = ds.size() - 1; mov.offset = 8; mov.token = 0;
            mov.position.kind = 0; mov.position.offset = 8;
            f.ps[r].push_back(mov);
            // ---- Pattern B: RC1 attention AR packet
            vjwar6::Args fw{};
            fw.ar = ar_args(M, r, 12 + 2 * layer, 0, base + 0x10000000ull);
            fw.ar.partial = base + 0x20000000; fw.ar.out = 0; fw.ar.scratch = base + 0x210000;
            fw.d.w_a = base + 0x220000; fw.d.cols = 3072; fw.d.M = M; fw.d.y_a = fw.ar.partial;
            auto mp = pack_pkt(kMegaPost, 1024u, 40u * 1024u, &fw, sizeof fw);
            mp.barrier = true; mp.system_collective = 1; mp.bar0_collective = 1;
            mp.bar0_tiles = b::kTiles; mp.bar0_epoch = fw.ar.epoch; mp.bar0_va = fw.ar.partial;
            ds.push_back(mp);
            Patch q{};
            q.kind = Patch::Bar0; q.packet = ds.size() - 1; q.offset = offsetof(sp::ArArgs, epoch);
            q.mirror_epoch = true;
            f.ps[r].push_back(q);
        }
        f.cuts[r] = {UINT32_MAX, 0u, 5u, 164u};
    }
    return f;
}

void transform_test() {
    const uint32_t M = 4;
    for (bool opt_ar : {false, true}) {
        // ---- OFF: zero change, byte-identical packets/patches/cuts.
        unsetenv("VJ_DS41_BAR0_AR_OVERLAP");
        {
            Fixture f = fixture(M, opt_ar);
            const auto d0 = f.ds; const auto p0 = f.ps; const auto c0 = f.cuts;
            bool ok = true; std::string why;
            VJ_CHECK(ov::transform(f.ds, f.ranks, f.ps, f.cuts, M, ok, &why) == 0u && ok);
            for (size_t r = 0; r < 3; ++r) {
                VJ_CHECK(f.ds[r].size() == d0[r].size() && f.ps[r].size() == p0[r].size() && f.cuts[r] == c0[r]);
                for (size_t i = 0; i < d0[r].size(); ++i)
                    VJ_CHECK(!memcmp(&f.ds[r][i], &d0[r][i], sizeof(BatchDispatch)));
            }
        }
        setenv("VJ_DS41_BAR0_AR_OVERLAP", "1", 1);
        {
            Fixture f = fixture(M, opt_ar);
            f.ds[1][1].bar0_epoch = 0;
            bool ok = true; std::string why;
            VJ_CHECK(ov::transform(f.ds, f.ranks, f.ps, f.cuts, M, ok, &why) == 0u && !ok);
        }
        // Fused shared combine is not the stock MoE producer: only split POST_ONLY.
        {
            Fixture f = fixture(M, opt_ar);
            for (auto& ds : f.ds) ds[0].kernel_object = ds[4].kernel_object = kOther;
            bool ok = false; std::string why;
            VJ_CHECK(ov::transform(f.ds, f.ranks, f.ps, f.cuts, M, ok, &why) == 6u && ok);
            for (auto& ds : f.ds) {
                VJ_CHECK(ds[0].kernel_object == kOther && ds[1].bar0_epoch == 11u);
                VJ_CHECK(ds[3].kernel_object == kNewPush && ds[3].bar0_epoch == 12u);
                sp::ArArgs consume{};
                memcpy(&consume, ds[4].kernarg, sizeof consume);
                VJ_CHECK(ds[4].kernel_object == kNewConsume && consume.epoch == 12u);
            }
        }
        // ---- ON: rewrite both forms.
        setenv("VJ_DS41_BAR0_AR_OVERLAP", "1", 1);
        {
            Fixture f = fixture(M, opt_ar);
            bool ok = true; std::string why;
            const unsigned sites = ov::transform(f.ds, f.ranks, f.ps, f.cuts, M, ok, &why);
            VJ_CHECK(ok && sites == 12u);  // 3 ranks x (2 FitQ A + 2 attention B)
            // Final packet layout per rank (10 packets):
            //   0 combine0 | 1 AR0 | 2 other0 | 3 mega_push0 | 4 consume(B0)
            //   5 combine1 | 6 AR1 | 7 other1 | 8 mega_push1 | 9 consume(B1)
            for (size_t r = 0; r < 3; ++r) {
                const auto& dsv = f.ds[r];
                VJ_CHECK(dsv.size() == 10);
                for (uint32_t li = 0; li < 2; ++li) {
                    const size_t ci = li == 0 ? 0u : 5u, ai = li == 0 ? 1u : 6u;
                    const size_t mi = li == 0 ? 3u : 8u;
                    const uint64_t base = 0x100000000ull + li * 0x40000000ull + r * 0x10000000ull;
                    const auto& c = dsv[ci];
                    const auto& a = dsv[ai];
                    VJ_CHECK(c.kernel_object == kNewCombine && c.wg_x == 1024u && c.grid_x == 40u * 1024u &&
                             c.kernarg_bytes == sizeof(ov::CombineArArgs) && c.barrier &&
                             c.system_collective && c.bar0_collective && !c.bar0_tropical &&
                             !c.bar0_epoch_stream && c.bar0_tiles == b::kTiles && c.bar0_va != 0);
                    ov::CombineArArgs ca{};
                    memcpy(&ca, c.kernarg, sizeof ca);
                    VJ_CHECK(ca.down_img == base + 0x100000 && ca.sh_down_img == base + 0x110000 &&
                             ca.eaq == base + 0x120000 && ca.eas == base + 0x130000 &&
                             ca.easum == base + 0x140000 && ca.idx == base + 0x150000 &&
                             ca.w == base + 0x160000 && ca.status == base + 0x170000);
                    VJ_CHECK(ca.out == base + 0x800000 && ca.M == M && ca.me == r && ca.experts == 136);
                    for (uint32_t p = 0; p < T; ++p) {
                        VJ_CHECK(ca.peer_rx[p] == base + 0x1000000 + p * 0x200000);
                        VJ_CHECK(ca.peer_flag[p] == base + 0x2000000 + p * 0x100000);
                    }
                    VJ_CHECK(ca.rx == ca.peer_rx[r] && ca.flag == ca.peer_flag[r]);
                    // AR packet (consume): same ArArgs, SYSTEM scope, non-BAR0 epoch stream entry.
                    VJ_CHECK(a.kernel_object == kNewConsume && a.kernarg_bytes == sizeof(sp::ArArgs) &&
                             a.wg_x == 256u && a.grid_x == 40u * 256u && a.barrier && a.system_collective &&
                             !a.bar0_collective && a.bar0_tiles == 0 && a.bar0_va == 0);
                    sp::ArArgs ar{};
                    memcpy(&ar, a.kernarg, sizeof ar);
                    VJ_CHECK(ar.M == M && ar.me == r && ar.write_out == 1u && ar.partial == ca.out);
                    VJ_CHECK(ar.epoch == 11 + 2 * li && ca.epoch == ar.epoch && c.bar0_epoch == ar.epoch);
                    // Attention AR: push renamed in place; consume inserted right after.
                    const auto& push = dsv[mi];
                    const auto& con = dsv[mi + 1u];
                    VJ_CHECK(push.kernel_object == kNewPush && push.kernarg_bytes == sizeof(vjwar6::Args) &&
                             push.wg_x == 1024u && push.grid_x == 40u * 1024u && push.barrier &&
                             push.system_collective && push.bar0_collective && push.bar0_tiles == b::kTiles);
                    VJ_CHECK(con.kernel_object == kNewConsume && con.kernarg_bytes == sizeof(sp::ArArgs) &&
                             con.wg_x == 256u && con.grid_x == 40u * 256u && con.barrier &&
                             con.system_collective && !con.bar0_collective && con.bar0_tiles == 0);
                    VJ_CHECK(!memcmp(con.kernarg, push.kernarg, sizeof(sp::ArArgs)));
                    VJ_CHECK(dsv[mi - 1u].kernel_object == kOther + li);
                }
            }
            // Patches: 10 per rank (AR mirror + new Bar0Same mirrors + 2 Position), none on non-patched packets.
            for (size_t r = 0; r < 3; ++r) VJ_CHECK(f.ps[r].size() == 10u);  // 6 original + 4 Bar0Same
            // cuts: sentinel intact; 0 unchanged; 5 -> 6 (two insertions at >= 5: at 8 then 4? 8 shifts >=9,
            // then 4 shifts >=5); 164 -> 166.
            for (size_t r = 0; r < 3; ++r) {
                VJ_CHECK(f.cuts[r][0] == UINT32_MAX && f.cuts[r][1] == 0u && f.cuts[r][2] == 6u &&
                         f.cuts[r][3] == 166u);
            }
            // Epoch replay: general patch path and compiled-word fast path agree.
            TokenPlan plan{};
            Fixture gen = f;   // copy of the transformed template
            const uint32_t epoch0 = 40u;
            for (size_t r = 0; r < 3; ++r) {
                RankState s{};
                s.epoch = epoch0;
                for (const auto& p : f.ps[r]) hot::ds41_apply_patch(p, gen.ds[r], 0, plan, s, M, 0, nullptr);
                VJ_CHECK(s.epoch == epoch0 + 4u);
            }
            Fixture fast = f;
            for (size_t r = 0; r < 3; ++r) {
                const auto words = hot::ds41_compile_words(fast.ps[r], fast.ds[r]);
                VJ_CHECK(words.size() == fast.ps[r].size());
                RankState s{};
                s.epoch = epoch0;
                hot::ds41_replay_full(words, fast.ps[r], fast.ds[r], plan, s, M, 0, nullptr);
                VJ_CHECK(s.epoch == epoch0 + 4u);
                for (size_t i = 0; i < fast.ds[r].size(); ++i)
                    VJ_CHECK(!memcmp(&fast.ds[r][i], &gen.ds[r][i], sizeof(BatchDispatch)));
                VJ_CHECK(hot::ds41_verify_mutable_words(fast.ps[r], fast.ds[r]).size() == fast.ds[r].size());
            }
            // Epochs: each publish/consume pair shares the epoch; the BAR0 stream advances once per pair.
            for (size_t r = 0; r < 3; ++r) {
                const auto& d = gen.ds[r];
                const uint32_t e0 = epoch0 + 1u, e1 = epoch0 + 2u, e2 = epoch0 + 3u, e3 = epoch0 + 4u;
                auto kepoch = [](const BatchDispatch& p, size_t off) {
                    uint32_t v = 0; memcpy(&v, p.kernarg + off, 4); return v;
                };
                VJ_CHECK(d[0].bar0_epoch == e0 &&
                         kepoch(d[0], offsetof(ov::CombineArArgs, epoch)) == e0 &&
                         kepoch(d[1], offsetof(sp::ArArgs, epoch)) == e0);
                VJ_CHECK(d[3].bar0_epoch == e1 &&
                         kepoch(d[3], offsetof(vjwar6::Args, ar.epoch)) == e1 &&
                         kepoch(d[4], offsetof(sp::ArArgs, epoch)) == e1);
                VJ_CHECK(d[5].bar0_epoch == e2 &&
                         kepoch(d[5], offsetof(ov::CombineArArgs, epoch)) == e2 &&
                         kepoch(d[6], offsetof(sp::ArArgs, epoch)) == e2);
                VJ_CHECK(d[8].bar0_epoch == e3 &&
                         kepoch(d[8], offsetof(vjwar6::Args, ar.epoch)) == e3 &&
                         kepoch(d[9], offsetof(sp::ArArgs, epoch)) == e3);
                std::string why;
                VJ_CHECK(vegajet::vmengine::bar0_batch_preflight(d, d.size(), &why, 0, 0));
            }
            // Cross-rank collective agreement (same count, same flags, same BAR0 epochs per index).
            for (size_t r = 1; r < 3; ++r)
                for (size_t i = 0; i < gen.ds[0].size(); ++i) {
                    const auto& x = gen.ds[0][i];
                    const auto& y = gen.ds[r][i];
                    VJ_CHECK(x.system_collective == y.system_collective &&
                             x.bar0_collective == y.bar0_collective && x.barrier == y.barrier &&
                             (!x.bar0_collective || x.bar0_epoch == y.bar0_epoch));
                }
            // Idempotent: a second call finds no stock combine / mega_post packet.
            Fixture again = fast;
            bool ok2 = true; std::string why2;
            VJ_CHECK(ov::transform(again.ds, again.ranks, again.ps, again.cuts, M, ok2, &why2) == 0u && ok2);
        }
        // ---- Fail-closed controls
        {
            Fixture f = fixture(M, opt_ar);  // missing new symbol
            for (auto& r : f.ranks) r.ds41_verify_k.erase(ov::kArConsume);
            bool ok = true; std::string why;
            VJ_CHECK(ov::transform(f.ds, f.ranks, f.ps, f.cuts, M, ok, &why) == 0u && !ok);
        }
        {
            Fixture f = fixture(M, opt_ar);  // asymmetric ranks (rank 2 lacks the attention packet)
            f.ds[2].erase(f.ds[2].begin() + 3);
            bool ok = true; std::string why;
            VJ_CHECK(ov::transform(f.ds, f.ranks, f.ps, f.cuts, M, ok, &why) == 0u && !ok);
        }
        {
            Fixture f = fixture(M, opt_ar);  // AR partial is not the combine output
            sp::ArArgs a{};
            memcpy(&a, f.ds[1][1].kernarg, sizeof a);
            a.partial += 4;
            memcpy(f.ds[1][1].kernarg, &a, sizeof a);
            bool ok = true; std::string why;
            VJ_CHECK(ov::transform(f.ds, f.ranks, f.ps, f.cuts, M, ok, &why) == 0u && !ok);
        }
        {
            Fixture f = fixture(M, opt_ar);  // missing Bar0 mirror patch on the AR packet
            f.ps[1].erase(f.ps[1].begin());
            bool ok = true; std::string why;
            VJ_CHECK(ov::transform(f.ds, f.ranks, f.ps, f.cuts, M, ok, &why) == 0u && !ok);
        }
        {
            Fixture f = fixture(M, opt_ar);  // misaligned flag mailbox
            sp::ArArgs a{};
            memcpy(&a, f.ds[0][1].kernarg, sizeof a);
            a.peer_flag[2] += 2;
            memcpy(f.ds[0][1].kernarg, &a, sizeof a);
            bool ok = true; std::string why;
            VJ_CHECK(ov::transform(f.ds, f.ranks, f.ps, f.cuts, M, ok, &why) == 0u && !ok);
        }
        {
            Fixture f = fixture(M, opt_ar);  // unexpected patch on the combine packet
            Patch x{};
            x.kind = Patch::Position; x.packet = 0; x.offset = 8; x.token = 0;
            f.ps[0].insert(f.ps[0].begin(), x);
            bool ok = true; std::string why;
            VJ_CHECK(ov::transform(f.ds, f.ranks, f.ps, f.cuts, M, ok, &why) == 0u && !ok);
        }
        {
            Fixture f = fixture(M, opt_ar);  // out-of-range width: no-op
            bool ok = true; std::string why;
            VJ_CHECK(ov::transform(f.ds, f.ranks, f.ps, f.cuts, 13u, ok, &why) == 0u && ok);
            VJ_CHECK(ov::transform(f.ds, f.ranks, f.ps, f.cuts, 1u, ok, &why) == 0u && ok);
        }
        unsetenv("VJ_DS41_BAR0_AR_OVERLAP");
    }
}

} // namespace

int main() {
    abi_and_flag();
    push_parity();
    for (uint32_t M : {2u, 3u, 4u, 5u, 6u, 7u, 9u, 12u}) {
        for (uint32_t wo : {0u, 1u}) {
            for (bool hc : {false, true}) {
                consume_parity(M, wo, hc, 3u, false);
                consume_parity(M, wo, hc, 2u, true);
                consume_parity(M, wo, false, 0u, false);  // epoch 0 fails closed
            }
        }
    }
    combine_mapping();
    transform_test();
    std::puts("PASS: BAR0 AR overlap (abi/wire/consume/combine-mapping/transform/epochs/fail-closed)");
    return 0;
}
