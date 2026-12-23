// SPDX-License-Identifier: AGPL-3.0-only
// Standalone CPU build: link ds41_dispatch_hot.cpp with -ffunction-sections -Wl,--gc-sections.
#include "core/ds41_dispatch_hot.hpp"
#include "tests/test_common.hpp"
#include <algorithm>
#include <chrono>
#include <limits>
#include <random>

using namespace vegajet;
using namespace vegajet::vmengine;

static void heads() {
    std::mt19937 rng(761);
    std::vector<uint32_t> ranks{2, 0, 1};
    std::vector<RankState> st(3);
    for (unsigned t = 0; t < 3; ++t) {
        st[t].io = 0x1000 + t * 4096;
        st[t].batch_toks_va = st[t].io + 128;
    }
    struct Pair { int32_t id; float score; } pairs[3][12];
    for (unsigned m = 2; m <= 12; ++m) for (int mode = 0; mode < 3; ++mode) {
        const bool plain = mode == 0, sharded = mode == 2;
        const unsigned heads = sharded ? 3 : 1;
        for (int trial = 0; trial < 64; ++trial) {
            for (auto& rank : pairs) for (auto& p : rank) {
                p.id = int32_t(rng() % 129280);
                p.score = float(int(rng() % 5) - 2);
            }
            for (auto& rank : pairs) rank[0].score = -std::numeric_limits<float>::max();
            pairs[0][1] = {23, -0.0f}; pairs[1][1] = {5, 0.0f}; pairs[2][1] = {17, 0.0f};
            if (m > 2) pairs[0][2].score = std::numeric_limits<float>::quiet_NaN();
            if (m > 3) pairs[1][3].score = std::numeric_limits<float>::infinity();
            int32_t gold[12], got[12]; float scores[12], actual[12];
            for (unsigned i = 0; i < m; ++i) {
                auto p = pairs[0][i];
                for (unsigned t = 1; t < heads; ++t) {
                    const auto q = pairs[t][i];
                    if (q.score > p.score || (q.score == p.score && q.id < p.id)) p = q;
                }
                scores[i] = p.score;
                gold[i] = std::isfinite(p.score) && p.score > -std::numeric_limits<float>::max() ? p.id : -1;
            }
            int calls = 0, fail = -1;
            const auto wave = [&](const Backend::DownloadRequest* req, size_t n, std::string*) {
                ++calls;
                VJ_CHECK(n == 3 + heads);
                for (size_t j = 0; j < n; ++j) {
                    const auto& d = req[j];
                    const size_t t = std::find(ranks.begin(), ranks.end(), d.rank) - ranks.begin();
                    VJ_CHECK(t < 3);
                    if (d.va == st[t].io) {
                        VJ_CHECK(d.bytes == sizeof(IoBlock));
                        static_cast<IoBlock*>(d.dst)->status = int(t) == fail ? 2 : 0;
                    } else {
                        const unsigned stride = plain ? 64 : 8;
                        VJ_CHECK(t < heads && d.va == st[t].batch_toks_va && d.bytes == stride * m);
                        std::memset(d.dst, 0xab, d.bytes);
                        for (unsigned i = 0; i < m; ++i) {
                            auto* row = static_cast<uint8_t*>(d.dst) + stride * i;
                            std::memcpy(row, &pairs[t][i].id, 4);
                            std::memcpy(row + (plain ? 52 : 4), &pairs[t][i].score, 4);
                        }
                    }
                }
                return fail != 3;
            };
            std::string why;
            const auto run = [&] { return hostzero::read_head<12>(ranks, st, m, plain, sharded, true,
                                                                 got, actual, wave, &why); };
            VJ_CHECK(run() && calls == 1 && !std::memcmp(gold, got, m * 4));
            VJ_CHECK(plain || !std::memcmp(scores, actual, m * 4));
            if (trial) continue;
            pairs[sharded ? 1 : 0][1].id ^= 1; // deliberately corrupt the winning token
            VJ_CHECK(run() && std::memcmp(gold, got, m * 4));
            for (fail = 0; fail <= 3; ++fail) {
                std::fill_n(got, m, 99);
                VJ_CHECK(!run() && std::all_of(got, got + m, [](int id) { return id == 99; }));
                if (fail != 3) VJ_CHECK(why.find("AllReduce timeout") != std::string::npos);
            }
        }
    }
}

static void rollback() {
    std::map<uint32_t, ds41rows::CircularWrite> writes{
        {0, {32, 4096, 2, 16}}, {1, {1024, 8192, 4, 64}}, {2, {12288, 81920, 128, 528}}};
    std::vector<uint8_t> original(90112);
    std::mt19937 rng(114);
    for (auto& b : original) b = uint8_t(rng());
    for (unsigned m = 2; m <= 12; ++m) for (unsigned keep = 0; keep <= m; ++keep)
        for (unsigned pos : {0u, 1u, 2u, 3u, 6u, 121u, 127u, 128u, 253u, 32767u}) {
            auto reference = original, actual = original;
            for (unsigned i = m; i-- > keep;) for (auto it = writes.rbegin(); it != writes.rend(); ++it) {
                const auto& w = it->second;
                if (w.overwrites(pos + i))
                    std::memcpy(reference.data() + w.live(pos + i), reference.data() + w.saved(i), w.bytes);
            }
            size_t packets = 0;
            VJ_CHECK(hostzero::undo_spans(writes, pos, m, keep, [&](uint64_t dst, uint64_t src, uint32_t n) {
                std::memcpy(actual.data() + dst, actual.data() + src, n);
                ++packets;
            }));
            VJ_CHECK(packets <= writes.size() * 2 && reference == actual);
        }
    writes[1].base = writes[0].base;
    VJ_CHECK(!hostzero::undo_spans(writes, 512, 12, 0, [](auto, auto, auto) { VJ_CHECK(false); }));
}

static void replay() {
    std::vector<std::vector<BatchDispatch>> ranks(3, std::vector<BatchDispatch>(950));
    for (auto& ds : ranks) {
        for (size_t i = 0; i < ds.size(); ++i) {
            auto& d = ds[i]; d.kernel_object = 1; d.grid_x = 256;
            if (i % 9) continue;
            d.system_collective = d.bar0_collective = 1;
            d.bar0_epoch_stream = i % 2; d.bar0_tiles = 40; d.bar0_epoch = i + 1; d.bar0_va = 4096;
        }
        VJ_CHECK(Backend::preflight_batch_dispatches_verify(ds, 1, nullptr));
    }
    hostzero::Replay check(ranks[0], true);
    VJ_CHECK(check.agree(ranks, nullptr));
    ranks.back()[9].bar0_epoch++;
    VJ_CHECK(!check.agree(ranks, nullptr));
    for (auto& ds : ranks) ds[18].bar0_epoch = 1;
    VJ_CHECK(!check.agree(ranks, nullptr));
    ranks[0][18].bar0_epoch = 19;
    for (uint32_t prev : {0u, 1u, 7u, 0x80000000u, UINT32_MAX}) {
        uint32_t a = prev, b = 0;
        VJ_CHECK(check.epochs(ranks[0], a, b, nullptr) == bar0_batch_preflight(ranks[0], 950, nullptr, prev));
        if (prev && prev != UINT32_MAX) VJ_CHECK(a == prev && !b);
    }
    using P = Ds41VerifyTemplateCache::Patch;
    std::vector<P> patches;
    for (unsigned i = 0; i < 950; ++i) {
        P p{}; p.packet = i; p.token = i % 12; p.offset = 52;
        if (!(i % 9)) { p.kind = i % 2 ? P::Handoff : P::Bar0; p.mirror_epoch = true; }
        else if (!(i % 7)) { p.kind = P::UndoSrc; p.undo = {8192, 1234, 512, 16}; }
        else { p.kind = P::Position; p.position = {0, 32, i % 5, 4, 4096, 8}; }
        patches.push_back(p);
        for (auto& ds : ranks) ds[i].kernarg_bytes = 128;
    }
    P tree{};
    tree.kind = P::TreeRing; tree.packet = 2; tree.offset = 64;
    tree.position.base = 0x200000008ull; tree.undo = {8192, 1234, 512, 16};
    patches.push_back(tree);
    P cp{};
    cp.kind = P::Coprune; cp.packet = 3; cp.down_packet = 4; cp.offset = 208;
    patches.push_back(cp);
    for (auto& ds : ranks) {
        ds[3].kernarg_bytes = ds[4].kernarg_bytes = 272;
        for (auto& d : ds) std::memset(d.kernarg, 0xa5, sizeof d.kernarg);
    }
    auto masks = ds41hot::ds41_verify_mutable_words(patches, ranks[0]);
    VJ_CHECK(masks.size() == ranks[0].size());
    auto bad = patches;
    bad.back().offset = 270;
    VJ_CHECK(ds41hot::ds41_verify_mutable_words(bad, ranks[0]).empty());
    auto sparse = ranks[0];
    vmplan::TokenPlan plan{};
    RankState a{}, b{};
    a.epoch = b.epoch = UINT32_MAX - 2;
    const auto words = ds41hot::ds41_compile_words(patches, ranks[0]);
    auto reference = ranks[0];
    for (unsigned pos : {0u, 106u, 507u, 512u, 32767u}) {
        for (const auto& p : patches) ds41hot::ds41_apply_patch(p, reference, 0, plan, a, 12, pos, nullptr);
        ds41hot::ds41_replay_full(words, patches, ranks[0], plan, b, 12, pos, nullptr);
        VJ_CHECK(a.epoch == b.epoch && a.handoff_epoch == b.handoff_epoch);
        for (size_t i = 0; i < reference.size(); ++i) {
            const auto bits = masks[i].bits;
            for (auto m = bits >> 8; m; m &= m - 1) {
                const auto off = 4 * ((bits & 255) - 1 + __builtin_ctzll(m));
                std::memcpy(sparse[i].kernarg + off, ranks[0][i].kernarg + off, 4);
            }
            VJ_CHECK(!std::memcmp(reference[i].kernarg, sparse[i].kernarg, sizeof reference[i].kernarg));
            VJ_CHECK(reference[i].bar0_epoch == ranks[0][i].bar0_epoch);
            VJ_CHECK(!std::memcmp(reference[i].kernarg, ranks[0][i].kernarg, sizeof reference[i].kernarg));
        }
    }
    for (bool fast : {false, true}) {
        const auto start = std::chrono::steady_clock::now();
        for (unsigned step = 0; step < 1000; ++step) for (auto& ds : ranks) {
            if (fast) ds41hot::ds41_replay_full(words, patches, ds, plan, b, 12, step, nullptr);
            else for (const auto& p : patches) ds41hot::ds41_apply_patch(p, ds, 0, plan, b, 12, step, nullptr);
        }
        const auto elapsed = std::chrono::steady_clock::now() - start;
        std::printf("synthetic M12 3x950 %s warm patch loop: %.3f us/step (not end-to-end)\n",
                    fast ? "new" : "old", std::chrono::duration<double, std::milli>(elapsed).count());
    }
}

int main() {
    hostzero::RawImage image{{{1, 4096}, {2, 8192}}, std::vector<uint8_t>(152064, 51)};
    auto dst = image.dst;
    auto src = image.data;
    VJ_CHECK(image.matches(dst, src.data(), src.size()));
    src.back() ^= 1;
    VJ_CHECK(!image.matches(dst, src.data(), src.size()));
    VJ_CHECK(image.matches(dst, src.data(), src.size() / 2));
    dst.back().va++;
    VJ_CHECK(!image.matches(dst, src.data(), src.size() / 2));
    heads();
    rollback();
    replay();
    std::puts("PASS: M2..12 head bytes, status, rollback, raw residency, epochs, replay and corruption controls");
}
