// SPDX-License-Identifier: AGPL-3.0-only
// Standalone CPU oracle: exercise the same range builder as VmEngine, including restorations.
#include "core/dspark_dyn_shortlist.hpp"
#include "ops/kernels/vj_dspark_ultra_v2.hpp"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>

using namespace vegajet::dspark;
using Bytes = std::vector<uint8_t>;
#define REQUIRE(x)                                                                                                     \
    do {                                                                                                               \
        if (!(x)) {                                                                                                    \
            std::fprintf(stderr, "line %d: %s\n", __LINE__, #x);                                                       \
            std::exit(1);                                                                                              \
        }                                                                                                              \
    } while (0)

namespace {
constexpr unsigned K = 4096, B = 256;
template <class T> T get(const uint8_t* p) {
    T v;
    std::memcpy(&v, p, sizeof v);
    return v;
}
template <class T> void put(uint8_t* p, T v) {
    std::memcpy(p, &v, sizeof v);
}
float reduce(float* lanes, unsigned n) {
    while (n > 1) {
        n /= 2;
        for (unsigned i = 0; i < n; ++i)
            lanes[i] += lanes[i + n];
    }
    return lanes[0];
}
// Signed adjacent nibbles (W4A8) or signed bytes, one half per 32 weights.
float score(const uint8_t* codes, const uint8_t* scales, const uint8_t* bias, bool w4, unsigned seed) {
    float head[32] = {}, markov[64] = {};
    for (unsigned b = 0; b < K / 32; ++b) {
        int dot = 0;
        for (unsigned j = b * 32; j < (b + 1) * 32; ++j) {
            int w = w4 ? int(((codes[j / 2] >> (4 * (j % 2))) & 15) ^ 8) - 8 : int(int8_t(codes[j]));
            dot += w * (int((j * 17 + seed) % 251) - 125);
        }
        float d = float(get<_Float16>(scales + 2 * b)) * (float(b % 7 + 1) / 512);
        head[b % 32] = std::fma(float(dot), d, head[b % 32]);
    }
    for (unsigned j = 0; j < B; ++j) {
        unsigned lane = j / 2 % 64;
        markov[lane] = std::fma(get<float>(bias + 4 * j), float(int((j + seed) % 19) - 9) / 16, markov[lane]);
    }
    return reduce(head, 32) + reduce(markov, 64);
}

void run(bool w4) {
    Shortlist s;
    s.vocab = 129280;
    s.n = 32768;
    s.n_ranks = 3;
    s.rank_count = balanced_rank_counts(s.n, 3);
    s.rank_offset = {0, 10944, 21888};
    s.inverse.assign(s.vocab, UINT32_MAX);
    for (unsigned i = 0; i < s.n; ++i) {
        s.ids.push_back(i + 300);
        s.inverse[i + 300] = i;
    }
    // Force head/tail of each stripe, including the shorter last stripe.
    std::vector<unsigned> selected;
    for (unsigned r = 0; r < 3; ++r) {
        auto first = s.ids.begin() + s.rank_offset[r];
        s.rank_rows.emplace_back(first, first + s.rank_count[r]);
        selected.push_back(*first);
        selected.push_back(first[s.rank_count[r] - 1]);
    }
    for (auto id : s.ids)
        if (std::find(selected.begin(), selected.end(), id) == selected.end()) s.freq_order.push_back(id);
    s.freq_order.insert(s.freq_order.end(), selected.begin(), selected.end());
    const auto slots = eviction_slots(s);
    const std::vector<int32_t> prompt = {301, 302, 303, 304, 305,   306,   307,   308,   309,    310,
                                         311, 312, 301, 302, 40710, 90568, 34824, 50284, 121711, 17055 + 20000};
    CachedHead src;
    src.code_rb = w4 ? K / 2 : K;
    src.scale_rb = K / 16;
    src.codes.resize(size_t(s.vocab) * src.code_rb);
    src.scales.resize(size_t(s.vocab) * src.scale_rb);
    Bytes bias(size_t(s.vocab) * B * 4);
    auto init = [&](unsigned id) {
        unsigned x = id;
        for (unsigned j = 0; j < src.code_rb; ++j)
            src.codes[id * src.code_rb + j] = (x = x * 1664525u + 1013904223u) >> 24;
        for (unsigned j = 0; j < K / 32; ++j)
            put(src.scales.data() + id * src.scale_rb + 2 * j, _Float16(float(1 + (id + j) % 97) / 2048));
        for (unsigned j = 0; j < B; ++j)
            put(bias.data() + 4 * (id * B + j), j == 0 ? -0.f : float(int((id + j) % 16) - 8) / 32);
    };
    for (auto id : selected)
        init(id);
    for (auto id : prompt)
        if (s.inverse[id] == UINT32_MAX) init(id);
    std::vector<CompactTarget> targets(3);
    std::vector<Bytes> mem(3);
    unsigned formats[] = {vjdsparkstraight::Wave64, vjdsparkstraight::BF16, vjdsparkv2::kQ8Exact};
    for (unsigned r = 0; r < 3; ++r) {
        auto& t = targets[r];
        t.rows = s.rank_count[r];
        t.code_va = 64;
        t.scale_va = t.code_va + t.rows * src.code_rb;
        t.map_va = t.scale_va + t.rows * src.scale_rb;
        t.biases.push_back({t.map_va + 4 * t.rows, B, formats[r], &bias});
        mem[r].resize(t.biases[0].va + vjdsparkv2::markov_bytes(t.rows * B, formats[r]));
        std::memcpy(mem[r].data() + t.map_va, s.rank_rows[r].data(), 4 * t.rows);
    }
    const DynConfig cfg{true, 6};
    std::vector<RowSwap> resident, delta;
    std::vector<RowWrite> writes;
    std::string err;
    auto apply = [&] {
        for (auto& w : writes) {
            REQUIRE(w.rank < 3 && w.va + w.bytes.size() <= mem[w.rank].size() && w.bytes.size() % 4 == 0);
            std::memcpy(mem[w.rank].data() + w.va, w.bytes.data(), w.bytes.size());
        }
    };
    unsigned checked = 0;
    for (const auto& ctx : std::vector<std::vector<int32_t>>{prompt, prompt, {40710, 90568, 34824}, {}}) {
        DynPlan p, dense;
        REQUIRE(plan_delta(s, slots, resident, ctx, cfg, &p, &delta, &err));
        REQUIRE(build_plan(s, ctx, cfg, &dense, &err));
        REQUIRE(stage_rows(src, targets, delta, &writes, &err));
        apply();
        if (!checked) REQUIRE(delta.size() == 6);
        for (unsigned r = 0; r < 3; ++r)
            REQUIRE(!std::memcmp(mem[r].data() + targets[r].map_va, dense.rank_rows[r].data(), 4 * targets[r].rows));
        for (unsigned seed : {1u, 11u, 47u}) {
            float best = -INFINITY, ref = -INFINITY;
            unsigned winner = 0, expected = 0;
            for (auto base_id : selected) {
                unsigned row = s.inverse[base_id],
                         r = row < 10944   ? 0
                             : row < 21888 ? 1
                                           : 2,
                         lr = row - s.rank_offset[r];
                const auto& t = targets[r];
                auto m = mem[r].data();
                unsigned id = dense.ids[row], mapped = get<unsigned>(m + t.map_va + 4 * lr);
                auto c = m + t.code_va + lr * src.code_rb, d = m + t.scale_va + lr * src.scale_rb,
                     b = m + t.biases[0].va;
                auto fc = src.codes.data() + id * src.code_rb, fd = src.scales.data() + id * src.scale_rb,
                     fb = bias.data() + id * B * 4;
                REQUIRE(!std::memcmp(c, fc, src.code_rb) && !std::memcmp(d, fd, src.scale_rb));
                uint8_t decoded[4 * B];
                for (unsigned j = 0; j < B; ++j) {
                    unsigned i = lr * B + j;
                    if (r == 0) put(decoded + 4 * j, get<float>(b + 4 * i));
                    if (r == 1) put(decoded + 4 * j, unsigned(get<uint16_t>(b + 2 * i)) << 16);
                    if (r == 2) {
                        int q = int8_t(b[i]);
                        float sc = get<float>(b + t.rows * B + 4 * (i / 32));
                        put(decoded + 4 * j, q == -128 ? -0.f : q * sc);
                    }
                }
                REQUIRE(!std::memcmp(decoded, fb, sizeof decoded));
                float a = score(c, d, decoded, w4, seed), f = score(fc, fd, fb, w4, seed);
                REQUIRE(!std::memcmp(&a, &f, 4));
                ++checked;
                if (a > best) {
                    best = a;
                    winner = mapped;
                }
                if (f > ref) {
                    ref = f;
                    expected = id;
                }
                if (checked == 1) {
                    auto save = get<uint16_t>(d);
                    put(d, _Float16(5));
                    REQUIRE(score(c, d, decoded, w4, seed) != f);
                    put(d, save);
                }
            }
            REQUIRE(winner == expected);
        }
        resident = std::move(p.swaps);
    }
    REQUIRE(resident.empty());
    std::vector<double> us;
    for (int i = 0; i < 1000; ++i) {
        const auto start = std::chrono::steady_clock::now();
        DynPlan p;
        std::vector<RowSwap> changes;
        std::vector<RowWrite> batch;
        REQUIRE(plan_delta(s, slots, resident, prompt, cfg, &p, &changes, &err));
        REQUIRE(stage_rows(src, targets, changes, &batch, &err));
        for (auto& w : batch)
            std::memcpy(mem[w.rank].data() + w.va, w.bytes.data(), w.bytes.size());
        us.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count());
    }
    std::sort(us.begin(), us.end());
    std::printf("%s PASS %u/%u logits, argmax, corruption control; six-row CPU stage+RAM copy p50=%.2fus p99=%.2fus\n",
                w4 ? "Q4_DOT8" : "Q8_DP4A", checked, checked, us[500], us[990]);
}
} // namespace
int main() {
    run(true);
    run(false);
}
