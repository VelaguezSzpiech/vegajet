// SPDX-License-Identifier: AGPL-3.0-only
#include "parallel.hpp"
#include <chrono>
#include <iostream>
#include <random>
#include <string_view>

using namespace vegajet::hy41::reading;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (false)
static std::mt19937 rng(1229);
static void fill(float& x) { x = (int(rng() % 1025) - 512) / 1024.f; }
template<class T> void fill(T& a) { for (auto& x : a) fill(x); }
template<class F> void rejects(F f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("unexpected acceptance");
}
static bool same(float a, float b) {
    return std::isfinite(a) && std::bit_cast<uint32_t>(a) == std::bit_cast<uint32_t>(b);
}
template<class T> bool same(const T& a, const T& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(),
        [](const auto& x, const auto& y) { return same(x, y); });
}
using Clock = std::chrono::steady_clock;
static double us(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}
static void gather_test() {
    std::vector<Packed> table(63);
    for (auto& row : table) {
        for (auto& b : row) b = uint8_t(rng());
        for (size_t j = 1; j < row.size(); j += 18) row[j] = 0x20;
    }
    table[0][0] = 0; table[0][1] = 0x3c; table[0][2] = 0xf0;
    Embedding known{};
    accumulate(known, table[0], 1);
    CHECK(known[0] == -127 && known[16] == 113);
    std::vector<Lookup> requests(513);
    for (auto& r : requests) { r.id = rng() % table.size(); fill(r.weight); }
    auto ref = engram(table, requests);
    auto g = engram(table, requests, Fetch::grouped);
    auto p = engram(table, requests, Fetch::pipeline);
    CHECK(same(ref.hidden, g.hidden) && same(ref.hidden, p.hidden));
    CHECK(p.batches == 5 && p.reads == g.reads && g.reads < ref.reads);
    rejects([&] { engram(table, requests, Fetch::pipeline, 0); });
    requests.back().id = table.size();
    rejects([&] { engram(table, requests, Fetch::pipeline); });
    std::cout << "R01 exact reads direct/grouped/pipeline=" << ref.reads << '/' << g.reads << '/' << p.reads << '\n';
}
static void mixture_test() {
    std::vector<Expert> weights(512);
    for (auto& w : weights) { fill(w.gate); fill(w.up); fill(w.down); }
    for (size_t n : {256, 8}) for (bool correlated : {false, true}) {
        std::vector<Input> inputs(n);
        for (size_t i = 0; i < n; ++i) {
            fill(inputs[i].x);
            for (size_t j = 0; j < 16; ++j)
                inputs[i].routes.push_back({(correlated ? 0 : (i % 32) * 16) + ((15 - j + i) % 16), 1.f / 16});
        }
        auto a = moe(weights, inputs), b = moe(weights, inputs, true);
        CHECK(same(a.hidden, b.hidden) && a.loads == 16 * n);
        CHECK(b.loads == (correlated ? 16 : std::min(n, size_t(32)) * 16));
        rejects([&] { moe(weights, inputs, true, n * 16 * sizeof(Vec) - 1); });
        inputs.back().routes.front().id = 512;
        rejects([&] { moe(weights, inputs, true); });
        std::cout << (n == 8 ? "P10" : "R02") << " exact correlated=" << correlated
                  << " logical_weight_bytes=" << a.loads * sizeof(Expert) << '/' << b.loads * sizeof(Expert) << '\n';
    }
}
static Reader reader() {
    Reader r;
    fill(r.embeddings); fill(r.key); fill(r.value); fill(r.head);
    return r;
}
static void prompt_test(bool full) {
    Reader r = reader();
    for (size_t n : {1, 127, 128, 129, 255, 256, 257, 512, 513, 2633, 3497}) {
        std::vector<unsigned> prompt(n);
        for (auto& x : prompt) x = rng() % 8;
        auto a = r.run(prompt, 64), b = r.run(prompt, 64, true);
        CHECK(same(a.first, b.first) && a.continuation == b.continuation);
        CHECK(a.batches == b.batches + (n % 128 != 1));
    }
    std::cout << "R03 X exact fixture logits and 64 continuation IDs at 11 lengths\n";
    std::vector<unsigned> prompt(full ? 1048576 : 4097);
    for (auto& x : prompt) x = rng() % 8;
    auto ref = r.run(prompt, 32, false, 0, 64);
    CHECK(ref.max_gap == prompt.size());
    for (size_t q : {128, 256, 512}) {
        auto start = Clock::now();
        auto run = r.run(prompt, 32, false, q, 64);
        CHECK(same(ref.first, run.first) && run.peer == ref.peer && run.continuation == ref.continuation);
        CHECK(run.max_gap == q && run.batches == ref.batches);
        std::cout << "R04 exact prompt=" << prompt.size() << " max_pending_gap_rows=" << run.max_gap
                  << " host_us=" << us(start) << '\n';
    }
    rejects([&] { r.run(prompt, 1, false, 129); });
}
static void attention_test() {
    std::vector<KV> data(8192);
    for (auto& x : data) { fill(x.k); fill(x.v); }
    CHECK(attend(data, std::array<Query, 1>{}).hidden[0] == Vec{});
    for (size_t percent : {0, 50, 95, 100}) {
        size_t shared = 2000 * percent / 100;
        std::array<Query, 4> queries;
        for (size_t slot = 0; slot < queries.size(); ++slot) {
            auto& q = queries[slot];
            fill(q.q);
            for (size_t i = 0; i < 2000; ++i) q.ids.push_back(i < shared ? i : slot * 2000 + i);
            std::shuffle(q.ids.begin() + shared, q.ids.end(), rng);
        }
        auto t = Clock::now();
        auto a = attend(data, queries);
        auto base = us(t);
        t = Clock::now();
        auto b = attend(data, queries, shared);
        auto split = us(t);
        t = Clock::now();
        auto c = attend(data, queries, 0, true);
        auto grouped = us(t);
        CHECK(a.reads == 8000 && c.reads == 8000 - 3 * shared && b.reads == c.reads);
        CHECK(same(a.hidden, c.hidden));
        float error = 0;
        size_t drift = 0;
        for (size_t j = 0; j < queries.size(); ++j) for (size_t k = 0; k < 8; ++k) {
            float x = a.hidden[j][k], y = b.hidden[j][k];
            CHECK(std::isfinite(y));
            drift += !same(x, y);
            error = std::max(error, std::abs(x - y));
        }
        CHECK(error < 1e-5f);
        std::cout << "R05 X shared=" << percent << "% changed=" << drift << "/32 max_abs=" << error
                  << " R06 exact reads=" << c.reads << "/8000 host_us base/split/coalesce="
                  << base << '/' << split << '/' << grouped << '\n';
    }
    std::array<Query, 2> q{{{{}, {3, 2, 3}}, {{}, {3, 3, 2}}}};
    CHECK(attend(data, q, 0, true).reads == 2 && same(attend(data, q).hidden, attend(data, q, 0, true).hidden));
    rejects([&] { attend(data, q, 2); });
    q[0].ids[0] = data.size();
    rejects([&] { attend(data, q, 0, true); });
}
static void compare(const Histories& a, const Histories& b) {
    for (size_t i = 0; i < 8; ++i) {
        CHECK(a[i].accepted == b[i].accepted && same(a[i].confidence, b[i].confidence));
        CHECK(same(a[i].logits, b[i].logits) && same(a[i].product, b[i].product));
    }
}
static void draft_test() {
    CorrectionWeights w{};
    fill(w.embeddings); fill(w.base); fill(w.out); fill(w.scale);
    for (auto& s : w.shards) {
        fill(s.gate_h); fill(s.gate_e); fill(s.up_h); fill(s.up_e); fill(s.down);
    }
    fill(w.confidence_h); fill(w.confidence_low); w.bias = 2;
    std::array<Draft, 8> src{};
    for (unsigned i = 0; i < src.size(); ++i) {
        src[i].bonus = i;
        src[i].threshold = i == 1 ? 1.f : (i == 3 ? 0.f : .8f);
        fill(src[i].hidden);
    }
    Dispatcher replay;
    for (size_t width : {1, 3, 7}) for (unsigned mask : {0xff, 0x2a, 0x89, 0x08}) {
        Slots slots{};
        for (size_t i = 0; i < 8; ++i) if ((mask >> i) & 1) slots[i] = {mask, &src[i]};
        Dispatcher scalar, batched;
        auto a = scalar.run(w, slots, slots, width);
        auto b = batched.run(w, slots, slots, width, true);
        Histories ref;
        for (size_t i = 0; i < slots.size(); ++i)
            if (slots[i].source) ref[i] = serial(w, *slots[i].source, width);
        compare(ref, a);
        compare(ref, b);
        CHECK(scalar.projections == batched.projections);
        if (mask == 0xff) {
            CHECK(b[1].accepted.empty() && b[1].logits.size() == 1 && b[3].accepted.size() == width);
            CHECK(batched.launches < scalar.launches);
        }
        for (bool batch : {false, true}) {
            compare(a, replay.run(w, slots, slots, width, batch, true));
            compare(a, replay.run(w, slots, slots, width, batch, true));
        }
        auto stale = slots;
        ++stale[3].generation;
        rejects([&] { replay.run(w, stale, slots, width, true, true); });
        stale = slots; stale[3].source = &src[4];
        rejects([&] { replay.run(w, stale, slots, width, true, true); });
    }
    CHECK(replay.hits == 30 && replay.misses == 18);
    std::cout << "P07 cached wave/lane bytes=" << replay.program_bytes() << '\n';
    Slots one{}; one[0] = {1, &src[0]};
    auto initial = replay.run(w, one, one, 3, true, true);
    src[0].bonus = 7;
    auto changed = replay.run(w, one, one, 3, true, true);
    CHECK(!same(initial[0].logits.front(), changed[0].logits.front()));
    rejects([&] { replay.run(w, {}, {}, 1, true, true); });
    rejects([&] { replay.run(w, one, one, 8, true, true); });
    w = {}; src[0].threshold = .25f;
    auto tie = replay.run(w, one, one, 7, true, true);
    CHECK(tie[0].accepted == std::vector<unsigned>({0, 0}) && tie[0].confidence.size() == 3);
    std::cout << "P06 exact confidence/logits/IDs P07 exact hits/misses=" << replay.hits << '/' << replay.misses << '\n';
}

// A deterministic causal target and deliberately imperfect proposals. Compare
// committed streams, not just row counts or the order of scheduler events.
static void scheduling_test() {
    auto r = reader();
    std::array<Curve, 4> profiles{};
    for (size_t i = 0; i < profiles.size(); ++i) {
        auto& p = profiles[i];
        for (size_t j = 0; j < 8; ++j) {
            p.survival[j] = std::pow(i == 2 ? .99 : .1, j);
            p.ms[j] = j ? .25 : 1;
        }
    }
    auto streams = [&](Policy policy, size_t budget) {
        std::array<Reader::State, 4> states{};
        std::array<std::vector<unsigned>, 4> output;
        for (unsigned i = 0; i < 4; ++i) r.tile(states[i], {&i, 1});
        for (size_t round = 0; round < 64; ++round) {
            auto plan = allocate(profiles, budget, policy);
            for (size_t i = 0; i < 4; ++i) {
                CHECK(plan.width[i] >= 1 && plan.width[i] <= 8);
                auto& s = states[i];
                for (size_t j = 0; j < plan.width[i] && output[i].size() < 64; ++j) {
                    unsigned proposal = unsigned((round + j + i) % 8);
                    unsigned target = s.token();
                    output[i].push_back(target);
                    r.tile(s, {&target, 1});
                    if (target != proposal) break;
                }
            }
        }
        return output;
    };
    auto raw = streams(Policy::raw, 4);
    for (size_t budget : {4, 8, 16, 32}) {
        CHECK(streams(Policy::equal, budget) == raw && streams(Policy::adaptive, budget) == raw);
    }
    auto plan = allocate(profiles, 8, Policy::adaptive);
    CHECK(plan.width == std::vector<size_t>({1, 1, 5, 1}));
    rejects([&] { allocate(profiles, 3); });
    std::cout << "P08 exact 4x64 committed IDs; adaptive widths 1/1/5/1 at budget 8\n";
    Request resident{1, 0, {3, 2, 1}};
    std::array<Reader::State, 4> cuts{};
    for (size_t i = 0; i < 3; ++i) {
        cuts[i + 1] = cuts[i];
        r.tile(cuts[i + 1], std::span(resident.prompt).subspan(i, 1));
    }
    for (bool affinity : {false, true}) {
        std::vector<Request> queue{{2, 0, {3, 2, 1}}, {1, 1, {3, 2}}};
        std::vector<uint64_t> waits;
        size_t saved = 0;
        rejects([&] { choose(queue, resident, 0, 5); });
        for (uint64_t t = 1; !queue.empty(); ++t) {
            size_t i = affinity ? choose(queue, resident, t, 5) : choose(queue, resident, t);
            auto req = queue[i];
            if (req.tenant == 2) CHECK(t == (affinity ? 5u : 1u));
            waits.push_back(t - req.arrival);
            auto ref = r.run(req.prompt, 8);
            size_t match = common(req, resident);
            saved += match;
            auto restored = cuts.at(match);
            if (match < req.prompt.size()) r.tile(restored, std::span(req.prompt).subspan(match));
            CHECK(same(restored.logits, ref.first));
            for (auto id : ref.continuation) {
                CHECK(restored.token() == id);
                r.tile(restored, {&id, 1});
            }
            queue.erase(queue.begin() + i);
            if (t <= 63) queue.push_back({1, t + 1, {3, 2, 0}});
        }
        std::sort(waits.begin(), waits.end());
        CHECK(waits.back() == (affinity ? 5u : 1u) && saved == 128);
        std::cout << "P09 exact affinity=" << affinity << " restored_rows=" << saved << " wait_ticks_p95/max="
                  << waits[(95 * waits.size() - 1) / 100] << '/' << waits.back() << '\n';
    }
}
int main(int argc, char** argv) {
    CHECK(argc == 1 || (argc == 2 && std::string_view(argv[1]) == "--million"));
    gather_test(); mixture_test(); prompt_test(argc == 2); attention_test(); draft_test(); scheduling_test();
    std::cout << "PASS CPU fixtures only\n";
}
