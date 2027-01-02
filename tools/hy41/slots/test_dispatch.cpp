// SPDX-License-Identifier: AGPL-3.0-only
#include "dispatch.hpp"

#include <cassert>
#include <iostream>
#include <numeric>
#include <string>

#ifdef NDEBUG
#error "Dispatch tests require active assertions."
#endif

using namespace vegajet;
using namespace vegajet::hy41;
using namespace vegajet::hy41::slots;
using Results = std::vector<Verified>;
using Out = std::vector<sched::Delivery>;
namespace {

int32_t next(int32_t id) { return int32_t((uint32_t(id) * 157 + 107) % kVocab); }

std::vector<int32_t> serial(int32_t anchor, uint32_t count) {
    std::vector<int32_t> tokens;
    for (unsigned i = 0; i < count; ++i) tokens.push_back(anchor = next(anchor));
    return tokens;
}

Results verify(const sched::StepPlan& plan) {
    Results results;
    for (const auto& w : plan.items) {
        if (!w.sample) continue;
        Verified reply{w.req, w.seq, w.pos0, {}};
        if (!w.decode) reply.tokens.push_back(next(w.tokens.back()));
        else {
            for (size_t j = 0; j < w.tokens.size(); ++j) {
                const auto t = next(w.tokens[j]);
                reply.tokens.push_back(t);
                if (j + 1 == w.tokens.size() || w.tokens[j + 1] != t) break;
            }
        }
        results.push_back(std::move(reply));
    }
    std::reverse(results.begin(), results.end());
    return results;
}

void replay(std::vector<uint32_t> widths, uint32_t budget, uint32_t reject,
            Allocation policy, bool fixed_total = false) {
    Driver engine(widths.size(), 262144, budget);
    const auto count = fixed_total ? 512u / widths.size() : 128u;
    std::map<uint64_t, std::vector<int32_t>> reference, actual;
    for (size_t i = 0; i < widths.size(); ++i) {
        const auto token = int32_t(i + 10);
        const auto id = engine.submit(std::vector<int32_t>(2633, token), count);
        reference[id] = serial(token, count);
    }
    bool tested = false;
    uint32_t together = 0;
    while (!engine.idle()) {
        Out out;
        const auto& p = engine.begin(policy, [&](uint64_t id, const std::vector<int32_t>& history, uint32_t n) {
            assert(history.size() == 2633 + actual[id].size());
            auto proposed = serial(history.back(), n);
            if (id == 1 && reject < n) proposed[reject] ^= 1;
            return proposed;
        }, out);
        assert(out.empty() && !p.items.empty());
        const auto epoch = engine.generation();
        const auto results = verify(p);
        if (!tested && p.items.front().decode) {
            size_t k = 0;
            for (const auto& w : p.items) {
                const auto want = policy == Allocation::raw ? 1u : widths[w.req - 1];
                assert(w.tokens.size() == want && engine.current(epoch, w.req));
                k += w.tokens.size();
            }
            assert(k <= budget);
            assert(!engine.commit(epoch - 1, results, out));
            auto broken = results;
            ++broken[0].sequence;
            assert(!engine.commit(epoch, broken, out));
            broken = results;
            ++broken[0].pos;
            assert(!engine.commit(epoch, broken, out));
            broken = results;
            broken[0].tokens.front() = kVocab;
            assert(!engine.commit(epoch, broken, out));
            broken = results;
            broken.push_back(results.front());
            assert(!engine.commit(epoch, broken, out));
            broken.clear();
            assert(!engine.commit(epoch, broken, out));
            if (results.front().tokens.size() > 1) {
                broken = results;
                broken.front().tokens[0] ^= 1;
                assert(!engine.commit(epoch, broken, out));
            }
            assert(out.empty());
            tested = true;
        }
        assert(engine.commit(epoch, results, out));
        assert(!engine.commit(epoch, results, out));
        together += out.size() == widths.size();
        for (const auto& d : out) {
            auto& generated = actual[d.req];
            generated.insert(generated.end(), d.tokens.begin(), d.tokens.end());
            if (d.end == sched::EndReason::None) engine.update({d.req, widths[d.req - 1]});
            else assert(d.end == sched::EndReason::Length);
        }
        assert(engine.scheduler().check_invariants());
    }
    assert(actual == reference && tested && together >= 2 && !engine.scheduler().kv().stats().used);
    std::cout << "PASS scripted active=" << widths.size() << " budget=" << budget << " widths=";
    for (auto width : widths) std::cout << width;
    std::cout << " reject=" << reject << " allocation=" << int(policy) << " output=" << count
              << " common_steps=" << together << "\n";
}

void cancellation() {
    Driver d(2, 262144, 4);
    for (uint32_t cycle = 0; cycle < 1000; ++cycle) {
        auto stale = d.submit({11}, 5);
        auto other = d.submit({17}, 2);
        auto later = d.submit({31}, 1);
        Out out;
        auto& first = d.begin(Allocation::raw, {}, out);
        assert(first.items.size() == 2);
        const auto ticket = d.generation();
        assert(d.current(ticket, stale) && d.current(ticket, other));
        auto r = verify(first);
        assert(d.cancel(stale) && !d.cancel(stale) && !d.current(ticket, stale));
        if (cycle % 2) r.pop_back(); // no result delivered after cancellation
        assert(d.commit(ticket, r, out));
        auto& second = d.begin(Allocation::equal, {}, out);
        assert(!d.current(ticket, stale) && !d.current(d.generation(), stale));
        assert(d.current(d.generation(), later));
        assert(!d.commit(ticket, r, out));
        assert(d.commit(d.generation(), verify(second), out));
        assert(d.idle() && !d.cancel(stale) && d.scheduler().check_invariants());
        size_t cancelled = 0, delivered = 0;
        for (const auto& x : out) {
            if (x.req == stale) {
                assert(x.end == sched::EndReason::Cancelled && x.tokens.empty());
                ++cancelled;
            } else {
                assert(x.req == other || x.req == later);
                delivered += x.tokens.size();
            }
        }
        assert(cancelled == 1 && delivered == 3 && !d.scheduler().kv().stats().used);
    }
    std::cout << "PASS 1000 cancellation/refill epochs without stale delivery\n";
}

void mixed() {
    for (uint32_t chunk : {128, 256, 512}) {
        Driver d(2, kMaxContext, 4, chunk);
        auto short_req = d.submit({1}, 512);
        auto long_req = d.submit(std::vector<int32_t>(1044480, 7), 2);
        uint32_t overlaps = 0, read = 0;
        while (!d.idle()) {
            Out out;
            auto& step = d.begin(Allocation::raw, {}, out);
            bool long_read = false, writing = false;
            for (const auto& w : step.items) {
                if (w.req == long_req && !w.decode) {
                    assert(w.pos0 == read && w.tokens.size() == chunk);
                    read += w.tokens.size();
                    long_read = true;
                }
                writing |= w.req == short_req && w.decode;
            }
            overlaps += long_read && writing;
            assert(d.commit(d.generation(), verify(step), out));
        }
        assert(read == 1044480 && overlaps == 511 && d.scheduler().check_invariants());
        std::cout << "PASS mixed reader quantum=" << chunk << " common_steps=" << overlaps << '\n';
    }
}

void policy() {
    const std::array<Demand, 2> d{{{1, 4, {.8, .7, .6}, {1, 1, 1}}, {2, 4, {.3, .2, .1}, {1, 1, 1}}}};
    auto a = assign(d, 4, Allocation::adaptive);
    auto e = assign(d, 4, Allocation::equal);
    assert(a.at(1) == 3 && a.at(2) == 1 && e.at(1) == 2 && e.at(2) == 2);
    auto tie = d;
    tie[1].probability = tie[0].probability;
    for (size_t i = 0; i < 10; ++i)
        assert(assign(tie, 3, Allocation::adaptive, i).at(1 + i % 2) == 2);
    for (unsigned i = 0; i < 4; ++i) {
        auto invalid = d;
        if (i == 0) invalid[0].probability[0] = NAN;
        if (i == 1) invalid[0].incremental_ms[1] = -1;
        if (i == 2) invalid[1].request = 1;
        bool caught = false;
        try { assign(invalid, i == 3 ? 1 : 4, Allocation::adaptive); }
        catch (const std::invalid_argument&) { caught = true; }
        assert(caught);
    }
    std::vector<Waiting> q{{1, 0, 0}};
    for (uint64_t i = 1; i <= 30; ++i) {
        q.push_back({i + 1, i, 8192});
        assert(choose(q, i, 0) == 0);
        const auto k = choose(q, i, 30);
        assert(k == (i == 30 ? 0u : 1u));
        q.erase(q.begin() + k);
    }
    Driver driver(1, 262144, 4);
    bool refused = false;
    try { driver.submit(std::vector<int32_t>(262143), 2); }
    catch (const std::invalid_argument&) { refused = true; }
    assert(refused);
    auto req = driver.submit({33}, 7);
    Out out;
    auto& p = driver.begin(Allocation::equal, {}, out);
    assert(driver.commit(driver.generation(), verify(p), out));
    bool failed = false;
    try {
        driver.begin(Allocation::equal, [](auto, const auto&, auto) -> std::vector<int32_t> {
            throw std::runtime_error("controlled test fault");
        }, out);
    } catch (const std::runtime_error&) { failed = true; }
    assert(failed && driver.idle() && out.back().req == req && out.back().end == sched::EndReason::Failed);
    std::cout << "PASS dynamic/equal/rotating ties, age bound, context overflow, fail-closed draft\n";
}
} // namespace
int main() {
    policy();
    for (auto widths : std::vector<std::vector<uint32_t>>{{4}, {2,2}, {1,1,1,1}, {3,1}, {2,1,1}})
        for (uint32_t i = 0; i <= 3; ++i) replay(widths, 4, i, Allocation::equal);
    for (uint32_t n : {1,2,4,8}) {
        for (bool fixed : {false,true}) replay(std::vector<uint32_t>(n, 1), std::max(n,4u), 0, Allocation::raw, fixed);
        for (uint32_t rows : {4,8,16,32}) {
            if (n > rows) continue;
            const auto width = std::min(4u, rows / n);
            replay(std::vector<uint32_t>(n, width), rows, 1, Allocation::adaptive);
        }
    }
    cancellation();
    mixed();
}
