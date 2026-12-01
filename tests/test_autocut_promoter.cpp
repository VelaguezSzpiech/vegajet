// SPDX-License-Identifier: AGPL-3.0-only
#include "core/hot_promoter.hpp"
#include "core/weight_loader.hpp"
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <thread>

using namespace vegajet::promo;
#define CHECK(x)                                                                                                       \
    do {                                                                                                               \
        if (!(x)) throw std::runtime_error(#x);                                                                        \
    } while (false)
static auto fill = [](const PromotionBatch& p) { return std::vector<uint8_t>(p.bytes, uint8_t(p.expert)); };
static PromotionBatch request(TransferStage& s, uint32_t layer, uint32_t expert, uint32_t slot, uint64_t bytes) {
    PromotionBatch p;
    p.layer = layer;
    p.expert = expert;
    p.slot = slot;
    p.bytes = bytes;
    for (const auto& v : s.view())
        if (v.layer == layer && v.slot == slot) p.generation = v.generation;
    return p;
}
static void publish(TransferStage& s, const PromotionBatch& p) {
    auto t = s.enqueue(p);
    CHECK(t);
    CHECK(s.complete(t, fill(p)));
    CHECK(s.check_invariants());
}
static void settings() {
    auto none = [](const char*) -> const char* { return nullptr; };
    auto on = [](const char*) { return "auto"; };
    auto bad = [](const char*) { return "wrong"; };
    CHECK(!enabled({}, {}, none));
    CHECK(enabled({}, "auto", none));
    CHECK(enabled({}, "off", on));
    CHECK(!enabled("off", "auto", on));
    CHECK(enabled("auto", "off", bad));
    bool threw = false;
    try {
        enabled({}, {}, bad);
    } catch (const std::invalid_argument&) {
        threw = true;
    }
    CHECK(threw);
    std::cout << "PASS default off; flag > env > file; malformed mode rejected\n";
}
static void stage_safety() {
    TransferStage s(2, 2, 100);
    auto p = request(s, 0, 1, 0, 40);
    auto t = s.enqueue(p);
    CHECK(t);
    CHECK(s.bytes() == 40);
    {
        auto b = s.acquire(0, {1});
        CHECK(!b.data(0));
    }
    CHECK(!s.enqueue(p));
    CHECK(s.complete(t, fill(p)));
    CHECK(!s.complete(t, fill(p)));
    CHECK(!s.enqueue(p)); // old generation
    publish(s, request(s, 1, 7, 0, 40));
    auto too_big = request(s, 1, 8, 1, 30);
    CHECK(!s.enqueue(too_big));
    CHECK(s.bytes() == 80);
    auto drop = s.view()[0];
    too_big.demotions = {drop};
    auto hold = s.acquire(0, {1});
    CHECK(hold.valid());
    CHECK(!s.enqueue(too_big));
    CHECK(s.bytes() == 80);
    hold = {};
    CHECK(s.enqueue(too_big));
    CHECK(s.bytes() == 70);
    CHECK(s.check_invariants());
    // An undersized terminal payload is not ready and its reservation is freed.
    TransferStage failure(1, 1, 8);
    auto f = request(failure, 0, 1, 0, 8);
    auto ft = failure.enqueue(f);
    CHECK(!failure.complete(ft, {1}));
    CHECK(failure.bytes() == 0);
    CHECK(!failure.complete(ft, fill(f)));
    publish(failure, request(failure, 0, 2, 0, 8));
    CHECK(failure.check_invariants());
    std::cout << "PASS pending bytes, stale/duplicate completion, atomic cross-layer budget, failed fill\n";
}
static void concurrent() {
    TransferStage s(1, 2, 32);
    publish(s, request(s, 0, 1, 0, 16));
    std::mutex mutex;
    std::condition_variable cv;
    uint32_t arrived = 0;
    bool release_first = false, release_second = false;
    std::atomic<bool> okay{true};
    auto reader = [&](uint32_t id) {
        auto b = s.acquire(0, {1, 1});
        {
            std::unique_lock<std::mutex> lock(mutex);
            ++arrived;
            cv.notify_all();
            cv.wait(lock, [&] { return id == 0 ? release_first : release_second; });
        }
        if (!b.valid() || !b.data(0) || *b.data(0) != std::vector<uint8_t>(16, 1) || b.data(0) != b.data(1))
            okay = false;
    };
    std::thread a(reader, 0), b(reader, 1);
    {
        std::unique_lock<std::mutex> lock(mutex);
        cv.wait(lock, [&] { return arrived == 2; });
    }
    auto p = request(s, 0, 2, 0, 16);
    CHECK(!s.enqueue(p));
    auto empty = request(s, 0, 3, 1, 16);
    CHECK(!s.enqueue(empty)); // layer generation also retained
    {
        std::lock_guard<std::mutex> lock(mutex);
        release_first = true;
        cv.notify_all();
    }
    a.join();
    CHECK(!s.enqueue(p));
    {
        std::lock_guard<std::mutex> lock(mutex);
        release_second = true;
        cv.notify_all();
    }
    b.join();
    CHECK(okay);
    publish(s, p);
    std::atomic<bool> stop{false};
    std::thread dispatch([&] {
        for (int n = 0; n < 10000; ++n) {
            auto batch = s.acquire(0, {1, 2});
            for (size_t r = 0; r < 2; ++r)
                if (auto data = batch.data(r))
                    if (!batch.valid() || data->size() != 16 || data->at(0) != r + 1) okay = false;
        }
        stop = true;
    });
    uint32_t expert = 1;
    while (!stop) {
        auto q = request(s, 0, expert, 0, 16);
        auto ticket = s.enqueue(q);
        if (ticket) {
            if (!s.complete(ticket, fill(q))) okay = false;
            expert = 3 - expert;
        }
    }
    dispatch.join();
    CHECK(okay);
    CHECK(s.check_invariants());
    std::cout << "PASS two concurrent in-flight batches block refill until LAST release; 10000 racing dispatches\n";
}
static Options options() {
    Options o;
    o.active = true;
    o.slots_per_layer = 16;
    o.budget_bytes = 16 * 64;
    o.bytes_per_step = 2 * 64;
    o.max_admits = 2;
    return o;
}
static std::vector<Expert> inventory() {
    std::vector<Expert> v;
    for (uint32_t e = 0; e < 256; ++e)
        v.push_back({0, e, 64, 0, e < 16, false});
    return v;
}
static void traces() {
    auto run = [](bool zipf) {
        auto o = options();
        HotPromoter p(o, inventory()), replay(o, inventory());
        p.seed(fill);
        replay.seed(fill);
        std::mt19937 rng(306);
        std::vector<double> weights(256, 1);
        if (zipf)
            for (size_t i = 0; i < 256; ++i)
                weights[i] = 1 / std::pow(double(i + 1), 1.1);
        std::discrete_distribution<uint32_t> route(weights.begin(), weights.end());
        uint64_t baseline = 0, measured = 0, hits = 0;
        for (uint64_t step = 1; step <= 30000; ++step) {
            uint32_t e = route(rng);
            if (zipf) e = (e + 128) % 256; // request differs from the offline static placement
            {
                auto b = p.stage().acquire(0, {e});
                if (step > 1000) {
                    ++measured;
                    hits += b.slots()[0] >= 0;
                    baseline += e < 16;
                }
            }
            p.observe(0, {e}, step);
            replay.observe(0, {e}, step);
            uint64_t bytes = 0;
            p.rebalance(step, [&](const auto& b) {
                bytes += b.bytes;
                return fill(b);
            });
            replay.rebalance(step, fill);
            CHECK(bytes <= o.bytes_per_step);
            CHECK(p.stage().bytes() <= o.budget_bytes);
            CHECK(p.stage().check_invariants());
            auto a = p.stage().view(), b = replay.stage().view();
            CHECK(a.size() == b.size());
            for (size_t i = 0; i < a.size(); ++i)
                CHECK(a[i].expert == b[i].expert && a[i].generation == b[i].generation);
        }
        const double gain = double(hits) / measured - double(baseline) / measured;
        if (zipf)
            CHECK(gain >= .10);
        else
            CHECK(p.stats().promotions == 0);
        CHECK(p.stats().promotions == replay.stats().promotions);
        std::cout << "PASS " << (zipf ? "Zipf(1.1)" : "uniform") << " hit_rate=" << double(hits) / measured
                  << " static=" << double(baseline) / measured << " gain=" << gain
                  << " promotions=" << p.stats().promotions << "; per-step/resident byte caps; deterministic replay\n";
    };
    run(true);
    run(false);
}
static void cross_layer() {
    Options o;
    o.active = true;
    o.layers = 2;
    o.slots_per_layer = 2;
    o.budget_bytes = 100;
    o.bytes_per_step = 60;
    o.window = 4;
    o.min_residency = 8;
    o.min_score = 1;
    std::vector<Expert> v{{0, 0, 40, 0, true, true},
                          {0, 1, 40, 0, true, false},
                          {1, 0, 60, 0, false, false},
                          {1, 1, 40, 0, false, false}};
    HotPromoter p(o, v);
    p.seed(fill);
    for (uint64_t step = 1; step <= 40; ++step) {
        p.observe(1, {0}, step);
        p.rebalance(step, fill);
        CHECK(p.stage().bytes() <= 100);
        CHECK(p.stage().check_invariants());
    }
    {
        auto a = p.stage().acquire(0, {0, 1});
        CHECK(a.data(0));
        CHECK(!a.data(1));
    }
    {
        auto b = p.stage().acquire(1, {0});
        CHECK(b.data(0));
    }
    CHECK(p.stats().demotions == 1);
    const double before = p.frequency(1, 0, 40);
    CHECK(p.frequency(1, 0, 104) < before * .3);
    // Short request deadline excludes all speculative admissions.
    HotPromoter short_request(o, v);
    short_request.seed(fill);
    for (uint64_t step = 1; step <= 40; ++step) {
        short_request.observe(1, {0}, step);
        short_request.rebalance(step, fill, step);
    }
    CHECK(short_request.stats().promotions == 0);
    std::cout << "PASS cross-layer 40+60 budget; pinned expert; decay; two-window hysteresis; request deadlines\n";
}
static void policy_controls() {
    Options o;
    o.active = true;
    o.slots_per_layer = 2;
    o.budget_bytes = 32;
    o.bytes_per_step = 32;
    o.window = 2;
    o.min_residency = 0;
    o.min_score = 0;
    HotPromoter p(o, {{0, 0, 16, 0, true, false},
                      {0, 1, 16, 0, false, false},
                      {0, 2, 16, 0, false, false},
                      {0, 3, 33, 0, false, false}});
    p.load_prior({0, 0, 0, 0});
    p.seed(fill);
    for (uint64_t step = 1; step <= 4; ++step) {
        p.observe(0, {1, 2}, step);
        p.rebalance(step, fill);
        if (step == 2) CHECK(p.stats().promotions == 0); // First eligible window alone cannot admit.
    }
    CHECK(p.stats().promotions == 1 && p.stats().demotions == 0); // Empty before unobserved resident.
    {
        auto b = p.stage().acquire(0, {0, 1});
        CHECK(b.data(0) && b.data(1));
    }
    p.rebalance(4, fill);
    CHECK(p.stats().promotions == 1); // Per-layer limit survives repeated calls.
    for (uint64_t step = 5; step <= 8; ++step) {
        p.observe(0, {2, 3}, step);
        p.rebalance(step, fill);
    }
    CHECK(p.stats().promotions == 2 && p.stats().demotions == 1);
    {
        auto b = p.stage().acquire(0, {2, 3});
        CHECK(b.data(0) && !b.data(1));
    } // Oversized expert never admitted.
    const auto routes = p.stats().routes;
    bool refused = false;
    try {
        p.observe(0, {2, 999}, 9);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    CHECK(refused && p.stats().routes == routes);
    refused = false;
    try {
        p.observe(0, {2}, 7);
    } catch (const std::invalid_argument&) {
        refused = true;
    }
    CHECK(refused);
    Options zero = o;
    zero.budget_bytes = 0;
    HotPromoter disabled_budget(zero, {{0, 0, 16, 0, false, false}});
    for (uint64_t step = 1; step <= 8; ++step) {
        disabled_budget.observe(0, {0}, step);
        disabled_budget.rebalance(step, fill);
    }
    CHECK(disabled_budget.stats().promotions == 0 && disabled_budget.stage().bytes() == 0);
    HotPromoter prior(o, {{0, 0, 16, .5, false, false}});
    CHECK(std::abs(prior.frequency(0, 0, 10) - .5 * std::pow(o.decay, 10)) < 1e-12);
    std::cout << "PASS two-window admission; free-slot preference; per-layer/step cap; oversized/zero budget; decayed "
                 "priors; rejected observations atomic\n";
}
static void loader(const std::filesystem::path& dir) {
    const auto path = dir / "vj306_rows.bin";
    {
        std::ofstream out(path, std::ios::binary);
        const auto bytes = std::vector<uint8_t>(64, 23);
        out.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
    }
    vegajet::load::LoaderOptions o;
    o.slots = 1;
    o.iodepth = 1;
    o.io.simulate_unavailable = true;
    vegajet::load::WeightLoader loader(std::make_unique<vegajet::load::RowSource>(path.string(), 32, 2), o);
    TransferStage s(1, 1, 32);
    auto p = request(s, 0, 23, 0, 32);
    CHECK(s.load(p, loader, 1));
    CHECK(loader.fetch(0).bytes == 32); // invalidates loader view, NOT the promoted copy
    {
        auto b = s.acquire(0, {23});
        CHECK(b.data(0) && *b.data(0) == std::vector<uint8_t>(32, 23));
    }
    auto fail = request(s, 0, 9, 0, 32);
    bool threw = false;
    try {
        s.load(fail, loader, 8);
    } catch (const std::exception&) {
        threw = true;
    }
    CHECK(threw);
    CHECK(s.bytes() == 0 && s.check_invariants());
    std::filesystem::remove(path);
    std::cout << "PASS VJ-400 loader demand-copy lifetime and failed-read reservation retirement\n";
}
int main(int argc, char** argv) {
    try {
        CHECK(argc == 2);
        settings();
        stage_safety();
        concurrent();
        cross_layer();
        policy_controls();
        loader(argv[1]);
        traces();
    } catch (const std::exception& e) {
        std::cerr << "FAIL " << e.what() << '\n';
        return 1;
    }
}
