// SPDX-License-Identifier: AGPL-3.0-only
// CPU admission and teacher-forced routing controls over the unified scheduler.
// Deliberately never constructs a GPU backend or reports an inference rate.
#include "capacity.hpp"
#include "core/request_scheduler.hpp"
#include <iostream>
#include <set>
#include <string>

using namespace vegajet;
using namespace vegajet::hy41;
using namespace vegajet::hy41::slots;

static void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
static uint32_t mix(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
static int32_t teacher(uint32_t slot, uint32_t position, uint32_t common, uint32_t seed) {
    return static_cast<int32_t>((mix(position ^ seed) % (kVocab - 8)) + (position < common ? 0 : slot));
}
static uint32_t replay(uint32_t n, uint32_t c, uint32_t prompt, uint32_t output,
                       uint32_t shared, uint32_t seed, uint32_t page) {
    check(n <= 8 && n && (shared == 0 || shared == 50 || shared == 95), "bad workload");
    check(valid_length(prompt, output, c) && !valid_length(c - 1, 2, c) &&
          valid_length(c - 1, 1, c) && !valid_length(c, 1, c), "context enforcement");
    // All requests share an arrival step. Disable generic token-prefix caching:
    // no physical HY41 snapshot may be assumed from matching IDs alone.
    sched::SchedulerConfig cfg;
    cfg.max_slots = n;
    cfg.prefill_chunk = 128;
    cfg.step_token_budget = n * cfg.prefill_chunk;
    cfg.kv_blocks = n * static_cast<uint32_t>(ceil_div(c, page));
    cfg.block_tokens = page;
    cfg.speculative = cfg.prefix_reuse = false;
    cfg.sequence_context = c;
    sched::RequestScheduler scheduler(cfg);
    const auto common = prompt * shared / 100;
    std::vector<uint32_t> seen(n), generated(n), finished(n);
    std::vector<int32_t> inputs(prompt);
    for (uint32_t slot = 0; slot < n; ++slot) {
        for (uint32_t i = 0; i < prompt; ++i) inputs[i] = teacher(slot + 1, i, common, seed);
        check(scheduler.submit(inputs, output) == slot + 1, "request IDs");
    }
    uint32_t together = 0;
    const auto route = [&](uint64_t id) {
        check(id > 0 && id <= n, "wrong generation");
        return static_cast<uint32_t>(id - 1);
    };
    while (!scheduler.idle()) {
        std::vector<sched::Delivery> out;
        const auto plan = scheduler.schedule({}, out);
        check(!plan.items.empty() && out.empty(), "unexpected drain or preemption");
        std::set<paged::SeqId> distinct;
        std::vector<sched::StepOutput> results;
        for (const auto& w : plan.items) {
            const auto s = route(w.req);
            check(distinct.insert(w.seq).second && seen[s] == w.pos0, "sequence alias or rewind");
            for (const auto t : w.tokens) {
                check(seen[s] < c && t == teacher(s + 1, seen[s], common, seed), "input mismatch");
                ++seen[s];
            }
            if (w.sample) {
                check(seen[s] < c, "output outside context");
                results.push_back({w.req, {teacher(s + 1, seen[s], common, seed)}});
            }
        }
        // Intentionally reverse completions to expose index-based result routing.
        std::reverse(results.begin(), results.end());
        scheduler.commit(plan, results, out);
        uint32_t delivered = 0;
        for (const auto& d : out) {
            const auto s = route(d.req);
            check(!finished[s] && d.tokens.size() == 1, "partial or duplicate delivery");
            check(d.tokens[0] == teacher(s + 1, prompt + generated[s], common, seed), "wrong output");
            ++generated[s];
            ++delivered;
            if (d.end == sched::EndReason::Length) ++finished[s];
            else check(d.end == sched::EndReason::None, "unexpected stop");
        }
        together += delivered == n;
    }
    for (uint32_t s = 0; s < n; ++s) {
        check(generated[s] == output && finished[s] == 1 && seen[s] + 1 == prompt + output, "short run");
    }
    const auto& stats = scheduler.stats();
    check(scheduler.check_invariants() && scheduler.kv().stats().used == 0 &&
          stats.prefix_hit_tokens == 0 && stats.preemptions == 0 && stats.finished == n &&
          stats.prefill_tokens == Amount(n) * prompt && stats.generated == Amount(n) * output &&
          stats.max_decode_batch == n && together == output, "scheduler invariants");
    return together;
}

int main() try {
    Calibration a;
    for (auto& i : a.short_taken) std::cin >> i;
    for (auto& i : a.deep_taken) std::cin >> i;
    std::cin >> a.arena;
    check(bool(std::cin), "missing calibration");
    uint32_t n, c, prompt, output, common, page, hot, rows, seed;
    while (std::cin >> n) {
        check(bool(std::cin >> c >> prompt >> output >> common >> page >> hot >> rows >> seed), "short test");
        const auto p = a.project(n, c, page, hot, rows);
        check(!sufficient(p, a.arena, {}), "projected bytes alone never grant residency");
        const uint32_t overlap = seed ? replay(n, c, prompt, output, common, seed, page) : 0;
        std::cout << overlap << ' ' << p.private_bytes << ' ' << p.replicated_pack << ' ' << p.striped_pack
                  << ' ' << p.tables << ' ' << p.staging << ' ' << p.writable_tails;
        for (auto ranks : {p.replicated, p.striped, p.with_costs})
            for (auto b : ranks) std::cout << ' ' << b;
        std::cout << '\n';
    }
    check(std::cin.eof(), "bad input");
    return 0;
} catch (const std::exception& e) {
    std::cerr << "REFUSE " << e.what() << '\n';
    return 2;
}
