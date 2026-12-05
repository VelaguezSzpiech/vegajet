// SPDX-License-Identifier: AGPL-3.0-only
#include "core/hot_cluster.hpp"

#include <algorithm>
#include <numeric>

namespace vegajet::hotva {

namespace {
uint64_t align_up(uint64_t v, uint64_t a) { return (v + a - 1u) & ~(a - 1u); }
}  // namespace

Plan plan_hot_cluster(const std::vector<Candidate>& tensors, uint32_t chunks, uint64_t chunk_bytes, uint64_t align) {
    Plan p;
    p.chunks = chunks;
    p.chunk_bytes = chunk_bytes;
    const uint64_t cap = static_cast<uint64_t>(chunks) * chunk_bytes;
    std::vector<size_t> order(tensors.size());
    std::iota(order.begin(), order.end(), size_t{0});
    // reads per byte of residency is reads_per_token itself (both scale with bytes); ties: larger, then name
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const Candidate& x = tensors[a];
        const Candidate& y = tensors[b];
        if (x.reads_per_token != y.reads_per_token) return x.reads_per_token > y.reads_per_token;
        if (x.bytes != y.bytes) return x.bytes > y.bytes;
        return x.name < y.name;
    });
    std::vector<bool> is_hot(tensors.size(), false);
    uint64_t cursor = 0;
    double read_total = 0.0, read_hot = 0.0;
    for (const auto& t : tensors) read_total += t.reads_per_token * static_cast<double>(t.bytes);
    for (size_t i : order) {
        const Candidate& t = tensors[i];
        if (t.bytes == 0 || t.reads_per_token <= 0.0) continue;
        const uint64_t start = align_up(cursor, align);
        if (start + t.bytes > cap) continue;  // a smaller, colder tensor may still fit after it
        p.hot.push_back({t.name, t.bytes, start});
        cursor = start + t.bytes;
        is_hot[i] = true;
        read_hot += t.reads_per_token * static_cast<double>(t.bytes);
    }
    for (size_t i = 0; i < tensors.size(); ++i)
        if (!is_hot[i]) p.cold.push_back(tensors[i].name);
    p.hot_bytes = cursor;
    p.hot_read_share = read_total > 0.0 ? read_hot / read_total : 0.0;
    return p;
}

bool apply_hot_cluster(kfd::KfdArena& arena, const Plan& plan, std::string* why) {
    const auto fail = [why](const std::string& w) {
        if (why) *why = w;
        return false;
    };
    if (plan.hot.empty()) return true;
    if (!arena.enable_tiers(static_cast<uint64_t>(plan.chunks) * plan.chunk_bytes, plan.chunk_bytes))
        return fail("the arena cannot hold a " + std::to_string(plan.chunks) + " x " + std::to_string(plan.chunk_bytes >> 20) +
                    " MiB hot tier (it is not empty, or the hot tier would leave no cold chunk)");
    const kfd::KfdArena::Mark m = arena.mark();
    for (const auto& h : plan.hot) {
        const uint64_t va = arena.alloc(h.bytes, kAlign, kfd::Tier::HOT);
        if (va == 0 || va - arena.slab.va != h.offset || arena.hot_spill_bytes != 0) {
            arena.rollback(m);
            return fail(h.name + " did not land at its planned hot offset " + std::to_string(h.offset) +
                        " (quarantined region or a plan built for another alignment)");
        }
    }
    return true;
}

}  // namespace vegajet::hotva
