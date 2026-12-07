// SPDX-License-Identifier: AGPL-3.0-only
// Host tests for the Equation 2 EVICT expert-union planner (core/eq2_union_planner.{hpp,cpp}).
//
// Everything here is checked against an independent reference written from first principles (naive O(n^2)
// dedup + selection sort + a per-expert scan of the token-major routing), never against the code under test.
#include "core/eq2_union_planner.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

using vegajet::eq2::Eq2ExpertUnionPlan;
using vegajet::eq2::Eq2PackResult;
using vegajet::eq2::Eq2RoutingInput;
using vegajet::eq2::Eq2UnionBuildResult;
using vegajet::eq2::ExpertEntry;
using vegajet::eq2::SlotRef;

namespace {

int g_checks = 0;
int g_fail = 0;

void report(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_fail;
        std::printf("FAIL %s\n", what.c_str());
    }
}

// ---------------------------------------------------------------------------------------------------
// Deterministic RNG (splitmix64) so the statistical tests are reproducible without <random> distributions.
// ---------------------------------------------------------------------------------------------------
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint64_t next() {
        s += 0x9E3779B97F4A7C15ull;
        uint64_t z = s;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint32_t bounded(uint32_t n) { return static_cast<uint32_t>(next() % n); }
};

// ---------------------------------------------------------------------------------------------------
// Routing patterns
// ---------------------------------------------------------------------------------------------------
enum Pattern : uint32_t {
    kPatternHot = 0,     // heavy reuse of a tiny pool: many multi-hit experts
    kPatternSpread = 1,  // every slot distinct (needs E >= M*top_k)
    kPatternSame = 2,    // one expert for every slot
    kPatternRandom = 3,  // uniform random over [0, E)
    kPatternPair = 4,    // exactly two experts, alternating
};

const char* pattern_name(uint32_t p) {
    switch (p) {
        case kPatternHot: return "hot";
        case kPatternSpread: return "spread";
        case kPatternSame: return "same";
        case kPatternRandom: return "random";
        default: return "pair";
    }
}

void make_ids(std::vector<int32_t>& ids, uint32_t M, uint32_t top_k, uint32_t E, uint32_t pattern, uint64_t seed) {
    Rng rng(seed);
    ids.assign(static_cast<size_t>(M) * top_k, 0);
    const uint32_t pool = E < 11u ? E : 11u;
    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t k = 0; k < top_k; ++k) {
            const uint32_t s = t * top_k + k;
            uint32_t v = 0;
            switch (pattern) {
                case kPatternHot: v = ((s * 17u) + 5u) % pool; break;
                case kPatternSpread: v = s % E; break;
                case kPatternSame: v = 7u % E; break;
                case kPatternRandom: v = rng.bounded(E); break;
                default: v = (s % 2u) * (E / 2u) % E; break;
            }
            ids[s] = static_cast<int32_t>(v % E);
        }
    }
}

// ---------------------------------------------------------------------------------------------------
// Independent reference: naive O(n^2) dedup, selection sort by (hit_count desc, expert_id asc), then a
// per-expert scan of the token-major routing for the slot list.
// ---------------------------------------------------------------------------------------------------
struct RefExpert {
    uint32_t id = 0;
    uint32_t hits = 0;
    uint32_t is_shared = 0;
    uint32_t l2 = 0;
    uint32_t shard = 0;
    uint32_t begin = 0;
    std::vector<std::pair<uint32_t, uint32_t>> slots; // (token, slot) in token-major order
};

struct RefPlan {
    uint32_t M = 0, top_k = 0, n_slots = 0, n_union = 0, n_streamed = 0, tp_rank = 0, tp_world = 1;
    std::vector<RefExpert> ex;
};

RefPlan ref_build(const std::vector<int32_t>& ids, uint32_t M, uint32_t top_k, const std::vector<uint8_t>& mask,
                  uint32_t tp_world, uint32_t tp_rank) {
    RefPlan r;
    r.M = M;
    r.top_k = top_k;
    r.n_slots = M * top_k;
    r.tp_world = tp_world;
    r.tp_rank = tp_rank;

    std::vector<uint32_t> uid;
    std::vector<uint32_t> hit;
    for (uint32_t s = 0; s < r.n_slots; ++s) {
        const uint32_t v = static_cast<uint32_t>(ids[s]);
        bool found = false;
        for (size_t i = 0; i < uid.size(); ++i) {
            if (uid[i] == v) {
                hit[i] += 1u;
                found = true;
                break;
            }
        }
        if (!found) {
            uid.push_back(v);
            hit.push_back(1u);
        }
    }

    // Selection sort on (hit descending, id ascending). Ids are unique, so this is a total order.
    std::vector<uint32_t> perm(uid.size());
    for (size_t i = 0; i < perm.size(); ++i) perm[i] = static_cast<uint32_t>(i);
    for (size_t i = 0; i < perm.size(); ++i) {
        size_t best = i;
        for (size_t j = i + 1; j < perm.size(); ++j) {
            const uint32_t a = perm[best];
            const uint32_t b = perm[j];
            if (hit[b] > hit[a] || (hit[b] == hit[a] && uid[b] < uid[a])) best = j;
        }
        if (best != i) {
            const uint32_t tmp = perm[i];
            perm[i] = perm[best];
            perm[best] = tmp;
        }
    }

    uint32_t begin = 0;
    for (size_t i = 0; i < perm.size(); ++i) {
        RefExpert e;
        e.id = uid[perm[i]];
        e.hits = hit[perm[i]];
        e.is_shared = mask.empty() ? 0u : static_cast<uint32_t>(mask[e.id]);
        e.l2 = (e.hits >= 2u || e.is_shared != 0u) ? 1u : 0u;
        e.shard = tp_world == 3u ? (e.id % 3u) : 0u;
        e.begin = begin;
        begin += e.hits;
        r.ex.push_back(e);
    }
    r.n_union = static_cast<uint32_t>(r.ex.size());

    // Slot lists: scan the routing in (token, slot) order so each expert's list is sorted by (token, slot).
    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t k = 0; k < top_k; ++k) {
            const uint32_t v = static_cast<uint32_t>(ids[t * top_k + k]);
            for (size_t i = 0; i < r.ex.size(); ++i) {
                if (r.ex[i].id == v) {
                    r.ex[i].slots.push_back(std::make_pair(t, k));
                    break;
                }
            }
        }
    }
    for (size_t i = 0; i < r.ex.size(); ++i) {
        if (r.ex[i].l2 == 0u) r.n_streamed += 1u;
    }
    return r;
}

void compare_plan(const Eq2ExpertUnionPlan& p, const RefPlan& r, const std::string& tag) {
    report(p.M == r.M, tag + ": M");
    report(p.top_k == r.top_k, tag + ": top_k");
    report(p.n_slots == r.n_slots, tag + ": n_slots");
    report(p.n_union == r.n_union, tag + ": n_union " + std::to_string(p.n_union) + " vs ref " +
                                       std::to_string(r.n_union));
    report(p.n_streamed == r.n_streamed, tag + ": n_streamed");
    report(p.tp_world == r.tp_world, tag + ": tp_world");
    report(p.tp_rank == r.tp_rank, tag + ": tp_rank");

    uint32_t cursor = 0;
    for (uint32_t i = 0; i < r.n_union && i < p.n_union; ++i) {
        const ExpertEntry& x = p.experts[i];
        const RefExpert& y = r.ex[i];
        const std::string at = tag + ": expert[" + std::to_string(i) + "]";
        report(x.expert_id == y.id, at + " expert_id " + std::to_string(x.expert_id) + " vs ref " +
                                        std::to_string(y.id));
        report(x.hit_count == y.hits, at + " hit_count");
        report(x.slot_count == y.hits, at + " slot_count");
        report(x.slot_begin == y.begin, at + " slot_begin");
        report(x.slot_begin == cursor, at + " contiguous slot_begin");
        report(x.is_shared == y.is_shared, at + " is_shared");
        report(x.use_l2_cache == y.l2, at + " use_l2_cache");
        report(x.shard == y.shard, at + " shard");
        report(x.reserved0 == 0u, at + " reserved0");
        for (uint32_t s = 0; s < y.hits && s < x.slot_count; ++s) {
            const SlotRef& ref = p.slots[x.slot_begin + s];
            report(ref.token_idx == y.slots[s].first && ref.slot_idx == y.slots[s].second,
                   at + " slot[" + std::to_string(s) + "] (" + std::to_string(ref.token_idx) + "," +
                       std::to_string(ref.slot_idx) + ") vs ref (" + std::to_string(y.slots[s].first) + "," +
                       std::to_string(y.slots[s].second) + ")");
        }
        cursor += x.slot_count;
    }
    report(cursor == p.n_slots, tag + ": plan slot ranges cover n_slots");
}

// ---------------------------------------------------------------------------------------------------
// 1. Plan == independent reference, and plan_violation() == nullptr, for every pattern / shape.
// ---------------------------------------------------------------------------------------------------
void test_reference_equivalence() {
    const uint32_t Ms[] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u};
    const uint32_t Es[] = {128u, 256u, 512u};
    const uint32_t patterns[] = {kPatternHot, kPatternSpread, kPatternSame, kPatternRandom, kPatternPair};
    uint64_t seed = 0xC0FFEEull;

    for (size_t mi = 0; mi < sizeof(Ms) / sizeof(Ms[0]); ++mi) {
        for (size_t ei = 0; ei < sizeof(Es) / sizeof(Es[0]); ++ei) {
            for (size_t pi = 0; pi < sizeof(patterns) / sizeof(patterns[0]); ++pi) {
                const uint32_t M = Ms[mi];
                const uint32_t E = Es[ei];
                const uint32_t pattern = patterns[pi];
                for (uint32_t top_k = 1; top_k <= 8u; top_k += 3u) {
                    for (uint32_t mask_mode = 0; mask_mode < 3u; ++mask_mode) {
                        std::vector<int32_t> ids;
                        make_ids(ids, M, top_k, E, pattern, ++seed);
                        std::vector<uint8_t> mask;
                        if (mask_mode != 0u) {
                            mask.assign(E, 0);
                            for (uint32_t e = 0; e < E; ++e) {
                                mask[e] = (mask_mode == 1u) ? 0u : static_cast<uint8_t>((e % 7u) == 3u ? 1u : 0u);
                            }
                        }
                        for (uint32_t tp = 0; tp < 2u; ++tp) {
                            const uint32_t tp_world = tp == 0u ? 1u : 3u;
                            Eq2RoutingInput in;
                            in.M = M;
                            in.top_k = top_k;
                            in.n_experts_local = E;
                            in.tp_rank = tp == 0u ? 0u : (seed % 3u);
                            in.tp_world = tp_world;
                            in.top_ids = ids.data();
                            in.shared_expert_mask = mask.empty() ? nullptr : mask.data();

                            const Eq2UnionBuildResult r = vegajet::eq2::build_union_plan(in);
                            std::string tag = std::string("ref M=") + std::to_string(M) + " E=" +
                                              std::to_string(E) + " k=" + std::to_string(top_k) + " pat=" +
                                              pattern_name(pattern) + " mask=" + std::to_string(mask_mode) +
                                              " tp=" + std::to_string(tp_world);
                            report(r.ok, tag + ": build ok");
                            report(r.why == nullptr, tag + ": why is null on success");
                            if (!r.ok) continue;
                            report(vegajet::eq2::plan_violation(r.plan) == nullptr,
                                   tag + ": plan_violation");
                            report(vegajet::eq2::packed_plan_violation(r.plan) == nullptr,
                                   tag + ": packed_plan_violation on a full plan");

                            const RefPlan ref = ref_build(ids, M, top_k, mask, tp_world, in.tp_rank);
                            compare_plan(r.plan, ref, tag);

                            // The strict entry point only differs when the mask is null.
                            const Eq2UnionBuildResult rs = vegajet::eq2::build_union_plan_strict(in);
                            if (mask.empty()) {
                                report(!rs.ok, tag + ": strict refuses a null mask");
                                report(rs.why != nullptr && rs.why[0] != '\0', tag + ": strict reason");
                                report(rs.plan.n_union == 0u && rs.plan.n_slots == 0u,
                                       tag + ": strict refusal leaves no partial plan");
                            } else {
                                report(rs.ok, tag + ": strict ok with a mask");
                                report(std::memcmp(&rs.plan, &r.plan, sizeof(r.plan)) == 0,
                                       tag + ": strict plan is identical to the lenient one");
                            }
                        }
                    }
                }
            }
        }
    }
    std::printf("  [1] reference equivalence done (%d checks so far)\n", g_checks);
}

// ---------------------------------------------------------------------------------------------------
// 2. Bit-exact scatter/gather through the union plan vs a naive per-token MoE routing loop.
//    The synthetic expert table holds small integers and the weights are powers of two, so every product
//    and every partial sum is exactly representable: the two routes must agree bit for bit even though they
//    accumulate the k terms in different orders.
// ---------------------------------------------------------------------------------------------------
constexpr uint32_t kDim = 8;

template <typename T>
void bit_exact_case(uint32_t M, uint32_t E, uint32_t pattern, uint64_t seed) {
    const uint32_t top_k = 8u;
    std::vector<int32_t> ids;
    make_ids(ids, M, top_k, E, pattern, seed);

    Eq2RoutingInput in;
    in.M = M;
    in.top_k = top_k;
    in.n_experts_local = E;
    in.tp_rank = 0;
    in.tp_world = 1;
    in.top_ids = ids.data();
    in.shared_expert_mask = nullptr;

    const Eq2UnionBuildResult r = vegajet::eq2::build_union_plan(in);
    const std::string tag = std::string("bitexact M=") + std::to_string(M) + " E=" + std::to_string(E) +
                            " pat=" + pattern_name(pattern) + " sizeof(T)=" + std::to_string(sizeof(T));
    report(r.ok, tag + ": build ok");
    if (!r.ok) return;

    // Synthetic expert table: integer-valued so every product is exact.
    std::vector<T> table(static_cast<size_t>(E) * kDim, T(0));
    for (uint32_t e = 0; e < E; ++e) {
        for (uint32_t d = 0; d < kDim; ++d) {
            const uint32_t raw = (e * 37u + d * 11u + 3u) % 2001u;
            table[static_cast<size_t>(e) * kDim + d] = static_cast<T>(static_cast<int32_t>(raw) - 1000);
        }
    }
    // Per-slot gate weights: (1..3) * 2^-(0..3), all dyadic -> exact.
    std::vector<T> w(static_cast<size_t>(M) * top_k, T(0));
    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t k = 0; k < top_k; ++k) {
            const int mult = static_cast<int>((t * 3u + k * 5u) % 3u) + 1;
            const int shift = static_cast<int>((t + 2u * k) % 4u);
            w[static_cast<size_t>(t) * top_k + k] = static_cast<T>(static_cast<double>(mult) * std::ldexp(1.0, -shift));
        }
    }

    // Naive per-token MoE: out[t] = sum_k w[t][k] * expert_row(ids[t][k]), accumulated in k order.
    std::vector<T> naive(static_cast<size_t>(M) * kDim, T(0));
    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t k = 0; k < top_k; ++k) {
            const uint32_t e = static_cast<uint32_t>(ids[t * top_k + k]);
            const T wv = w[static_cast<size_t>(t) * top_k + k];
            for (uint32_t d = 0; d < kDim; ++d) {
                naive[static_cast<size_t>(t) * kDim + d] += wv * table[static_cast<size_t>(e) * kDim + d];
            }
        }
    }

    // Union pass: one gather per expert, then one weighted scatter per slot of that expert.
    std::vector<T> via(static_cast<size_t>(M) * kDim, T(0));
    for (uint32_t i = 0; i < r.plan.n_union; ++i) {
        const ExpertEntry& x = r.plan.experts[i];
        const T* row = &table[static_cast<size_t>(x.expert_id) * kDim];
        for (uint32_t s = 0; s < x.slot_count; ++s) {
            const SlotRef& ref = r.plan.slots[x.slot_begin + s];
            const T wv = w[static_cast<size_t>(ref.token_idx) * top_k + ref.slot_idx];
            T* out = &via[static_cast<size_t>(ref.token_idx) * kDim];
            for (uint32_t d = 0; d < kDim; ++d) out[d] += wv * row[d];
        }
    }

    bool all_equal = true;
    bool nonzero = false;
    for (size_t i = 0; i < naive.size(); ++i) {
        if (!(naive[i] == via[i])) all_equal = false;
        if (via[i] != static_cast<T>(0)) nonzero = true;
    }
    report(all_equal, tag + ": every element is bit-identical to the naive loop");
    report(std::memcmp(naive.data(), via.data(), naive.size() * sizeof(T)) == 0,
           tag + ": byte-identical result buffers");
    report(nonzero, tag + ": the synthetic case actually produced non-zero activations");
}

void test_bit_exact_scatter() {
    const uint32_t Ms[] = {1u, 2u, 4u, 5u, 8u};
    const uint32_t Es[] = {128u, 256u, 512u};
    const uint32_t patterns[] = {kPatternHot, kPatternSpread, kPatternSame, kPatternRandom, kPatternPair};
    uint64_t seed = 0x5EEDull;
    for (size_t mi = 0; mi < sizeof(Ms) / sizeof(Ms[0]); ++mi) {
        for (size_t ei = 0; ei < sizeof(Es) / sizeof(Es[0]); ++ei) {
            for (size_t pi = 0; pi < sizeof(patterns) / sizeof(patterns[0]); ++pi) {
                const uint64_t s = ++seed;
                bit_exact_case<float>(Ms[mi], Es[ei], patterns[pi], s);
                bit_exact_case<double>(Ms[mi], Es[ei], patterns[pi], s);
            }
        }
    }
    std::printf("  [2] bit-exact scatter/gather done (%d checks so far)\n", g_checks);
}

// ---------------------------------------------------------------------------------------------------
// 3. Coupon collector: mean unique-expert count == E * (1 - (1 - 1/E)^(M*top_k)).
// ---------------------------------------------------------------------------------------------------
void test_coupon_collector() {
    const uint32_t Ms[] = {1u, 2u, 4u, 5u, 8u};
    const uint32_t Es[] = {128u, 256u, 512u};
    const uint32_t top_k = 8u;
    const uint32_t trials = 3000u;

    for (size_t mi = 0; mi < sizeof(Ms) / sizeof(Ms[0]); ++mi) {
        for (size_t ei = 0; ei < sizeof(Es) / sizeof(Es[0]); ++ei) {
            const uint32_t M = Ms[mi];
            const uint32_t E = Es[ei];
            const uint32_t n = M * top_k;
            Rng rng(0x1234ull + static_cast<uint64_t>(M) * 1000u + E);

            std::vector<int32_t> ids(static_cast<size_t>(n), 0);
            std::vector<uint32_t> counts(E, 0);
            double sum_u = 0.0;
            uint32_t max_u = 0;
            bool bound_ok = true;
            bool slots_ok = true;
            bool counts_ok = true;

            for (uint32_t trial = 0; trial < trials; ++trial) {
                for (uint32_t s = 0; s < n; ++s) ids[s] = static_cast<int32_t>(rng.bounded(E));

                Eq2RoutingInput in;
                in.M = M;
                in.top_k = top_k;
                in.n_experts_local = E;
                in.tp_rank = 0;
                in.tp_world = 1;
                in.top_ids = ids.data();
                in.shared_expert_mask = nullptr;

                const Eq2UnionBuildResult r = vegajet::eq2::build_union_plan(in);
                if (!r.ok) {
                    report(false, "coupon: build failed");
                    continue;
                }
                const uint32_t U = r.plan.n_union;
                sum_u += static_cast<double>(U);
                if (U > max_u) max_u = U;
                if (U > n) bound_ok = false;
                if (r.plan.n_slots != n) slots_ok = false;

                // Dedup must neither lose nor duplicate a slot nor mis-attribute a hit.
                for (uint32_t s = 0; s < n; ++s) counts[static_cast<uint32_t>(ids[s])] += 1u;
                uint32_t seen = 0;
                for (uint32_t i = 0; i < r.plan.n_union; ++i) {
                    const ExpertEntry& x = r.plan.experts[i];
                    if (x.expert_id >= E) counts_ok = false;
                    if (x.hit_count != counts[x.expert_id]) counts_ok = false;
                    seen += x.slot_count;
                }
                if (seen != n) slots_ok = false;
                for (uint32_t s = 0; s < n; ++s) counts[static_cast<uint32_t>(ids[s])] = 0u;
                if (trial == 0u) {
                    report(vegajet::eq2::plan_violation(r.plan) == nullptr,
                           "coupon: plan_violation on the first trial");
                }
            }

            const double mean_u = sum_u / static_cast<double>(trials);
            const double inv = 1.0 - 1.0 / static_cast<double>(E);
            const double p1 = 1.0 - std::pow(inv, static_cast<double>(n));
            const double expected = static_cast<double>(E) * p1;
            const double p2 = 1.0 - 2.0 * std::pow(inv, static_cast<double>(n)) +
                              std::pow(1.0 - 2.0 / static_cast<double>(E), static_cast<double>(n));
            const double var_bin = static_cast<double>(E) * p1 * (1.0 - p1) +
                                   static_cast<double>(E) * static_cast<double>(E - 1u) *
                                       (p2 - p1 * p1);
            const double sd_mean = std::sqrt((var_bin > 0.0 ? var_bin : 0.0) / static_cast<double>(trials));
            const double tol = 6.0 * sd_mean + 1e-9;

            const std::string tag = "coupon M=" + std::to_string(M) + " E=" + std::to_string(E);
            report(std::fabs(mean_u - expected) <= tol,
                   tag + ": mean U " + std::to_string(mean_u) + " vs closed form " + std::to_string(expected) +
                       " (tol " + std::to_string(tol) + ")");
            report(bound_ok, tag + ": U <= M*top_k on every trial");
            report(slots_ok, tag + ": n_slots preserved and hit counts sum to n_slots");
            report(counts_ok, tag + ": every hit_count matches an independent per-id tally");
            report(std::fabs(mean_u - expected) / expected < 0.05, tag + ": mean U within 5% of the closed form");
            std::printf("  [3] M=%u E=%3u n=%2u  mean U = %8.3f  closed form = %8.3f  (max U = %u)\n", M, E, n,
                        mean_u, expected, max_u);
        }
    }
}

// ---------------------------------------------------------------------------------------------------
// 4. Cache hints: n_streamed == number of 1-hit, non-shared experts; multi-hit and shared stay cacheable.
// ---------------------------------------------------------------------------------------------------
void test_cache_hints() {
    const uint32_t M = 4u;
    const uint32_t top_k = 8u;
    const uint32_t E = 128u;
    // expert 5 hit 3x, expert 7 hit 2x, then 27 one-hit experts.
    const int32_t raw[4][8] = {
        {5, 7, 20, 21, 22, 23, 24, 25},
        {5, 7, 30, 31, 32, 33, 34, 35},
        {5, 40, 41, 42, 43, 44, 45, 46},
        {60, 61, 62, 63, 64, 65, 66, 67},
    };
    std::vector<int32_t> ids(32u, 0);
    for (uint32_t t = 0; t < M; ++t) {
        for (uint32_t k = 0; k < top_k; ++k) ids[t * top_k + k] = raw[t][k];
    }
    // 5 -> shared too (multi-hit + shared), 21 and 60 -> shared one-hit.
    std::vector<uint8_t> mask(E, 0);
    mask[5] = 1;
    mask[21] = 1;
    mask[60] = 1;

    Eq2RoutingInput in;
    in.M = M;
    in.top_k = top_k;
    in.n_experts_local = E;
    in.tp_rank = 0;
    in.tp_world = 1;
    in.top_ids = ids.data();
    in.shared_expert_mask = mask.data();

    const Eq2UnionBuildResult r = vegajet::eq2::build_union_plan(in);
    report(r.ok, "hints: build ok");
    if (!r.ok) return;
    report(vegajet::eq2::plan_violation(r.plan) == nullptr, "hints: plan_violation");

    uint32_t expect_one_hit = 0;
    uint32_t seen_ids[128] = {0};
    for (uint32_t s = 0; s < 32u; ++s) {
        const uint32_t v = static_cast<uint32_t>(ids[s]);
        if (seen_ids[v] == 0u) {
            uint32_t n = 0;
            for (uint32_t q = 0; q < 32u; ++q) {
                if (static_cast<uint32_t>(ids[q]) == v) ++n;
            }
            if (n == 1u && mask[v] == 0u) ++expect_one_hit;
        }
        seen_ids[v] += 1u;
    }

    report(r.plan.n_union == 29u, "hints: 29 unique experts, got " + std::to_string(r.plan.n_union));
    report(r.plan.n_streamed == expect_one_hit,
           "hints: n_streamed " + std::to_string(r.plan.n_streamed) + " vs expected " +
               std::to_string(expect_one_hit));
    report(expect_one_hit == 25u, "hints: the reference count itself is 25");

    uint32_t streamed = 0, cacheable = 0;
    uint32_t one_hit = 0, multi_hit = 0, shared = 0;
    bool order_ok = true;
    bool hints_ok = true;
    for (uint32_t i = 0; i < r.plan.n_union; ++i) {
        const ExpertEntry& x = r.plan.experts[i];
        const uint32_t want = vegajet::eq2::use_l2_cache_for(x.hit_count, x.is_shared);
        if (x.use_l2_cache != want) hints_ok = false;
        if (x.use_l2_cache == 0u) {
            ++streamed;
            if (x.hit_count != 1u || x.is_shared != 0u) hints_ok = false;
        } else {
            ++cacheable;
            if (x.hit_count < 2u && x.is_shared == 0u) hints_ok = false;
        }
        if (x.hit_count == 1u) ++one_hit; else ++multi_hit;
        if (x.is_shared != 0u) ++shared;
        if (i > 0u) {
            const ExpertEntry& pv = r.plan.experts[i - 1u];
            if (pv.hit_count < x.hit_count) order_ok = false;
            if (pv.hit_count == x.hit_count && pv.expert_id > x.expert_id) order_ok = false;
        }
    }
    report(hints_ok, "hints: every use_l2_cache matches use_l2_cache_for(hit_count, is_shared)");
    report(streamed + cacheable == r.plan.n_union, "hints: streamed + cacheable == n_union");
    report(streamed == r.plan.n_streamed, "hints: n_streamed == counted streamed experts");
    report(order_ok, "hints: 2+-hit experts precede 1-hit experts, ids ascending inside a tier");
    report(shared == 3u, "hints: three experts are flagged shared, got " + std::to_string(shared));
    report(one_hit == 27u && multi_hit == 2u, "hints: 27 one-hit and 2 multi-hit experts");
    report(r.plan.experts[0].expert_id == 5u && r.plan.experts[0].hit_count == 3u,
           "hints: the heaviest expert is id 5 with 3 hits");
    report(r.plan.experts[1].expert_id == 7u && r.plan.experts[1].hit_count == 2u,
           "hints: the second expert is id 7 with 2 hits");
    report(r.plan.experts[2].expert_id == 20u, "hints: then the one-hit tier starts at the smallest id (20)");

    // A shared 1-hit expert must be cacheable even though it streams data it never reuses.
    for (uint32_t i = 0; i < r.plan.n_union; ++i) {
        if (r.plan.experts[i].expert_id == 21u || r.plan.experts[i].expert_id == 60u) {
            report(r.plan.experts[i].use_l2_cache == 1u, "hints: a shared 1-hit expert stays cacheable");
            report(r.plan.experts[i].is_shared == 1u, "hints: is_shared is propagated from the mask");
        }
    }
    std::printf("  [4] cache hints done (%d checks so far)\n", g_checks);
}

void test_refusals() {
    const uint32_t E = 128u;
    const uint32_t kBaseSlots = 8u;

    // Every case owns its routing storage, so a pointer captured before the vector grows stays valid.
    struct Case {
        std::string name;
        uint32_t cause; // cases that share a cause must share a reason, and vice versa
        Eq2RoutingInput in;
        std::vector<int32_t> ids;
        std::vector<uint8_t> mask;
    };
    std::vector<Case> cases;
    cases.reserve(16);

    auto add = [&](uint32_t cause, const char* name, const std::vector<int32_t>& ids,
                   const std::vector<uint8_t>& mask) {
        Case c;
        c.name = name;
        c.cause = cause;
        c.ids = ids;
        c.mask = mask;
        cases.push_back(c);
    };
    auto base_ids = [&]() {
        std::vector<int32_t> v(kBaseSlots, 0);
        for (uint32_t i = 0; i < kBaseSlots; ++i) v[i] = static_cast<int32_t>((i * 13u) % E);
        return v;
    };
    const std::vector<int32_t> good_ids = base_ids();
    const std::vector<uint8_t> zero_mask(E, 0);

    struct Patch {
        uint32_t M, top_k, n_experts_local, tp_rank, tp_world;
        bool null_ids;
        bool null_mask;
    };
    const Patch ok_patch = {4u, 2u, E, 0u, 1u, false, false};

    auto add_case = [&](uint32_t cause, const char* name, const Patch& p, const std::vector<int32_t>& ids,
                        const std::vector<uint8_t>& mask) {
        add(cause, name, ids, mask);
        Case& c = cases.back();
        c.in.M = p.M;
        c.in.top_k = p.top_k;
        c.in.n_experts_local = p.n_experts_local;
        c.in.tp_rank = p.tp_rank;
        c.in.tp_world = p.tp_world;
        c.in.top_ids = p.null_ids ? nullptr : c.ids.data();
        c.in.shared_expert_mask = p.null_mask ? nullptr : c.mask.data();
    };

    auto patched = [&](uint32_t M, uint32_t top_k, uint32_t n_local, uint32_t rank, uint32_t world, bool no_ids,
                       bool no_mask) {
        Patch p = ok_patch;
        p.M = M;
        p.top_k = top_k;
        p.n_experts_local = n_local;
        p.tp_rank = rank;
        p.tp_world = world;
        p.null_ids = no_ids || ok_patch.null_ids;
        p.null_mask = no_mask || ok_patch.null_mask;
        return p;
    };

    const uint32_t max_m = vegajet::eq2::kMaxM;
    const uint32_t max_k = vegajet::eq2::kMaxTopK;
    const uint32_t max_e = vegajet::eq2::kMaxExpertId;

    add_case(1u, "M == 0", patched(0u, 2u, E, 0u, 1u, false, false), good_ids, zero_mask);
    add_case(2u, "M > kMaxM", patched(max_m + 1u, 2u, E, 0u, 1u, false, false), good_ids, zero_mask);
    add_case(3u, "top_k == 0", patched(4u, 0u, E, 0u, 1u, false, false), good_ids, zero_mask);
    add_case(4u, "top_k > kMaxTopK", patched(4u, max_k + 1u, E, 0u, 1u, false, false), good_ids, zero_mask);
    add_case(5u, "null top_ids", patched(4u, 2u, E, 0u, 1u, true, false), good_ids, zero_mask);
    add_case(6u, "n_experts_local == 0", patched(4u, 2u, 0u, 0u, 1u, false, false), good_ids, zero_mask);
    add_case(7u, "n_experts_local > kMaxExpertId", patched(4u, 2u, max_e + 1u, 0u, 1u, false, false), good_ids,
             zero_mask);
    add_case(8u, "tp_world == 2", patched(4u, 2u, E, 0u, 2u, false, false), good_ids, zero_mask);
    add_case(8u, "tp_world == 0", patched(4u, 2u, E, 0u, 0u, false, false), good_ids, zero_mask);
    add_case(9u, "tp_rank >= tp_world", patched(4u, 2u, E, 3u, 3u, false, false), good_ids, zero_mask);

    {
        std::vector<int32_t> bad = good_ids;
        bad[3] = -1;
        add_case(10u, "negative id", patched(4u, 2u, E, 0u, 1u, false, false), bad, zero_mask);
    }
    {
        std::vector<int32_t> bad = good_ids;
        bad[5] = static_cast<int32_t>(E);
        add_case(11u, "id == n_experts_local", patched(4u, 2u, E, 0u, 1u, false, false), bad, zero_mask);
    }
    {
        std::vector<int32_t> bad = good_ids;
        bad[6] = static_cast<int32_t>(vegajet::eq2::kMaxExpertId);
        std::vector<uint8_t> wide(max_e, 0);
        add_case(11u, "id == kMaxExpertId with E == kMaxExpertId", patched(4u, 2u, max_e, 0u, 1u, false, false), bad,
                 wide);
    }
    {
        std::vector<int32_t> bad = good_ids;
        bad[7] = 100000;
        add_case(11u, "id far above the domain", patched(4u, 2u, E, 0u, 1u, false, false), bad, zero_mask);
    }
    {
        std::vector<uint8_t> bad_mask = zero_mask;
        bad_mask[static_cast<size_t>(good_ids[0])] = 2u;
        add_case(12u, "mask byte is not a flag", patched(4u, 2u, E, 0u, 1u, false, false), good_ids, bad_mask);
    }
    {
        std::vector<uint8_t> bad_mask = zero_mask;
        bad_mask[static_cast<size_t>(good_ids[1])] = 255u;
        add_case(12u, "mask byte is 255", patched(4u, 2u, E, 0u, 1u, false, false), good_ids, bad_mask);
    }
    std::vector<const char*> reasons;
    for (size_t i = 0; i < cases.size(); ++i) {
        const Eq2UnionBuildResult r = vegajet::eq2::build_union_plan(cases[i].in);
        const std::string tag = std::string("refuse ") + cases[i].name;
        report(!r.ok, tag + ": must refuse");
        report(r.why != nullptr, tag + ": reason is non-null");
        if (r.why != nullptr) report(std::strlen(r.why) > 0u, tag + ": reason is non-empty");
        report(r.plan.n_union == 0u, tag + ": no partial plan (n_union)");
        report(r.plan.n_slots == 0u, tag + ": no partial plan (n_slots)");
        report(r.plan.M == 0u && r.plan.top_k == 0u, tag + ": no partial plan (shape)");
        report(vegajet::eq2::packed_plan_violation(r.plan) != nullptr, tag + ": the empty plan is not consumable");
        reasons.push_back(r.why);
    }

    // Each refusal cause names one static reason: different causes never share a string, and inputs that trip the
    // same clause report the same string (so a caller can switch on the pointer).
    uint32_t distinct_causes = 0;
    for (size_t i = 0; i < cases.size(); ++i) {
        bool first_of_cause = true;
        for (size_t j = 0; j < i; ++j) {
            if (cases[j].cause == cases[i].cause) first_of_cause = false;
        }
        if (first_of_cause) ++distinct_causes;
        for (size_t j = i + 1; j < cases.size(); ++j) {
            const bool same_cause = cases[j].cause == cases[i].cause;
            const bool same_string = reasons[i] != nullptr && reasons[j] != nullptr &&
                                     std::strcmp(reasons[i], reasons[j]) == 0;
            const std::string tag = std::string("refusals: ") + cases[i].name + " vs " + cases[j].name;
            if (same_cause) {
                report(same_string, tag + ": the same cause reports the same reason");
            } else {
                report(!same_string, tag + ": different causes report different reasons");
            }
        }
    }
    report(distinct_causes >= 10u, "refusals: the suite covers at least 10 distinct refusal causes");

    // The unpatched shape of the base case must build, otherwise the refusal set proves nothing.
    Eq2RoutingInput base;
    base.M = ok_patch.M;
    base.top_k = ok_patch.top_k;
    base.n_experts_local = ok_patch.n_experts_local;
    base.tp_rank = ok_patch.tp_rank;
    base.tp_world = ok_patch.tp_world;
    base.top_ids = good_ids.data();
    base.shared_expert_mask = zero_mask.data();
    report(vegajet::eq2::build_union_plan(base).ok, "refuse: the uncorrupted base input builds");

    // A null mask is the one documented optional field: lenient accepts it, strict refuses it.
    {
        Eq2RoutingInput in = base;
        in.shared_expert_mask = nullptr;
        const Eq2UnionBuildResult lax = vegajet::eq2::build_union_plan(in);
        report(lax.ok, "refuse: a null mask is accepted by the lenient build");
        bool all_zero = true;
        for (uint32_t i = 0; i < lax.plan.n_union; ++i) {
            if (lax.plan.experts[i].is_shared != 0u) all_zero = false;
        }
        report(all_zero, "refuse: a null mask means no expert is shared");
        const Eq2UnionBuildResult strict = vegajet::eq2::build_union_plan_strict(in);
        report(!strict.ok, "refuse: the strict build rejects a null mask");
        report(strict.why != nullptr && std::strlen(strict.why) > 0u, "refuse: strict reason is non-empty");
        report(strict.plan.n_union == 0u, "refuse: strict refusal leaves no partial plan");
    }

    // Packing refusals.
    {
        Eq2UnionBuildResult good = vegajet::eq2::build_union_plan(base);
        report(good.ok, "refuse: the base input builds");
        const Eq2PackResult bad_rank = vegajet::eq2::pack_plan_for_rank(good.plan, 1u);
        report(!bad_rank.ok, "refuse: pack with rank >= tp_world is rejected");
        report(bad_rank.why != nullptr && std::strlen(bad_rank.why) > 0u, "refuse: pack reason is non-empty");
        report(bad_rank.plan.n_union == 0u, "refuse: pack refusal leaves no partial plan");

        Eq2ExpertUnionPlan broken = good.plan;
        broken.n_union = broken.n_union + 1u;
        const Eq2PackResult bad_plan = vegajet::eq2::pack_plan_for_rank(broken, 0u);
        report(!bad_plan.ok, "refuse: pack of a malformed plan is rejected");

        Eq2ExpertUnionPlan broken2 = good.plan;
        broken2.experts[0].hit_count += 1u;
        report(!vegajet::eq2::pack_plan_for_rank(broken2, 0u).ok,
               "refuse: pack of a plan with an inconsistent hit_count is rejected");
    }
    std::printf("  [5] refusals done (%d checks so far)\n", g_checks);
}

void test_determinism() {
    Rng rng(0xD00DFEEDull);
    for (uint32_t iter = 0; iter < 200u; ++iter) {
        const uint32_t M = 1u + rng.bounded(vegajet::eq2::kMaxM);
        const uint32_t top_k = 1u + rng.bounded(vegajet::eq2::kMaxTopK);
        const uint32_t E = (rng.bounded(2u) == 0u) ? 128u : 512u;
        std::vector<int32_t> ids(static_cast<size_t>(M) * top_k, 0);
        for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>(rng.bounded(E));
        std::vector<uint8_t> mask(E, 0);
        for (uint32_t e = 0; e < E; ++e) mask[e] = static_cast<uint8_t>(rng.bounded(4u) == 0u ? 1u : 0u);

        Eq2RoutingInput in;
        in.M = M;
        in.top_k = top_k;
        in.n_experts_local = E;
        in.tp_world = 3u;
        in.tp_rank = rng.bounded(3u);
        in.top_ids = ids.data();
        in.shared_expert_mask = mask.data();

        const Eq2UnionBuildResult a = vegajet::eq2::build_union_plan(in);
        const Eq2UnionBuildResult b = vegajet::eq2::build_union_plan(in);
        report(a.ok && b.ok, "determinism: both builds succeed");
        report(std::memcmp(&a.plan, &b.plan, sizeof(a.plan)) == 0, "determinism: byte-identical plans");

        const Eq2PackResult pa = vegajet::eq2::pack_plan_for_rank(a.plan, in.tp_rank);
        const Eq2PackResult pb = vegajet::eq2::pack_plan_for_rank(b.plan, in.tp_rank);
        report(pa.ok && pb.ok, "determinism: both packs succeed");
        report(std::memcmp(&pa.plan, &pb.plan, sizeof(pa.plan)) == 0, "determinism: byte-identical packed plans");
    }
    std::printf("  [6] determinism done (%d checks so far)\n", g_checks);
}

void test_tp_shards() {
    // Column-shard wrappers must be the frozen geometry, not a copy of it.
    report(vegajet::eq2::expert_col_count(0u, 1u) == 512u, "tp: tp=1 rank 0 owns all 512 columns");
    report(vegajet::eq2::expert_col_begin(0u, 1u) == 0u, "tp: tp=1 rank 0 column begin is 0");
    report(vegajet::eq2::expert_col_quanta(0u, 1u) == vegajet::eq2::kTp3TotalQuanta, "tp: tp=1 has every quantum");
    report(vegajet::eq2::expert_col_count(1u, 1u) == 0u, "tp: tp=1 rank 1 is not servable");
    report(vegajet::eq2::expert_col_count(0u, 3u) == 160u, "tp: tp=3 rank 0 width");
    report(vegajet::eq2::expert_col_count(1u, 3u) == 192u, "tp: tp=3 rank 1 width");
    report(vegajet::eq2::expert_col_count(2u, 3u) == 160u, "tp: tp=3 rank 2 width");
    report(vegajet::eq2::expert_col_count(3u, 3u) == 0u, "tp: tp=3 rank 3 is not servable");
    report(vegajet::eq2::expert_col_begin(0u, 3u) == 0u, "tp: tp=3 rank 0 column begin");
    report(vegajet::eq2::expert_col_begin(1u, 3u) == 160u, "tp: tp=3 rank 1 column begin");
    report(vegajet::eq2::expert_col_begin(2u, 3u) == 352u, "tp: tp=3 rank 2 column begin");
    report(vegajet::eq2::expert_col_quanta(0u, 3u) == 5u, "tp: tp=3 rank 0 quanta");
    report(vegajet::eq2::expert_col_quanta(1u, 3u) == 6u, "tp: tp=3 rank 1 quanta");
    report(vegajet::eq2::expert_col_quanta(2u, 3u) == 5u, "tp: tp=3 rank 2 quanta");
    report(vegajet::eq2::expert_col_count(0u, 3u) + vegajet::eq2::expert_col_count(1u, 3u) +
                   vegajet::eq2::expert_col_count(2u, 3u) ==
               vegajet::eq2::kTp3TotalCols,
           "tp: the three column shards tile 512 columns");
    report(vegajet::eq2::n_experts_owned_by_rank(512u, 0u, 3u) == 171u, "tp: rank 0 owns 171 of 512 experts");
    report(vegajet::eq2::n_experts_owned_by_rank(512u, 1u, 3u) == 171u, "tp: rank 1 owns 171 of 512 experts");
    report(vegajet::eq2::n_experts_owned_by_rank(512u, 2u, 3u) == 170u, "tp: rank 2 owns 170 of 512 experts");
    report(vegajet::eq2::n_experts_owned_by_rank(512u, 0u, 1u) == 512u, "tp: tp=1 owns every expert");
    report(vegajet::eq2::expert_shard(9u, 3u) == 0u && vegajet::eq2::expert_shard(7u, 3u) == 1u &&
               vegajet::eq2::expert_shard(8u, 3u) == 2u,
           "tp: expert_shard is id %% 3");
    report(vegajet::eq2::expert_shard(511u, 1u) == 0u, "tp: expert_shard is 0 under tp=1");

    const uint32_t E = 512u;
    const uint32_t M = 8u;
    const uint32_t top_k = 8u;
    std::vector<int32_t> ids(static_cast<size_t>(M) * top_k, 0);
    Rng rng(0xABCDEFull);
    for (size_t i = 0; i < ids.size(); ++i) ids[i] = static_cast<int32_t>(rng.bounded(E));

    Eq2RoutingInput in;
    in.M = M;
    in.top_k = top_k;
    in.n_experts_local = E;
    in.tp_world = 3;
    in.tp_rank = 0;
    in.top_ids = ids.data();
    in.shared_expert_mask = nullptr;

    const Eq2UnionBuildResult full = vegajet::eq2::build_union_plan(in);
    report(full.ok, "tp: tp=3 build ok");
    if (!full.ok) return;
    report(vegajet::eq2::plan_violation(full.plan) == nullptr, "tp: tp=3 plan_violation");

    bool shard_ok = true;
    for (uint32_t i = 0; i < full.plan.n_union; ++i) {
        if (full.plan.experts[i].shard != full.plan.experts[i].expert_id % 3u) shard_ok = false;
    }
    report(shard_ok, "tp: every entry carries shard == expert_id % 3");

    uint32_t kept_total = 0;
    uint32_t streamed_total = 0;
    for (uint32_t rank = 0; rank < 3u; ++rank) {
        uint32_t expect_kept = 0;
        for (uint32_t i = 0; i < full.plan.n_union; ++i) {
            if (full.plan.experts[i].expert_id % 3u == rank) ++expect_kept;
        }
        const Eq2PackResult pk = vegajet::eq2::pack_plan_for_rank(full.plan, rank);
        const std::string tag = "tp: pack rank " + std::to_string(rank);
        report(pk.ok, tag + " ok");
        report(pk.why == nullptr, tag + " has no reason on success");
        if (!pk.ok) continue;
        report(pk.plan.tp_rank == rank, tag + " keeps tp_rank");
        report(pk.plan.tp_world == 3u, tag + " keeps tp_world");
        report(pk.plan.M == M && pk.plan.top_k == top_k, tag + " keeps the batch shape");
        report(pk.plan.n_union == expect_kept, tag + " keeps exactly the experts this rank owns");
        report(vegajet::eq2::packed_plan_violation(pk.plan) == nullptr, tag + " satisfies the packed invariants");

        // Experts must appear in the same relative order as in the full plan, with identical slot lists.
        uint32_t next_full = 0;
        bool order_ok = true;
        bool slots_ok = true;
        bool shard_ok2 = true;
        for (uint32_t i = 0; i < pk.plan.n_union; ++i) {
            const ExpertEntry& x = pk.plan.experts[i];
            if (x.shard != rank) shard_ok2 = false;
            uint32_t j = next_full;
            while (j < full.plan.n_union && full.plan.experts[j].expert_id != x.expert_id) ++j;
            if (j == full.plan.n_union) {
                order_ok = false;
                break;
            }
            next_full = j + 1u;
            const ExpertEntry& src = full.plan.experts[j];
            if (x.hit_count != src.hit_count) slots_ok = false;
            for (uint32_t s = 0; s < src.slot_count; ++s) {
                const SlotRef& a = pk.plan.slots[x.slot_begin + s];
                const SlotRef& b = full.plan.slots[src.slot_begin + s];
                if (a.token_idx != b.token_idx || a.slot_idx != b.slot_idx) slots_ok = false;
            }
        }
        report(order_ok, tag + " preserves the heaviest-first expert order");
        report(slots_ok, tag + " keeps every slot of every kept expert in order");
        report(shard_ok2, tag + " only contains experts of this rank");
        kept_total += pk.plan.n_slots;
        streamed_total += pk.plan.n_streamed;
    }
    report(kept_total == full.plan.n_slots, "tp: the three rank views tile every slot of the full plan");
    report(streamed_total == full.plan.n_streamed, "tp: the three rank views tile every streamed expert");

    // tp_world == 1 pass-through is the plan itself.
    Eq2RoutingInput in1 = in;
    in1.tp_world = 1;
    in1.tp_rank = 0;
    const Eq2UnionBuildResult one = vegajet::eq2::build_union_plan(in1);
    report(one.ok, "tp: tp=1 build ok");
    report(vegajet::eq2::plan_violation(one.plan) == nullptr, "tp: tp=1 plan_violation");
    bool all_shard0 = true;
    for (uint32_t i = 0; i < one.plan.n_union; ++i) {
        if (one.plan.experts[i].shard != 0u) all_shard0 = false;
    }
    report(all_shard0, "tp: tp=1 sets shard 0 for every expert");
    const Eq2PackResult pass = vegajet::eq2::pack_plan_for_rank(one.plan, 0u);
    report(pass.ok, "tp: tp=1 pack rank 0 ok");
    report(std::memcmp(&pass.plan, &one.plan, sizeof(one.plan)) == 0, "tp: tp=1 pack is a byte-identical pass-through");
    report(!vegajet::eq2::pack_plan_for_rank(one.plan, 1u).ok, "tp: tp=1 pack rank 1 is refused");

    // A rank that owns nothing gets a valid, empty view instead of an error or a clamped plan.
    {
        Eq2RoutingInput tiny;
        tiny.M = 1;
        tiny.top_k = 1;
        tiny.n_experts_local = E;
        tiny.tp_world = 3;
        tiny.tp_rank = 0;
        int32_t only[1] = {1}; // expert 1 lives on rank 1
        tiny.top_ids = only;
        tiny.shared_expert_mask = nullptr;
        const Eq2UnionBuildResult t = vegajet::eq2::build_union_plan(tiny);
        report(t.ok, "tp: single-expert build ok");
        const Eq2PackResult empty = vegajet::eq2::pack_plan_for_rank(t.plan, 0u);
        report(empty.ok, "tp: an empty rank view is not an error");
        report(empty.plan.n_union == 0u && empty.plan.n_slots == 0u, "tp: the empty rank view carries no work");
        report(vegajet::eq2::packed_plan_violation(empty.plan) == nullptr, "tp: the empty rank view is well formed");
        const Eq2PackResult owner = vegajet::eq2::pack_plan_for_rank(t.plan, 1u);
        report(owner.ok && owner.plan.n_union == 1u && owner.plan.n_slots == 1u,
               "tp: the owning rank gets the single slot");
    }
    std::printf("  [7] TP sharding + packing done (%d checks so far)\n", g_checks);
}

} // namespace

int main() {
    std::printf("eq2 union planner host tests\n");
    test_reference_equivalence();
    test_bit_exact_scatter();
    test_coupon_collector();
    test_cache_hints();
    test_refusals();
    test_determinism();
    test_tp_shards();

    if (g_fail != 0) {
        std::printf("FAIL %d/%d checks failed\n", g_fail, g_checks);
        return 1;
    }
    std::printf("PASS %d/%d\n", g_checks, g_checks);
    return 0;
}
