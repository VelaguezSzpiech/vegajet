// SPDX-License-Identifier: AGPL-3.0-only
// CPU acceptance experiment. Both decoders see the same frozen greedy target;
// neither the draft model nor the suffix index has access to future target IDs.
#include "core/spec_cascade.hpp"
#include "core/ds41_dspark_smart_exit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>

namespace sc = vegajet::spec_cascade;
namespace tr = vegajet::ds41tree;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

namespace {
using Tokens = std::vector<int32_t>;

void m12_edges() {
    CHECK(tr::chain_take(10, 25, 11, 5, .9f) == 5);
    CHECK(tr::chain_take(10, 25, 11, 10, .9f) == 1);
    CHECK(!tr::chain_take(10, 24, 11, 10, .9f));  // full third replay doesn't fit
    CHECK(!tr::chain_take(10, 25, 10, 10, .9f));
    CHECK(!tr::chain_take(10, 25, 11, 10, .5f));

    // Only [a] matches: neither the root nor [a,b,c] can supply the replacement.
    sc::CascadeConfig cfg;
    cfg.enabled = true;
    cfg.min_match = 3;
    sc::ZeroTaxCascade cache(cfg);
    cache.commit(Tokens{9,0,1,7,8,6,9,0});
    Tokens draft{1,2,3};
    float p[]{.9f,.2f,.9f};
    tr::Alternatives forks;
    CHECK(cache.suffix_draft().tokens.empty() && cache.extension_after(draft, 2).tokens.empty());
    CHECK(cache.extension_after({1}, 2).tokens == Tokens({7,8}));
    CHECK(cache.splice_m12_tail(draft, p, forks) == 1);
    CHECK(draft == Tokens({1,7,8}) && p[1] >= .5f && p[2] >= .5f);
    const auto t = cache.m12_tree(0, draft, forks, p, {}, 11);
    const int32_t pred[12]{1,7,8,99};
    const auto hit = tr::accept(t, pred);
    CHECK(hit.accepted == 3 && hit.bonus == 99);

    // A small linear cap must not veto an already-budgeted M12 replacement.
    cfg.max_draft = 2;
    cfg.explicit_max = true;
    sc::ZeroTaxCascade wide(cfg);
    wide.commit(Tokens{9,0,1,7,8,10,11,12,13,14,15,16,17,6,9,0});
    Tokens line(11, 2);
    line[0] = 1;
    float scores[11]{.64f,.2f};
    forks.id.fill(42);
    CHECK(wide.splice_weak_tail(line, scores) == 11);
    CHECK(wide.splice_m12_tail(line, scores, forks) == 1);
    CHECK(line == Tokens({1,7,8,10,11,12,13,14,15,16,17}));
    CHECK(forks.id[0] == 42 && std::all_of(forks.id.begin()+1, forks.id.end(), [](int id) { return id == -1; }));
    const auto full = wide.m12_tree(0, line, forks, scores, {}, 11);
    CHECK(full.M == 12 && std::equal(line.begin(), line.end(), full.token.begin()+1));
}

void edges() {
    sc::ZeroTaxCascade cold;
    const Tokens a{1,2,3,4,5};
    const std::array<int32_t,2> b{6,7};
    CHECK(!cold.prose_tree(0, a, b, {.70f,.99f}, {}, 12).M);
    CHECK(!cold.prose_tree(0, a, {1,-1}, {.5f,.5f}, {}, 12).M);
    for (uint32_t rows = 1; rows <= 16; ++rows) {
        const auto t = cold.prose_tree(0, a, b, {.5f,.5f}, {}, rows);
        CHECK(t.M == (rows < 3 ? 0u : std::min(rows,12u)));
        if (rows >= 3) CHECK(t.token[2] == 6 && t.parent[2] == 0);
        if (rows >= 5) CHECK(t.token[4] == 7 && t.parent[4] == 1);
    }
    auto t = cold.prose_tree(0, a, b, {.8f,.55f}, {}, 12);
    CHECK(t.token[2] == 2 && t.parent[2] == 1 && t.token[3] == 7 && t.parent[3] == 1);
    CHECK(!cold.prose_tree(0, a, b, {.8f,.55f}, {}, 12, .5f).M);
    sc::CascadeConfig cfg;
    cfg.enabled = true;
    cfg.min_match = 2;
    sc::ZeroTaxCascade cache(cfg);
    cache.commit(Tokens{9,0,6,8,11,12,13,9,0});
    const auto suffix = cache.decide(true);
    CHECK(suffix.source == sc::DraftSource::NEURAL_DRAFTER && suffix.suffix.tokens.front() == 6);
    t = cache.prose_tree(0, a, b, {.5f,.5f}, suffix.suffix, 12);
    CHECK(t.M == 12 && cache.index().history().size() == 9);
    // Shared prefix 0->6 must occur only once. The cache continuation wins over rejoin guesses.
    std::array<int32_t,12> pred{};
    pred[0] = 6; pred[2] = 8;
    const auto rescue = tr::accept(t, pred.data());
    CHECK(rescue.accepted == 2 && t.token[rescue.rows[2]] == 8);
    // Corruption control: an invalid sibling must not become a second path to the same prefix.
    t.token[2] = 1;
    CHECK(!tr::finalize(t));
    const Tokens one{1};
    CHECK(!tr::make_root_rescue(0, one, 6, .5f, 1).M);
    CHECK(!tr::make_root_rescue(0, {}, 6, .5f, 11).M);
    CHECK(!tr::make_root_rescue(0, a, 6, .5f, 11).M);
    for (float p : {0.f, -.5f, .70f, 1.f, NAN}) CHECK(!tr::make_root_rescue(0, one, 6, p, 11).M);
    for (int id : {-1, 1}) CHECK(!tr::make_root_rescue(0, one, id, .5f, 11).M);
    t = tr::make_root_rescue(0, one, 6, .5f, 2);
    CHECK(t.M == 3 && t.mask[1] == 3 && t.mask[2] == 5);
    pred[0] = 6; pred[1] = 41; pred[2] = 42;
    auto hit = tr::accept(t, pred.data());
    CHECK(hit.accepted == 1 && hit.bonus == 42 && vjds41tree::path_row(hit.path, 1) == 2);
    // Corrupt the runner's parent. This still encodes a valid chain but can no
    // longer reproduce the two-token oracle output for the same predictions.
    t.parent[2] = 1;
    CHECK(tr::finalize(t) && tr::accept(t, pred.data()).accepted == 0);
    // Longest legal winning path tests both packed formats at their upper bit indices.
    Tokens full{1,2,3,4,5,6,7,8,9,10,11};
    t = tr::make_chain(0, full, 12);
    for (int i = 0; i < 12; ++i) pred[i] = i+1;
    const auto all = tr::accept(t, pred.data());
    CHECK(all.accepted == 11 && all.bonus == 12);
    for (unsigned i = 1; i <= 11; ++i) CHECK(vjds41tree::path_row(all.path, i) == i);
}

uint64_t mix(uint64_t x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
struct Prefix {
    uint64_t hash = 0x8675309;
    int32_t last = 0;
    Prefix push(int32_t id) const { return {mix(hash + uint64_t(id) + 1), id}; }
};

// First-order Markov drafter: Zipf-popular function words recur across contexts,
// but each previous token has its own weighted ranking of collocations. A frozen
// higher-order target adds a deterministic Gumbel logit perturbation per prefix.
// This gives controlled top-1 agreement without picking the draft from the oracle.
struct Prose {
    static constexpr int V = 128;
    std::array<std::array<int32_t,V>,V> rank{};
    std::array<double,V> logit{};
    float p;
    explicit Prose(float agreement) : p(agreement) {
        std::mt19937 rng(1701);
        for (auto& row : rank) {
            std::array<double,V> keys{};
            for (int i = 0; i < V; ++i) {
                row[i] = i;
                keys[i] = -std::log((rng()+.5) * 0x1p-32) * std::pow(i+1., 1.08);
            }
            std::sort(row.begin(), row.end(), [&](int a, int b) { return keys[a] < keys[b]; });
        }
        double z = 0;
        for (int i = 2; i < V; ++i) z += 1. / std::pow(i-1., 1.15);
        logit[0] = std::log(p);
        logit[1] = std::log((1-p) * .45);
        for (int i = 2; i < V; ++i) logit[i] = std::log((1-p) * .55 / (z * std::pow(i-1., 1.15)));
    }
    int32_t target(Prefix s) const {
        double best = -INFINITY;
        int32_t id = -1;
        for (int i = 0; i < V; ++i) {
            const double u = (double(mix(s.hash + i) >> 12) + .5) * 0x1p-52;
            const double score = logit[i] - std::log(-std::log(u));
            if (score > best) { best = score; id = rank[s.last][i]; }
        }
        return id;
    }
};

enum Mode { Linear11, Branch, Hybrid, Singleton, RootRescue };
struct Stats {
    unsigned verifies = 0, accepted = 0, full = 0, suffix = 0, hits = 0, rescued = 0;
    double mean() const { return double(accepted) / verifies; }
};
Stats decode(const Prose& model, const Tokens& reference, Mode mode) {
    sc::CascadeConfig cfg;
    cfg.enabled = mode == Hybrid;
    cfg.min_match = 4;
    sc::ZeroTaxCascade cache(cfg);
    Prefix state;
    cache.commit(state.last);
    Stats st;
    size_t pos = 0;
    while (pos < reference.size()) {
        const uint32_t rows = uint32_t(std::min<size_t>(12, reference.size() - pos)); // leave room for bonus
        Tokens primary;
        std::array<int32_t,2> runner{-1,-1};
        int32_t last = state.last;
        for (uint32_t j = 0; j + 1 < rows && j < (mode == Linear11 ? 11u : 5u); ++j) {
            if (j < 2) runner[j] = model.rank[last][1];
            last = model.rank[last][0];
            primary.push_back(last);
        }
        tr::Tree t;
        if (mode == Singleton || mode == RootRescue) {
            // Conditional experiment: a weak second slot makes smart exit
            // retain exactly one primary. Both runs decode the same target.
            const float p[] = {model.p, .2f};
            primary.resize(vegajet::dspark_smart::Policy{}.keep(p, std::min(2u, rows - 1)));
            if (mode == RootRescue)
                t = tr::make_root_rescue(state.last, primary, runner[0], p[0], rows - 1);
        } else if (mode != Linear11) {
            const auto step = cache.decide(true);
            st.suffix += !step.suffix.tokens.empty();
            t = cache.prose_tree(state.last, primary, runner, {model.p, model.p}, step.suffix, rows);
        }
        if (!t.M) t = tr::make_chain(state.last, primary, uint32_t(primary.size()+1));
        CHECK(t.M && t.M <= rows);
        ++st.verifies;
        st.full += t.M == 12;
        std::array<Prefix,12> prefix;
        std::array<int32_t,12> pred;
        prefix[0] = state;
        for (uint32_t i = 0; i < t.M; ++i) {
            if (i) prefix[i] = prefix[t.parent[i]].push(t.token[i]);
            pred[i] = model.target(prefix[i]);
        }
        st.hits += !primary.empty() && pred[0] == primary[0];
        const auto acc = tr::accept(t, pred.data());
        st.accepted += acc.accepted;
        st.rescued += acc.accepted && acc.rows[1] == 2;
        cache.observe_cycle(false, t.M-1, acc.accepted);
        for (uint32_t e = 1; e <= acc.accepted + 1; ++e) {
            const auto id = e <= acc.accepted ? t.token[acc.rows[e]] : acc.bonus;
            CHECK(pos < reference.size() && id == reference[pos]);
            ++pos;
            state = state.push(id);
            if (cfg.enabled) cache.commit(id);
        }
    }
    CHECK(st.verifies + st.accepted == reference.size());
    CHECK(std::abs(double(st.hits)/st.verifies - model.p) < .02);
    return st;
}
} // namespace

int main() {
    m12_edges();
    edges();
    for (float p : {.45f, .55f, .65f}) {
        Prose model(p);
        Tokens truth(30000);
        Prefix state;
        for (auto& id : truth) { id = model.target(state); state = state.push(id); }
        const Stats linear = decode(model, truth, Linear11);
        const Stats tree = decode(model, truth, Branch);
        const Stats hybrid = decode(model, truth, Hybrid);
        const Stats one = decode(model, truth, Singleton);
        const Stats rescue = decode(model, truth, RootRescue);
        CHECK(!rescue.full && rescue.rescued && rescue.hits + rescue.rescued == rescue.accepted);
        CHECK(rescue.verifies < one.verifies);
        std::printf("p=%.2f smart singleton rounds=%u rescue rounds=%u runner wins=%u exact=%zu\n",
                    p, one.verifies, rescue.verifies, rescue.rescued, truth.size());
        CHECK(tree.mean() > linear.mean() && hybrid.mean() > linear.mean());
        CHECK(hybrid.suffix && hybrid.full > hybrid.verifies * .95);
        std::printf("p=%.2f measured=%.4f accepted/verify linear11=%.4f branch=%.4f hybrid=%.4f "
                    "hybrid+bonus=%.4f M12=%u/%u suffix_hits=%u exact=%zu\n", p,
                    double(hybrid.hits)/hybrid.verifies, linear.mean(), tree.mean(), hybrid.mean(),
                    1+hybrid.mean(), hybrid.full, hybrid.verifies, hybrid.suffix, truth.size());
    }
}
