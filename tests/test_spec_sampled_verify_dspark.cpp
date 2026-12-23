// SPDX-License-Identifier: AGPL-3.0-only
#include "core/spec_dspark_stochastic.hpp"
#include <array>
#include <cassert>
#include <cstdio>

using namespace vegajet;
using namespace spec_sampled;

static void filters() {
    sampling::StackParams s;
    s.temperature = 0.7f;
    s.top_k = 3;
    s.top_p = 0.85f;
    s.min_p = 0.15f;
    s.presence_penalty = 1.5f;
    s.repeat_penalty = 1.2f;
    sampling::SamplerStack stack(s);
    stack.accept(6);
    DsparkRow row(7);
    row.add_shard({6, 3}, {4, 2}, {0, 1});
    row.add_shard({1, 4}, {1, -3}, {1.5f, 0});
    const auto q = row.law(stack);
    const float masked[] = {-INFINITY, 2.5f, -INFINITY, 3, -3, -INFINITY, 4};
    const Law expected(stack.probabilities(masked, 7));
    for (int i = 0; i < 7; ++i) assert(q[i] == expected[i]);
    assert(q.mode() == 3 && q[1] > 0 && q[4] == 0);
    for (uint32_t id : {6u, 7u}) {
        try { row.add_shard({id}, {0}, {0}); assert(false); }
        catch (const std::invalid_argument&) {}
    }
}

static void parity(float temperature) {
    constexpr int vocab = 96, shortlist = 64, chains = 100000, length = 32;
    sampling::StackParams s;
    s.temperature = temperature;
    s.top_k = 0;
    s.top_p = 1;
    s.min_p = 0;
    sampling::SamplerStack stack(s);
    // Zipf-like synthetic prose, shuffled global IDs and a perturbed head.
    std::vector<float> logits(vocab);
    std::vector<double> oracle(vocab);
    DsparkRow row(vocab);
    for (int t = 0; t < 3; ++t) {
        std::vector<uint32_t> ids;
        std::vector<float> base, bias;
        for (int rank = t; rank < vocab; rank += 3) {
            const int id = (37 * rank + 11) % vocab;
            logits[id] = -1.12f * std::log(1.f + rank);
            if (rank >= shortlist) continue;
            ids.push_back(id);
            base.push_back(logits[id]);
            bias.push_back(0.42f * std::sin(1.7f * rank + 0.2f));
            oracle[id] = std::exp(double(base.back() + bias.back()) / temperature);
        }
        row.add_shard(ids, base, bias);
    }
    const Law p(stack.probabilities(logits.data(), vocab)), q = row.law(stack), ref(std::move(oracle));
    double expected = 1, tail = 0, entropy = 0;
    for (int i = 0; i < vocab; ++i) {
        assert(std::abs(q[i] - ref[i]) < 1e-6);
        expected -= 0.5 * std::abs(p[i] - q[i]);
        entropy -= p[i] * std::log2(p[i]);
        if (!ref[i]) { assert(!q[i]); tail += p[i]; }
    }
    assert(tail > 0 && expected < 0.98);
    // Independent chains of IID contexts: pool token marginals, not whole sequences.
    // Each transition is one K=1 proposal; no bonus enters the histogram.
    std::array<int, vocab> verified{}, direct{}, uncorrected{};
    int accepted = 0;
    for (int c = 0; c < chains; ++c) {
        Verifier rng(2ull * c), target(2ull * c + 1);
        for (int j = 0; j < length; ++j) {
            const int x = rng.draw(q);
            const auto d = rng.verify(p, q, x);
            ++verified[d.token];
            ++direct[target.draw(p)];
            ++uncorrected[x];
            accepted += d.accepted;
        }
    }
    constexpr double n = chains * length;
    double tv = 0, negative = 0, exact = 0;
    for (int i = 0; i < vocab; ++i) {
        tv += 0.5 * std::abs(verified[i] - direct[i]) / n;
        negative += 0.5 * std::abs(uncorrected[i] - direct[i]) / n;
        exact += 0.5 * std::abs(verified[i] / n - p[i]);
    }
    std::printf("T=%.1f H=%.3f tail=%.6f TV_direct=%.6f TV_p=%.6f uncorrected=%.6f acceptance=%.6f expected=%.6f\n",
                temperature, entropy, tail, tv, exact, negative, accepted / n, expected);
    assert(tv < 0.005 && exact < 0.005 && negative > 0.005);
    assert(std::abs(accepted / n - expected) < 0.002);
}

int main() {
    filters();
    for (float t : {0.6f, 0.7f, 1.f}) parity(t);
}
