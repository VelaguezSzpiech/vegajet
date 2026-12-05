// SPDX-License-Identifier: AGPL-3.0-only
// core/spec_runtime: the live speculative cascade, CPU only, against a toy hybrid target that has a recurrent FP32
// state (GDN-like, rolled back through the 6-slot StateRing), an attention KV list and an indexer pool (both
// truncated on rollback). The target's greedy next token depends on all three, so any rollback error changes the
// output.
//   * speculative output is token-for-token identical to plain greedy decode (suffix drafts, neural drafts through
//     an FR-Spec shortlist, both mixed), with real accepts and real partial rejects;
//   * the suffix trie drafts the repetitive stretches on its own (qwen4exp has no MTP: suffix-only cascade);
//   * B >= 3 never drafts; a drafter that costs more than it saves is disabled by the speed comparison and
//     re-probed later; EVICT truncates drafts whose expert union exceeds the budget;
//   * M = 12 drafts per verify are undoable through the 16-slot ring (kMaxVerify = 13).
#include "core/spec_runtime.hpp"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

namespace {

using namespace vegajet;
int failures = 0;
void check(bool ok, const std::string& w) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s\n", w.c_str());
    }
}

constexpr uint32_t kVocab = 97;

// Greedy next token of a context: mostly a periodic phrase (so suffix drafts get accepted), perturbed by the
// recurrent state, the KV history and the indexer pool.
struct Toy : spec::Target {
    std::vector<float> h = std::vector<float>(4, 0.0f);
    std::vector<int32_t> kv, pool;
    spec::StateRing ring{4};
    double* clock = nullptr;
    double base_cost = 10.0, tok_cost = 1.0;
    uint64_t forwards = 0;
    int32_t next() const {
        const int32_t last = kv.empty() ? 0 : kv.back();
        const uint32_t pos = static_cast<uint32_t>(kv.size());
        const int32_t pool_sum = pool.empty() ? 0 : pool.back();
        const int hb = static_cast<int>(h[0] * 7.0f + h[1] * 3.0f) & 31;
        if (hb == 5) return (last * 31 + pool_sum) % kVocab;  // state-driven deviation
        return static_cast<int32_t>((pos % 23) * 3 + 1) % kVocab;  // the phrase
    }
    void push(int32_t t) {
        for (size_t i = 0; i < h.size(); ++i) h[i] = 0.83f * h[i] + 0.01f * static_cast<float>((t * (int)(i + 3)) % 17);
        kv.push_back(t);
        pool.push_back(static_cast<int32_t>((pool.empty() ? 0 : pool.back()) + t) % 1009);
        ring.push(h);
    }
    void forward(const int32_t* tok, uint32_t n, int32_t* argmax) override {
        ++forwards;
        for (uint32_t i = 0; i < n; ++i) {
            push(tok[i]);
            argmax[i] = next();
        }
        if (clock) *clock += base_cost + tok_cost * n;
    }
    bool rollback(uint32_t drop) override {
        if (drop >= spec::kStateRingSlots || drop > ring.depth() - 1 || drop > kv.size()) return false;
        h = ring.slot(drop);
        kv.resize(kv.size() - drop);
        pool.resize(pool.size() - drop);
        return true;
    }
    // EVICT: token t routes to experts {t % 8, (t / 8) % 8} in each of 2 layers
    bool predicted_routing(const int32_t* tok, uint32_t n, std::vector<spec_cascade::Routing>* out) override {
        out->clear();
        for (uint32_t i = 0; i < n; ++i)
            out->push_back({{static_cast<uint16_t>(tok[i] % 8), static_cast<uint16_t>((tok[i] / 8) % 8)},
                            {static_cast<uint16_t>(tok[i] % 8)}});
        return true;
    }
    uint32_t policies = 0, kept = 0, streamed = 0;
    void set_cache_policy(const spec::VerifyCachePolicy& p) override {
        ++policies;
        for (const auto& l : p.flags)
            for (uint8_t f : l) {
                kept += f == 0;
                streamed += f == 3;
            }
    }
    uint32_t n_layers() const override { return 2; }
    uint32_t n_experts() const override { return 8; }
};

std::vector<int32_t> greedy(const std::vector<int32_t>& prompt, uint32_t n) {
    Toy t;
    std::vector<int32_t> am(prompt.size()), out;
    t.forward(prompt.data(), static_cast<uint32_t>(prompt.size()), am.data());
    int32_t p = am.back();
    while (out.size() < n) {
        out.push_back(p);
        int32_t a;
        t.forward(&p, 1, &a);
        p = a;
    }
    return out;
}

// Proposes the true continuation for the first `good` tokens, then garbage, through a shortlist that maps row r to
// full id (r * 5) % kVocab.
struct Oracleish : spec::Drafter {
    const Toy* t;
    uint32_t good;
    double* clock = nullptr;
    double cost = 0.0;
    fr_spec::IdMap map;
    Oracleish(const Toy* tt, uint32_t g) : t(tt), good(g) {
        map.full_to_short.assign(kVocab, -1);
        for (int32_t r = 0; r < static_cast<int32_t>(kVocab); ++r) {
            map.short_to_full.push_back((r * 5) % kVocab);
            map.full_to_short[(r * 5) % kVocab] = r;
        }
    }
    std::vector<int32_t> draft(int32_t last, uint32_t k) override {
        Toy c = *t;  // simulate the target from its committed state: last is pending
        c.clock = nullptr;
        std::vector<int32_t> rows;
        int32_t cur = last;
        for (uint32_t i = 0; i < k; ++i) {
            int32_t nx;
            c.forward(&cur, 1, &nx);
            const int32_t prop = i < good ? nx : (nx + 1) % static_cast<int32_t>(kVocab);
            rows.push_back(map.to_short(prop));
            cur = prop;
        }
        if (clock) *clock += cost * k;
        return rows;
    }
    const fr_spec::IdMap* ids() const override { return &map; }
};

std::vector<int32_t> prompt() {
    std::vector<int32_t> p;
    for (int i = 0; i < 40; ++i) p.push_back((i % 23) * 3 % kVocab);
    return p;
}

}  // namespace

int main() {
    {  // dead-end guards: EVICT is opt-in (a live --sweep must prove a net win first); shared / multi-hit experts
       // are never streamed (blanket glc=1 slc=1 regressed +10 ms), single-use decode experts are
        const spec::RuntimeConfig def;
        check(def.evict.max_unique_total == 0 && def.evict.max_unique_per_layer == 0, "EVICT is off by default (opt-in)");
    }
    const auto ref = greedy(prompt(), 600);
    // 1. suffix-only cascade (no neural drafter: the qwen4exp case)
    {
        Toy t;
        double clk = 0;
        t.clock = &clk;
        spec::RuntimeConfig cfg;
        cfg.max_draft = 12;  // M = 12: no clamp below kMaxVerify - 1
        spec::Runtime rt(t, cfg, nullptr, [&] { return clk; });
        check(rt.prefill(prompt()), "prefill");
        auto out = rt.generate(600);
        out.resize(600);
        const auto& s = rt.stats();
        check(out == ref, "suffix-only speculative output is identical to greedy");
        check(s.suffix_cycles > 20 && s.accepted > 50 && s.rollbacks > 0, "suffix drafts accepted, with real partial rejects");
        check(s.drafted <= 12 * s.cycles, "no cycle drafts more than 12 tokens");
        check(s.drafted > 5 * s.cycles / 2, "long suffix drafts are no longer capped at 5");
        check(t.forwards < 600, "fewer target forwards than tokens");
        std::printf("suffix-only: %llu tokens, %llu cycles, %llu/%llu accepted, %llu rollbacks, %llu forwards\n",
                    (unsigned long long)s.tokens, (unsigned long long)s.cycles, (unsigned long long)s.accepted,
                    (unsigned long long)s.drafted, (unsigned long long)s.rollbacks, (unsigned long long)t.forwards);
    }
    // 2. neural drafter through the FR-Spec shortlist + EVICT budget
    {
        Toy t;
        double clk = 0;
        t.clock = &clk;
        Oracleish d(&t, 3);
        spec::RuntimeConfig cfg;
        cfg.cascade.min_confident = 64;  // force the neural path
        cfg.evict.max_unique_per_layer = 4;
        spec::Runtime rt(t, cfg, &d, [&] { return clk; });
        rt.prefill(prompt());
        auto out = rt.generate(400);
        out.resize(400);
        const auto& s = rt.stats();
        check(out == std::vector<int32_t>(ref.begin(), ref.begin() + 400), "neural + shortlist output is identical to greedy");
        check(s.neural_cycles > 20 && s.accepted >= 2 * s.neural_cycles / 2, "neural drafts accepted");
        check(s.evict_truncations > 0, "EVICT truncated drafts over the expert-union budget");
        check(s.cache_policies == s.cycles && t.policies == s.cycles && t.kept > 0 && t.streamed > 0,
              "every verify forward gets per-expert keep / stream flags");
        std::printf("neural: %llu cycles, %llu/%llu accepted, %llu EVICT truncations\n", (unsigned long long)s.cycles,
                    (unsigned long long)s.accepted, (unsigned long long)s.drafted, (unsigned long long)s.evict_truncations);
    }
    // 3. B >= 3 never drafts
    {
        Toy t;
        spec::RuntimeConfig cfg;
        cfg.batch_width = 3;
        spec::Runtime rt(t, cfg);
        rt.prefill(prompt());
        auto out = rt.generate(200);
        out.resize(200);
        check(rt.stats().cycles == 0 && rt.stats().width_blocked > 0 && out == std::vector<int32_t>(ref.begin(), ref.begin() + 200),
              "B = 3 decodes raw, same output");
    }
    // 4. a drafter that costs more than it saves is disabled, then re-probed
    {
        Toy t;
        double clk = 0;
        t.clock = &clk;
        Oracleish d(&t, 0);  // every draft wrong
        d.clock = &clk;
        d.cost = 50.0;
        spec::RuntimeConfig cfg;
        cfg.cascade.min_confident = 64;
        cfg.reprobe_every = 64;
        spec::Runtime rt(t, cfg, &d, [&] { return clk; });
        rt.prefill(prompt());
        auto out = rt.generate(400);
        out.resize(400);
        const auto& s = rt.stats();
        check(out == std::vector<int32_t>(ref.begin(), ref.begin() + 400), "slow drafter: output still identical");
        check(s.speed_disables >= 1 && s.reprobes >= 1 && s.raw_steps > 300, "slower-than-raw speculation is disabled and re-probed");
        std::printf("slow drafter: %llu disables, %llu reprobes, %llu raw steps, spec %.3f vs raw %.3f tok/unit\n",
                    (unsigned long long)s.speed_disables, (unsigned long long)s.reprobes, (unsigned long long)s.raw_steps,
                    s.spec_rate, s.raw_rate);
    }
    // 5. suffix lookup cost per step at a long history (< 0.10 ms)
    {
        spec_cascade::CascadeConfig c;
        c.enabled = true;
        spec_cascade::ZeroTaxCascade z(c);
        std::vector<int32_t> h;
        for (int i = 0; i < 16384; ++i) h.push_back((i % 97) * 7 % 1000 + (i % 1013 == 0 ? 3 : 0));
        z.commit(h);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 200; ++i) {
            (void)z.decide();
            z.commit(static_cast<int32_t>(i % 97));
        }
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 200.0;
        std::printf("suffix decide+commit: %.1f us per step at 16K history\n", us);
        check(us < 100.0, "suffix trie step under 0.10 ms");
    }
    if (failures) {
        std::printf("test_spec_runtime: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_spec_runtime: all checks passed\n");
    return 0;
}
