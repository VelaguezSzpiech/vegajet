// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_round_policy.hpp"
#include "core/spec_cascade.hpp"
#include "tests/test_common.hpp"

using namespace vegajet;
using namespace vegajet::ds41round;

namespace {
Draft chain(uint32_t n, float p, bool neural = true) {
    Draft d;
    d.n = n;
    d.neural = neural ? n : 0;
    for (uint32_t j = 0; j < n; ++j) {
        d.ids[j] = int32_t(100 + j);
        d.p[j] = p;
    }
    return d;
}

void paid_probe() {
    Config cfg;
    cfg.verify_ms[1] = 10;
    cfg.verify_ms[2] = 14;
    cfg.raw_seed_ms = 9;
    Policy policy(cfg);
    Options o;
    o.slots = o.room = 1;
    VJ_CHECK(policy.prelaunch(o).source == Source::Probe);
    // 1.35/18 beats 1/14, NOT 1/10. Dropping sunk D from root reverses the decision.
    const auto win = policy.postlaunch(o, chain(1, .35f), {}, 4);
    VJ_CHECK(win.source == Source::Neural && win.k == 1 && win.cost_ms == 18);
    VJ_CHECK(win.rate() > 1./14 && win.rate() < 1./10);
    const auto root = policy.postlaunch(o, chain(1, .01f), {}, 4);
    VJ_CHECK(!root.k && root.source == Source::Root && root.cost_ms == 14);
    o.raw_seed = true;
    const auto raw = policy.postlaunch(o, chain(1, .01f), {}, 4);
    VJ_CHECK(!raw.k && raw.source == Source::RawSeed && raw.cost_ms == 13);
    VJ_CHECK(policy.prelaunch(o).cost_ms == 9); // skip really is free
    o.suffix = chain(1, .95f, false);
    const auto suffix = policy.postlaunch(o, chain(1, .01f), {}, 4);
    VJ_CHECK(suffix.source == Source::Suffix && suffix.cost_ms == 18);
    VJ_CHECK(policy.prelaunch(o).cost_ms == 14);
    o.suffix = {};
    o.raw_seed = false;
    o.root_m1 = false;
    o.slots = 0;
    const auto guess = policy.prelaunch(o);
    VJ_CHECK(guess.source == Source::Root && !guess.k && guess.m == 2 && guess.cost_ms == 14);
}

void transitions() {
    Config cfg;
    cfg.fixed = true;
    cfg.verify_ms[1] = 10;
    cfg.reprobe = 3;
    Policy p(cfg);
    Options o;
    o.room = o.slots = 5;
    o.suffix = chain(5, .99f, false);
    const auto repeated = p.prelaunch(o);
    VJ_CHECK(repeated.source == Source::Suffix && repeated.k == 5);
    p.observe(o, repeated, false, 5, true, 6, 0, 20);
    o.suffix = {};
    VJ_CHECK(p.prelaunch(o).source == Source::Probe);
    const auto hard = p.postlaunch(o, chain(5, .01f), {}, 2);
    VJ_CHECK(hard.source == Source::Root);
    p.observe(o, hard, true, 0, false, 1, 2, 10);
    for (int j = 1; j < 3; ++j) {
        const auto skip = p.prelaunch(o);
        VJ_CHECK(skip.source == Source::Root && skip.cost_ms == 10);
        p.observe(o, skip, false, 0, false, 1, 0, 10);
    }
    VJ_CHECK(p.prelaunch(o).source == Source::Probe);
    const auto code = p.postlaunch(o, chain(5, .99f), {}, 3);
    VJ_CHECK(code.source == Source::Neural && code.k == 5);
    p.observe(o, code, true, 5, true, 6, 3, 10);
    VJ_CHECK(p.prelaunch(o).source == Source::Probe);
    o.suffix = chain(5, 1.f, false);
    VJ_CHECK(p.prelaunch(o).source == Source::Suffix);
}

void launch_hysteresis() {
    Config cfg;
    cfg.fixed = true;
    cfg.verify_ms[1] = 10;
    cfg.verify_ms[2] = 12;
    cfg.draft_ms = 3;
    Policy p(cfg);
    Options o;
    o.room = o.slots = 1;
    // Forecast 1.47/15 is within 5% of the free 1/10. Retain the prior
    // launch decision on either side; a strongly winning free suffix flips it.
    const auto c = p.postlaunch(o, chain(1, .47f), {}, 999);
    VJ_CHECK(c.k == 1 && c.cost_ms == 15);
    p.observe(o, c, true, 1, true, 2, 999, 999);
    VJ_CHECK(p.prelaunch(o).source == Source::Probe);
    o.suffix = chain(1, 1.f, false);
    const auto suffix = p.prelaunch(o);
    VJ_CHECK(suffix.source == Source::Suffix);
    p.observe(o, suffix, false, 1, true, 2, 0, 999);
    o.suffix = {};
    VJ_CHECK(p.prelaunch(o).source == Source::Root);
}

void caps_and_reach() {
    Config cfg;
    cfg.verify_ms[1] = 10;
    cfg.verify_ms[8] = 30; // explicit wide sample, never extrapolate M=12
    Policy p(cfg);
    Options o;
    o.slots = 0;
    o.room = 11;
    VJ_CHECK(p.prelaunch(o).source != Source::Probe);
    o.suffix = chain(11, 1.f, false);
    VJ_CHECK(p.prelaunch(o).k == 7);
    o.room = 2;
    VJ_CHECK(p.prelaunch(o).k == 2); // context cap wins over wide suffix
    o.room = 0;
    o.slots = 5;
    VJ_CHECK(p.prelaunch(o).source == Source::Root);
    o.room = 5;
    o.slots = 2;
    o.suffix = {};
    const auto d = chain(5, 1.f);
    VJ_CHECK(p.postlaunch(o, d, {}, 5).k == 2);
    o.slots = 5;
    const auto c = p.postlaunch(o, d, {}, 5);
    VJ_CHECK(c.k == 5 && c.expected == 6);
    p.observe(o, c, true, 2, true, 6, 5, 25); // clipped by guard
    p.observe(o, c, true, 1, false, 6, 5, 25); // one genuine rejection
    p.observe(o, c, true, 0, false, 0, 5, 25); // serial, not an M=6 sample
    auto at = [&](uint32_t j) { return p.trial(o, Source::Neural, d, 6, j); };
    VJ_CHECK(at(0).reached == 2 && at(0).passed == 2);
    VJ_CHECK(at(1).reached == 2 && at(1).passed == 1);
    VJ_CHECK(!at(2).reached && !at(4).reached);
    VJ_CHECK(!p.trial(o, Source::Neural, d, 3, 0).reached);
    VJ_CHECK(!p.trial(o, Source::Suffix, d, 6, 0).reached);
    o.pos = 8192;
    VJ_CHECK(!at(0).reached);
}

void splice_and_parity() {
    spec_cascade::CascadeConfig sc;
    sc.enabled = sc.splice = true;
    sc.min_confident = 1;
    sc.min_confidence = 0;
    sc.max_draft = 5;
    spec_cascade::ZeroTaxCascade index(sc);
    const std::vector<int32_t> block{10, 11, 12, 13, 100, 101, 102, 103, 104};
    for (int j = 0; j < 12; ++j) index.commit(block);
    index.commit({10, 11, 12, 13});
    const auto suffix = index.round_suffix();
    VJ_CHECK(suffix.n == 5 && suffix.ids[0] == 100 && suffix.ids[4] == 104);
    const auto neural = chain(2, 1.f);
    const auto splices = index.round_splices(neural, 5, false);
    VJ_CHECK(splices.size() == 1);
    const auto& splice = splices.front();
    VJ_CHECK(splice.neural == 2 && splice.n == 5 && splice.ids == suffix.ids);
    VJ_CHECK(!index.stats().splice_steps && !index.stats().suffix_only);
    // A bad third neural slot can be replaced without appending stale
    // Markov successors. Neither candidate generation mutates the index.
    auto weak = chain(5, 1.f);
    weak.ids[2] = 9999;
    weak.p[2] = 0;
    const auto repaired = index.round_splices(weak, 5, true);
    VJ_CHECK(!repaired.empty() && repaired.front().neural == 2 && repaired.front().ids == suffix.ids);
    Options o;
    o.room = 5;
    o.slots = 2;
    Policy policy;
    const auto c = policy.postlaunch(o, neural, splices, 4);
    VJ_CHECK(c.source == Source::Splice && c.k == 5 && c.cost_ms == 29.4);
    double expected = 1, survival = 1;
    for (unsigned j = 0; j < 5; ++j) { survival *= splice.p[j]; expected += survival; }
    VJ_CHECK(std::abs(c.expected - expected) < 1e-10);
    index.observe_round(c, 3, false);
    VJ_CHECK(index.stats().splice_steps == 1 && index.stats().splice_tokens == 3);

    // Replay a deterministic target at every possible rejection boundary.
    // A corrupted proposal must not leak into committed IDs, even at a cap.
    for (uint32_t miss = 0; miss <= 5; ++miss) {
        std::vector<int32_t> target{13, 100, 101, 102, 103, 104, 999};
        if (miss < 5) target[1 + miss] ^= 0x4000;
        for (uint32_t room = 1; room <= 5; ++room) {
            o.room = room;
            const auto v = policy.postlaunch(o, neural, splices, 4);
            VJ_CHECK(v.k <= room && v.m == v.k + 1);
            std::vector<int32_t> emitted{13};
            uint32_t a = 0;
            while (a < v.k && v.draft.ids[a] == target[1 + a]) emitted.push_back(v.draft.ids[a++]);
            VJ_CHECK(a == std::min(v.k, miss));
            emitted.push_back(target[1 + a]); // verified bonus, not a guessed tail
            VJ_CHECK(!std::memcmp(emitted.data(), target.data(), emitted.size() * sizeof(int32_t)));
        }
    }
}
} // namespace

int main() {
    paid_probe();
    transitions();
    launch_hysteresis();
    caps_and_reach();
    splice_and_parity();
    std::puts("DS41 round policy: paid probes, transitions, caps, censored reach and exact IDs OK");
}
