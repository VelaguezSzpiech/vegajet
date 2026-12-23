// CPU test of the NemoChonk speculative loop: token parity against raw greedy with a toy recurrent
// model (state cannot be un-stepped, so any rollback mistake changes the output).
#include "core/m5n_spec.hpp"

#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

using namespace vegajet::m5n;

#define CHECK(c)                                                          \
    do {                                                                  \
        if (!(c)) {                                                       \
            std::fprintf(stderr, "FAIL %s:%d %s\n", __FILE__, __LINE__, #c); \
            std::exit(1);                                                 \
        }                                                                 \
    } while (0)

static uint64_t mix(uint64_t s, int32_t t) {
    s = (s ^ uint64_t(uint32_t(t))) * 0x9E3779B97F4A7C15ull;
    return s ^ (s >> 29);
}
static int32_t argmax_of(uint64_t s) { return int32_t((s >> 7) % 97); }

struct Toy {
    uint64_t state;
    std::vector<uint64_t> snap;
    std::mt19937 rng;
    double p;
    size_t fed = 0, fed_before = 0;
    void mtp_draft(int32_t pending, int k, int32_t* out) {
        uint64_t s = state;
        int32_t t = pending;
        for (int i = 0; i < k; ++i) {
            s = mix(s, t);
            t = argmax_of(s);
            if (std::uniform_real_distribution<>(0, 1)(rng) >= p) t = (t + 1) % 97;
            out[i] = t;
        }
    }
    uint64_t ds = 0;
    int32_t mtp_draft_one(int32_t token, int i, float& margin) {
        if (!i) ds = state;
        ds = mix(ds, token);
        const bool ok = std::uniform_real_distribution<>(0, 1)(rng) < p;
        margin = std::uniform_real_distribution<float>(0, ok ? 8.0f : 2.0f)(rng);
        return ok ? argmax_of(ds) : (argmax_of(ds) + 1) % 97;
    }
    void verify(std::span<const int32_t> in, int32_t* pred) {
        CHECK(!in.empty() && in.size() <= 4);
        snap.clear();
        fed_before = fed;
        for (size_t i = 0; i < in.size(); ++i) {
            state = mix(state, in[i]);
            snap.push_back(state);
            pred[i] = argmax_of(state);
        }
        fed += in.size();
    }
    void rollback(int keep) {
        CHECK(keep >= 1 && size_t(keep) <= snap.size());
        state = snap[keep - 1];
        fed = fed_before + size_t(keep);
    }
};

static std::vector<int32_t> raw(uint64_t s, int32_t first, size_t n, std::span<const int32_t> eos) {
    std::vector<int32_t> out{first};
    int32_t t = first;
    while (out.size() < n && std::find(eos.begin(), eos.end(), t) == eos.end()) {
        s = mix(s, t);
        t = argmax_of(s);
        out.push_back(t);
    }
    return out;
}

int main() {
    const std::vector<int32_t> no_eos, eos{13};
    for (int seed = 0; seed < 200; ++seed) {
        for (int min_k : {0, 1, 3}) {
            for (double p : {0.0, 0.5, 0.95, 1.0}) {
                const size_t n = 1 + size_t(seed % 70);
                const auto& stop = seed % 2 ? eos : no_eos;
                Toy be{uint64_t(seed) * 77 + 1, {}, std::mt19937(seed), p};
                const uint64_t s0 = be.state;
                SpecConfig cfg;
                cfg.min_k = min_k;
                AdaptiveK policy(cfg);
                SpecStats st;
                const auto got = spec_decode(be, 5, n, stop, policy, st, [] { return 0.0; });
                CHECK(got == raw(s0, 5, n, stop));
                CHECK(st.emitted == got.size());
                CHECK(st.accepted <= st.drafted);
                CHECK(got.size() <= n);
                // State covers exactly the emitted tokens except the last, unless EOS cut a step.
                if (stop.empty()) CHECK(be.fed == got.size() - 1);
                if (p == 1.0) CHECK(st.accepted == st.drafted);
                // Gated: same ids and state, whatever the gate decides.
                Toy g{s0, {}, std::mt19937(seed), p};
                DraftGate gate(seed % 2);
                AdaptiveK full(cfg);
                SpecStats gs;
                double clock = 0;
                CHECK(spec_decode(g, 5, n, stop, full, gs, [&] { return clock += 1 + seed % 7; }, &gate) == got);
                if (stop.empty()) CHECK(g.fed == got.size() - 1);
            }
        }
    }
    // The policy follows acceptance and cost.
    SpecConfig cfg;
    cfg.probe_every = 0;
    AdaptiveK good(cfg), bad(cfg);
    for (int i = 0; i < 300; ++i) good.observe(3, 3, 0), bad.observe(3, 0, 0);
    CHECK(good.choose() == 3);
    CHECK(bad.choose() == 1);
    cfg.min_k = 0;
    AdaptiveK off(cfg);
    for (int i = 0; i < 300; ++i) off.observe(3, 0, 0);
    CHECK(off.choose() == 0);

    const auto plan = prefill_plan(1300, 512);
    CHECK(plan.size() == 3 && plan[2].begin == 1024 && plan[2].rows == 276 && plan[2].lm_head && !plan[0].lm_head);
    const auto suffix = prefill_plan(1300, 512, 1000);
    CHECK(suffix.size() == 1 && suffix[0].begin == 1000 && suffix[0].rows == 300);
    std::puts("m5n spec: PASS");
}
