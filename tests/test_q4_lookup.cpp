// SPDX-License-Identifier: AGPL-3.0-only
// Host only: the output must equal plain greedy decoding whatever the drafts are.
#include <cstdio>
#include <cstdlib>
#include <random>
#include "tools/q4/q4_lookup.hpp"
using namespace vegajet::q4;
#define CHECK(x) do { if (!(x)) { std::printf("FAILED line %d: %s\n", __LINE__, #x); std::exit(1); } } while (0)

struct Fake {
    std::vector<int32_t> truth;  // the greedy continuation of everything
    size_t pos;                  // position of the pending token
    std::mt19937 rng{7};
    std::vector<int32_t> last{};
    double ms = 0;
    void mtp_draft(int32_t t, int k, int32_t* out) { float m; for (int i = 0; i < k; ++i) out[i] = mtp_draft_one(t, i, m); }
    int32_t mtp_draft_one(int32_t, int depth, float& margin) {
        ms += 0.56;
        const double m = std::uniform_real_distribution<>(0, 8)(rng);
        margin = float(m);
        return std::uniform_real_distribution<>()(rng) < std::min(0.98, 0.35 + 0.1 * m) ? truth[pos + 1 + size_t(depth)] : -5;
    }
    void expect_drafts(int) {}
    void lookup_draft(int32_t pending, std::span<const int32_t> d) { CHECK(pending == truth[pos] && !d.empty()); }
    void verify(std::span<const int32_t> in, int32_t* p) {
        CHECK(in[0] == truth[pos]);
        last.assign(in.begin(), in.end());
        ms += 4.2 + 0.85 * double(in.size());
        bool ok = true;
        for (size_t i = 0; i < in.size(); ++i) ok = ok && in[i] == truth[pos + i], p[i] = ok ? truth[pos + i + 1] : -9;
    }
    void rollback(int keep) {
        for (int i = 0; i < keep; ++i) CHECK(last[size_t(i)] == truth[pos + size_t(i)]);
        pos += size_t(keep);
    }
};

int main() {
    LookupIndex x;
    x.append(std::vector<int32_t>{1, 2, 3, 4, 9, 1, 2, 3});
    CHECK(x.find().next == 3 && x.find().match == 3);
    LookupIndex y;
    y.append(std::vector<int32_t>{5, 5, 5, 5});
    CHECK(y.find().next == 3);  // overlapping repeat: the draft is the last token itself
    LookupIndex z;
    z.append(std::vector<int32_t>{1, 2, 3});
    CHECK(!z.find().match);
    for (const bool repeat : {false, true}) for (const bool adaptive : {false, true}) for (int look : {0, 1, 3, 7}) for (size_t n : {1u, 2u, 5u, 400u}) {
        std::mt19937 r(3);
        std::vector<int32_t> t;
        for (int i = 0; i < 1500; ++i) t.push_back(repeat && i >= 300 && i % 97 ? t[size_t(i) - 300] : int32_t(r() % 5000));
        const size_t p = 500;
        Fake be{t, p};
        LookupStats st;
        auto out = lookup_decode(be, std::span<const int32_t>(t.data(), p), t[p], n, adaptive ? 7 : 3, look, st, [&] { return be.ms; }, adaptive);
        CHECK(out == std::vector<int32_t>(t.begin() + p, t.begin() + p + std::ptrdiff_t(n)));
        CHECK(look || !st.rounds);
        if (n == 400) std::printf("repeat %d, adaptive %d, up to %d copied: %.0f tok/s, copied %llu/%llu, mtp %llu/%llu\n", repeat, adaptive, look, 399e3 / be.ms, (unsigned long long)st.accepted,
                                  (unsigned long long)st.drafted, (unsigned long long)st.mtp_accepted, (unsigned long long)st.mtp_drafted);
    }
    std::printf("ALL LOOKUP TESTS PASSED\n");
}
