// Root policy against the python simulation it was tuned with (9 recorded texts: 9 = skipped, 7 = stopped, else depth), plus parser and stop behaviour.
#include "core/ds41_root_policy.hpp"
#include <fstream>
#include <string>
#include <vector>
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); return 1; } } while (0)
int main(int, char** v) {
    const char* P = "0.125 1.027 0.061 9.2 12.95 15.3 18.3 20.6 22.8 0.3 1 2.88 9.6 9.03 10 0.005";
    using ds41root::Policy;
    CHECK(!Policy::parse(nullptr).on && !Policy::parse("").on && !Policy::parse("1 2 3").on && !Policy::parse("0.1 1 0 9 1 1 1 1 1 0.3 1 2.88").on);
    CHECK(!Policy::parse((std::string(P) + " x").c_str()).on && Policy::parse("log").log && Policy::parse(P).stop);
    CHECK(Policy::parse("0.125 1.027 0.061 8.95 12.95 15.3 18.3 20.6 22.8 0.3 1").on && !Policy::parse("0.125 1.027 0.061 8.95 12.95 15.3 18.3 20.6 22.8 0.3 1").stop);
    std::ifstream f(v[1]); CHECK(f);
    std::string name, want; size_t n, texts = 0, steps = 0;
    while (f >> name >> n >> want) {
        std::vector<std::vector<float>> p(n, std::vector<float>(5)); std::vector<uint32_t> acc(n);
        for (size_t i = 0; i < n; ++i) { for (float& x : p[i]) f >> x; f >> acc[i]; }
        CHECK(f);
        auto q = Policy::parse(P); std::string got;
        for (size_t i = 0; i < n;) {
            if (q.skip) { q.take_skip(); ++i; got += '9'; }
            else { const uint32_t k = q.choose(5, p[i].data(), 5); got += char('0' + k); i += 1 + std::min(acc[i], k); }
            if (q.stopped) { got += '7'; break; }
        }
        CHECK(got == want); ++texts; steps += got.size();
    }
    CHECK(texts == 9);
    auto q = Policy::parse(P); const float bad[5] = {.01f, .01f, .01f, .01f, .01f}, good[5] = {.99f, .99f, .99f, .99f, .99f};
    CHECK(q.choose(5, good, 5) == 5 && q.choose(2, good, 5) == 2 && q.choose(5, nullptr, 0) == 0);
    q = Policy::parse(P); int i = 0; while (!q.stopped && ++i < 50) q.skip ? q.take_skip() : void(q.choose(5, bad, 5)); CHECK(q.stopped && i < 10);
    // Position-dependent costs: none below 512 or without the two numbers, more raw time per token makes the same draft worth more.
    const std::string F = std::string(P) + " 0.002 0.0005"; CHECK(Policy::parse(F.c_str()).stop && !Policy::parse((std::string(P) + " 0.002").c_str()).on && !Policy::parse((std::string(P) + " 0.002 -1").c_str()).on);
    const float mid[5] = {.35f, .3f, .3f, .3f, .3f}; const auto pick = [&](const char* e, uint32_t pos) { auto x = Policy::parse(e); x.at(pos); return x.choose(5, mid, 5); };
    CHECK(pick(F.c_str(), 512) == pick(P, 512) && pick(P, 3000) == pick(P, 0) && pick(F.c_str(), 30000) > pick(F.c_str(), 512));
    std::printf("PASS %zu texts, %zu decisions\n", texts, steps); return 0;
}
