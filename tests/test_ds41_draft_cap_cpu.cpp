// SPDX-License-Identifier: AGPL-3.0-only
// Standalone: link core/spec_cascade.cpp and core/suffix_trie.cpp.
#include "core/spec_cascade.hpp"
#include "core/ds41_tag_mri.hpp"
#include <cstdlib>
#include <cstdio>
#include <cstring>
using namespace vegajet::spec_cascade;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr,"FAIL %d: %s\n",__LINE__,#x); return 1; } } while (0)

static CascadeStep run(unsigned rows, const char* cap, unsigned base) {
    setenv("VEGAJET_DS41_VERIFY", std::to_string(rows).c_str(), 1);
    if (cap) setenv(kCascadeMaxEnv, cap, 1); else unsetenv(kCascadeMaxEnv);
    auto cfg = config_from_env();
    cfg.governor.enabled = false;
    // generate() promotes splice capacity even when MAX was explicitly set.
    cfg.max_burst_rows = cfg.single_pass_rows = rows;
    ZeroTaxCascade c(cfg);
    for (unsigned i = 0; i < 20; ++i) c.commit(base + i);
    for (unsigned i = 0; i < 5; ++i) c.commit(base + i);
    return c.decide();
}
int main() {
    setenv(kCascadeEnv, "1", 1);
    setenv(kSpliceEnv, "1", 1);
    setenv(kCascadeMinEnv, "1", 1);
    setenv(kMinMatchEnv, "4", 1);
    unsetenv("VEGAJET_LING_VERIFY");
    CHECK(run(12, nullptr, 100).draft.size() == 11);
    CHECK(run(12, "invalid", 100).draft.size() == 11);
    for (unsigned i = 0; i < 128; ++i) {
        const unsigned base = 100 + 50*i;
        auto ref = run(6, nullptr, base);
        auto got = run(12, "5", base);
        CHECK(got.source == DraftSource::SUFFIX_ONLY && ref.source == got.source);
        CHECK(got.draft.size() == 5 && ref.draft == got.draft);
        CHECK(got.suffix.confidence.size() == 5 && ref.suffix.confidence.size() == 5);
        CHECK(!std::memcmp(ref.suffix.confidence.data(),got.suffix.confidence.data(),5*sizeof(float)));
        for (unsigned j = 0; j < 5; ++j) CHECK(got.draft[j] == int32_t(base+5+j));
        got.draft[i%5] ^= 1;
        CHECK(got.draft != ref.draft);
    }
    // Same 2109 us group with a single late rendezvous, not three 703 us calls.
    using namespace vegajet::ds41tagmri;
    const std::string ar = "vj_ds41_hc_post_ar_fused_batch";
    const std::string labels[] = {"gu", ar, "gu", ar, "gu", ar};
    for (uint64_t origin : {1ull, 999999ull, 88888888ull}) {
        std::vector<uint64_t> raw{origin}, elapsed;
        for (auto us : {100,34,100,2041,100,34}) raw.push_back(raw.back() + 25*us);
        CHECK(join_verify_slices(raw, 6, 6, elapsed));
        auto agg = aggregate_stamps(elapsed.data(), labels, 6);
        CHECK(agg.groups[0].count == 3 && agg.groups[0].ticks == 2109*25);
        CHECK(ticks_to_us(elapsed[4]-elapsed[3]) == 2041.0);
        raw[4] = raw[3]-1;
        CHECK(!join_verify_slices(raw, 6, 6, elapsed));
    }
    std::puts("PASS: 640 suffix IDs and confidence words, 128 corruption controls, 3 synthetic stamp origins");
}
