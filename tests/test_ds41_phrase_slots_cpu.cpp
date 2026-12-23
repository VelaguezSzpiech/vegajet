// SPDX-License-Identifier: AGPL-3.0-only
#include "core/ds41_phrase_slots.hpp"
#include "core/ds41_verify_trunc.hpp"
#include "core/spec_sampled_verify.hpp"
#include <iostream>
#include <numeric>
#include <stdexcept>
#include <string>

using namespace vegajet;
using Tokens = phrase::Bank::Tokens;
#define CHECK(x) do { if (!(x)) throw std::runtime_error(#x); } while (0)

static bool valid(int32_t id) { return id > 0 && id < 129280; }
static void check_pack(const phrase::Pack& p, uint32_t cap) {
    CHECK(p.n <= cap);
    uint32_t total = 0;
    for (auto len : p.lengths) {
        CHECK(len <= phrase::max_phrase && (len || total == p.n));
        total += len;
    }
    CHECK(total == p.n);
}

static void local() {
    sfx::SuffixIndex idx;
    Tokens reference(16);
    std::iota(reference.begin(), reference.end(), 1);
    idx.extend(reference);
    idx.extend({24, 1, 2, 3});
    const auto history = idx.history();
    const float conf[] = {.96f, .98f, .94f, .99f, .98f};
    for (uint32_t k = 1; k <= 5; ++k) {
        for (uint32_t cap = 0; cap <= 11; ++cap) {
            auto p = phrase::expand(idx, reference.data()+3, conf, k, cap, valid);
            check_pack(p, cap);
            CHECK(p.n == (cap >= k + 2 ? cap : 0u));
            CHECK(std::equal(p.ids.begin(), p.ids.begin()+p.n, reference.begin()+3));
            CHECK(history == idx.history());
        }
    }
    int32_t wrong[] = {4, 5, 6, 90, 8};
    CHECK(!phrase::expand(idx, wrong, conf, 5, 11, valid).n);
    const float mid[] = {.5f};
    CHECK(phrase::expand(idx, wrong, mid, 1, 11, valid).n == 5);
    const float low[] = {.1f};
    CHECK(!phrase::expand(idx, wrong, low, 1, 11, valid).n);
    CHECK(!phrase::expand(idx, wrong, conf, 1, 11, [](int32_t id){ return id != 6; }).n);
    idx.extend({4, 77, 25, 1, 2, 3}); // two distinct followers of 1,2,3,4
    CHECK(!phrase::expand(idx, wrong, conf, 1, 11, valid).n);
    CHECK(phrase::budget(1048564,1048576,11,12) == 11);
    CHECK(phrase::budget(1048565,1048576,11,12) == 10);
    CHECK(!phrase::budget(1048576,1048576,11,12));
    CHECK(!phrase::budget(UINT32_MAX,1048576,11,12));
    CHECK(phrase::budget(128,512,5,12) == 5);
    CHECK(phrase::budget(128,512,11,6) == 5);
    CHECK(!phrase::budget(128,512,11,5));
}

// Full target is a deterministic next-ID table on the golden path. Off-path
// rows return poison, so treating them as reachable fails immediately. Model
// the linear 128-row undo contract, including the unconsumed bonus.
static void replay(const std::string& name, const Tokens& prompt, const Tokens& clean, const Tokens& gold,
                   int corrupt = -1) {
    CHECK(clean.size() == gold.size() && gold.size() >= 12);
    Tokens old = prompt;
    old.insert(old.end(), clean.begin(), clean.end());
    if (corrupt >= 0) old[prompt.size()+corrupt] = gold[corrupt] == 1 ? 2 : 1;
    phrase::Bank cache;
    cache.publish(prompt, old, clean.size(), 1);
    Tokens history = prompt;
    history.push_back(gold.front());
    auto proposal = [&](uint32_t pos, uint64_t gen, uint32_t cap) {
        return cache.propose(history, prompt.size(), pos, gen, cap, valid);
    };
    CHECK(!proposal(prompt.size(), 1, 11).n);
    CHECK(!proposal(prompt.size(), 2, 1).n);
    CHECK(!proposal(prompt.size(), 2, 12).n);
    CHECK(!cache.propose(history, prompt.size(), prompt.size(), 2, 11, [](int32_t){return false;}).n);
    CHECK(!proposal(prompt.size()+1, 2, 11).n);
    history.front() ^= 1;
    CHECK(!proposal(prompt.size(), 2, 11).n);
    history.front() ^= 1;
    uint32_t rounds = 0, accepted = 0, hits = 0, rejected = 0, deep = 0;
    std::array<int32_t,128> ring{}, scalar{};
    for (size_t j=0; j<prompt.size(); ++j) ring[j%128] = scalar[j%128] = prompt[j];
    while (history.size() < prompt.size()+gold.size()) {
        const uint32_t pos = uint32_t(history.size()-1);
        const size_t j = pos-prompt.size();
        const uint32_t cap = phrase::budget(pos,1048576,uint32_t(gold.size()-j-1),12);
        auto p = proposal(pos,2,cap);
        check_pack(p,cap);
        ++rounds;
        hits += p.n != 0;
        auto before = ring;
        int32_t pred[12];
        bool reachable = history.back() == gold[j];
        for (uint32_t i = 0; i <= p.n; ++i) {
            const int32_t token = i ? p.ids[i-1] : history.back();
            ring[(pos+i)%128] = token;
            reachable &= token == gold[j+i];
            pred[i] = reachable ? (j+i+1 < gold.size() ? gold[j+i+1] : 0) : -99;
        }
        const auto a = ds41trunc::matches(p.ids.data(), pred, p.n);
        if (a < p.n) ++rejected;
        if (a > 5) deep += a-5;
        accepted += a;
        for (size_t i=a+1; i<=p.n; ++i) ring[(pos+i)%128] = before[(pos+i)%128];
        for (size_t i=0; i<=a; ++i) scalar[(pos+i)%128] = gold[j+i];
        CHECK(ring == scalar);
        history.insert(history.end(),p.ids.begin(),p.ids.begin()+a);
        if (history.size() < prompt.size()+gold.size()) history.push_back(pred[a]);
        CHECK(std::equal(history.begin()+prompt.size(),history.end(),gold.begin()));
    }
    CHECK(history.size() == prompt.size()+gold.size());
    if (corrupt > 0) {
        CHECK(rejected == 1 && hits == 1); // no re-entry after prefix divergence
    } else {
        CHECK(!rejected && deep && rounds == (gold.size()+11)/12 && accepted+rounds == gold.size());
        std::cout << name << " exact=" << gold.size() << " rounds=" << rounds << " A=" << accepted
                  << " beyond5=" << deep << " hits=" << hits << '\n';
    }
}

// Optimistic diagnostic: at each eligible root give the planner the TRUE
// first k IDs and confidence one. No prompt or cross-request continuation.
// This measures opportunity in the output, not held-out DSpark accuracy.
static void opportunity(const std::string& name, const Tokens& gold) {
    sfx::SuffixIndex idx;
    const float prob[5] = {1,1,1,1,1};
    uint32_t roots = 0, best = 0;
    for (size_t j=0; j+6<gold.size(); ++j) {
        idx.push(gold[j]);
        const auto cap = uint32_t(std::min<size_t>(11,gold.size()-j-1));
        size_t matched = 0;
        for (uint32_t k=1; k<=5; ++k) {
            auto plan = phrase::expand(idx,gold.data()+j+1,prob,k,cap,valid);
            check_pack(plan,cap);
            matched = std::max(matched,ds41trunc::matches(plan.ids.data(),gold.data()+j+1,plan.n));
        }
        roots += matched>5;
        best = std::max(best,uint32_t(matched));
    }
    std::cout << name << " output-only ideal-head roots beyond5=" << roots << " best expanded A=" << best << '\n';
}

static void sampled_control() {
    // Stock sampled verifier is not routed through the greedy planner. Check
    // both branches of its point-law rejection rule and deterministic residual.
    using namespace spec_sampled;
    Verifier rng(21);
    const Law q({0,1,0});
    const auto a=rng.verify(q,q,1);
    CHECK(a.accepted && a.token==1);
    const auto b=rng.verify(Law({0,0,1}),q,1,Stops{2});
    CHECK(!b.accepted && b.token==2 && b.stop);
}

int main(int argc, char** argv) {
    local();
    sampled_control();
    Tokens seq(64);
    std::iota(seq.begin(),seq.end(),100);
    replay("synthetic",Tokens(127,44),seq,seq);
    for (int j=1; j<=11; ++j) replay("corrupt",Tokens(511,45),seq,seq,j);
    if (argc==2 && std::string(argv[1])=="--trace") {
        for (int i=0; i<3; ++i) {
            std::string name;
            int prompt, n;
            CHECK(std::cin >> name >> prompt >> n);
            CHECK(prompt>0 && prompt<=4096 && (n==64 || n==128));
            Tokens clean(n),warm(n);
            for (auto& id:clean) CHECK((std::cin >> id) && valid(id));
            for (auto& id:warm) CHECK((std::cin >> id) && valid(id));
            CHECK(clean==warm);
            opportunity(name,warm);
            // Prompt payload is absent from the log. Equal opaque key of the
            // recorded length, different namespace per request pair.
            replay(name,Tokens(prompt,120000+i),clean,warm);
            for (int j=1; j<=11; ++j) replay(name,Tokens(prompt,120000+i),clean,warm,j);
        }
    }
    std::cout << "PASS local slots, cache/undo, corruption at all 11 depths, sampled control\n";
}
