#pragma once
// VJ_DS41_ROOT_POLICY (read per request; needs DEPTH_GOV=1, DEPTH_GOV_RAW_STEP=1, DSPARK_SMART_EXIT=0 and a dual raw plan with draft seeds):
//   "log"                                      draft at every position, commit one raw token each (trace for offline fits)
//   "lam a b c0 c1 c2 c3 c4 c5 skip_p skip_n [draft skip_ms plain b0 b1 [rs vs]]"
// After each draft take the k in 0..5 with the largest E(k) - lam*c[k]; E(k) = 1 + sum prod p'_i, p' = sigmoid(a*logit(p)+b);
// c[0] = raw step that feeds the drafter, c[k] = verify of k drafts, ms. k=0 commits one raw token; with p'_1 < skip_p the next
// skip_n steps are raw without a draft. With the last five numbers a balance of the EXPECTED gain over plain raw steps (plain ms per
// token) is kept; below -(b0 + b1*model ms so far) the rest of the request runs as plain raw steps, no drafts, no feeding.
// Above 512 context tokens every step also scores the index rows: rs = extra ms per context token above 512 of a raw step, vs = the same
// per row of a verify. The value of time (lam) falls as the raw step gets slower. Without them the costs are those of a short context.
// Fixed costs, no clock: the same text gives the same decisions on every run.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sstream>

namespace ds41root {
struct Policy {
    bool on = false, log = false, stop = false, stopped = false;
    double lam = 0, a = 1, b = 0, c[6] = {}, skip_p = 0, draft = 0, skip_ms = 0, plain = 0, b0 = 0, b1 = 0, balance = 0, spent = 0, rs = 0, vs = 0, far = 0;
    uint32_t skip_n = 0, skip = 0, steps = 0;
    static Policy parse(const char* e) {
        Policy q;
        if (!e || !*e) return q;
        if (!std::strcmp(e, "log")) { q.on = q.log = true; return q; }
        std::istringstream in(e);
        in >> q.lam >> q.a >> q.b;
        for (double& x : q.c) in >> x;
        in >> q.skip_p >> q.skip_n;
        q.on = bool(in);
        if (q.on && !(in >> std::ws).eof()) q.on = q.stop = bool(in >> q.draft >> q.skip_ms >> q.plain >> q.b0 >> q.b1);
        if (q.on && q.stop && !(in >> std::ws).eof()) q.on = q.stop = bool(in >> q.rs >> q.vs) && q.rs >= 0 && q.vs >= 0 && (in >> std::ws).eof();
        if (!q.on) std::fprintf(stderr, "[vegajet] VJ_DS41_ROOT_POLICY='%s' ignored\n", e);
        return q;
    }
    static Policy from_env() { return parse(std::getenv("VJ_DS41_ROOT_POLICY")); }
    void at(uint32_t pos) { far = pos > 512 ? pos - 512 : 0; }
    double cost(uint32_t k) const { return c[k] + far * (k ? vs * (k + 1) : rs); }  // k = 0: raw step
    uint32_t choose(uint32_t cap, const float* p, uint32_t n) {
        if (log || !p) return 0;
        const double lam = rs > 0 ? this->lam * plain / (plain + rs * far) : this->lam;
        double best = 1 - lam * cost(0), expect = 1, prod = 1, first = 0, taken = 1;
        uint32_t k = 0;
        for (uint32_t j = 0; j < std::min({cap, n, 5u}); ++j) {
            const double x = std::clamp(double(p[j]), 1e-6, 1 - 1e-6), z = 1 / (1 + std::exp(-(a * std::log(x / (1 - x)) + b)));
            if (!j) first = z;
            expect += prod *= z;
            if (const double g = expect - lam * cost(j + 1); g > best) best = g, k = j + 1, taken = expect;
        }
        if (!k && first < skip_p) skip = skip_n;
        account(taken, draft + cost(k));
        return k;
    }
    void take_skip() { --skip; account(1, skip_ms + rs * far); }
private:
    void account(double tokens, double ms) {
        ++steps;
        spent += ms, balance += tokens * (plain + rs * far) - ms;
        if (stop && !stopped && balance < -(b0 + b1 * spent)) {
            stopped = true;
            std::fprintf(stderr, "[vegajet] root policy: drafting stopped after %u steps\n", steps);
        }
    }
};
}  // namespace ds41root
