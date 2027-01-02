// SPDX-License-Identifier: AGPL-3.0-only
// D10: causal pre-draft decision on synthetic round streams. No device timings.
#pragma once
#include "draft_rows.hpp"
#include <stdexcept>

namespace vegajet::hy41::trials {
struct FallbackParams {
    float fixed_threshold=.80f;
    uint32_t rows_on_draft=4, min_dwell=4, probe_interval=32;
    double enter_margin=.06, exit_margin=.03, ewma_alpha=.30;
    double controller_cost_ms=.0025;
    double prior_base_ms=.32, prior_row_ms=.02, prior_draft_ms=.40, prior_commits=2.5;
    void check() const {
        if (!(fixed_threshold>=0 && fixed_threshold<=1 && rows_on_draft>=2 && rows_on_draft<=4 &&
              probe_interval>=min_dwell && probe_interval && enter_margin>=0 && enter_margin<1 &&
              exit_margin>=0 && exit_margin<1 && ewma_alpha>0 && ewma_alpha<=1 &&
              controller_cost_ms>=0 && std::isfinite(controller_cost_ms) && prior_commits>=1 && prior_commits<=4 &&
              valid_inputs({prior_base_ms,prior_row_ms,prior_draft_ms},nullptr,0)))
            throw std::invalid_argument("fallback policy");
    }
};
struct FallbackRound {
    std::array<float,3> conf{};
    double base_ms=0, row_ms=0, draft_ms=0;
};
struct FallbackStreamSpec {
    uint32_t depth=8192, concurrency=1, rounds=1200;
    uint64_t seed=1;
};
inline std::vector<FallbackRound> make_fallback_stream(const FallbackStreamSpec& s) {
    if (!s.depth || !s.concurrency) throw std::invalid_argument("stream geometry");
    Rng rng(s.seed);
    const double dep=std::sqrt(s.depth/8192.);
    std::vector<FallbackRound> v(s.rounds);
    for (size_t i=0; i<v.size(); ++i) {
        auto& r=v[i];
        const bool expensive=i>=v.size()/3 && i<2*v.size()/3;
        float c=(expensive?.69f:.96f)+rng.signed_f32()*.03f;
        r.conf={c,c*.98f,c*.96f};
        r.base_ms=.30+.055*dep;
        r.row_ms=.018+.006*dep;
        r.draft_ms=(.32+.035*dep)*(1+.22*(s.concurrency-1))*(expensive?2:1)+rng.signed_f32()*.002;
    }
    return v;
}
struct FallbackReport {
    double total_cost_ms=0, controller_cost_ms=0, total_commits=0, tokens_per_ms=0;
    uint64_t draft_rounds=0, raw_rounds=0, switches=0, probes=0;
};
class FallbackController {
    FallbackParams p;
    double raw, draft, commits;
    bool drafting=true;
    uint64_t age=0;
public:
    explicit FallbackController(FallbackParams params):p(params),raw(p.prior_base_ms+p.prior_row_ms),
        draft(p.prior_base_ms+p.rows_on_draft*p.prior_row_ms+p.prior_draft_ms),commits(p.prior_commits) { p.check(); }
    // No access to current confidence, costs or unobserved counterfactuals.
    bool select(bool& switched, bool& probe) {
        switched=probe=false;
        if (age>=p.min_dwell) {
            double ratio=draft/(commits*raw);
            if (drafting && ratio>1+p.exit_margin) drafting=false, switched=true;
            else if (!drafting && ratio<1-p.enter_margin) drafting=true, switched=true;
            else if (!drafting && age>=p.probe_interval) probe=true;
        }
        if (switched || probe) age=0;
        ++age;
        return drafting || probe;
    }
    void observe(double cost, double expected, bool drafted) {
        const double a=p.ewma_alpha;
        if (drafted) {
            draft+=a*(cost-draft);
            commits+=a*(expected-commits);
        } else raw+=a*(cost-raw);
    }
};
inline FallbackReport run_d10(const TrialFlags& flags, const std::vector<FallbackRound>& stream, const FallbackParams& p) {
    FallbackController ctl(p);
    FallbackReport rep;
    for (const auto& r:stream) {
        bool switched=false,probe=false;
        const bool drafted=!flags.d10 || ctl.select(switched,probe);
        if (!valid_inputs({r.base_ms,r.row_ms,r.draft_ms},r.conf.data(),3)) throw std::invalid_argument("round");
        // Fixed baseline must pay the drafter even when rows_for returns one.
        uint32_t rows=drafted?confidence_rows(r.conf.data(),p.rows_on_draft-1,p.fixed_threshold):1;
        double cost=r.base_ms+rows*r.row_ms+(drafted?r.draft_ms:0);
        double expected=expected_commits(r.conf.data(),rows-1);
        if (flags.d10) {
            ctl.observe(cost,expected,drafted);
            rep.controller_cost_ms+=p.controller_cost_ms;
        }
        rep.total_cost_ms+=cost;
        rep.total_commits+=expected;
        rep.draft_rounds+=drafted;
        rep.raw_rounds+=!drafted;
        rep.switches+=switched;
        rep.probes+=probe;
    }
    rep.total_cost_ms+=rep.controller_cost_ms;
    if (rep.total_cost_ms) rep.tokens_per_ms=rep.total_commits/rep.total_cost_ms;
    return rep;
}
} // namespace vegajet::hy41::trials
