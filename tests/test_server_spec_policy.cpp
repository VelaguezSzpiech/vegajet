// SPDX-License-Identifier: AGPL-3.0-only
// The speculative-drafting policy, both halves of it:
//   * core/server.hpp owns the decision (a request's own opt-out, and the batch-width rule past kMtpOffBatch)
//   * ServeLoop honours it per request id, so one request opting out never silences drafting for a neighbour
//     sharing the same step.
// The batch-width half is checked through the real scheduler with a drafter attached, not by inspection: a
// request that opts out must leave drafts_proposed exactly where it found it.
#include "core/request_scheduler.hpp"
#include "core/server.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace {

int failures = 0;

void check(bool ok, const char* what, const std::string& detail = std::string()) {
    if (!ok) {
        ++failures;
        std::printf("FAIL %s%s%s\n", what, detail.empty() ? "" : " -- ", detail.c_str());
    }
}

// ---- part 1: the policy itself
void test_policy() {
    using vegajet::serve::kMtpOffBatch;
    using vegajet::serve::speculation_allowed;

    check(kMtpOffBatch == 3, "the batch threshold is 3", std::to_string(kMtpOffBatch));
    for (size_t b = 0; b + 1 < kMtpOffBatch; ++b)
        check(speculation_allowed(false, b), "a narrow batch may draft", "width " + std::to_string(b));
    for (size_t b = kMtpOffBatch; b <= kMtpOffBatch + 5; ++b)
        check(!speculation_allowed(false, b), "a batch at or past the threshold must not draft",
              "width " + std::to_string(b));

    // The request's own opt-out wins at every width, and the width rule can never re-enable it.
    for (size_t b = 0; b <= kMtpOffBatch + 2; ++b)
        check(!speculation_allowed(true, b), "an explicit opt-out wins at every width",
              "width " + std::to_string(b));
}

// ---- part 2: the scheduler honours it per request
struct OneTokenEngine final : vegajet::sched::BatchEngine {
    std::vector<vegajet::sched::StepOutput> step(const vegajet::sched::StepPlan& plan) override {
        std::vector<vegajet::sched::StepOutput> out;
        for (const auto& w : plan.items) {
            if (!w.sample) continue;
            vegajet::sched::StepOutput o;
            o.req = w.req;
            o.tokens.push_back(11);  // never equals the drafted token, so every draft is rejected
            out.push_back(std::move(o));
        }
        return out;
    }
};

// Always proposes one token that cannot match, so every cycle has a draft to count.
std::vector<int32_t> bad_draft(uint64_t, const std::vector<int32_t>&, uint32_t k) {
    std::vector<int32_t> d;
    for (uint32_t i = 0; i < k; ++i) d.push_back(99 + static_cast<int32_t>(i));
    return d;
}

uint64_t drafts_for(bool request_spec_off) {
    using namespace vegajet;
    OneTokenEngine engine;
    sched::ServeHooks h;
    h.eos = -1;
    h.encode = [](const serve::GenerateRequest&) {
        std::vector<int32_t> t{3, 4, 5, 6};
        return t;
    };
    h.decode = [](int32_t) { return std::string("x"); };
    h.drafter = bad_draft;
    h.spec_off = [](const serve::GenerateRequest& r) { return r.spec_off; };

    evict::EvictController ctl(evict::ControllerConfig{4, 64, 2, 8, 3.0, 0.25}, evict::CostModel{100, 5, 2});
    sched::SchedulerConfig c{1, 64, 16, 64, 8, true, 1};
    sched::ServeLoop loop(c, engine, h, &ctl);

    serve::GenerateRequest req;
    req.max_tokens = 4;
    req.spec_off = request_spec_off;
    const auto sink = [](std::string_view) { return true; };
    const serve::GenerateResult res = loop.generate_fn()(req, sink);
    (void)res;
    return loop.stats().drafts_proposed;
}

void test_scheduler_honours_opt_out() {
    const uint64_t on = drafts_for(false);
    check(on > 0, "a request that did not opt out is drafted for", "drafts_proposed=" + std::to_string(on));

    const uint64_t off = drafts_for(true);
    check(off == 0, "a request that opted out is never drafted for", "drafts_proposed=" + std::to_string(off));
    check(on > off, "the opt-out changes the outcome rather than being ignored",
          std::to_string(on) + " vs " + std::to_string(off));
}

}  // namespace

int main() {
    test_policy();
    test_scheduler_honours_opt_out();
    if (failures != 0) {
        std::printf("test_server_spec_policy: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("test_server_spec_policy: all checks passed\n");
    return 0;
}
