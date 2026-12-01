// SPDX-License-Identifier: AGPL-3.0-only
#include "planner/autocut.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace {
using namespace vegajet;
void check(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}
bool same(const Plan& a, const Plan& b) {
    if (a.error.code != b.error.code || a.prediction.has_value() != b.prediction.has_value()) return false;
    if (!a.prediction) return true;
    const auto& x = *a.prediction;
    const auto& y = *b.prediction;
    return x.quant == y.quant && x.bpw == y.bpw && x.prune == y.prune && x.quality == y.quality && x.size == y.size &&
           x.vram_used == y.vram_used && x.offload == y.offload && x.miss == y.miss && x.tok_s == y.tok_s &&
           x.speed == y.speed && x.kv_gb == y.kv_gb;
}
void advisory(const Plan& plan, double max_p) {
    check(!plan.quality_measured && !plan.placement_ready && plan.cut_experts.empty(), "not executable");
    if (plan.prediction) check(plan.prediction->prune * 100 <= max_p, "no extrapolation");
}
} // namespace
int main(int argc, char** argv) {
    try {
        check(argc == 2, "fixture directory required");
        const std::string dir = argv[1];
        cut::MeasuredQualityCurve flat, declining;
        check(!cut::read_score(dir + "/valid.vjscore", flat), "read VJ-206 curve");
        check(!cut::read_score(dir + "/declining.vjscore", declining), "read declining curve");
        check(flat.model_id == "synthetic-autocut-test" && flat.points.size() == 3, "curve provenance");
        for (const auto* name : {"non_monotone", "partial", "missing_points", "out_of_range_p", "absent"}) {
            auto output = flat;
            const auto error = cut::read_score(dir + "/" + name + ".vjscore", output);
            check(error.code == status::ErrorCode::InvalidInput, "reject invalid score");
            check(output.model_id == flat.model_id && output.points.size() == flat.points.size() &&
                      output.points.back().q == flat.points.back().q,
                  "failed read preserves output");
        }
        const double nan = std::numeric_limits<double>::quiet_NaN();
        const double inf = std::numeric_limits<double>::infinity();
        for (auto points : std::vector<std::vector<cut::QualityPoint>>{{},
                                                                       {{0, 1}},
                                                                       {{1, 1}, {10, .9}},
                                                                       {{0, 1}, {0, .9}},
                                                                       {{0, 1}, {-1, .9}},
                                                                       {{0, 1}, {101, .9}},
                                                                       {{0, 1}, {10, 1.01}},
                                                                       {{0, 1}, {10, -.1}},
                                                                       {{0, 1}, {nan, .9}},
                                                                       {{0, 1}, {10, inf}},
                                                                       {{0, nan}, {10, .9}}}) {
            cut::MeasuredQualityCurve invalid{"bad", points};
            check(planning::validate_quality_curve(invalid).code == status::ErrorCode::InvalidInput,
                  "validate programmatic curve");
        }
        const cut::MeasuredQualityCurve sparse{"sparse", {{0, 1}, {17, .94}}};
        check(!planning::validate_quality_curve(sparse), "accept sparse curve");
        check(std::abs(*planning::measured_retention(sparse, 8.5) - .97) < 1e-12, "linear interpolation");
        check(*planning::measured_retention(sparse, 0) == 1 && *planning::measured_retention(sparse, 17) == .94,
              "exact endpoints");
        check(!planning::measured_retention(sparse, -1) && !planning::measured_retention(sparse, 18) &&
                  !planning::measured_retention(sparse, nan) && !planning::measured_retention({}, 0),
              "reject extrapolation and nonfinite p");
        HwProfile hw;
        check(!planning::inventory("mi50-32:3", hw), "inventory");
        const auto model = *planning::catalog_model("ornith-122b");
        planning::Options options;
        for (const auto* name : {"ornith-122b", "llama-3.3-70b", "gpt-oss-120b"}) {
            const auto budget = planning::catalog_model(name);
            check(budget.has_value(), "catalog model");
            const auto result = cut::solve(*budget, hw, options);
            check(result.quality_source == cut::QualitySource::Estimate, "fallback labels estimate");
            check(same(result.plan, planning::solve(*budget, hw, options)), "reference fallback unchanged");
            check(result.explain().find("placeholder polynomial") != std::string::npos, "estimate explanation");
        }
        bool changed = false, distinct = false, interpolated = false, speed_refusal = false;
        // Force different memory/speed/quality regimes without tying tests to one catalog default.
        for (unsigned cards : {1u, 2u, 3u}) {
            check(!planning::inventory("mi50-32:" + std::to_string(cards), hw), "grid inventory");
            for (double ram : {0., 32., 128.})
                for (double quality : {.9, .98, 1.}) {
                    options.ram_gb = ram;
                    options.quality_floor = quality;
                    options.speed_floor = 1;
                    const auto estimated = cut::solve(model, hw, options);
                    const auto measured = cut::solve(model, hw, options, flat);
                    const auto sloped = cut::solve(model, hw, options, declining);
                    const auto limited = cut::solve(model, hw, options, sparse);
                    check(measured.quality_source == cut::QualitySource::Measured, "measured source");
                    changed |= !same(estimated.plan, measured.plan);
                    distinct |= !same(measured.quality_first, measured.speed_first);
                    speed_refusal |= sloped.plan.error.code == status::ErrorCode::SpeedFloor;
                    for (const auto* plan : {&limited.plan, &limited.quality_first, &limited.speed_first})
                        advisory(*plan, 17);
                    for (const auto* plan : {&measured.plan, &measured.quality_first, &measured.speed_first})
                        advisory(*plan, 60);
                    if (measured.plan.meets_estimated_targets()) {
                        check(measured.plan.prediction->quality >= quality && measured.plan.prediction->speed >= 1,
                              "requested floors preserved");
                        check(measured.quality_first.prediction->quality >= measured.plan.prediction->quality,
                              "quality-first maximizes quality");
                        check(measured.speed_first.prediction->speed >= measured.plan.prediction->speed,
                              "speed-first maximizes speed");
                    }
                    if (sloped.plan.prediction && sloped.plan.prediction->prune > 0) {
                        const auto& p = *sloped.plan.prediction;
                        // Fixture has knots at 0/30/60, not at every five-percent candidate.
                        if (measured.plan.prediction && measured.plan.prediction->quant == p.quant) {
                            const double baseline = measured.plan.prediction->quality;
                            check(std::abs(p.quality - baseline * (1 - p.prune / 3)) < 1e-12,
                                  "measured interpolation replaces polynomial");
                            interpolated = true;
                        }
                    }
                }
        }
        check(changed, "measured curve changes requested plan");
        check(distinct, "counterfactual plans differ");
        auto low_precision = model;
        low_precision.source_max_bpw = 2.35;
        options = {};
        options.ram_gb = 0;
        options.quality_floor = .5;
        check(!planning::inventory("mi50-32:1", hw), "interpolation inventory");
        const auto sample = cut::solve(low_precision, hw, options, declining);
        check(sample.plan.meets_estimated_targets() && sample.plan.prediction->prune > 0,
              "memory-constrained prediction prunes");
        const auto& p = *sample.plan.prediction;
        interpolated |= std::abs(p.quality - .9 * (1 - p.prune / 3)) < 1e-12;
        check(interpolated, "exercise interpolated prediction");
        const cut::MeasuredQualityCurve narrow{"coverage", {{0, 1}, {5, 1}}};
        check(cut::solve(low_precision, hw, options, narrow).plan.error.code == status::ErrorCode::NoPlan,
              "valid but insufficient measured coverage refuses rather than extrapolating");
        check(speed_refusal, "exercise SpeedFloor refusal");
        cut::MeasuredQualityCurve invalid{"bad", {{0, 1}, {10, 1.1}}};
        check(cut::solve(model, hw, options, invalid).plan.error.code == status::ErrorCode::InvalidInput,
              "supplied invalid curve never falls back");
        const auto explanation = cut::solve(model, hw, {}, flat).explain();
        check(explanation.find("VJ-206 q(p)") != std::string::npos &&
                  explanation.find("quality-first") != std::string::npos &&
                  explanation.find("speed-first") != std::string::npos &&
                  explanation.find("not an executable placement") != std::string::npos,
              "counterfactual explanations");
        std::cout
            << "PASS: measured AutoCut fixtures, validation, interpolation, fallback, counterfactuals and refusals\n";
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << '\n';
        return 1;
    }
}
