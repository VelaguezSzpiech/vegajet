// SPDX-License-Identifier: AGPL-3.0-only
#include "planner/autocut.hpp"
#include "core/json_lite.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <limits>
#include <set>
#include <sstream>

namespace vegajet::planning {
status::Error validate_quality_curve(const cut::MeasuredQualityCurve& curve) {
    if (curve.points.size() < 2 || curve.points.front().p != 0)
        return {status::ErrorCode::InvalidInput, "Measured curve needs at least two points starting at p=0."};
    double previous_p = -1, previous_q = std::numeric_limits<double>::infinity();
    for (const auto& point : curve.points) {
        if (!std::isfinite(point.p) || point.p < 0 || point.p > 100 || point.p <= previous_p ||
            !std::isfinite(point.q) || point.q < 0 || point.q > previous_q)
            return {status::ErrorCode::InvalidInput,
                    "Measured curve requires finite p in [0,100], strictly increasing p and non-increasing q >= 0."};
        previous_p = point.p;
        previous_q = point.q;
    }
    return {};
}
std::optional<double> measured_retention(const cut::MeasuredQualityCurve& curve, double percent) {
    if (curve.points.empty() || !std::isfinite(percent) || percent < curve.points.front().p ||
        percent > curve.points.back().p)
        return std::nullopt;
    auto upper = std::lower_bound(curve.points.begin(), curve.points.end(), percent,
                                  [](const auto& point, double p) { return point.p < p; });
    if (upper == curve.points.begin() || upper->p == percent) return upper->q;
    const auto& lower = *(upper - 1);
    return lower.q + (upper->q - lower.q) * ((percent - lower.p) / (upper->p - lower.p));
}
} // namespace vegajet::planning

namespace vegajet::cut {
namespace {
status::Error invalid(const std::string& why) {
    return {status::ErrorCode::InvalidInput, "VJ-206 score: " + why};
}
bool text(const json::Value* value, const char* expected) {
    return value && value->is_string() && value->str == expected;
}
bool number(const json::Value* value) {
    return value && value->is_number() && std::isfinite(value->num);
}
// json_lite accepts leading-zero numbers; reject those before its structural parse.
// Skip strings (including escaped quotes) so provenance text is not interpreted.
bool strict_number_tokens(const std::string& bytes) {
    bool in_string = false;
    for (size_t i = 0; i < bytes.size(); ++i) {
        const char c = bytes[i];
        if (in_string) {
            if (c == '\\')
                ++i;
            else if (c == '"')
                in_string = false;
        } else if (c == '"') {
            in_string = true;
        } else if (c == '-' || (c >= '0' && c <= '9')) {
            if (c == '-') ++i;
            if (i + 1 < bytes.size() && bytes[i] == '0' && bytes[i + 1] >= '0' && bytes[i + 1] <= '9') return false;
            while (i + 1 < bytes.size() && std::string("0123456789.eE+-").find(bytes[i + 1]) != std::string::npos)
                ++i;
        }
    }
    return true;
}
bool unique_keys(const json::Value& value) {
    std::set<std::string> keys;
    for (const auto& entry : value.obj)
        if (!keys.insert(entry.first).second || !unique_keys(entry.second)) return false;
    for (const auto& entry : value.arr)
        if (!unique_keys(entry)) return false;
    return true;
}
void describe(std::ostream& out, const Plan& plan) {
    if (plan.error)
        out << "Refused: " << plan.error.message;
    else
        out << "Targets met in CPU cost estimate.";
    if (plan.prediction) {
        const auto& p = *plan.prediction;
        out << " " << p.quant << ", prune " << p.prune * 100 << "%, quality " << p.quality << ", speed " << p.speed
            << ", " << p.tok_s << " tok/s, " << p.offload << " GB in RAM.";
    }
}
} // namespace
status::Error read_score(const std::string& path, MeasuredQualityCurve& output) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) return invalid("cannot read file");
    const auto size = file.tellg();
    constexpr std::streamoff limit = 16 * 1024 * 1024;
    if (size < 0 || size > limit) return invalid("file exceeds 16 MiB input limit");
    std::string bytes(static_cast<size_t>(size), '\0');
    file.seekg(0);
    if (!file.read(bytes.data(), static_cast<std::streamsize>(bytes.size()))) return invalid("file read failed");
    json::Value root;
    if (!strict_number_tokens(bytes) || !json::parse(bytes, root) || !unique_keys(root))
        return invalid("malformed JSON or duplicate keys");
    if (!text(root.get("schema"), "vegajet.vjscore.v1")) return invalid("unsupported schema");
    const auto* model = root.get("model");
    const auto* id = model ? model->get("id") : nullptr;
    if (!id || !id->is_string() || id->str.empty()) return invalid("missing model.id");
    const auto* curve = root.get("quality_curve");
    if (!curve || !text(curve->get("metric"), "suite_score_ratio") || !text(curve->get("status"), "complete"))
        return invalid("requires a complete suite_score_ratio quality_curve");
    const auto* p_max = curve->get("p_max");
    if (!number(p_max) || p_max->num <= 0 || p_max->num > 100) return invalid("p_max outside (0,100]");
    const auto* fit = curve->get("fit");
    const auto* knots = fit ? fit->get("knots") : nullptr;
    if (!knots || !knots->is_array()) return invalid("missing fit.knots");
    MeasuredQualityCurve candidate;
    candidate.model_id = id->str;
    for (const auto& knot : knots->arr) {
        if (!knot.is_array() || knot.arr.size() != 2 || !number(&knot.arr[0]) || !number(&knot.arr[1]))
            return invalid("each fit knot must be a finite [p,q] pair");
        candidate.points.push_back({knot.arr[0].num, knot.arr[1].num});
    }
    if (auto error = planning::validate_quality_curve(candidate)) return error;
    if (candidate.points.back().p > p_max->num) return invalid("knot p exceeds p_max");
    const auto* points = curve->get("points");
    if (!points || !points->is_array()) return invalid("missing measurement points");
    // VJ-206 rounds point q_fit to six places, but leaves fitted knots unrounded.
    constexpr double fit_tolerance = 1e-6;
    size_t screens = 0, fulls = 0;
    double previous_p = -1;
    for (const auto& point : points->arr) {
        const auto* p = point.get("p");
        const auto* q = point.get("q");
        if (!number(p) || p->num < 0 || p->num > 100 || p->num > p_max->num || p->num < previous_p || !number(q) ||
            q->num < 0)
            return invalid("measurement requires ordered finite p in [0,p_max] and q >= 0");
        previous_p = p->num;
        if (text(point.get("mode"), "screen")) {
            if (screens >= candidate.points.size() || p->num != candidate.points[screens].p)
                return invalid("screen points must match fit knot locations");
            const auto* fitted = point.get("q_fit");
            if (fitted && (!number(fitted) || std::abs(fitted->num - candidate.points[screens].q) > fit_tolerance))
                return invalid("screen q_fit differs from fit knot");
            ++screens;
        } else if (text(point.get("mode"), "full")) {
            const auto retention = planning::measured_retention(candidate, p->num);
            if (!retention) return invalid("full point outside measured domain");
            const auto* fitted = point.get("q_fit");
            if (fitted && (!number(fitted) || std::abs(fitted->num - *retention) > fit_tolerance))
                return invalid("full q_fit differs from interpolated fit");
            ++fulls;
        } else
            return invalid("unknown point mode");
    }
    if (screens != 3 || screens != candidate.points.size() || fulls != 1)
        return invalid("complete curve needs three screen points and one full point");
    const auto* chosen = curve->get("chosen_p");
    if (!number(chosen) || chosen->num < 0 || chosen->num > candidate.points.back().p)
        return invalid("missing/out-of-domain chosen_p");
    output = std::move(candidate);
    return {};
}

SolveResult solve(const planning::ModelBudget& model, const HwProfile& hw, const planning::Options& options,
                  const std::optional<MeasuredQualityCurve>& measured) {
    SolveResult out;
    out.quality_source = measured ? QualitySource::Measured : QualitySource::Estimate;
    planning::AutoCutOptions policy;
    if (measured) policy.measured_quality = &*measured;
    out.plan = planning::solve_autocut(model, hw, options, policy);
    // Never launder invalid input by relaxing a floor for a counterfactual.
    if (out.plan.error.code == status::ErrorCode::InvalidInput) {
        out.quality_first.error = out.speed_first.error = out.plan.error;
        return out;
    }
    auto alternative = options;
    alternative.speed_floor = std::numeric_limits<double>::min();
    policy.goal = planning::SearchGoal::QualityFirst;
    out.quality_first = planning::solve_autocut(model, hw, alternative, policy);
    alternative = options;
    alternative.quality_floor = 0;
    policy.goal = planning::SearchGoal::SpeedFirst;
    policy.reference_quality_floor = options.quality_floor;
    out.speed_first = planning::solve_autocut(model, hw, alternative, policy);
    return out;
}
std::string SolveResult::explain() const {
    std::ostringstream out;
    out << "Quality retention source: " << (quality_source == QualitySource::Measured ? "measured" : "estimate")
        << (quality_source == QualitySource::Measured ? " (VJ-206 q(p), interpolated; quant baseline estimated). "
                                                      : " (placeholder polynomial). ");
    describe(out, plan);
    out << "\nquality-first counterfactual (speed floor waived): ";
    describe(out, quality_first);
    out << "\nspeed-first counterfactual (quality floor waived): ";
    describe(out, speed_first);
    out << "\nAdvisory only: speed/memory/quant quality estimated; model identity and KLD/task gates unverified; "
           "not an executable placement.";
    return out.str();
}
} // namespace vegajet::cut
