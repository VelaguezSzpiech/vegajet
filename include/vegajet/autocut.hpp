// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "vegajet/planner.hpp"
#include "vegajet/offload.hpp"
namespace vegajet::cut {
// Existing estimate-only entry point and all existing layouts/signatures stay unchanged.
inline Plan estimate(const planning::ModelBudget& model, const HwProfile& hw, const planning::Options& options = {}) {
    return planning::solve(model, hw, options);
}

// Rev 3 PROPOSAL (owner review pending): VJ-206 suite_score_ratio retention q(p).
// p is percent of routed experts removed [0,100], NOT Prediction::prune's ratio.
// At least two finite points, strictly increasing p starting at 0, q >= 0 and
// non-increasing. Sparse points are linearly interpolated; never extrapolated.
struct QualityPoint {
    double p = 0, q = 1;
};
struct MeasuredQualityCurve {
    std::string model_id; // provenance, not a verified model/content identity
    std::vector<QualityPoint> points;
};
enum class QualitySource { Estimate, Measured };
struct SolveResult {
    Plan plan;
    QualitySource quality_source = QualitySource::Estimate;
    // Advisory counterfactuals only: quality-first waives the speed floor;
    // speed-first waives the quality floor. Neither authorizes execution.
    Plan quality_first, speed_first;
    std::string explain() const;
};

// Read vegajet.vjscore.v1 quality_curve.fit.knots from a complete VJ-206 file.
// Validate the screening/full measurement points as well as fitted monotonicity;
// raw noisy q may rise, but fitted q must not. Missing/partial curves, malformed
// values, duplicate/unordered p, p outside [0,100], unsupported schema/metric or
// non-monotone fits return InvalidInput. Read errors also return InvalidInput.
// Failure leaves output unchanged. Other VJ-206 metadata is not certified here.
status::Error read_score(const std::string& path, MeasuredQualityCurve& output);

// Additive facade: absent curve preserves the reference estimate algorithm.
// Supplied measured q(p) REPLACES the estimated pruning retention polynomial;
// quantization quality and all speed/memory costs remain estimates. Candidates
// outside measured coverage are excluded, never silently estimated. Invalid
// supplied curves return InvalidInput, never fallback. NoPlan/SpeedFloor retain
// existing meanings. Plan::quality_measured remains false (quant baseline is
// estimated); quality_source identifies the retention source, not a serving gate.
// No file I/O in solve. No placement readiness, KLD/task gate or identity binding
// is implied; the execution consumer must validate these separately.
SolveResult solve(const planning::ModelBudget&, const HwProfile&, const planning::Options& = {},
                  const std::optional<MeasuredQualityCurve>& measured = std::nullopt);
} // namespace vegajet::cut
