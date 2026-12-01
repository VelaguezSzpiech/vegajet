// SPDX-License-Identifier: AGPL-3.0-only
// VJ-205 parity harness: every decision the rig jobs take about whether a
// real-model IR run agrees with its reference is made here, in CPU-only code,
// so a synthetic test can prove the same logic the GPU job uses.
#pragma once
#include <limits>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

namespace universal::parity {
// Masterplan VJ-205: logit cosine at least 0.9999 at every compared position.
constexpr double kCosineMin = 0.9999;
// Optional strict absolute bound (compare_case max_abs_limit). A 1e-4 bound would pass the CPU family fixtures
// (worst 8.3e-7), so this tolerance cannot explain away a lowering mistake; it is used for CPU-vs-CPU checks.
// Owner decision 2026-12-01: the GPU gate is the masterplan cosine; max_abs is reported, not gated, because the
// GPU VM keeps an FP16 KV cache (J5a's own GPU bound for the same VM is 1e-3).
constexpr double kAbsoluteTolerance = 1e-5;
constexpr double kNoAbsoluteLimit = std::numeric_limits<double>::infinity();

struct PositionComparison {
    double cosine = 0, max_abs = 0, mean_abs = 0;
    size_t worst = 0; // index of the largest absolute error
    bool finite = false;
    bool pass = false;
};
struct CaseResult {
    std::string family; // dense, moe (or any rig label)
    std::string layer;  // e.g. blk.0 (the compared trunk/routed layer)
    std::string source; // where the reference came from (CPU IR, fixture, ...)
    std::string target; // GPU engine
    uint32_t sequence = 0, vocab = 0;
    std::vector<PositionComparison> positions;
    double worst_cosine = 1, max_abs = 0, mean_abs = 0;
    bool pass = false;
    std::string reason; // first failure, empty on success
};
struct Report {
    std::string job;   // vj205_dense | vj205_moe
    std::string model; // path exactly as given on the command line
    // Model/quant identity is part of the evidence, so a report never carries
    // an unhashed claim: the digests are computed by this harness.
    std::string model_sha256, model_digest_tool, quant_sha256;
    std::string reference, target;
    double cosine_min = kCosineMin;
    double max_abs_limit = kNoAbsoluteLimit;  // infinity: max_abs reported, not gated (DEC-011)
    std::vector<CaseResult> cases;
    bool pass = false;
    std::string reason;
};

// Row-major [sequence, vocab] F32. Nonfinite values and a zero-norm row fail;
// cosine over an all-zero reference is undefined, so it is never reported as 1.
PositionComparison compare_position(const std::vector<float>& reference,
                                    const std::vector<float>& actual,
                                    uint32_t row, uint32_t vocab);
// Ties tolerance and cosine in one place. Every required position must pass; a
// minimum other than kCosineMin is only accepted by an explicit argument, and
// never looser than the masterplan value.
CaseResult compare_case(const std::string& family, const std::string& layer, const std::string& source,
                        const std::string& target, const std::vector<float>& reference,
                        const std::vector<float>& actual, uint32_t sequence, uint32_t vocab,
                        double cosine_min = kCosineMin, double max_abs_limit = kNoAbsoluteLimit);

bool evaluate(Report&, double cosine_min = kCosineMin);

std::string to_json(const Report&);

// Lowercase hex SHA-256 of a file, streamed in bounded chunks. Empty on error.
std::string sha256_file(const std::string& path);
// Preferred external hasher, for a reported independent digest: the rig image
// always ships sha256sum. Returns an empty string (and fills `how`) otherwise.
std::string external_sha256(const std::string& path, std::string& how);

// Writes the report next to nothing else: fail-closed on any write error, so a
// missing JSON artifact can never be mistaken for a passing run.
bool write_file(const std::string& path, const std::string& text);

// Minimal JSON string escaping for report fields; control characters are
// escaped, so a path can never break the document.
std::string json_string(const std::string&);
} // namespace universal::parity
