// SPDX-License-Identifier: AGPL-3.0-only
// R03 (X track): Bloomery-style final prompt token inside the prompt batch versus
// a separate final-token step.
//
// Baseline: prefill prompt tokens [0, N-1) in 128-row reader tiles, then run one
// separate step for the last prompt token and project its first logits.
// Candidate: include the final token in the last prompt tile and project its logits
// in the batch. Two variants are reported:
//   exact order       - same per-row hidden/logit accumulation order as separate step
//   reassociated      - batch kernel sums rank-128 outputs with an even/odd partial
//                       order (models a fused batched reduction); strict comparison
//                       detects bit drift and rejects it from the exact path.
// TTFT values come from an explicit tile/step cost model; no device times.
#pragma once
#include "common.hpp"
#include "confidence.hpp"
#include "trial_config.hpp"
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::hy41::trials {

struct R03TimingModel {
    uint32_t reader_tile_rows = 128;
    double prefill_tile_ms = 1.20;
    double separate_step_ms = 0.45;
    double in_batch_head_ms = 0.05;
};

struct R03Params {
    R03TimingModel timing;
    uint32_t continuation_steps = 24;
};

enum class R03Variant { ExactInBatch, ReassociatedInBatch };

struct R03Report {
    R03Variant variant = R03Variant::ExactInBatch;
    bool baseline_enabled = true;
    bool candidate_enabled = false;
    uint64_t prompt_tokens = 0;
    uint32_t prefill_tiles_baseline = 0, prefill_tiles_candidate = 0;
    uint32_t final_tile_rows = 0;
    std::vector<float> first_logits_baseline, first_logits_candidate;
    uint32_t first_token_baseline = UINT32_MAX, first_token_candidate = UINT32_MAX;
    bool first_logits_bit_equal = false;
    uint64_t logit_bit_diffs = 0;
    double logit_max_abs_diff = 0.0;
    bool finite = true;
    std::vector<uint32_t> continuation_baseline, continuation_candidate;
    uint32_t continuation_match_prefix = 0;
    bool whole_continuation_equal = false;
    int32_t first_divergence_step = -1;
    double ttft_baseline_ms = 0.0;
    double ttft_candidate_ms = 0.0;
    double ttft_saved_ms = 0.0;
    bool exact_path_ok = false;
    bool rejected_from_exact_path = false;
    std::string note;
};

// Deterministic transition used for greedy continuation in both paths. It mixes the
// previous 128-d vector with the predicted token in a fixed order; both baseline and
// candidate call this exact same function so continuation differences isolate the
// logits projection arithmetic.
inline void r03_next_low(const float* prev, uint32_t token, float* out) {
    for (uint32_t r = 0; r < kLcRank; ++r) {
        const float mix = std::sin(float((token + 1u) * (r + 3u)) * 0.001f) * 0.05f;
        out[r] = prev[r] * 0.98f + mix;
    }
}

// The final token's hidden projection stays exact in both variants (the numerical
// question is the batched vocabulary projection), so candidate and baseline compute
// the same low vector; reassociation is applied only in the candidate projection.
inline void r03_prompt_last_low(const std::vector<std::vector<float>>& lows, std::vector<float>& out) {
    if (lows.empty()) { out.clear(); return; }
    out = lows.back();
}

inline bool r03_project(const VocabHeadModel& head, const float* low, R03Variant v, std::vector<float>& logits) {
    logits.resize(head.vocab);
    if (v == R03Variant::ExactInBatch) head.project_one(low, logits.data());
    else rank128_logits_reassociated(head.base.data(), head.out_w.data(), head.vocab, low, logits.data());
    return true;
}

inline R03Report run_r03(const TrialFlags& flags, const VocabHeadModel& head,
                         const std::vector<std::vector<float>>& prompt_lows, const R03Params& params,
                         R03Variant variant) {
    R03Report rep;
    rep.variant = variant;
    rep.prompt_tokens = prompt_lows.size();
    rep.candidate_enabled = flags.r03;
    if (prompt_lows.empty()) { rep.finite = false; rep.note = "empty prompt"; return rep; }
    if (!prompt_lows.back().empty() && prompt_lows.back().size() != kLcRank) {
        rep.finite = false; rep.note = "prompt low rank must be 128"; return rep;
    }
    const uint32_t N = uint32_t(prompt_lows.size());
    const uint32_t T = params.timing.reader_tile_rows ? params.timing.reader_tile_rows : 128u;
    // Baseline prefill covers the first N-1 tokens; last token is a separate step.
    rep.prefill_tiles_baseline = ((N > 1 ? N - 1u : 0u) + T - 1u) / T;
    rep.prefill_tiles_candidate = (N + T - 1u) / T;
    rep.prefill_tiles_candidate = std::max(rep.prefill_tiles_candidate, rep.prefill_tiles_baseline);
    rep.final_tile_rows = ((N - 1u) % T) + 1u;

    std::vector<float> low;
    r03_prompt_last_low(prompt_lows, low);
    if (low.size() != kLcRank) { low.assign(kLcRank, 0.0f); }
    // Baseline first logits: exact projection of the last prompt token in separate step.
    rep.first_logits_baseline.resize(head.vocab);
    head.project_one(low.data(), rep.first_logits_baseline.data());
    rep.first_token_baseline = argmax_lowest(rep.first_logits_baseline.data(), head.vocab);

    if (flags.r03 && variant == R03Variant::ExactInBatch) {
        // Exact per-row loop; one batched call concept, same bits.
        rep.first_logits_candidate.resize(head.vocab);
        rank128_logits(head.base.data(), head.out_w.data(), head.vocab, low.data(), rep.first_logits_candidate.data());
    } else if (flags.r03 && variant == R03Variant::ReassociatedInBatch) {
        r03_project(head, low.data(), R03Variant::ReassociatedInBatch, rep.first_logits_candidate);
    } else {
        rep.first_logits_candidate = rep.first_logits_baseline;
    }
    rep.first_token_candidate = argmax_lowest(rep.first_logits_candidate.data(), head.vocab);
    rep.first_logits_bit_equal = true;
    for (uint32_t v = 0; v < head.vocab; ++v) {
        const float a = rep.first_logits_baseline[v], b = rep.first_logits_candidate[v];
        if (!std::isfinite(a) || !std::isfinite(b)) rep.finite = false;
        if (fbits(a) != fbits(b)) {
            rep.first_logits_bit_equal = false;
            ++rep.logit_bit_diffs;
        }
        rep.logit_max_abs_diff = std::max(rep.logit_max_abs_diff, std::fabs(double(a) - double(b)));
    }

    // Whole greedy continuation: each path feeds its own predicted token and uses its
    // own projection arithmetic. Candidate disabled follows baseline exactly.
    const uint32_t G = params.continuation_steps;
    rep.continuation_baseline.resize(G);
    rep.continuation_candidate.resize(G);
    std::vector<float> low_b = low, low_c = low;
    for (uint32_t g = 0; g < G; ++g) {
        std::vector<float> lb, lc;
        if (g == 0) { lb = rep.first_logits_baseline; lc = rep.first_logits_candidate; }
        else {
            lb.resize(head.vocab);
            head.project_one(low_b.data(), lb.data());
            if (flags.r03 && variant == R03Variant::ReassociatedInBatch) {
                lc.resize(head.vocab);
                rank128_logits_reassociated(head.base.data(), head.out_w.data(), head.vocab, low_c.data(), lc.data());
            } else {
                lc.resize(head.vocab);
                head.project_one(low_c.data(), lc.data());
            }
        }
        const uint32_t tb = argmax_lowest(lb.data(), head.vocab);
        const uint32_t tc = argmax_lowest(lc.data(), head.vocab);
        rep.continuation_baseline[g] = tb;
        rep.continuation_candidate[g] = tc;
        if (g + 1 < G) {
            std::vector<float> nb(kLcRank), nc(kLcRank);
            r03_next_low(low_b.data(), tb, nb.data());
            r03_next_low(low_c.data(), tc, nc.data());
            low_b.swap(nb); low_c.swap(nc);
        }
    }
    rep.continuation_match_prefix = 0;
    for (uint32_t g = 0; g < G; ++g) {
        if (rep.continuation_baseline[g] == rep.continuation_candidate[g]) ++rep.continuation_match_prefix;
        else break;
    }
    rep.whole_continuation_equal = rep.continuation_match_prefix == G;
    rep.first_divergence_step = rep.whole_continuation_equal ? -1 : int32_t(rep.continuation_match_prefix);

    // TTFT cost model (explicit, not a device measurement).
    const double base_prefill = double(rep.prefill_tiles_baseline) * params.timing.prefill_tile_ms;
    rep.ttft_baseline_ms = base_prefill + params.timing.separate_step_ms;
    if (flags.r03) {
        const double cand_prefill = double(rep.prefill_tiles_candidate) * params.timing.prefill_tile_ms;
        rep.ttft_candidate_ms = cand_prefill + params.timing.in_batch_head_ms;
    } else {
        rep.ttft_candidate_ms = rep.ttft_baseline_ms;
    }
    rep.ttft_saved_ms = rep.ttft_baseline_ms - rep.ttft_candidate_ms;
    rep.exact_path_ok = rep.first_logits_bit_equal && rep.finite && rep.whole_continuation_equal;
    rep.rejected_from_exact_path = flags.r03 && !rep.exact_path_ok;
    if (!rep.exact_path_ok && rep.first_logits_bit_equal && !rep.whole_continuation_equal)
        rep.note = "first logits equal but continuation diverged";
    else if (!rep.first_logits_bit_equal) rep.note = "batched target arithmetic changed first logits bits";
    return rep;
}

}  // namespace vegajet::hy41::trials
