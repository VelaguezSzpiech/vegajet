// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "core/sampler_stack.hpp"
#include "core/spec_sampled_verify.hpp"

namespace vegajet::spec_sampled {

// The packed confidence is not a categorical distribution. Reconstruct the
// actual Markov score in global ID space so history penalties address the
// right tokens, including after dynamic shortlist replacements.
class DsparkRow {
    std::vector<float> logits_;
public:
    explicit DsparkRow(size_t vocab) : logits_(vocab, -INFINITY) {}

    void add_shard(const std::vector<uint32_t>& ids, const std::vector<float>& base,
                   const std::vector<float>& bias) {
        if (ids.empty() || ids.size() != base.size() || ids.size() != bias.size())
            throw std::invalid_argument("invalid DSpark shortlist shard");
        for (size_t j = 0; j < ids.size(); ++j) {
            const auto id = ids[j];
            const float score = base[j] + bias[j];
            if (id >= logits_.size() || logits_[id] != -INFINITY || !std::isfinite(score))
                throw std::invalid_argument("invalid DSpark shortlist ID or score");
            logits_[id] = score;
        }
    }

    Law law(sampling::SamplerStack& prefix) const {
        return Law(prefix.probabilities(logits_.data(), logits_.size()));
    }
};
} // namespace vegajet::spec_sampled
