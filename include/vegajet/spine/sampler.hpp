// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <cstdint>
#include <random>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace vegajet::spine {
struct SamplerConfig {
    float temperature = 0.0f;
    float top_p = 1.0f;
    int top_k = 0;
    float min_p = 0.0f;
    float repeat_penalty = 1.0f;
    float frequency_penalty = 0.0f;
    float presence_penalty = 0.0f;
    std::uint64_t seed = 42;
    int repeat_last_n = 64; // -1: full history; 0: disabled
};

class Sampler {
public:
    explicit Sampler(SamplerConfig config = {});
    // History is oldest first. Negative infinity masks a token.
    int sample(std::span<const float> logits, std::span<const int> history = {});
private:
    struct Candidate { int id; double score; };
    SamplerConfig config_;
    std::mt19937_64 rng_;
    std::vector<Candidate> pool_;
    std::vector<int> recent_;
};

struct StopMatcher {
    explicit StopMatcher(std::vector<std::string> stops);
    // Returns only safe text. Discards the stop and all subsequent bytes.
    std::string push(std::string_view bytes);
    std::string finish();
    bool stopped() const noexcept { return stopped_; }
private:
    std::vector<std::string> stops_;
    std::string pending_;
    bool stopped_ = false;
};
} // namespace vegajet::spine
