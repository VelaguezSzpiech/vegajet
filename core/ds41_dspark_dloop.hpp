// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>

namespace vegajet::dsparkdloop {
constexpr uint32_t kWidth = 3;
constexpr uint32_t kWindow = 128;
constexpr uint32_t kKvBytes = 528;

inline bool env_on(const char* key) {
    const char* v = std::getenv(key);
    return v && std::strcmp(v, "1") == 0;
}

struct Config {
    uint32_t stages = 0;
    double logp_min = -0.35;
};

inline Config config(uint32_t verify_rows) {
    Config c;
    if (verify_rows < 5 || !env_on("VJ_DS41_DSPARK_DLOOP")) return c;
    c.stages = 2;
    if (const char* v = std::getenv("VJ_DS41_DLOOP_MAX_LOOPS")) {
        char* end = nullptr;
        errno = 0;
        const long n = std::strtol(v, &end, 10);
        if (end != v && !*end && !errno)
            c.stages = static_cast<uint32_t>(std::clamp(n, 0L, static_cast<long>(verify_rows - 1)));
    }
    if (const char* v = std::getenv("VJ_DS41_DLOOP_LOGP_MIN")) {
        char* end = nullptr;
        const double g = std::strtod(v, &end);
        if (end != v && !*end && std::isfinite(g)) c.logp_min = g;
    }
    return c;
}

inline bool gate(const double* logp, uint32_t n, double threshold) {
    if (n != kWidth) return false;
    double sum = 0;
    for (uint32_t j = 0; j < n; ++j) {
        if (!std::isfinite(logp[j]) || logp[j] > 0) return false;
        sum += logp[j];
    }
    return sum >= threshold;
}

// Stable online log-sum-exp across disjoint vocabulary stripes. Score addition
// is FP32, just like the actual DSpark argmax; normalization is host FP64.
struct LogProbability {
    double max = -std::numeric_limits<double>::infinity(), sum = 0;
    bool valid = true;
    void add(float base, float bias) {
        const double x = base + bias;
        if (!std::isfinite(x)) { valid = false; return; }
        if (x > max) {
            sum = sum * std::exp(max - x) + 1;
            max = x;
        } else sum += std::exp(x - max);
    }
    // The global winner has logit max; all tied winners give the same log p.
    double argmax_logp() const {
        return valid && sum > 0 ? -std::log(sum) : -std::numeric_limits<double>::infinity();
    }
};
}  // namespace vegajet::dsparkdloop
