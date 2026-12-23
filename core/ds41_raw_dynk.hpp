// SPDX-License-Identifier: AGPL-3.0-only
// Rung 2a host policy: Raw M=1 dynamic-k routed-expert pruning (BOUNDED-QUALITY, opt-in).
//
//   VJ_DS41_RAW_DYNK_MIN=2..6     enables the route (unset = stock lossless route, byte-identical)
//   VJ_DS41_RAW_DYNK_THRESH=0..1  cumulative router-mass target (default 0.80)
//   VJ_DS41_RAW_DYNK_RENORM=0|1   rescale kept experts to the original mass (default 1)
//
// MIN=6 (or THRESH=1) selects the dynk objects with an identity policy: the token
// stream must then be bit-identical to the stock raw arm (the live parity gate).
// Any malformed value is a hard configuration error, never a silent fallback.
#pragma once
#include "ops/kernels/vj_ds41_fitq_dynk.hpp"

#include <cerrno>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <string>

namespace ds41dynk {
struct Config {
    bool enabled = false;
    fitq_dynk::Policy policy{fitq_dynk::slots, 1.f, 1u, fitq_dynk::abi_v1};
    std::string error; // non-empty: refuse to bind
};

inline Config parse(const char* kmin, const char* thresh, const char* renorm) {
    Config c;
    if (!kmin) {
        if (thresh || renorm) c.error = "VJ_DS41_RAW_DYNK_THRESH/RENORM require VJ_DS41_RAW_DYNK_MIN";
        return c;
    }
    char* end = nullptr;
    errno = 0;
    const unsigned long k = std::strtoul(kmin, &end, 10);
    if (!*kmin || *end || errno || k < 1 || k > fitq_dynk::slots) {
        c.error = std::string("VJ_DS41_RAW_DYNK_MIN must be an integer 1..6, got '") + kmin + "'";
        return c;
    }
    float t = 0.80f;
    if (thresh) {
        errno = 0;
        const float v = std::strtof(thresh, &end);
        if (!*thresh || *end || errno || !std::isfinite(v) || v < 0.f || v > 1.f) {
            c.error = std::string("VJ_DS41_RAW_DYNK_THRESH must be a number in [0,1], got '") + thresh + "'";
            return c;
        }
        t = v;
    }
    unsigned r = 1;
    if (renorm) {
        if (!std::strcmp(renorm, "0")) r = 0;
        else if (std::strcmp(renorm, "1")) {
            c.error = std::string("VJ_DS41_RAW_DYNK_RENORM must be 0 or 1, got '") + renorm + "'";
            return c;
        }
    }
    c.enabled = true;
    c.policy = {fitq_dynk::U(k), t, r, fitq_dynk::abi_v1};
    return c;
}

inline Config from_env() {
    return parse(std::getenv("VJ_DS41_RAW_DYNK_MIN"), std::getenv("VJ_DS41_RAW_DYNK_THRESH"),
                 std::getenv("VJ_DS41_RAW_DYNK_RENORM"));
}

// Binding, template build and replay must see one setting on every rank.
inline const Config& config() {
    static const Config c = from_env();
    return c;
}

inline std::string describe(const Config& c) {
    if (!c.enabled) return "off";
    return "kmin=" + std::to_string(c.policy.kmin) + " thresh=" + std::to_string(c.policy.thresh) +
           " renorm=" + std::to_string(c.policy.renorm) +
           (fitq_dynk::policy_identity(c.policy) ? " (identity: parity arm)" : " (BOUNDED-QUALITY)");
}
} // namespace ds41dynk
