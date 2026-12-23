// SPDX-License-Identifier: AGPL-3.0-only
// EVICT adaptive verification length (arXiv:2605.00342, Eqs. 6-10) for the DS41 DSpark driver.
//
// For a chain draft of K tokens with draft acceptance probabilities p_0..p_{K-1}, the pre-verification
// expected accepted length is
//     E[accepted(K)] = 1 + sum_{i=0}^{K-1} prod_{j=0}^{i} p_j      (the +1 is the verifier's bonus token)
// and the throughput-optimal verify length is
//     K* = argmax_{K in 1..K_max} E[accepted(K)] / T_verify(K)
// where T_verify(K) is the calibrated cost of a verify pass with K drafts (M = K+1 rows) plus the draft time.
// High-confidence drafts keep a long chain, medium-confidence drafts settle mid-depth, and low-confidence
// drafts truncate to K=1. This is a pure function over metadata; the verifier remains lossless because greedy
// verification of a shorter prefix commits a prefix of the same stream.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

namespace vegajet::ds41evict {

inline constexpr const char* kEnv = "VJ_DS41_EVICT";

// Live 40-layer DS41 M=1..6 verify curve (ms), indexed by M = verify rows (1 = raw token, 6 = anchor + 5 drafts).
// The DSpark draft submission time is added once per cycle as T_verify(K) = draft_ms + curve_ms[K + 1].
inline constexpr std::array<double, 6> kDefaultLiveVerifyMs = {15.30, 27.00, 33.50, 39.00, 43.50, 47.36};
inline constexpr double kDefaultDraftMs = 6.88;

struct CostCurve {
    double draft_ms = kDefaultDraftMs;
    std::array<double, 6> verify_ms = kDefaultLiveVerifyMs;  // index M-1, M = 1..6

    double total_ms(uint32_t k) const {
        const uint32_t m = std::min<uint32_t>(6u, std::max<uint32_t>(1u, k + 1u));
        const double v = verify_ms[m - 1u];
        return (v > 0.0 ? v : 0.0) + (draft_ms > 0.0 ? draft_ms : 0.0);
    }
};

struct Config {
    bool enabled = false;      // VJ_DS41_EVICT, opt-in default OFF (0)
    uint32_t k_max = 5;        // VJ_DS41_EVICT_MAX_K (1..6); draft width cap
    CostCurve cost;
};

struct TableEntry {
    uint32_t k = 0;           // verified draft tokens (M = k + 1 rows)
    double expected = 0.0;    // E[accepted(k)] including the bonus token
    double t_ms = 0.0;        // T_verify(k)
    double rate = 0.0;        // expected / t_ms
};

struct Selection {
    bool ok = false;
    uint32_t k = 0;           // selected verify length K* (0 when no drafts are available)
    double expected = 0.0;
    double t_ms = 0.0;
    double rate = 0.0;
    std::vector<TableEntry> table;
};

inline bool env_truthy(const char* v) {
    if (!v || !*v) return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "yes") == 0;
}

inline double confidence_probability(double logit) {
    if (!std::isfinite(logit)) return 0.0;
    if (logit >= 0.0) return 1.0 / (1.0 + std::exp(-logit));
    const double e = std::exp(logit);
    return e / (1.0 + e);
}

inline double parse_double(const char* s, double dflt) {
    if (!s || !*s) return dflt;
    char* end = nullptr;
    const double v = std::strtod(s, &end);
    if (end == s) return dflt;
    while (*end == ' ' || *end == '\t' || *end == '\r' || *end == '\n') ++end;
    if (*end != '\0' || !std::isfinite(v) || v < 0.0) return dflt;
    return v;
}

inline Config config_from_env(const char* (*gv)(const char*) = nullptr, std::string* note = nullptr) {
    if (note) note->clear();
    const auto get = [gv](const char* name) -> const char* { return gv ? gv(name) : std::getenv(name); };
    Config c;
    c.enabled = env_truthy(get(kEnv));
    if (const char* v = get("VJ_DS41_EVICT_MAX_K")) {
        char* end = nullptr;
        const long n = std::strtol(v, &end, 10);
        if (end != v && *end == '\0' && n >= 1 && n <= 6) c.k_max = static_cast<uint32_t>(n);
        else if (note) *note = "VJ_DS41_EVICT_MAX_K ignored (use 1..6)";
    }
    if (const char* v = get("VJ_DS41_EVICT_DRAFT_MS")) {
        const double d = parse_double(v, c.cost.draft_ms);
        if (d > 0.0 && std::isfinite(d)) c.cost.draft_ms = d;
        else if (note) *note = "VJ_DS41_EVICT_DRAFT_MS ignored";
    }
    // Optional live endpoint recalibration: linear M=1..6 curve from measured M=1 and M=6 times.
    double m1 = c.cost.verify_ms.front(), m6 = c.cost.verify_ms.back();
    bool endpoints = false;
    if (const char* v = get("VJ_DS41_EVICT_M1_MS")) {
        const double x = parse_double(v, m1);
        if (x > 0.0) { m1 = x; endpoints = true; }
    }
    if (const char* v = get("VJ_DS41_EVICT_M6_MS")) {
        const double x = parse_double(v, m6);
        if (x > 0.0) { m6 = x; endpoints = true; }
    }
    if (endpoints) {
        for (uint32_t i = 0; i < 6u; ++i)
            c.cost.verify_ms[i] = m1 + (m6 - m1) * (static_cast<double>(i) / 5.0);
    }
    // Optional exact six-point M=1..6 table: "m1,m2,m3,m4,m5,m6".
    if (const char* v = get("VJ_DS41_EVICT_VERIFY_MS")) {
        std::array<double, 6> table{};
        uint32_t n = 0;
        const char* p = v;
        bool ok = true;
        while (*p && n < 6u) {
            char* end = nullptr;
            const double x = std::strtod(p, &end);
            if (end == p || !std::isfinite(x) || x < 0.0) { ok = false; break; }
            table[n++] = x;
            p = end;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p == ',') ++p;
            else if (*p) { ok = false; break; }
        }
        while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
        if (ok && n == 6u && *p == '\0') c.cost.verify_ms = table;
        else if (note) *note = "VJ_DS41_EVICT_VERIFY_MS ignored (need 6 comma-separated ms values)";
    }
    return c;
}

inline Selection choose(const float* probs, uint32_t n, uint32_t k_max, const CostCurve& cost) {
    Selection out;
    if (!probs || n == 0u) return out;
    const uint32_t km = std::min<uint32_t>(std::min<uint32_t>(n, k_max ? k_max : 5u), 6u);
    if (km == 0u) return out;
    out.table.reserve(km);
    double surv = 1.0;
    double expected = 1.0;  // verifier bonus / correction token
    for (uint32_t k = 1u; k <= km; ++k) {
        double p = static_cast<double>(probs[k - 1u]);
        if (!std::isfinite(p) || p < 0.0) p = 0.0;
        if (p > 1.0) p = 1.0;
        surv *= p;
        expected += surv;
        const double t = cost.total_ms(k);
        const double rate = t > 0.0 ? expected / t : 0.0;
        TableEntry e{k, expected, t, rate};
        out.table.push_back(e);
        if (!out.ok || rate > out.rate) {
            out.ok = true;
            out.k = k;
            out.expected = expected;
            out.t_ms = t;
            out.rate = rate;
        }
    }
    return out;
}

inline Selection choose_logits(const float* logits, uint32_t n, uint32_t k_max, const CostCurve& cost) {
    if (!logits || !n) return Selection{};
    std::vector<float> probs(std::min<uint32_t>(n, 6u));
    for (size_t i = 0; i < probs.size(); ++i)
        probs[i] = static_cast<float>(confidence_probability(logits[i]));
    return choose(probs.data(), static_cast<uint32_t>(probs.size()), k_max, cost);
}

}  // namespace vegajet::ds41evict
