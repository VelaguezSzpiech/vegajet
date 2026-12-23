// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include "core/presence_window.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace vegajet::sampling::certified_head {

struct Pair {
    float value = -INFINITY;
    uint32_t id = UINT32_MAX; // no eligible row

    void offer(float v, uint32_t i) {
        if (v > value || (v == value && i < id)) *this = {v, i};
    }
    bool identical(Pair p) const {
        return id == p.id && std::memcmp(&value, &p.value, sizeof(float)) == 0;
    }
};

struct Shard {
    uint32_t row0, rows;
    std::vector<Pair> maxima;

    // Scalar HeadArgs::part is SoA, NOT Pair[]; IDs already include row0.
    static Shard scalar(uint32_t row0, uint32_t rows, const void* part, size_t bytes) {
        static_assert(sizeof(float) == 4);
        const uint32_t groups = rows ? std::min(360u, 1u + (rows - 1u) / 8u) : 0u;
        if (!groups || !part || bytes != 8u * groups) throw std::invalid_argument("bad head scratch");
        Shard s{row0, rows, std::vector<Pair>(groups)};
        const auto* src = static_cast<const unsigned char*>(part);
        for (uint32_t g = 0; g < groups; ++g) {
            std::memcpy(&s.maxima[g].value, src + 4u * g, 4);
            std::memcpy(&s.maxima[g].id, src + 4u * (groups + g), 4);
        }
        return s;
    }
};

// Optional adapter for *unchanged* vj_ds41_head_rescore, M=1. It only
// exposes 32 WG maxima, not 256 scores. Put one valid global ID in each
// group of eight candidates. Launch rank-locally (tp_n=1, me=0), with
// private scratch and neither output bound. launch(cand) must return the
// completed 256-byte part, not out_pairs. This is a parity path, not a
// one-launch implementation; a score-writing kernel can bypass it.
using StockCandidates = std::array<uint32_t, 256 * 2>;
using StockPart = std::array<uint32_t, 32 * 2>;
template<class Launch>
std::vector<float> stock_rescore(const Shard& s, const std::vector<uint32_t>& local, Launch&& launch) {
    std::vector<float> scores(local.size());
    for (size_t base = 0; base < local.size(); base += 32) {
        StockCandidates cand{};
        for (size_t j = 0; j < 256; ++j) cand[2 * j + 1] = UINT32_MAX;
        const size_t count = std::min<size_t>(32, local.size() - base);
        for (size_t g = 0; g < count; ++g) {
            const uint32_t i = local[base + g];
            if (i >= s.rows || i >= UINT32_MAX - s.row0) throw std::invalid_argument("bad head candidate");
            cand[16 * g + 1] = s.row0 + i;
        }
        const StockPart part = launch(std::as_const(cand));
        for (size_t g = 0; g < count; ++g) {
            if (part[32 + g] != cand[16 * g + 1]) throw std::runtime_error("rescore ID mismatch");
            std::memcpy(&scores[base + g], &part[g], 4);
        }
    }
    return scores;
}

struct Rules {
    float presence = 0, frequency = 0;
    std::unordered_map<uint32_t, float> logit_bias;
    std::unordered_set<uint32_t> banned;
};

namespace detail {
// Preserve FP32 operation order, including on FMA-capable hosts. Skip zero
// adjustments so a raw -0.0 stays -0.0. Requires ordinary IEEE arithmetic.
inline float cost(float frequency, uint32_t n) {
    if (!frequency || !n) return 0;
    const volatile float rounded = frequency * float(n);
    return rounded;
}
inline float adjust(float v, float presence, float frequency_cost, float bias) {
    if (presence) v -= presence;
    if (frequency_cost) v -= frequency_cost;
    if (bias) v += bias;
    return v;
}

// Component-wise extrema give safe bounds even when effects overlap.
// In real arithmetic: hot iff group >= anchor - (max_penalty + max_boost).
// Compare the two monotone FP32 envelopes instead: subtracting a rounded
// tau directly can miss a lower-ID tie (e.g. tiny negative + 1 rounds to 1).
struct Bounds {
    float p, f, lo = 0, hi = 0;
    Bounds(const Rules& r, const PresenceWindow& history) : p(r.presence), f(0) {
        uint32_t max_count = 0;
        if (r.frequency) for (auto entry : history.counts()) max_count = std::max(max_count, entry.second);
        f = cost(r.frequency, max_count);
        if (!std::isfinite(p) || !std::isfinite(r.frequency) || !std::isfinite(f))
            throw std::invalid_argument("invalid head penalty");
        for (auto entry : r.logit_bias) {
            if (!std::isfinite(entry.second)) throw std::invalid_argument("invalid head bias");
            lo = std::min(lo, entry.second);
            hi = std::max(hi, entry.second);
        }
    }
    float lower(float v) const { return adjust(v, std::max(p, 0.f), std::max(f, 0.f), lo); }
    float upper(float v) const { return adjust(v, std::min(p, 0.f), std::min(f, 0.f), hi); }
    double tau() const { return std::abs(double(p)) + std::abs(double(f)) + double(hi) - lo; }
};
} // namespace detail

struct Result {
    Pair winner;
    uint32_t groups = 0, hot = 0, rows = 0;
    double tau = 0;
};

// One immutable row and one history snapshot (normally PresenceWindow(kPresenceWindow)).
// evaluate(rank, local_rows) -> vector<float> in list order, once per nonempty
// rank. Must reproduce the SAME head arithmetic and inputs, not an approximate
// shortlist. Throw on invalid/inconsistent inputs; never commit history here.
template<class Evaluate>
Result rescan(Pair raw, const std::vector<Shard>& shards, const PresenceWindow& history,
              const Rules& rules, Evaluate&& evaluate) {
    const detail::Bounds bounds(rules, history);
    Result result;
    result.tau = bounds.tau();
    Pair global, anchor;
    uint64_t covered = 0;
    for (const auto& s : shards) {
        if (covered != s.row0 || covered + s.rows > INT32_MAX || s.maxima.empty() ||
            s.maxima.size() > 360 || s.maxima.size() > (s.rows + 7u) / 8u)
            throw std::invalid_argument("bad head partition");
        covered += s.rows;
        for (uint32_t g = 0; g < s.maxima.size(); ++g) {
            const Pair m = s.maxima[g];
            const uint32_t local = m.id - s.row0;
            if (!std::isfinite(m.value) || local >= s.rows || (local / 8) % s.maxima.size() != g)
                throw std::invalid_argument("invalid head partial");
            global.offer(m.value, m.id);
            if (!rules.banned.count(m.id)) anchor.offer(m.value, m.id);
            ++result.groups;
        }
    }
    if (!covered || !global.identical(raw)) throw std::invalid_argument("head winner mismatch");

    // Normally anchor == raw. A ban is NOT a finite penalty: re-anchor on
    // the best eligible partial. If none exists lower(-inf) admits all WGs.
    // A cold WG cannot tie even this known eligible row after adjustment.
    const float floor = bounds.lower(anchor.value);
    for (size_t rank = 0; rank < shards.size(); ++rank) {
        const Shard& s = shards[rank];
        const uint32_t nwg = static_cast<uint32_t>(s.maxima.size());
        std::vector<uint32_t> local;
        std::array<size_t, 360> ends{};
        for (uint32_t g = 0; g < nwg; ++g) {
            if (bounds.upper(s.maxima[g].value) < floor) continue;
            ++result.hot;
            // Eight half-waves, persistent grid, possibly truncated last stripe.
            for (uint32_t base = 8 * g; base < s.rows; base += 8 * nwg)
                for (uint32_t i = base; i < std::min(base + 8, s.rows); ++i) local.push_back(i);
            ends[g] = local.size();
        }
        if (local.empty()) continue;
        const auto scores = evaluate(rank, std::as_const(local));
        if (scores.size() != local.size()) throw std::runtime_error("incomplete head rescan");
        result.rows += static_cast<uint32_t>(local.size());
        size_t j = 0;
        for (uint32_t g = 0; g < nwg; ++g) {
            if (!ends[g]) continue;
            Pair check;
            while (j < ends[g]) {
                const uint32_t id = s.row0 + local[j];
                const float v = scores[j++];
                if (!std::isfinite(v)) throw std::runtime_error("nonfinite head rescore");
                check.offer(v, id);
                if (rules.banned.count(id)) continue;
                const auto it = history.counts().find(static_cast<int32_t>(id));
                const uint32_t n = it == history.counts().end() ? 0 : it->second;
                const auto b = rules.logit_bias.find(id);
                const float score = detail::adjust(v, n ? rules.presence : 0.f, detail::cost(rules.frequency, n),
                                                   b == rules.logit_bias.end() ? 0.f : b->second);
                if (!std::isfinite(score)) throw std::runtime_error("head adjustment overflow");
                result.winner.offer(score, id);
            }
            if (!check.identical(s.maxima[g])) throw std::runtime_error("rescored head partial mismatch");
        }
    }
    return result;
}

} // namespace vegajet::sampling::certified_head
