// SPDX-License-Identifier: AGPL-3.0-only
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

namespace vegajet::spec_sampled {

// Dense token-id order. Supply nonnegative masses, NOT logits. For an already
// filtered sampler law leave top_p=1 (zero outside its own retained support).
class Law {
    std::vector<double> mass_;
    int32_t mode_;
public:
    explicit Law(std::vector<double> w, double top_p = 1) : mass_(std::move(w)) {
        if (mass_.empty() || mass_.size() > INT32_MAX || !(top_p > 0 && top_p <= 1))
            throw std::invalid_argument("invalid vocabulary or top_p");
        double sum = 0;
        for (double v : mass_) {
            if (!(v >= 0)) throw std::invalid_argument("invalid mass");
            sum += v;
        }
        if (!(sum > 0 && std::isfinite(sum))) throw std::invalid_argument("invalid total mass");
        mode_ = int32_t(std::max_element(mass_.begin(), mass_.end()) - mass_.begin());
        if (top_p < 1) {
            std::vector<int32_t> ids(mass_.size());
            std::iota(ids.begin(), ids.end(), 0);
            std::sort(ids.begin(), ids.end(), [&](int32_t a, int32_t b) {
                return mass_[a] == mass_[b] ? a < b : mass_[a] > mass_[b];
            });
            const double cutoff = top_p * sum;
            sum = 0;
            for (auto i : ids) {
                if (sum > 0 && sum >= cutoff) mass_[i] = 0;
                else sum += mass_[i];
            }
        }
        for (double& v : mass_) v /= sum;
    }
    int32_t size() const { return int32_t(mass_.size()); }
    int32_t mode() const { return mode_; }
    double operator[](int32_t i) const { return mass_[i]; }
};

struct Stats {
    uint64_t checked = 0, accepted = 0, agreements = 0, residual_draws = 0;
    long double overlap_sum = 0;
    double mean_accept() const { return checked ? double(accepted) / checked : 0; }
    double empirical_1_minus_tv() const { return checked ? double(overlap_sum / checked) : 0; }
    double greedy_agreement() const { return checked ? double(agreements) / checked : 0; }
};

struct Stops {
    int32_t eos = -1;
    const int32_t* ids = nullptr;
    std::size_t count = 0;
    bool operator()(int32_t x) const {
        if (x == eos) return true;
        for (std::size_t i = 0; i < count; ++i) if (ids[i] == x) return true;
        return false;
    }
};

struct Decision {
    int32_t token;
    bool accepted; // false for a correction or a bonus
    bool stop;     // terminal token, never inspect another row
};

class Verifier {
    uint64_t state_;
    double uniform() { // SplitMix64; fixed high-53-bit conversion to [0,1)
        uint64_t z = (state_ += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return double((z ^ (z >> 31)) >> 11) * 0x1p-53;
    }
    template<class Weight>
    int32_t choose(int32_t n, double total, Weight weight) {
        double u = uniform() * total;
        int32_t last = -1;
        for (int32_t i = 0; i < n; ++i) {
            const double w = weight(i);
            if (w <= 0) continue;
            last = i;
            if (u < w) return i;
            u -= w;
        }
        return last; // endpoint rounding; never return a zero-mass token
    }
public:
    explicit Verifier(uint64_t seed) : state_(seed) {}
    int32_t draw(const Law& law) {
        return choose(law.size(), 1, [&](int32_t i) { return law[i]; });
    }
    Decision bonus(const Law& p, Stops stops = {}) {
        const auto x = draw(p);
        return {x, false, stops(x)};
    }

    // x MUST have been drawn from q conditional on this exact prefix.
    // Without diagnostics accepted rows take O(1); no verification allocations.
    Decision verify(const Law& p, const Law& q, int32_t x, Stops stops = {}, Stats* stats = nullptr) {
        if (p.size() != q.size() || x < 0 || x >= q.size() || !q[x])
            throw std::invalid_argument("invalid draft token or law");
        const bool accept = p[x] >= q[x] || uniform() < p[x] / q[x];
        auto residual = [&](int32_t i) { return std::max(0.0, p[i] - q[i]); };
        double z = 0;
        if (!accept) {
            for (int32_t i = 0; i < p.size(); ++i) z += residual(i);
        }
        if (stats) {
            // Sum overlap directly: 1 - Z loses small shared tails.
            long double overlap = 0;
            for (int32_t i = 0; i < p.size(); ++i) overlap += std::min(p[i], q[i]);
            ++stats->checked;
            stats->agreements += p.mode() == q.mode();
            stats->overlap_sum += overlap;
        }
        if (accept) {
            if (stats) ++stats->accepted;
            return {x, true, stops(x)};
        }
        // Never epsilon-clip a small positive Z. For equal laws rejection
        // is impossible; zero here can only be a normalization roundoff.
        const auto y = z > 0 ? choose(p.size(), z, residual) : draw(p);
        if (stats && z > 0) ++stats->residual_draws;
        return {y, false, stops(y)};
    }
};
} // namespace vegajet::spec_sampled
