// SPDX-License-Identifier: AGPL-3.0-only
#include "vegajet/spine/sampler.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace vegajet::spine {
Sampler::Sampler(SamplerConfig c) : config_(c), rng_(c.seed) {
    if (!std::isfinite(c.temperature) || !(c.top_p >= 0 && c.top_p <= 1) ||
        !(c.min_p >= 0 && c.min_p <= 1) || c.top_k < 0 || c.repeat_last_n < -1 ||
        !std::isfinite(c.repeat_penalty) || c.repeat_penalty <= 0 ||
        !std::isfinite(c.frequency_penalty) || !std::isfinite(c.presence_penalty))
        throw std::invalid_argument("invalid sampler config");
}

int Sampler::sample(std::span<const float> logits, std::span<const int> history) {
    if (logits.empty() || logits.size() > std::numeric_limits<int>::max())
        throw std::invalid_argument("invalid vocabulary size");
    const auto& c = config_;
    const bool penalize = c.repeat_last_n && !history.empty() &&
        (c.repeat_penalty != 1 || c.frequency_penalty != 0 || c.presence_penalty != 0);
    if (!penalize && c.temperature <= 0) {
        const auto best = std::max_element(logits.begin(), logits.end());
        if (!std::isfinite(*best)) throw std::domain_error("no finite maximum");
        return static_cast<int>(best - logits.begin());
    }
    recent_.clear();
    if (penalize) {
        if (c.repeat_last_n >= 0 && history.size() > static_cast<size_t>(c.repeat_last_n))
            history = history.last(c.repeat_last_n);
        for (int id : history)
            if (id >= 0 && static_cast<size_t>(id) < logits.size()) recent_.push_back(id);
        std::sort(recent_.begin(), recent_.end());
    }
    auto cursor = recent_.begin();
    Candidate best{-1, -std::numeric_limits<double>::infinity()};
    pool_.clear();
    if (c.temperature > 0) pool_.reserve(logits.size());
    for (int id = 0; id < static_cast<int>(logits.size()); ++id) {
        double score = logits[id];
        auto first = cursor;
        while (cursor != recent_.end() && *cursor == id) ++cursor;
        if (score == -std::numeric_limits<double>::infinity()) continue;
        if (!std::isfinite(score)) throw std::domain_error("invalid logit");
        if (first != cursor) {
            score = score < 0 ? score * c.repeat_penalty : score / c.repeat_penalty;
            score -= c.presence_penalty + double(cursor - first) * c.frequency_penalty;
        }
        if (score > best.score) best = {id, score};
        if (c.temperature > 0) pool_.push_back({id, score});
    }
    if (best.id < 0) throw std::domain_error("all tokens masked");
    if (c.temperature <= 0 || c.top_k == 1 || c.top_p == 0) return best.id;
    auto higher = [](Candidate a, Candidate b) {
        return a.score == b.score ? a.id < b.id : a.score > b.score;
    };
    if (c.top_k && static_cast<size_t>(c.top_k) < pool_.size()) {
        std::nth_element(pool_.begin(), pool_.begin() + c.top_k, pool_.end(), higher);
        pool_.resize(c.top_k);
    }
    // Max-shifted softmax has peak weight 1, so min_p needs no normalization.
    for (auto& item : pool_) item.score = std::exp((item.score - best.score) / c.temperature);
    std::erase_if(pool_, [&](Candidate x) { return x.score == 0 || x.score < c.min_p; });
    if (c.top_p < 1 || c.top_k) std::sort(pool_.begin(), pool_.end(), higher);
    double sum = 0;
    for (auto item : pool_) sum += item.score;
    if (c.top_p < 1) {
        const double target = sum * c.top_p;
        sum = 0;
        size_t n = 0;
        do { sum += pool_[n++].score; } while (sum < target && n < pool_.size());
        pool_.resize(n);
    }
    const double draw = (rng_() >> 11) * 0x1.0p-53 * sum;
    double cumulative = 0;
    for (auto item : pool_) {
        cumulative += item.score;
        if (draw < cumulative) return item.id;
    }
    return pool_.back().id;
}

StopMatcher::StopMatcher(std::vector<std::string> stops) : stops_(std::move(stops)) {
    for (const auto& stop : stops_)
        if (stop.empty()) throw std::invalid_argument("empty stop");
}

std::string StopMatcher::push(std::string_view bytes) {
    if (stopped_) return {};
    pending_.append(bytes);
    size_t safe = pending_.size();
    for (const auto& stop : stops_) {
        const auto pos = pending_.find(stop);
        if (pos != std::string::npos) {
            if (!stopped_ || pos < safe) safe = pos;
            stopped_ = true;
        } else if (!stopped_) {
            for (size_t n = std::min(stop.size() - 1, pending_.size()); n; --n) {
                if (pending_.ends_with(std::string_view(stop).substr(0, n))) {
                    safe = std::min(safe, pending_.size() - n);
                    break;
                }
            }
        }
    }
    if (!stopped_) {
        // Withhold an incomplete final UTF-8 scalar, even without stop strings.
        size_t i = safe;
        while (i && (pending_[i-1] & 0xc0) == 0x80) --i;
        if (i) {
            const unsigned char lead = pending_[i-1];
            const size_t width = lead >= 0xf0 ? 4 : lead >= 0xe0 ? 3 : lead >= 0xc0 ? 2 : 1;
            if (safe - i + 1 < width) safe = i - 1;
        }
    }
    auto out = pending_.substr(0, safe);
    pending_.erase(0, stopped_ ? std::string::npos : safe);
    return out;
}
std::string StopMatcher::finish() { return std::exchange(pending_, {}); }
} // namespace vegajet::spine
