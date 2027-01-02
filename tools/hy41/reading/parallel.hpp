// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include "reader.hpp"
#include <optional>
#include <tuple>

namespace vegajet::hy41::reading {
using Low = std::array<float, 128>;
struct CorrectionWeights {
    Matrix embeddings, base;
    struct Shard { Matrix gate_h, gate_e, up_h, up_e; std::array<Vec, 128> down; };
    std::array<Shard, 3> shards;
    std::array<Low, 8> out;
    Vec confidence_h;
    Low confidence_low;
    float bias;
    std::array<float, 7> scale;
};
struct Draft {
    unsigned bonus;
    float threshold;
    std::array<Vec, 7> hidden;
};
struct History {
    std::vector<unsigned> accepted;
    std::vector<float> confidence;
    std::vector<Vec> logits;
    float product = 1;
};
inline Vec rms(Vec x) {
    float f = 1.f / std::sqrt(dot(x, x) / x.size() + 1e-5f);
    for (auto& v : x) v *= f;
    return x;
}
inline Low correct(const CorrectionWeights& w, Vec hidden, unsigned prev, size_t step) {
    auto h = rms(hidden), e = rms(w.embeddings.at(prev));
    Low sum{};
    for (const auto& shard : w.shards) {
        Vec act{};
        for (size_t j = 0; j < act.size(); ++j) {
            float g = dot(shard.gate_h[j], h) + dot(shard.gate_e[j], e);
            float u = dot(shard.up_h[j], h) + dot(shard.up_e[j], e);
            act[j] = g * sigmoid(g) * u;
        }
        for (size_t k = 0; k < sum.size(); ++k) sum[k] += dot(shard.down[k], act);
    }
    for (float& x : sum) x *= w.scale.at(step);
    return sum;
}
inline float low_dot(const Low& w, const Low& x) {
    return std::inner_product(w.begin(), w.end(), x.begin(), 0.f);
}

// Slot-major control, deliberately independent of the wave builder, masking,
// batched projection and cache. Same dot primitives and rank arithmetic.
inline History serial(const CorrectionWeights& w, const Draft& d, size_t width) {
    require(width && width <= 7 && d.bonus < 8 && d.threshold >= 0 && d.threshold <= 1);
    History h;
    unsigned prev = d.bonus;
    for (size_t j = 0; j < width; ++j) {
        const auto& x = d.hidden[j];
        auto low = correct(w, x, prev, j);
        Vec scores{};
        unsigned best = 0;
        for (unsigned v = 0; v < scores.size(); ++v) {
            scores[v] = dot(w.base[v], x) + low_dot(w.out[v], low);
            require(std::isfinite(scores[v]));
            if (scores[v] > scores[best]) best = v;
        }
        h.logits.push_back(scores);
        float c = sigmoid(dot(w.confidence_h, x) + low_dot(w.confidence_low, low) + w.bias);
        require(std::isfinite(c));
        h.confidence.push_back(c);
        h.product *= c;
        if (h.product < d.threshold) break;
        h.accepted.push_back(best);
        prev = best;
    }
    return h;
}

// P07: graph entries refer to compact lane indices only. A capture binds
// generation and address separately. Validate ALL bindings before execution.
struct Binding {
    uint64_t generation = 0;
    const Draft* source = nullptr;
    bool operator==(const Binding&) const = default;
};
using Slots = std::array<Binding, 8>;
using Histories = std::array<History, 8>;
class Dispatcher {
    struct Wave { size_t step; std::vector<size_t> lanes; };
    using Program = std::vector<Wave>;
    using Shape = std::tuple<size_t, size_t, bool>;
    std::map<Shape, Program> cache;
    static Program build(size_t active, size_t width, bool batch) {
        Program p;
        if (batch) {
            for (size_t j = 0; j < width; ++j) {
                p.push_back({j, {}});
                for (size_t i = 0; i < active; ++i) p.back().lanes.push_back(i);
            }
        } else {
            for (size_t i = 0; i < active; ++i)
                for (size_t j = 0; j < width; ++j) p.push_back({j, {i}});
        }
        return p;
    }
public:
    size_t hits = 0, misses = 0, launches = 0, projections = 0;
    size_t program_bytes() const {
        size_t bytes = 0;
        for (const auto& entry : cache) {
            bytes += entry.second.capacity() * sizeof(Wave);
            for (const auto& wave : entry.second) bytes += wave.lanes.capacity() * sizeof(size_t);
        }
        return bytes;
    }
    Histories run(const CorrectionWeights& w, const Slots& capture, const Slots& live,
                  size_t width, bool batch = false, bool replay = false) {
        require(capture == live && width && width <= 7);
        std::vector<size_t> ids;
        for (size_t i = 0; i < live.size(); ++i) {
            auto b = live[i];
            if (!b.source) continue;
            require(b.generation && b.source->bonus < 8 && b.source->threshold >= 0 && b.source->threshold <= 1);
            ids.push_back(i);
        }
        require(!ids.empty());
        Shape key{ids.size(), width, batch};
        Program transient;
        const Program* plan;
        if (replay) {
            auto it = cache.find(key);
            if (it == cache.end()) {
                ++misses;
                it = cache.emplace(key, build(ids.size(), width, batch)).first;
            } else ++hits;
            plan = &it->second;
        } else {
            transient = build(ids.size(), width, batch);
            plan = &transient;
        }
        Histories result;
        for (const auto& wave : *plan) {
            struct Work { size_t id; Low low; Vec logits; };
            std::vector<Work> work;
            size_t j = wave.step;
            for (auto lane : wave.lanes) {
                auto i = ids[lane];
                const auto& d = *live[i].source;
                auto& state = result[i];
                if (state.accepted.size() != j) continue;
                unsigned prev = j ? state.accepted.back() : d.bonus;
                work.push_back({i, correct(w, d.hidden[j], prev, j), project(w.base, d.hidden[j])});
            }
            if (work.empty()) continue;
            ++launches;
            projections += work.size();
            // P06: traverse each vocabulary row once for all survivors.
            for (size_t v = 0; v < w.out.size(); ++v) {
                const Low row = w.out[v];
                for (auto& item : work) item.logits[v] += low_dot(row, item.low);
            }
            for (auto& item : work) {
                auto& state = result[item.id];
                const auto& d = *live[item.id].source;
                for (float x : item.logits) require(std::isfinite(x));
                auto winner = std::max_element(item.logits.begin(), item.logits.end());
                float c = sigmoid(dot(w.confidence_h, d.hidden[j]) + low_dot(w.confidence_low, item.low) + w.bias);
                require(std::isfinite(c));
                state.logits.push_back(item.logits);
                state.confidence.push_back(c);
                state.product *= c;
                if (state.product >= d.threshold) state.accepted.push_back(unsigned(winner - item.logits.begin()));
            }
        }
        return result;
    }
};

// P08: width includes the anchor; predictions for width k reflect the
// probability that all k-1 previous proposals survive, not raw token scores.
struct Curve {
    std::array<double, 8> survival, ms;
};
enum class Policy { equal, raw, adaptive };
struct Allocation {
    std::vector<size_t> width;
    double expected = 0, ms = 0;
};
inline Allocation allocate(std::span<const Curve> slots, size_t budget, Policy policy = Policy::equal) {
    require(!slots.empty() && slots.size() <= 8 && budget >= slots.size() && budget <= 32);
    Allocation a{std::vector<size_t>(slots.size(), 1)};
    for (size_t i = 0; i < slots.size(); ++i) {
        const auto& s = slots[i];
        require(s.survival[0] == 1);
        for (size_t j = 0; j < 8; ++j) {
            require(std::isfinite(s.ms[j]) && s.ms[j] > 0 && s.survival[j] >= 0 &&
                    (!j || s.survival[j] <= s.survival[j - 1]));
        }
        a.expected += 1;
        a.ms += s.ms[0];
    }
    if (policy == Policy::raw) return a;
    for (size_t n = slots.size(); n < budget; ++n) {
        size_t best = slots.size();
        double score = a.expected / a.ms;
        for (size_t i = 0; i < slots.size(); ++i) {
            size_t j = a.width[i];
            if (j == 8) continue;
            if (policy == Policy::equal) {
                if (best == slots.size() || j < a.width[best]) best = i;
            } else {
                double rate = (a.expected + slots[i].survival[j]) / (a.ms + slots[i].ms[j]);
                if (rate > score) { best = i; score = rate; }
            }
        }
        if (best == slots.size()) break;
        size_t j = a.width[best]++;
        a.expected += slots[best].survival[j];
        a.ms += slots[best].ms[j];
    }
    return a;
}

// P09: prefix matches are scoped to one authorized tenant. Oldest overdue
// request takes precedence; equal arrivals use enqueue order.
struct Request {
    uint64_t tenant, arrival;
    std::vector<unsigned> prompt;
};
inline size_t common(const Request& r, const Request& resident) {
    if (r.tenant != resident.tenant) return 0;
    auto pair = std::mismatch(r.prompt.begin(), r.prompt.end(), resident.prompt.begin(), resident.prompt.end());
    return size_t(pair.first - r.prompt.begin());
}
inline size_t choose(std::span<const Request> queue, const Request& resident,
                     uint64_t now, std::optional<uint64_t> age = {}) {
    require(!queue.empty());
    size_t best = 0, longest = 0;
    bool forced = false;
    for (size_t i = 0; i < queue.size(); ++i) {
        const auto& r = queue[i];
        require(r.arrival <= now);
        bool late = !age || now - r.arrival >= *age;
        size_t match = late ? 0 : common(r, resident);
        if ((late && !forced) || (late == forced && (match > longest ||
            (match == longest && r.arrival < queue[best].arrival)))) {
            best = i;
            longest = match;
            forced = late;
        }
    }
    return best;
}
} // namespace vegajet::hy41::reading
