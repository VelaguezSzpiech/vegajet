// SPDX-License-Identifier: AGPL-3.0-only
#pragma once
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <future>
#include <limits>
#include <map>
#include <numeric>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <vector>
#include "core/hy41_iq_grids.hpp"

namespace vegajet::hy41::reading {
using std::size_t;
inline void require(bool ok) {
    if (!ok) throw std::invalid_argument("invalid reading fixture or state");
}
using Vec = std::array<float, 8>;
using Matrix = std::array<Vec, 8>;
inline float dot(const Vec& a, const Vec& b) {
    return std::inner_product(a.begin(), a.end(), b.begin(), 0.f);
}
inline Vec project(const Matrix& w, const Vec& x) {
    Vec y{};
    for (size_t i = 0; i < y.size(); ++i) y[i] = dot(w[i], x);
    return y;
}
inline float sigmoid(float x) { return 1.f / (1.f + std::exp(-x)); }

// R01: 48 IQ4_NL blocks per 1536-element lookup. Offsets are relative to
// the start of the supplied table. Gather before reducing in lookup order.
using Packed = std::array<uint8_t, 48 * 18>;
using Embedding = std::array<float, 1536>;
inline void accumulate(Embedding& out, const Packed& row, float weight) {
    for (size_t i = 0; i < 48; ++i) {
        auto p = row.data() + 18 * i;
        int e = (p[1] >> 2) & 31;
        require(e != 31);
        int m = p[0] + 256 * (p[1] & 3);
        float scale = std::ldexp(float(e ? 1024 + m : m), e ? e - 25 : -24);
        if (p[1] & 128) scale = -scale;
        for (size_t j = 0; j < 32; ++j) {
            auto code = (p[2 + j % 16] >> (j >= 16 ? 4 : 0)) & 15;
            out[32 * i + j] += weight * (scale * iq::kvalues_iq4nl[code]);
        }
    }
}
struct Lookup { size_t id; float weight; };
enum class Fetch { direct, grouped, pipeline };
struct Gather { Embedding hidden{}; size_t reads = 0, batches = 0; };
inline Gather engram(std::span<const Packed> table, std::span<const Lookup> requests,
                     Fetch mode = Fetch::direct, size_t batch = 128) {
    require(batch && batch <= 512);
    Gather result;
    for (auto r : requests) require(r.id < table.size() && std::isfinite(r.weight));
    if (mode == Fetch::direct) {
        for (auto r : requests) {
            accumulate(result.hidden, table[r.id], r.weight);
            ++result.reads;
        }
        return result;
    }
    struct Stage { std::vector<Packed> rows; std::vector<size_t> scatter; };
    auto load = [&](size_t start) {
        auto part = requests.subspan(start, std::min(batch, requests.size() - start));
        Stage s;
        s.scatter.resize(part.size());
        std::vector<size_t> order(part.size());
        std::iota(order.begin(), order.end(), 0);
        // Ascending row offset also orders page starts, including straddlers.
        std::sort(order.begin(), order.end(), [&](auto i, auto j) { return part[i].id < part[j].id; });
        s.rows.reserve(part.size());
        size_t last = table.size();
        for (auto i : order) {
            if (part[i].id != last) s.rows.push_back(table[last = part[i].id]);
            s.scatter[i] = s.rows.size() - 1;
        }
        return s;
    };
    std::future<Stage> pending;
    for (size_t start = 0; start < requests.size(); start += batch) {
        auto s = pending.valid() ? pending.get() : load(start);
        if (mode == Fetch::pipeline && start + batch < requests.size())
            pending = std::async(std::launch::async, load, start + batch);
        ++result.batches;
        result.reads += s.rows.size();
        for (size_t i = 0; i < s.scatter.size(); ++i)
            accumulate(result.hidden, s.rows[s.scatter[i]], requests[start + i].weight);
    }
    return result;
}

// R02 / P10: one layer, input rows in prompt or slot order. Preserve router
// order even if the gather evaluates a different expert first.
struct Expert { Matrix gate, up, down; };
struct Route { size_t id; float weight; };
struct Input { Vec x; std::vector<Route> routes; };
struct Mixture { std::vector<Vec> hidden; size_t loads = 0; };
inline Vec expert(const Expert& w, const Vec& x) {
    Vec g = project(w.gate, x), u = project(w.up, x);
    for (size_t i = 0; i < g.size(); ++i) {
        float a = std::min(g[i], 10.f);
        g[i] = a * sigmoid(a) * std::clamp(u[i], -10.f, 10.f);
    }
    return project(w.down, g);
}
inline Mixture moe(std::span<const Expert> weights, std::span<const Input> rows,
                   bool grouped = false, size_t scratch = 512 * 16 * sizeof(Vec)) {
    require(rows.size() <= 512);
    Mixture result;
    result.hidden.resize(rows.size());
    struct Job { size_t row, offset; };
    std::map<size_t, std::vector<Job>> by_id;
    size_t count = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        require(rows[i].routes.size() <= 16);
        for (auto r : rows[i].routes) {
            require(r.id < weights.size() && std::isfinite(r.weight));
            if (grouped) by_id[r.id].push_back({i, count++});
        }
    }
    require(count * sizeof(Vec) <= scratch);
    std::vector<Vec> staged(count);
    for (auto& [id, jobs] : by_id) {
        const Expert tile = weights[id];
        ++result.loads;
        for (auto j : jobs) staged[j.offset] = expert(tile, rows[j.row].x);
    }
    size_t next = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
        for (auto r : rows[i].routes) {
            Vec v = grouped ? staged[next++] : expert(weights[r.id], rows[i].x);
            if (!grouped) ++result.loads;
            for (size_t j = 0; j < v.size(); ++j) result.hidden[i][j] += r.weight * v[j];
        }
    }
    return result;
}

// R05 / R06. IDs index one immutable physical snapshot, not slot-local offsets.
struct KV { Vec k, v; };
struct Query { Vec q; std::vector<size_t> ids; };
struct Softmax {
    float peak = -std::numeric_limits<float>::infinity(), mass = 0;
    Vec value{};
    void add(float score, const Vec& v, float weight = 1.f) {
        require(std::isfinite(score));
        float high = std::max(peak, score);
        float a = std::exp(peak - high), b = std::exp(score - high);
        for (size_t i = 0; i < v.size(); ++i) value[i] = value[i] * a + v[i] * b;
        mass = mass * a + weight * b;
        peak = high;
    }
    void visit(const Vec& q, const KV& row) { add(dot(q, row.k) / std::sqrt(8.f), row.v); }
    void merge(const Softmax& tail) {
        if (tail.mass) add(tail.peak, tail.value, tail.mass);
    }
    Vec finish() const {
        auto out = value;
        if (mass) for (auto& x : out) x /= mass;
        return out;
    }
};
struct Attention { std::vector<Vec> hidden; size_t reads = 0; };
inline Attention attend(std::span<const KV> data, std::span<const Query> queries,
                        size_t split_prefix = 0, bool coalesce = false) {
    require(queries.size() <= 32);
    for (const auto& q : queries) {
        require(split_prefix <= q.ids.size() && q.ids.size() <= 2048);
        for (size_t i = 0; i < q.ids.size(); ++i)
            require(q.ids[i] < data.size() && (i >= split_prefix || q.ids[i] == queries.front().ids[i]));
    }
    Attention result;
    std::vector<Softmax> shared(queries.size());
    for (size_t i = 0; i < split_prefix && !queries.empty(); ++i) {
        const auto row = data[queries.front().ids[i]];
        ++result.reads;
        for (size_t j = 0; j < queries.size(); ++j) shared[j].visit(queries[j].q, row);
    }
    std::unordered_map<size_t, KV> cache;
    if (coalesce && !queries.empty()) cache.reserve(queries.front().ids.size());
    for (size_t j = 0; j < queries.size(); ++j) {
        const auto& q = queries[j];
        Softmax tail;
        for (size_t i = split_prefix; i < q.ids.size(); ++i) {
            auto id = q.ids[i];
            if (coalesce) {
                auto [it, fresh] = cache.try_emplace(id, data[id]);
                result.reads += fresh;
                tail.visit(q.q, it->second);
            } else {
                ++result.reads;
                tail.visit(q.q, data[id]);
            }
        }
        if (split_prefix) shared[j].merge(tail);
        result.hidden.push_back((split_prefix ? shared[j] : tail).finish());
    }
    return result;
}

// R03 / R04: causal window with a batched K/V projection and a separate
// decode stream. No read can see later rows of its own tile.
struct Reader {
    Matrix embeddings, key, value, head;
    struct State {
        std::array<KV, 512> ring{};
        size_t pos = 0;
        Vec logits{};
        unsigned token() const { return unsigned(std::max_element(logits.begin(), logits.end()) - logits.begin()); }
    };
    void tile(State& s, std::span<const unsigned> tokens) const {
        require(!tokens.empty() && tokens.size() <= 128);
        std::array<KV, 128> kv;
        for (size_t i = 0; i < tokens.size(); ++i) {
            require(tokens[i] < embeddings.size());
            auto& x = embeddings[tokens[i]];
            kv[i] = {project(key, x), project(value, x)};
        }
        for (size_t i = 0; i < tokens.size(); ++i) {
            s.ring[s.pos++ % s.ring.size()] = kv[i];
            Softmax a;
            for (size_t j = s.pos - std::min(s.pos, s.ring.size()); j < s.pos; ++j)
                a.visit(embeddings[tokens[i]], s.ring[j % s.ring.size()]);
            s.logits = project(head, a.finish());
        }
    }
    struct Run {
        Vec first{};
        std::vector<unsigned> continuation, peer;
        size_t batches = 0, max_gap = 0;
    };
    Run run(std::span<const unsigned> prompt, size_t steps, bool include_last = false,
            size_t quantum = 0, size_t peer_steps = 0) const {
        require(!prompt.empty() && (!quantum || quantum == 128 || quantum == 256 || quantum == 512));
        State main, other;
        Run r;
        auto advance = [&](State& s, std::vector<unsigned>& stream) {
            stream.push_back(s.token());
            tile(s, std::span(stream).last(1));
        };
        size_t gap = 0, pos = 0, end = prompt.size() - !include_last;
        while (pos < prompt.size()) {
            size_t n = pos < end ? std::min(size_t(128), end - pos) : 1;
            tile(main, prompt.subspan(pos, n));
            ++r.batches;
            pos += n;
            gap += n;
            if (r.peer.size() < peer_steps && ((quantum && gap >= quantum) || pos == prompt.size())) {
                r.max_gap = std::max(r.max_gap, gap);
                advance(other, r.peer);
                gap = 0;
            }
        }
        r.first = main.logits;
        while (r.peer.size() < peer_steps) advance(other, r.peer);
        while (r.continuation.size() < steps) advance(main, r.continuation);
        return r;
    }
};
} // namespace vegajet::hy41::reading
