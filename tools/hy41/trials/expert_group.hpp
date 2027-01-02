// SPDX-License-Identifier: AGPL-3.0-only
// R02 and P10: grouped expert weight reads across prompt steps (R02) and shared
// expert reads across active slots (P10), compared with per-token / per-slot readers.
//
// Expert routing: scores descending, ties to the lower expert id. Selected experts
// are applied in ascending expert id order (the token's original accumulation order),
// so grouping/reusing loads never changes per-token reduction order or output bits.
// The scratch budget bounds resident expert weight bytes; groups that do not fit are
// split deterministically, and a single token with more experts than fit is streamed
// in chunks while preserving expert order. Read time is an explicit bandwidth/latency
// model, not a hardware measurement.
#pragma once
#include "common.hpp"
#include "trial_config.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::hy41::trials {

struct ExpertBank {
    uint32_t num_experts = 32;
    uint32_t in_dim = 4;
    uint32_t out_dim = 4;
    std::vector<float> w;  // [expert][out_dim][in_dim]

    uint64_t expert_bytes() const { return uint64_t(in_dim) * out_dim * sizeof(float); }
    const float* expert(uint32_t e) const { return w.data() + size_t(e) * out_dim * in_dim; }
    static ExpertBank synthetic(uint32_t experts, uint32_t in_dim, uint32_t out_dim, uint64_t seed) {
        ExpertBank b;
        b.num_experts = experts; b.in_dim = in_dim; b.out_dim = out_dim;
        b.w.resize(size_t(experts) * out_dim * in_dim);
        Rng rng(seed);
        for (float& x : b.w) x = rng.signed_f32();
        return b;
    }
};

struct RoutedToken {
    std::vector<float> x;
    std::vector<uint32_t> route_ids;     // routing order (as returned by router)
    std::vector<float> route_weights;
};

struct RoutedSelection {
    std::vector<uint32_t> route_order_ids;
    std::vector<uint32_t> apply_order_ids;
    std::vector<float> apply_weights;
};

// Top-k by score descending, ties to lower expert id. Returns both the routing order
// and the ascending-id application order.
inline RoutedSelection route_scores(const std::vector<float>& scores, uint32_t topk) {
    RoutedSelection r;
    const uint32_t n = uint32_t(scores.size());
    const uint32_t k = std::min(topk, n);
    std::vector<uint32_t> ids(n);
    for (uint32_t i = 0; i < n; ++i) ids[i] = i;
    std::vector<uint8_t> bad(n, 0);
    for (uint32_t i = 0; i < n; ++i) if (!std::isfinite(scores[i])) bad[i] = 1;
    std::sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) {
        if (bad[a] != bad[b]) return bad[a] < bad[b];  // reject nonfinite: push last
        if (scores[a] != scores[b]) return scores[a] > scores[b];
        return a < b;
    });
    ids.resize(k);
    r.route_order_ids = ids;
    std::vector<std::pair<uint32_t, float>> aw;
    for (uint32_t id : ids) aw.push_back({id, 1.0f / float(k ? k : 1)});
    std::sort(aw.begin(), aw.end(), [](auto& a, auto& b) { return a.first < b.first; });
    for (auto& p : aw) { r.apply_order_ids.push_back(p.first); r.apply_weights.push_back(p.second); }
    return r;
}

// Apply one token's experts in the specified (ascending) application order.
inline void apply_experts(const ExpertBank& bank, const float* x, const uint32_t* ids, const float* weights,
                          size_t k, float* out) {
    for (uint32_t d = 0; d < bank.out_dim; ++d) out[d] = 0.0f;
    for (size_t i = 0; i < k; ++i) {
        const uint32_t e = ids[i];
        const float* w = bank.expert(e);
        for (uint32_t d = 0; d < bank.out_dim; ++d) {
            float acc = 0.0f;
            for (uint32_t c = 0; c < bank.in_dim; ++c) acc += w[size_t(d) * bank.in_dim + c] * x[c];
            out[d] += weights[i] * acc;
        }
    }
}

struct ExpertReadModel {
    double bandwidth_bytes_per_ms = 8.0e6;  // 8 GB/s explicit model
    double latency_ms_per_load = 0.002;
    double modeled_ms(uint64_t bytes, uint64_t loads) const {
        return double(bytes) / bandwidth_bytes_per_ms + double(loads) * latency_ms_per_load;
    }
};

struct ExpertStats {
    std::string mode;
    bool valid = true;
    std::string err;
    uint64_t tokens = 0;
    uint64_t expert_loads = 0;      // number of expert weight loads
    uint64_t unique_experts = 0;    // distinct experts in the workload
    uint64_t bytes_loaded = 0;      // expert weight bytes read
    uint64_t reused_loads = 0;      // loads avoided by deduplication/grouping
    uint64_t scratch_peak_bytes = 0;
    uint64_t group_splits = 0;      // extra groups caused by scratch budget
    uint64_t chunked_tokens = 0;    // single tokens streamed in expert chunks
    double weight_bytes_per_token = 0.0;
    double modeled_read_ms = 0.0;
    double modeled_tokens_per_sec = 0.0;
};

inline std::vector<uint32_t> apply_order_of(const RoutedToken& t, std::vector<float>& weights_out) {
    std::vector<std::pair<uint32_t, float>> p;
    for (size_t i = 0; i < t.route_ids.size(); ++i) p.push_back({t.route_ids[i], i < t.route_weights.size() ? t.route_weights[i] : 0.0f});
    std::sort(p.begin(), p.end(), [](auto& a, auto& b) { return a.first < b.first; });
    std::vector<uint32_t> ids;
    weights_out.clear();
    for (auto& x : p) { ids.push_back(x.first); weights_out.push_back(x.second); }
    return ids;
}

inline uint64_t count_unique_experts(const std::vector<RoutedToken>& toks) {
    std::vector<uint8_t> seen(64, 0);
    uint64_t uniq = 0;
    for (const auto& t : toks) for (uint32_t id : t.route_ids) {
        if (id >= seen.size()) seen.resize(id + 1, 0);
        if (!seen[id]) { seen[id] = 1; ++uniq; }
    }
    return uniq;
}

// Current R02 reader: per token, load and apply each selected expert in order.
inline std::vector<std::vector<float>> run_r02_current(const ExpertBank& bank, const std::vector<RoutedToken>& tokens,
                                                       const ExpertReadModel& model, uint64_t scratch_budget,
                                                       ExpertStats& st) {
    st = {}; st.mode = "r02_current_reader";
    std::vector<std::vector<float>> out(tokens.size(), std::vector<float>(bank.out_dim, 0.0f));
    if (bank.expert_bytes() > scratch_budget) { st.valid = false; st.err = "expert weight exceeds scratch budget"; return out; }
    std::vector<uint8_t> seen(bank.num_experts, 0);
    for (size_t ti = 0; ti < tokens.size(); ++ti) {
        const auto& t = tokens[ti];
        if (t.x.size() != bank.in_dim) { st.valid = false; st.err = "token input dim"; return out; }
        std::vector<float> wts;
        auto ids = apply_order_of(t, wts);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] >= bank.num_experts) { st.valid = false; st.err = "expert id out of range"; return out; }
            if (!std::isfinite(wts[i])) { st.valid = false; st.err = "non-finite expert weight"; return out; }
            ++st.expert_loads;
            st.bytes_loaded += bank.expert_bytes();
            st.scratch_peak_bytes = std::max<uint64_t>(st.scratch_peak_bytes, bank.expert_bytes());
            if (!seen[ids[i]]) { seen[ids[i]] = 1; ++st.unique_experts; }
        }
        // Apply with weights in ascending apply order.
        for (uint32_t d = 0; d < bank.out_dim; ++d) out[ti][d] = 0.0f;
        for (size_t i = 0; i < ids.size(); ++i) {
            const uint32_t e = ids[i];
            const float* w = bank.expert(e);
            for (uint32_t d = 0; d < bank.out_dim; ++d) {
                float acc = 0.0f;
                for (uint32_t c = 0; c < bank.in_dim; ++c) acc += w[size_t(d) * bank.in_dim + c] * t.x[c];
                out[ti][d] += wts[i] * acc;
            }
        }
        ++st.tokens;
    }
    st.weight_bytes_per_token = st.tokens ? double(st.bytes_loaded) / double(st.tokens) : 0.0;
    st.modeled_read_ms = model.modeled_ms(st.bytes_loaded, st.expert_loads);
    st.modeled_tokens_per_sec = st.modeled_read_ms > 0 ? double(st.tokens) / (st.modeled_read_ms / 1000.0) : 0.0;
    return out;
}

inline std::vector<uint32_t> union_sorted(const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
    std::vector<uint32_t> u = a;
    u.insert(u.end(), b.begin(), b.end());
    std::sort(u.begin(), u.end());
    u.erase(std::unique(u.begin(), u.end()), u.end());
    return u;
}

// R02 grouped reader: greedily group prompt tokens so the union of selected experts
// fits scratch_budget, load each union expert once, and apply in original token order.
inline std::vector<std::vector<float>> run_r02_grouped(const ExpertBank& bank, const std::vector<RoutedToken>& tokens,
                                                       const ExpertReadModel& model, uint64_t scratch_budget,
                                                       ExpertStats& st) {
    st = {}; st.mode = "r02_grouped_reader";
    std::vector<std::vector<float>> out(tokens.size(), std::vector<float>(bank.out_dim, 0.0f));
    const uint64_t ebytes = bank.expert_bytes();
    if (ebytes > scratch_budget || ebytes == 0) { st.valid = false; st.err = "expert weight exceeds scratch budget"; return out; }
    const uint64_t max_experts_fit = scratch_budget / ebytes;
    std::vector<uint8_t> seen_global(bank.num_experts, 0);
    st.tokens = tokens.size();
    for (const auto& t : tokens) {
        if (t.x.size() != bank.in_dim) { st.valid = false; st.err = "token input dim"; return out; }
        for (float v : t.x) if (!std::isfinite(v)) { st.valid = false; st.err = "non-finite input"; return out; }
        if (t.route_ids.size() != t.route_weights.size()) { st.valid = false; st.err = "route/weight size"; return out; }
        for (size_t i = 0; i < t.route_ids.size(); ++i) {
            if (t.route_ids[i] >= bank.num_experts) { st.valid = false; st.err = "expert id out of range"; return out; }
            if (!std::isfinite(t.route_weights[i])) { st.valid = false; st.err = "non-finite expert weight"; return out; }
        }
    }

    auto apply_token_with_loaded = [&](size_t ti, const std::vector<uint32_t>& loaded_ids) {
        const auto& t = tokens[ti];
        std::vector<float> wts;
        auto ids = apply_order_of(t, wts);
        std::vector<float> acc(bank.out_dim, 0.0f);
        for (size_t i = 0; i < ids.size(); ++i) {
            if (!std::binary_search(loaded_ids.begin(), loaded_ids.end(), ids[i])) {
                st.valid = false; st.err = "internal: expert not loaded"; return;
            }
            const float* w = bank.expert(ids[i]);
            for (uint32_t d = 0; d < bank.out_dim; ++d) {
                float y = 0.0f;
                for (uint32_t c = 0; c < bank.in_dim; ++c) y += w[size_t(d) * bank.in_dim + c] * t.x[c];
                acc[d] += wts[i] * y;
            }
        }
        out[ti] = acc;
    };

    size_t i = 0;
    uint64_t reused_expected = 0;
    while (i < tokens.size()) {
        std::vector<uint32_t> ids_i;
        { std::vector<float> wts; ids_i = apply_order_of(tokens[i], wts); }
        for (uint32_t id : ids_i) if (id >= bank.num_experts) { st.valid = false; st.err = "expert id out of range"; return out; }
        // Single token larger than scratch: stream in expert chunks preserving order.
        if (ids_i.size() > max_experts_fit) {
            std::vector<float> wts;
            auto ids = apply_order_of(tokens[i], wts);
            std::vector<float> acc(bank.out_dim, 0.0f);
            for (size_t start = 0; start < ids.size(); start += size_t(max_experts_fit)) {
                const size_t end = std::min(ids.size(), start + size_t(max_experts_fit));
                std::vector<uint32_t> chunk(ids.begin() + long(start), ids.begin() + long(end));
                st.scratch_peak_bytes = std::max<uint64_t>(st.scratch_peak_bytes, uint64_t(chunk.size()) * ebytes);
                for (size_t ci = start; ci < end; ++ci) {
                    const uint32_t id = ids[ci];
                    ++st.expert_loads; st.bytes_loaded += ebytes;
                    if (!seen_global[id]) { seen_global[id] = 1; ++st.unique_experts; }
                    const float* w = bank.expert(id);
                    for (uint32_t d = 0; d < bank.out_dim; ++d) {
                        float y = 0.0f;
                        for (uint32_t c = 0; c < bank.in_dim; ++c) y += w[size_t(d) * bank.in_dim + c] * tokens[i].x[c];
                        acc[d] += wts[ci] * y;
                    }
                }
            }
            out[i] = acc;
            ++st.chunked_tokens;
            ++i;
            continue;
        }
        // Build a group of consecutive tokens whose expert union fits scratch.
        std::vector<size_t> group;
        std::vector<uint32_t> uni;
        while (i < tokens.size()) {
            std::vector<float> wts;
            auto ids = apply_order_of(tokens[i], wts);
            for (uint32_t id : ids) if (id >= bank.num_experts) { st.valid = false; st.err = "expert id out of range"; return out; }
            auto next = union_sorted(uni, ids);
            if (next.size() > max_experts_fit && !group.empty()) break;
            group.push_back(i);
            uni = std::move(next);
            ++i;
        }
        if (group.empty()) continue;
        st.scratch_peak_bytes = std::max<uint64_t>(st.scratch_peak_bytes, uint64_t(uni.size()) * ebytes);
        for (uint32_t id : uni) {
            ++st.expert_loads; st.bytes_loaded += ebytes;
            if (!seen_global[id]) { seen_global[id] = 1; ++st.unique_experts; }
        }
        for (size_t ti : group) apply_token_with_loaded(ti, uni);
        if (!st.valid) return out;
        ++st.group_splits;  // counts loaded groups (extra groups beyond first derived later)
    }
    if (st.group_splits > 0) --st.group_splits;  // extra groups/splits beyond the first
    // Reused loads = naive per-token loads minus actual loads.
    uint64_t sum_sel = 0;
    for (const auto& t : tokens) sum_sel += t.route_ids.size();
    st.reused_loads = sum_sel > st.expert_loads ? sum_sel - st.expert_loads : 0;
    (void)reused_expected;
    st.weight_bytes_per_token = st.tokens ? double(st.bytes_loaded) / double(st.tokens) : 0.0;
    st.modeled_read_ms = model.modeled_ms(st.bytes_loaded, st.expert_loads);
    st.modeled_tokens_per_sec = st.modeled_read_ms > 0 ? double(st.tokens) / (st.modeled_read_ms / 1000.0) : 0.0;
    return out;
}

// ---- P10: shared expert reads across active slots ----------------------------
struct SlotExperts {
    std::vector<float> x;
    std::vector<uint32_t> route_ids;
    std::vector<float> route_weights;
};

struct P10Result {
    std::vector<std::vector<float>> independent, shared;
    ExpertStats independent_stats, shared_stats;
    bool exact = false;
    double saved_bytes = 0.0;
    double byte_fraction = 1.0;
    uint64_t unique_routed_experts = 0;
};

inline P10Result run_p10(const ExpertBank& bank, const std::vector<SlotExperts>& slots, const ExpertReadModel& model,
                         uint64_t scratch_budget) {
    P10Result res;
    const uint64_t ebytes = bank.expert_bytes();
    const uint32_t S = uint32_t(slots.size());
    res.independent.assign(S, std::vector<float>(bank.out_dim, 0.0f));
    res.shared.assign(S, std::vector<float>(bank.out_dim, 0.0f));
    if (ebytes == 0 || ebytes > scratch_budget) {
        res.independent_stats.valid = false; res.independent_stats.err = "expert weight exceeds scratch budget";
        res.shared_stats = res.independent_stats;
        return res;
    }
    // Independent loops: per slot, load its experts (deduplicated only within its top-k).
    std::vector<uint8_t> seen_indep(bank.num_experts, 0);
    for (uint32_t s = 0; s < S; ++s) {
        const auto& t = slots[s];
        if (t.x.size() != bank.in_dim) { res.independent_stats.valid = false; res.independent_stats.err = "slot input dim"; return res; }
        if (t.route_ids.size() != t.route_weights.size()) { res.independent_stats.valid = false; res.independent_stats.err = "route/weight size"; return res; }
        for (size_t i = 0; i < t.route_ids.size(); ++i) {
            if (t.route_ids[i] >= bank.num_experts) { res.independent_stats.valid = false; res.independent_stats.err = "expert id out of range"; return res; }
            if (!std::isfinite(t.route_weights[i])) { res.independent_stats.valid = false; res.independent_stats.err = "non-finite expert weight"; return res; }
        }
        std::vector<float> wts;
        std::vector<std::pair<uint32_t, float>> p;
        for (size_t i = 0; i < t.route_ids.size(); ++i) p.push_back({t.route_ids[i], i < t.route_weights.size() ? t.route_weights[i] : 0.0f});
        std::sort(p.begin(), p.end(), [](auto& a, auto& b) { return a.first < b.first; });
        for (auto& pr : p) { wts.push_back(pr.second); }
        std::vector<uint32_t> ids;
        for (auto& pr : p) ids.push_back(pr.first);
        for (uint32_t id : ids) {
            if (id >= bank.num_experts) { res.independent_stats.valid = false; res.independent_stats.err = "expert id out of range"; return res; }
            ++res.independent_stats.expert_loads;
            res.independent_stats.bytes_loaded += ebytes;
            res.independent_stats.scratch_peak_bytes = std::max<uint64_t>(res.independent_stats.scratch_peak_bytes, ebytes);
            if (!seen_indep[id]) { seen_indep[id] = 1; ++res.independent_stats.unique_experts; }
        }
        apply_experts(bank, t.x.data(), ids.data(), wts.data(), ids.size(), res.independent[s].data());
    }
    res.independent_stats.tokens = S;
    res.independent_stats.mode = "p10_independent_slots";
    res.independent_stats.weight_bytes_per_token = S ? double(res.independent_stats.bytes_loaded) / double(S) : 0.0;
    res.independent_stats.modeled_read_ms = model.modeled_ms(res.independent_stats.bytes_loaded, res.independent_stats.expert_loads);
    res.independent_stats.modeled_tokens_per_sec = res.independent_stats.modeled_read_ms > 0 ? double(S) / (res.independent_stats.modeled_read_ms / 1000.0) : 0.0;

    // Shared loops: group consecutive slots whose expert union fits scratch; load each
    // union expert once per group; apply each slot in its original ascending-id order.
    const uint64_t max_experts_fit = scratch_budget / ebytes;
    std::vector<uint8_t> seen_shared(bank.num_experts, 0);
    uint32_t s = 0;
    while (s < S) {
        std::vector<uint32_t> ids_s;
        { std::vector<float> w; ids_s = apply_order_of({slots[s].x, slots[s].route_ids, slots[s].route_weights}, w); }
        if (ids_s.size() > max_experts_fit) {
            // Single slot exceeds scratch: stream its experts in chunks in order.
            std::vector<float> wts;
            const auto& t = slots[s];
            auto ids = apply_order_of({t.x, t.route_ids, t.route_weights}, wts);
            std::vector<float> acc(bank.out_dim, 0.0f);
            for (size_t start = 0; start < ids.size(); start += size_t(max_experts_fit)) {
                const size_t end = std::min(ids.size(), start + size_t(max_experts_fit));
                st_scratch:;
                res.shared_stats.scratch_peak_bytes = std::max<uint64_t>(res.shared_stats.scratch_peak_bytes,
                                                                         uint64_t(end - start) * ebytes);
                for (size_t ci = start; ci < end; ++ci) {
                    const uint32_t id = ids[ci];
                    ++res.shared_stats.expert_loads;
                    res.shared_stats.bytes_loaded += ebytes;
                    if (!seen_shared[id]) { seen_shared[id] = 1; ++res.shared_stats.unique_experts; }
                    const float* w = bank.expert(id);
                    for (uint32_t d = 0; d < bank.out_dim; ++d) {
                        float y = 0.0f;
                        for (uint32_t c = 0; c < bank.in_dim; ++c) y += w[size_t(d) * bank.in_dim + c] * t.x[c];
                        acc[d] += wts[ci] * y;
                    }
                }
            }
            res.shared[s] = acc;
            ++res.shared_stats.chunked_tokens;
            ++s;
            continue;
        }
        std::vector<uint32_t> group;
        std::vector<uint32_t> uni;
        while (s < S) {
            std::vector<float> w;
            auto ids = apply_order_of({slots[s].x, slots[s].route_ids, slots[s].route_weights}, w);
            for (uint32_t id : ids) if (id >= bank.num_experts) { res.shared_stats.valid = false; res.shared_stats.err = "expert id out of range"; return res; }
            auto next = union_sorted(uni, ids);
            if (next.size() > max_experts_fit && !group.empty()) break;
            group.push_back(s);
            uni = std::move(next);
            ++s;
        }
        res.shared_stats.scratch_peak_bytes = std::max<uint64_t>(res.shared_stats.scratch_peak_bytes, uint64_t(uni.size()) * ebytes);
        for (uint32_t id : uni) {
            ++res.shared_stats.expert_loads;
            res.shared_stats.bytes_loaded += ebytes;
            if (!seen_shared[id]) { seen_shared[id] = 1; ++res.shared_stats.unique_experts; }
        }
        for (uint32_t slot : group) {
            const auto& t = slots[slot];
            std::vector<float> wts;
            auto ids = apply_order_of({t.x, t.route_ids, t.route_weights}, wts);
            apply_experts(bank, t.x.data(), ids.data(), wts.data(), ids.size(), res.shared[slot].data());
        }
        ++res.shared_stats.group_splits;
    }
    if (res.shared_stats.group_splits > 0) --res.shared_stats.group_splits;
    res.shared_stats.tokens = S;
    res.shared_stats.mode = "p10_shared_slots";
    res.shared_stats.weight_bytes_per_token = S ? double(res.shared_stats.bytes_loaded) / double(S) : 0.0;
    res.shared_stats.modeled_read_ms = model.modeled_ms(res.shared_stats.bytes_loaded, res.shared_stats.expert_loads);
    res.shared_stats.modeled_tokens_per_sec = res.shared_stats.modeled_read_ms > 0 ? double(S) / (res.shared_stats.modeled_read_ms / 1000.0) : 0.0;

    res.unique_routed_experts = count_unique_experts([&]() {
        std::vector<RoutedToken> tmp;
        for (const auto& t : slots) tmp.push_back({t.x, t.route_ids, t.route_weights});
        return tmp;
    }());
    res.exact = true;
    for (uint32_t i = 0; i < S; ++i) {
        if (res.independent[i].size() != res.shared[i].size()) { res.exact = false; break; }
        for (size_t d = 0; d < res.independent[i].size(); ++d)
            if (fbits(res.independent[i][d]) != fbits(res.shared[i][d])) { res.exact = false; break; }
    }
    res.saved_bytes = res.independent_stats.bytes_loaded > res.shared_stats.bytes_loaded
                        ? double(res.independent_stats.bytes_loaded - res.shared_stats.bytes_loaded) : 0.0;
    res.byte_fraction = res.independent_stats.bytes_loaded
                          ? double(res.shared_stats.bytes_loaded) / double(res.independent_stats.bytes_loaded) : 1.0;
    return res;
}

// Default-off wrappers.
inline std::vector<std::vector<float>> r02_run(const TrialFlags& flags, const ExpertBank& bank,
                                               const std::vector<RoutedToken>& tokens, const ExpertReadModel& model,
                                               uint64_t scratch_budget, ExpertStats& st) {
    if (!flags.r02) return run_r02_current(bank, tokens, model, scratch_budget, st);
    return run_r02_grouped(bank, tokens, model, scratch_budget, st);
}
inline P10Result p10_run(const TrialFlags& flags, const ExpertBank& bank, const std::vector<SlotExperts>& slots,
                         const ExpertReadModel& model, uint64_t scratch_budget) {
    if (!flags.p10) {
        P10Result r = run_p10(bank, slots, model, scratch_budget);
        r.shared = r.independent;
        r.shared_stats = r.independent_stats;
        r.exact = true;
        r.saved_bytes = 0.0;
        r.byte_fraction = 1.0;
        return r;
    }
    return run_p10(bank, slots, model, scratch_budget);
}

}  // namespace vegajet::hy41::trials
