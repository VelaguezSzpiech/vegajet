// SPDX-License-Identifier: AGPL-3.0-only
#include "core/sharder.hpp"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <queue>

namespace vegajet::shard {

std::vector<uint64_t> apportion(uint64_t units, const std::vector<double>& weights) {
    const size_t n = weights.size();
    std::vector<uint64_t> out(n, 0);
    if (n == 0) return out;
    double total = 0;
    for (double w : weights) total += std::max(0.0, w);
    if (total <= 0) { out[0] = units; return out; }
    std::vector<std::pair<double, size_t>> rem;
    uint64_t given = 0;
    for (size_t i = 0; i < n; ++i) {
        const double q = static_cast<double>(units) * std::max(0.0, weights[i]) / total;
        out[i] = static_cast<uint64_t>(std::floor(q));
        given += out[i];
        rem.push_back({q - std::floor(q), i});
    }
    std::stable_sort(rem.begin(), rem.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
    for (size_t k = 0; given < units; ++k, ++given) out[rem[k % n].second]++;
    return out;
}

static std::vector<Range> to_ranges(const std::vector<uint64_t>& sizes, uint64_t scale, uint64_t limit) {
    std::vector<Range> r(sizes.size());
    uint64_t pos = 0;
    for (size_t i = 0; i < sizes.size(); ++i) {
        r[i].begin = std::min(pos, limit);
        pos += sizes[i] * scale;
        r[i].end = std::min(pos, limit);
    }
    return r;
}

// The one place a discrete bandwidth-proportional split chooses its allocator, so a caller that wants the minimax
// answer for heads, K groups and experts cannot accidentally mix the two rules.
static std::vector<uint64_t> units_for(Alloc alloc, uint64_t units, const std::vector<double>& w) {
    return alloc == Alloc::Minimax ? minimax_tiles(units, w) : apportion(units, w);
}

static std::vector<Range> head_ranges(Alloc alloc, uint64_t n_heads, const std::vector<double>& w) {
    return to_ranges(units_for(alloc, n_heads, w), 1, n_heads);
}

std::vector<uint64_t> minimax_tiles(uint64_t tiles, const std::vector<double>& bw) {
    const size_t n = bw.size();
    std::vector<uint64_t> out(n, 0);
    if (n == 0) return out;
    std::vector<double> r(n, 0.0);
    double total = 0.0;
    for (size_t i = 0; i < n; ++i) {
        r[i] = bw[i] > 0.0 ? bw[i] : 0.0;  // a negative or NaN measurement is "no bandwidth", not a slow card
        total += r[i];
    }
    if (total <= 0.0) {  // no measured bandwidth: keep the whole tensor on rank 0 rather than divide by zero
        out[0] = tiles;
        return out;
    }
    uint64_t given = 0;
    for (size_t i = 0; i < n; ++i) {
        out[i] = static_cast<uint64_t>(std::floor(static_cast<double>(tiles) * r[i] / total));
        given += out[i];
    }
    // The floors are at most P - 1 tiles short (each loses strictly less than one), so `rem` < P and the loop below
    // runs at most P - 1 times: O(P log P) after the O(P) floors, never O(T). Only the rank that was just bumped
    // has a changed key and it can only grow, so pop / bump / push keeps the heap valid. The invariant the whole
    // thing establishes is, for every donor a and receiver b, t_a / R_a <= (t_b + 1) / R_b: moving one tile from a
    // to b never lowers the slowest rank's load, which is the minimax local-optimality condition.
    auto worse = [&out, &r](size_t a, size_t b) {
        const double ka = static_cast<double>(out[a] + 1) / r[a];  // +inf for R == 0: never wins a tile
        const double kb = static_cast<double>(out[b] + 1) / r[b];
        if (ka != kb) return ka > kb;          // the larger (t + 1) / R is the worse candidate
        if (r[a] != r[b]) return r[a] < r[b];  // tie: the faster rank wins
        return a > b;                          // tie: the lower rank index wins
    };
    if (given <= tiles) {
        const uint64_t rem = tiles - given;
        if (rem == 0) return out;
        std::vector<size_t> init(n);
        for (size_t i = 0; i < n; ++i) init[i] = i;
        std::priority_queue<size_t, std::vector<size_t>, decltype(worse)> pq(worse, std::move(init));
        for (uint64_t k = 0; k < rem; ++k) {
            const size_t a = pq.top();
            pq.pop();
            ++out[a];
            pq.push(a);
        }
        return out;
    }
    // Reached only if double rounding pushed a floor across an integer (the real floors sum to at most T), so this
    // is a guard rather than a path: take the excess back from the largest t_r / R_r, the same greedy in reverse,
    // which keeps the invariant above. A rank holding nothing never gives anything back.
    while (given > tiles) {
        size_t victim = n;
        double worst = 0.0;
        for (size_t i = 0; i < n; ++i) {
            if (out[i] == 0) continue;
            const double k = static_cast<double>(out[i]) / r[i];
            if (victim == n || k > worst || (k == worst && i > victim)) {
                victim = i;
                worst = k;
            }
        }
        if (victim == n) break;
        --out[victim];
        --given;
    }
    return out;
}

std::vector<Range> minimax_rows(uint64_t rows, uint64_t quantum, const std::vector<double>& bw) {
    const uint64_t q = quantum ? quantum : 1;
    // ceil(rows / q) written as a division plus a remainder so a rows near UINT64_MAX cannot overflow the +q-1.
    const uint64_t tiles = rows / q + (rows % q ? 1 : 0);
    return to_ranges(minimax_tiles(tiles, bw), q, rows);
}

std::vector<Range> split_rows(uint64_t rows, const std::vector<double>& bw, uint32_t row_unit) {
    const uint64_t u = row_unit ? static_cast<uint64_t>(row_unit) : static_cast<uint64_t>(kRowUnit);
    const uint64_t units = (rows + u - 1) / u;
    return to_ranges(apportion(units, bw), u, rows);
}

std::vector<Range> split_experts(uint64_t n_experts, const std::vector<double>& bw) {
    return to_ranges(apportion(n_experts, bw), 1, n_experts);
}

std::vector<Range> split_heads(uint64_t n_heads, const std::vector<double>& bw) {
    return head_ranges(Alloc::Hamilton, n_heads, bw);
}

std::vector<Range> split_heads_even(uint64_t n_heads, size_t n_ranks) {
    return to_ranges(apportion(n_heads, std::vector<double>(n_ranks, 1.0)), 1, n_heads);
}

uint32_t AttnShardPlan::total_kv_heads_stored() const {
    uint32_t s = 0;
    for (const auto& g : gpus) s += static_cast<uint32_t>(g.kv_heads.size());
    return s;
}

AttnShardPlan plan_attention(uint32_t n_q, uint32_t n_kv, const std::vector<double>& bw, bool is_mla,
                             OrnithPolicy policy) {
    return plan_attention(n_q, n_kv, bw, is_mla, policy, Alloc::Hamilton);
}

AttnShardPlan plan_attention(uint32_t n_q, uint32_t n_kv, const std::vector<double>& bw, bool is_mla,
                             OrnithPolicy policy, Alloc alloc) {
    AttnShardPlan p;
    p.n_q_heads = n_q;
    p.n_kv_heads = n_kv;
    p.group = n_kv ? n_q / n_kv : 0;
    const size_t n = bw.size();
    p.gpus.resize(n);
    if (is_mla || (n_kv == 1 && n > 1)) {
        p.mode = AttnShardMode::SequenceSharded;
        double total = 0;
        for (double w : bw) total += w;
        for (size_t i = 0; i < n; ++i) {
            p.gpus[i].q_heads = {0, n_q};
            p.gpus[i].kv_heads = {0, n_kv};
            p.gpus[i].seq_fraction = total > 0 ? bw[i] / total : 1.0 / n;
        }
        return p;
    }
    // Ornith's persistent O projection stages at most 16 heads per rank: its own 32Q/2KV geometry is split evenly.
    // Every other geometry, including a 16Q/2KV QSA model, takes the generic bandwidth-proportional split.
    const bool bounded = policy == OrnithPolicy::Auto && n_q == 32 && n_kv == 2 && n > 1;
    const auto q = bounded ? split_heads_even(n_q, n) : head_ranges(alloc, n_q, bw);
    std::vector<uint32_t> owners(n_kv, 0);
    for (size_t i = 0; i < n; ++i) {
        p.gpus[i].q_heads = q[i];
        if (q[i].size() == 0 || p.group == 0) continue;
        p.gpus[i].kv_heads = {q[i].begin / p.group, (q[i].end - 1) / p.group + 1};
        for (uint64_t h = p.gpus[i].kv_heads.begin; h < p.gpus[i].kv_heads.end; ++h) owners[h]++;
    }
    for (size_t i = 0; i < n; ++i)
        for (uint64_t h = p.gpus[i].kv_heads.begin; h < p.gpus[i].kv_heads.end; ++h)
            if (owners[h] > 1) p.gpus[i].replicated_kv++;
    return p;
}

static bool gdn_shards(uint32_t n_k_groups, uint32_t n_v_heads, const std::vector<double>& bw, Alloc alloc,
                       bool order_largest_last, std::vector<GdnShard>* out, std::string* why) {
    auto fail = [&](const std::string& m) {
        if (why) *why = m;
        if (out) out->clear();
        return false;
    };
    if (!out) return fail("no output vector");
    if (n_k_groups == 0) return fail("zero K groups");
    if (n_v_heads == 0) return fail("zero V heads");
    if (bw.empty()) return fail("no ranks");
    if (n_v_heads % n_k_groups != 0)
        return fail(std::to_string(n_v_heads) + " V heads are not a multiple of " + std::to_string(n_k_groups) +
                    " K groups: a value head belongs to exactly one group");
    const uint32_t per = n_v_heads / n_k_groups;
    auto sizes = units_for(alloc, n_k_groups, bw);
    // Larger GDN shards go to the LAST ranks. On the 3x MI50 rig (2026-12-01, campaign F, layout forced with
    // VEGAJET_GDN_VSHARD) Ornith-122B speculative verify was lossless with K groups 5/5/6 (Hybrid 423.8 tok/s,
    // 129/129) and broke with 6/5/5 under both the lumotree and ring verifiers (15/129); raw M=1 was 32/32 in
    // both. The kernel-side cause is still open; this keeps every plan on the verified layout and stops ~0.2 %
    // bandwidth-probe noise from flipping between the two. Only the per-rank counts are reordered.
    if (order_largest_last && bw.size() > 1) std::sort(sizes.begin(), sizes.end());
    const auto g = to_ranges(sizes, 1, n_k_groups);
    out->assign(g.size(), GdnShard{});
    for (size_t i = 0; i < g.size(); ++i) (*out)[i] = {g[i], {g[i].begin * per, g[i].end * per}};
    if (why) why->clear();
    return true;
}

bool split_gdn_heads(uint32_t n_k_groups, uint32_t n_v_heads, const std::vector<double>& bw,
                     std::vector<GdnShard>* out, std::string* why, bool order_largest_last) {
    return gdn_shards(n_k_groups, n_v_heads, bw, Alloc::Hamilton, order_largest_last, out, why);
}

std::vector<GdnShard> plan_gdn(uint32_t n_k_groups, uint32_t n_v_heads, const std::vector<double>& bw) {
    return plan_gdn(n_k_groups, n_v_heads, bw, Alloc::Hamilton);
}

std::vector<GdnShard> plan_gdn(uint32_t n_k_groups, uint32_t n_v_heads, const std::vector<double>& bw,
                               Alloc alloc) {
    // Ornith 16 K / 64 V: the persistent SSM output stages at most 32 V heads, so a split that would give a rank no
    // group or more than 8 groups falls back to an even one, and the extra group goes last (rig-verified 5/5/6).
    const bool ornith = n_k_groups == 16 && n_v_heads == 64 && bw.size() > 1;
    std::vector<double> w = bw;
    if (ornith) {
        const auto s = units_for(alloc, n_k_groups, bw);
        if (std::any_of(s.begin(), s.end(), [](uint64_t k) { return k == 0 || k > 8; }))
            w.assign(bw.size(), 1.0);
    }
    std::vector<GdnShard> out;
    if (gdn_shards(n_k_groups, n_v_heads, w, alloc, ornith, &out, nullptr)) return out;
    // No exact division exists (V heads are not a multiple of the K groups). Keep the historical partition and put
    // the leftover heads on the first ranks instead of dropping them silently.
    const uint32_t per = n_k_groups ? n_v_heads / n_k_groups : 0;
    const uint32_t rem = n_k_groups ? n_v_heads % n_k_groups : 0;
    auto sizes = units_for(alloc, n_k_groups, bw);
    if (ornith) std::sort(sizes.begin(), sizes.end());
    out.assign(sizes.size(), GdnShard{});
    uint64_t kpos = 0, vpos = 0;
    for (size_t i = 0; i < sizes.size(); ++i) {
        const uint32_t own = per + (i < rem ? 1u : 0u);
        out[i].k_groups = {kpos, kpos + sizes[i]};
        out[i].v_heads = {vpos, vpos + sizes[i] * own};
        kpos = out[i].k_groups.end;
        vpos = out[i].v_heads.end;
    }
    return out;
}

} // namespace vegajet::shard
