// SPDX-License-Identifier: AGPL-3.0-only
// W87 Lane 4: DS41 top-2 branching tree verify, host side (VJ_DS41_VERIFY_TREE=1, default 0).
//
// Pure, engine-agnostic logic shared by the engine hook and the CPU parity test:
//   - topology:   W88 M<=6 or an adaptive M<=12 tree from spec_cascade
//   - gating:     per-step eligibility (else the step runs the unchanged linear verify)
//   - acceptance: greedy walk over the target argmax rows (lossless: every emitted token is a target argmax)
//   - commit:     the winning path, packed for vj_ds41_verify_tree_commit, plus the CPU reference of that kernel
//   - Engram:     per-row n-gram contexts along the ancestor chain (no positional cache writes for branches)
// Nothing here reads the environment except tree_verify_on(); linear verify never calls into this header.
#pragma once

#include "ops/kernels/vj_ds41_verify_tree.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace vegajet::ds41tree {

// All modes require explicit opt-in before binding the plan. Root rescue uses
// the existing prose Top2 readback, not the W88 dual Markov continuation.
inline bool tree_verify_requested(const char* v) { return v && v[0] == '1' && v[1] == '\0'; }
inline bool root_rescue_on() { return tree_verify_requested(std::getenv("VJ_DS41_PROSE_ROOT_RESCUE")); }
inline bool m12_tree_on() { return tree_verify_requested(std::getenv("VJ_DS41_DSPARK_M12_TREE")); }
inline bool prose_tree_on() {
    return m12_tree_on() || root_rescue_on() || tree_verify_requested(std::getenv("VJ_DS41_PROSE_ADAPTIVE_TREE"));
}
inline bool tree_verify_on() { return prose_tree_on() || tree_verify_requested(std::getenv("VJ_DS41_VERIFY_TREE")); }

enum class Shape : uint8_t {
    // M=5: root, a1, b1, a2, b2                    (both branches to depth 2)
    Top2M5,
    // M=6: root, a1, b1, a2, b2, a3                (branch A to depth 3, branch B to depth 2)
    Top2M6,
};

struct Tree {
    uint32_t M = 0;
    std::array<int32_t, vjds41tree::kMaxRows> token{};   // physical row -> token id
    std::array<int8_t, vjds41tree::kMaxRows> parent{};   // -1 for row 0
    std::array<uint8_t, vjds41tree::kMaxRows> depth{};   // slot_pos_delta: RoPE / causal position = pos0 + depth
    std::array<uint16_t, vjds41tree::kMaxRows> mask{};   // ancestor-or-self bitmask (parent_mask incl. self)
    uint64_t anc = 0;                                    // byte masks or tagged triangular masks
};

using Proposal = Tree;
constexpr uint32_t kBlock = 5, kForks = 3;
constexpr float kForkThreshold = .65f;
// Runner j is conditioned on primary[0..j). Absent heads are never guessed IDs.
struct Alternatives {
    std::array<int32_t, vjds41tree::kMaxRows - 1> id;
    Alternatives() { id.fill(-1); }
};

// Legacy DLoop replays once. Only M12 can carry scratch across two replays.
inline bool valid_replay_prefix(uint32_t width, uint32_t prefix) {
    return width && (prefix == width || (width == kBlock && prefix == 2 * width && m12_tree_on()));
}

// Replay computes all five RoPE rows through pos-1+k+kBlock even for a
// one-token take. Separately reserve the target root in the verify budget.
inline uint32_t chain_take(uint32_t pos, uint32_t capacity, uint32_t room, uint32_t k, float last) {
    if (!pos || pos >= capacity || (k != kBlock && k != 2 * kBlock) ||
        capacity - pos < k + kBlock || !(last > kForkThreshold && last <= 1.f)) return 0;
    const uint32_t cap = std::min({room, capacity - pos - 1u, vjds41tree::kMaxRows - 1u});
    // Keep the first extension's two-token minimum. Block three buys K=11 only.
    if (cap < k + (k == kBlock ? 2u : 1u)) return 0;
    return std::min(kBlock, cap - k);
}

// Validate parents (strictly smaller index), derive depth and ancestor masks, pack `anc`.
inline bool finalize(Tree& t) {
    if (t.M < 1 || t.M > vjds41tree::kMaxRows || t.parent[0] != -1) return false;
    const bool wide = t.M > vjds41tree::kLegacyRows;
    t.anc = wide ? vjds41tree::kWide : 0;
    for (uint32_t m = 0; m < t.M; ++m) {
        if (t.token[m] < 0) return false;
        if (m == 0) { t.depth[0] = 0; t.mask[0] = 1; }
        else {
            const int p = t.parent[m];
            if (p < 0 || uint32_t(p) >= m) return false;
            t.depth[m] = uint8_t(t.depth[p] + 1);
            t.mask[m] = uint16_t(t.mask[p] | (1u << m));
            // Siblings must be distinct, or the greedy walk would be ambiguous.
            for (uint32_t s = 1; s < m; ++s)
                if (t.parent[s] == p && t.token[s] == t.token[m]) return false;
        }
        if (!wide) t.anc |= uint64_t(t.mask[m]) << (8 * m);
        else if (m >= 2u) t.anc |= uint64_t(t.mask[t.parent[m]] >> 1u) << vjds41tree::offset(m);
    }
    // ABI self-check: the device derives depth/at_depth from `anc` alone.
    for (uint32_t m = 0; m < t.M; ++m) {
        if (vjds41tree::depth(t.anc, m) != t.depth[m]) return false;
        for (uint32_t e = 0; e <= t.depth[m]; ++e) {
            uint32_t x = m;
            while (t.depth[x] > e) x = uint32_t(t.parent[x]);
            if (vjds41tree::at_depth(t.anc, m, e) != x) return false;
        }
    }
    return true;
}

// Linear chain (used as the reference shape and when the drafter has no runner-up).
inline Tree make_chain(int32_t anchor, const std::vector<int32_t>& drafts, uint32_t M) {
    Tree t;
    if (!M || M > vjds41tree::kMaxRows || M > drafts.size() + 1u) return t;
    t.M = M;
    t.token[0] = anchor;
    t.parent[0] = -1;
    for (uint32_t m = 1; m < M; ++m) { t.token[m] = drafts.at(m - 1); t.parent[m] = int8_t(m - 1); }
    if (!finalize(t)) t.M = 0;
    return t;
}

// Add exactly one sibling to a weak smart-exit singleton. Never displace a
// primary token or spend spare rows on unconditioned rejoin guesses. A zero
// probability is also the engine's sentinel for non-finite confidence.
inline Tree make_root_rescue(int32_t anchor, const std::vector<int32_t>& drafts, int32_t runner,
                             float first, uint32_t room) {
    if (room < 2 || drafts.size() != 1 || !(first > 0.f && first < .70f) || runner < 0 || runner == drafts[0])
        return {};
    Tree t;
    t.M = 3;
    t.token = {anchor, drafts[0], runner};
    t.parent = {-1, 0, 0};
    if (!finalize(t)) return {};
    return t;
}

// DSpark top-2 tree. a[] = top-1 Markov chain from the anchor (a1, a2, a3 = the existing linear drafts);
// b1 = runner-up of the depth-1 row, b2 = Markov step from b1 on the depth-2 base row. Rows are ordered
// breadth-first so every parent precedes its children: 0:root 1:a1 2:b1 3:a2 4:b2 [5:a3].
inline Tree make_top2(Shape shape, int32_t anchor, const std::array<int32_t, 3>& a, int32_t b1, int32_t b2) {
    Tree t;
    t.M = shape == Shape::Top2M6 ? 6u : 5u;
    t.token = {anchor, a[0], b1, a[1], b2, a[2]};
    t.parent = {-1, 0, 0, 1, 2, 3};
    if (!finalize(t)) t.M = 0;
    return t;
}

// Drafter side: (best, runner-up) of a DSpark depth-1 row, with the drafter's head_merge order (larger value
// wins, ties to the lower id). `x` = base logits row 0 + Markov bias of the anchor. b1 = second; if second is
// invalid (V < 2 or NaN rows) the step uses make_chain instead.
inline std::array<int32_t, 2> top2(const float* x, uint32_t V) {
    std::array<int32_t, 2> id{-1, -1};
    for (uint32_t i = 0; i < V; ++i) {
        const float v = x[i];
        if (v != v) continue;
        if (id[0] < 0 || v > x[id[0]]) { id[1] = id[0]; id[0] = int32_t(i); }
        else if (id[1] < 0 || v > x[id[1]]) id[1] = int32_t(i);
    }
    return id;
}

// Per-step eligibility. Tree rows are compressed only for ratios the tree pool can stage (<= 4, the CSA
// ratio); a heavily-compressed (HCA, ratio 128) group completing at depth >= 1 falls back to linear verify
// for that step (probability <= Dmax / 128 per step). Long-context indexer select needs the select twin.
struct Gate {
    std::vector<uint32_t> stateful_ratios;  // every ratio > 1 present in the graph's compressors
    bool have_select_twin = false;
};
inline bool step_eligible(const Tree& t, uint32_t pos0, const Gate& g) {
    if (!t.M || t.M > vjds41tree::kMaxRows) return false;
    uint32_t dmax = 0;
    for (uint32_t m = 0; m < t.M; ++m) dmax = t.depth[m] > dmax ? t.depth[m] : dmax;
    for (const uint32_t r : g.stateful_ratios) {
        if (r <= vjidx::kTreeGatherRatio) continue;
        for (uint32_t e = 1; e <= dmax; ++e)
            if ((pos0 + e + 1u) % r == 0u) return false;
    }
    // W72 identity selection holds while the last logical position is < 512.
    if (pos0 + dmax >= 512u && !g.have_select_twin) return false;
    return true;
}

struct Acceptance {
    std::array<uint8_t, vjds41tree::kMaxRows> rows{};  // rows[e] = physical row at depth e on the winning path
    uint32_t accepted = 0;                            // L: accepted draft rows (depth of the last accepted row)
    int32_t bonus = -1;                               // target argmax after the last accepted row
    uint32_t path = 0;                                // CommitArgs::path
};
// pred[m] = full-vocabulary target greedy argmax after physical row m. Walk from the root: follow the unique
// child whose token equals the parent's prediction. Emitted = drafts on the path + bonus, every one of them a
// target argmax of its exact prefix, which is what makes the tree lossless vs serial M=1.
inline Acceptance accept(const Tree& t, const int32_t* pred) {
    Acceptance a;
    uint32_t cur = 0;
    a.rows[0] = 0;
    for (;;) {
        uint32_t next = 0;
        for (uint32_t c = cur + 1; c < t.M; ++c)
            if (t.parent[c] == int(cur) && t.token[c] == pred[cur]) { next = c; break; }
        if (!next) break;
        cur = next;
        ++a.accepted;
        a.rows[a.accepted] = uint8_t(cur);
        // Physical indices increase along a path. A tagged bitset encodes all 11 depths.
        if (t.anc & vjds41tree::kWide) a.path |= vjds41tree::kWidePath | (1u << cur);
        else a.path |= cur << (3u * (a.accepted - 1u));
    }
    a.bonus = pred[cur];
    return a;
}

// CPU reference of vj_ds41_verify_tree_commit (same addressing helpers as the kernel).
inline void commit_cpu(const vjds41tree::CommitEntry* entries, uint32_t n, uint32_t pos0, const Acceptance& acc) {
    for (uint32_t i = 0; i < n; ++i) {
        const auto& c = entries[i];
        for (uint32_t e = 1; e <= acc.accepted; ++e) {
            uint64_t off = 0;
            if (!vjds41tree::commit_slot(c, pos0 + e, &off)) continue;
            std::memcpy(reinterpret_cast<void*>(c.live + off),
                        reinterpret_cast<const void*>(c.tree + uint64_t(vjds41tree::path_row(acc.path, e)) * c.tree_stride),
                        c.row_bytes);
        }
    }
}
inline vjds41tree::CommitArgs commit_args(uint64_t entries, uint32_t n, uint64_t status, uint32_t pos0,
                                          const Acceptance& acc) {
    vjds41tree::CommitArgs a{};
    a.entries = entries; a.n_entries = n; a.status = status; a.pos0 = pos0; a.path = acc.path; a.accepted = acc.accepted;
    return a;
}

// Engram: row m's n-gram window. tok[s] = token at logical position pos0 + depth(m) - s, taken from the
// ancestor chain for s <= depth(m) and from the committed history (`history(pos)`, the HashPlanner cache)
// otherwise. The planner's positional cache is written for the root only during verify; the accepted path
// is seeded after acceptance (HashPlanner::seed(accepted, L, pos0 + 1)), exactly what serial M=1 would hold.
template <class History>
inline void engram_context(const Tree& t, uint32_t m, uint32_t pos0, uint32_t ngram, History history,
                           int32_t* tok /* [ngram] */) {
    const uint32_t d = t.depth[m];
    for (uint32_t s = 0; s < ngram; ++s) {
        if (s <= d) {
            uint32_t x = m;
            while (t.depth[x] > d - s) x = uint32_t(t.parent[x]);
            tok[s] = t.token[x];
        } else {
            const uint64_t pos = uint64_t(pos0) + d;
            tok[s] = pos >= s ? history(uint32_t(pos - s)) : -1;  // -1: before sequence start (pad)
        }
    }
}

}  // namespace vegajet::ds41tree
