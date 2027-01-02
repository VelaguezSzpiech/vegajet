// SPDX-License-Identifier: AGPL-3.0-only
// D05: incremental per-session suffix automaton vs D01 indexed copy vs draft-only.
//
// The SAM keeps committed session history only, is append-only in steady state,
// and uses a link-cut tree to maintain the latest occurrence end for the longest
// repeated suffix (latest-match tie rule of copy_drafts). Rewind/truncate
// rebuilds from the remaining history and is counted.
#pragma once
#include "common.hpp"
#include "trial_config.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace vegajet::hy41::trials {

constexpr uint32_t kCopyMin = 5, kCopyMax = 16;

// Exact reference: reverse scan in core/hy41_copy_draft.hpp, latest match of equal length.
inline uint32_t copy_drafts_ref(const std::vector<uint32_t>& t, uint32_t want, uint32_t* d) {
    const size_t n = t.size();
    uint32_t best = 0; size_t at = 0;
    for (size_t p = n < 2u ? 0u : n - 1u; p-- > 0u && best < kCopyMax;) {
        if (t[p] != t[n - 1u]) continue;
        uint32_t l = 1;
        while (l < kCopyMax && l <= p && t[p - l] == t[n - 1u - l]) ++l;
        if (l > best) best = l, at = p;
    }
    if (best < kCopyMin) return 0u;
    for (uint32_t i = 0; i < want; ++i) {
        const size_t q = at + 1u + i;
        d[i] = q < n ? t[q] : d[q - n];
    }
    return best;
}

// D01 indexed copy port (F-02 ee34b0b3 + af4c1461): append-only hash chain,
// newest first, compare tokens on every hash hit, chain cap falls back to scan.
class D01CopyIndex {
public:
    static constexpr uint32_t kBuckets = 1u << 16;
    uint32_t lookup(const std::vector<uint32_t>& t, uint32_t want, uint32_t* d) {
        const size_t n = t.size();
        if (n <= kCopyMin || n > std::numeric_limits<uint32_t>::max()) { ++fallbacks_; return copy_drafts_ref(t, want, d); }
        // External histories may branch at the same length. This defensive API
        // pays a linear prefix check; do not time it as the append-only D01 port.
        if (indexed_.size() >= n || !std::equal(indexed_.begin(), indexed_.end(), t.begin())) reset();
        indexed_.insert(indexed_.end(), t.begin()+indexed_.size(), t.end()-1);
        if (head_.empty()) { head_.assign(kBuckets, 0); prev_.reserve(n + 4096); prev_.assign(kCopyMin - 1u, 0); }
        const size_t start = prev_.size();
        if (prev_.capacity() < n - 1u) prev_.reserve(n + 4096);
        prev_.resize(n - 1u);
        for (size_t p = start; p < n - 1u; ++p) {
            uint32_t& first = head_[bucket(t.data() + p)];
            prev_[p] = first;
            first = uint32_t(p);
        }
        size_t at = 0;
        uint32_t best = 0, visited = 0;
        for (uint32_t p = head_[bucket(t.data() + n - 1u)]; p && best < kCopyMax; p = prev_[p]) {
            if (++visited > 128) { ++fallbacks_; return copy_drafts_ref(t, want, d); }
            uint32_t len = 0;
            while (len < kCopyMax && len <= p && t[p - len] == t[n - 1u - len]) ++len;
            if (len > best) best = len, at = p;
        }
        if (best < kCopyMin) return 0;
        ++hits_;
        for (uint32_t i = 0; i < want; ++i) {
            const size_t q = at + 1u + i;
            d[i] = q < n ? t[q] : d[q - n];
        }
        return best;
    }
    void reset() {
        head_.clear();
        prev_.clear(); indexed_.clear();
        ++resets_;
    }
    uint64_t resets() const { return resets_; }
    uint64_t memory_bytes() const {
        return head_.capacity() * sizeof(uint32_t) + (prev_.capacity()+indexed_.capacity()) * sizeof(uint32_t);
    }
    uint64_t fallbacks() const { return fallbacks_; }
    uint64_t hits() const { return hits_; }
private:
    std::vector<uint32_t> head_, prev_, indexed_;
    uint64_t fallbacks_ = 0, hits_ = 0, resets_ = 0;
    static uint32_t bucket(const uint32_t* end) {
        static_assert(kCopyMin == 5);
        const uint32_t h = (end[0] * 16777619u) ^ (end[-1] * 2654435761u) ^
                           (end[-2] * 2246822519u) ^ (end[-3] * 3266489917u) ^ end[-4];
        return (h ^ (h >> 16)) & (kBuckets - 1u);
    }
};

// Incremental suffix automaton with flat transitions and a link-cut tree for
// latest end-position queries on the suffix-link tree.
class IncrementalSuffixAutomaton {
public:
    struct Stats {
        uint64_t appends = 0, hits = 0, misses = 0, uploads = 0, rebuilds = 0;
        uint64_t last_match_len = 0, sum_hit_len = 0;
    };

    explicit IncrementalSuffixAutomaton(uint64_t max_states = 0) : max_states_(max_states ? max_states : (1ull << 31)) {
        init_empty();
    }

    void clear() {
        text_.clear();
        len_.clear(); link_.clear(); end_pos_.clear(); head_.clear(); lct_.clear();
        trans_.clear(); trans_state_.clear(); trans_.shrink_to_fit(); trans_state_.shrink_to_fit();
        ht_.assign(1024u, 0);
        ht_mask_ = 1023u; ht_count_ = 0;
        stats_ = {};
        overflow_ = false;
        have_repeat_ = false; repeat_state_ = 0; repeat_end_ = -1;
        init_root();
    }

    bool overflow() const { return overflow_; }
    const std::vector<uint32_t>& text() const { return text_; }
    size_t size() const { return text_.size(); }
    const Stats& stats() const { return stats_; }

    // Append one committed token. `probe_latest` is only needed for the final
    // token of a batch before lookup(); intermediate appends skip the query.
    bool append(uint32_t token, bool probe_latest = true) {
        if (overflow_) return false;
        if (len_.size() >= max_states_) { overflow_ = true; return false; }
        const size_t pos = text_.size();
        text_.push_back(token);
        ++stats_.appends;
        const int cur = new_state(int(len_of(last_) + 1u), int(pos));
        int p = last_;
        while (p >= 0 && !has(p, token)) {
            set_trans(p, token, uint32_t(cur), true);
            p = link_of(p);
        }
        if (p < 0) {
            set_link(cur, 0);
            lct_link(cur, 0);
        } else {
            const int q = int(get(p, token));
            if (len_of(p) + 1u == len_of(q)) {
                set_link(cur, q);
                lct_link(cur, q);
            } else {
                if (len_.size() >= max_states_) { overflow_ = true; text_.pop_back(); return false; }
                const int clone = new_state(len_of(p) + 1u, int(end_pos_[q]), true);
                copy_transitions(q, clone);
                // Previous latest occurrence of clone's endpos set equals q's latest.
                const int64_t q_latest = lct_point_query(q);
                lct_set_point(clone, q_latest);
                const int old_link_q = link_of(q);
                lct_cut_parent(q);
                set_link(clone, old_link_q);
                lct_link(clone, old_link_q);
                lct_link(q, clone);
                set_link(q, clone);
                while (p >= 0 && get(p, token) == uint32_t(q)) {
                    set_trans(p, token, uint32_t(clone), false);
                    p = link_of(p);
                }
                set_link(cur, clone);
                lct_link(cur, clone);
            }
        }
        // Query previous occurrence of the longest repeated suffix before
        // propagating current end position into the suffix-link ancestors.
        have_repeat_ = false;
        if (probe_latest) probe_repeat(cur, int(pos));
        last_ = uint32_t(cur);
        lct_path_assign(cur, int64_t(pos));
        return true;
    }

    // Append a whole committed batch; only queries latest occurrence for final token.
    bool append_batch(const uint32_t* tokens, size_t n) {
        for (size_t i = 0; i < n; ++i) {
            if (!append(tokens[i], i + 1u == n)) return false;
        }
        return true;
    }

    // Truncate committed history (rewind/branch) by rebuilding from remaining text.
    bool truncate(size_t new_size) {
        if (new_size > text_.size()) return false;
        if (new_size == text_.size() && !overflow_) return true;
        std::vector<uint32_t> keep(text_.begin(), text_.begin() + long(new_size));
        clear();
        ++stats_.rebuilds;
        return append_batch(keep.data(), keep.size());
    }

    bool lookup(uint32_t want, uint32_t* out) {
        if (overflow_) { ++stats_.misses; return false; }
        if (!have_repeat_ || repeat_end_ < 0 || len_of(repeat_state_) < kCopyMin) { ++stats_.misses; return false; }
        const uint32_t match = std::min<uint32_t>(len_of(repeat_state_), kCopyMax);
        if (match < kCopyMin) { ++stats_.misses; return false; }
        const size_t n = text_.size();
        for (uint32_t i = 0; i < want; ++i) {
            const size_t q = size_t(repeat_end_) + 1u + i;
            out[i] = q < n ? text_[q] : out[q - n];
        }
        ++stats_.hits;
        ++stats_.uploads;
        stats_.last_match_len = match;
        stats_.sum_hit_len += match;
        return true;
    }

    uint32_t match_length() const {
        return have_repeat_ && repeat_end_ >= 0 ? std::min<uint32_t>(len_of(repeat_state_), kCopyMax) : 0u;
    }
    uint32_t actual_suffix_length() const { return have_repeat_ ? len_of(repeat_state_) : 0u; }
    uint64_t memory_bytes() const {
        uint64_t b = text_.capacity() * sizeof(uint32_t);
        b += len_.capacity() * 4u + link_.capacity() * 4u + end_pos_.capacity() * 4u + head_.capacity() * 4u;
        b += trans_.capacity() * sizeof(Trans) + trans_state_.capacity() * sizeof(uint32_t);
        b += ht_.capacity() * sizeof(uint32_t);
        b += lct_.capacity() * sizeof(LctNode);
        return b;
    }
    uint64_t states() const { return len_.size(); }
    uint64_t transitions() const { return trans_.size(); }

private:
    struct Trans { uint32_t token, dest, next; };
    struct LctNode { uint32_t ch[2] = {0, 0}; uint32_t fa = 0; int64_t val = -1; int64_t lazy = -1; };
    uint64_t max_states_;
    std::vector<uint32_t> text_;
    std::vector<uint32_t> len_;
    std::vector<int32_t> link_;
    std::vector<int32_t> end_pos_;
    std::vector<uint32_t> head_;   // transition list head per state (UINT32_MAX empty)
    std::vector<Trans> trans_;
    std::vector<uint32_t> ht_;     // open addressing: entry index + 1
    uint32_t ht_mask_ = 0, ht_count_ = 0;
    std::vector<LctNode> lct_;     // index 0 sentinel; state s -> node s+1
    uint32_t last_ = 0;
    bool overflow_ = false;
    bool have_repeat_ = false;
    uint32_t repeat_state_ = 0;
    int repeat_end_ = -1;
    Stats stats_;

    void init_empty() {
        len_.clear(); link_.clear(); end_pos_.clear(); head_.clear(); trans_.clear(); trans_state_.clear(); lct_.clear(); text_.clear();
        ht_.assign(1024u, 0); ht_mask_ = 1023u; ht_count_ = 0;
        have_repeat_ = false; repeat_state_ = 0; repeat_end_ = -1; overflow_ = false;
        init_root();
    }
    void init_root() {
        new_state(0, -1); // root state 0
        set_link(0, -1);
        last_ = 0;
    }
    uint32_t len_of(int s) const { return s < 0 ? 0u : len_[size_t(s)]; }
    int link_of(int s) const { return s < 0 ? -1 : int(link_[size_t(s)]); }

    int new_state(uint32_t l, int end, bool clone = false) {
        const int id = int(len_.size());
        len_.push_back(l); link_.push_back(-1); end_pos_.push_back(end); head_.push_back(UINT32_MAX);
        LctNode node; // index id+1, since lct_[0] is sentinel and first state created after init vector
        if (lct_.empty()) lct_.push_back(LctNode{}); // sentinel once
        (void)clone;
        lct_.push_back(node);
        return id;
    }
    uint32_t lnode(int state) const { return uint32_t(state) + 1u; }

    // --- flat transitions ---
    static uint64_t tkey(uint32_t s, uint32_t tok) { return (uint64_t(s) << 32) | tok; }
    static uint64_t thash(uint64_t k) {
        k ^= k >> 33; k *= 0xff51afd7ed558ccdull; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ull; k ^= k >> 33; return k;
    }
    size_t ht_find_slot(uint64_t key) const {
        size_t i = size_t(thash(key)) & ht_mask_;
        while (ht_[i]) {
            const uint32_t e = ht_[i] - 1u;
            const uint32_t st = trans_state_[e];
            if (((uint64_t(st) << 32) | trans_[e].token) == key) return i;
            i = (i + 1u) & ht_mask_;
        }
        return i;
    }
    // Parallel state array for transition entries.
    std::vector<uint32_t> trans_state_;
    void ht_grow() {
        std::vector<uint32_t> old = std::move(ht_);
        size_t cap = std::max<size_t>(1024u, old.size() * 2u);
        ht_.assign(cap, 0); ht_mask_ = uint32_t(cap - 1u); ht_count_ = 0;
        for (uint32_t idx = 0; idx < trans_.size(); ++idx) {
            const uint64_t key = tkey(trans_state_[idx], trans_[idx].token);
            size_t i = size_t(thash(key)) & ht_mask_;
            while (ht_[i]) i = (i + 1u) & ht_mask_;
            ht_[i] = idx + 1u; ++ht_count_;
        }
    }
    bool has(int s, uint32_t tok) {
        if (s < 0) return false;
        const size_t i = ht_find_slot(tkey(uint32_t(s), tok));
        return ht_[i] != 0;
    }
    uint32_t get(int s, uint32_t tok) const {
        if (s < 0) return UINT32_MAX;
        const size_t i = ht_find_slot(tkey(uint32_t(s), tok));
        if (!ht_[i]) return UINT32_MAX;
        return trans_[ht_[i] - 1u].dest;
    }
    void set_trans(int s, uint32_t tok, uint32_t dest, bool allow_add) {
        const uint64_t key = tkey(uint32_t(s), tok);
        const size_t i = ht_find_slot(key);
        if (ht_[i]) { trans_[ht_[i] - 1u].dest = dest; return; }
        if (!allow_add) return;
        if ((ht_count_ + 1u) * 10u >= ht_.size() * 7u) ht_grow();
        const uint32_t idx = uint32_t(trans_.size());
        trans_.push_back({tok, dest, head_[size_t(s)]});
        trans_state_.push_back(uint32_t(s));
        head_[size_t(s)] = idx;
        const size_t slot = ht_find_slot(key);
        ht_[slot] = idx + 1u; ++ht_count_;
    }
    void copy_transitions(int src, int dst) {
        for (uint32_t e = head_[size_t(src)]; e != UINT32_MAX; e = trans_[e].next)
            set_trans(dst, trans_[e].token, trans_[e].dest, true);
    }
    void set_link(int s, int parent) { link_[size_t(s)] = parent; }

    // --- link-cut tree (rooted, path assign, point query/set, cut/link) ---
    bool is_root(uint32_t x) const {
        const uint32_t f = lct_[x].fa;
        return f == 0 || (lct_[f].ch[0] != x && lct_[f].ch[1] != x);
    }
    void apply_assign(uint32_t x, int64_t v) {
        if (!x) return;
        lct_[x].val = v; lct_[x].lazy = v;
    }
    void push_down(uint32_t x) {
        if (!x) return;
        const int64_t lz = lct_[x].lazy;
        if (lz != -1) {
            apply_assign(lct_[x].ch[0], lz);
            apply_assign(lct_[x].ch[1], lz);
            lct_[x].lazy = -1;
        }
    }
    void rotate(uint32_t x) {
        const uint32_t y = lct_[x].fa, z = lct_[y].fa;
        const bool right = lct_[y].ch[1] == x;
        const uint32_t b = lct_[x].ch[right ? 0 : 1];
        if (!is_root(y)) {
            if (lct_[z].ch[0] == y) lct_[z].ch[0] = x; else lct_[z].ch[1] = x;
        }
        lct_[x].fa = z;
        lct_[x].ch[right ? 0 : 1] = y;
        lct_[y].fa = x;
        lct_[y].ch[right ? 1 : 0] = b;
        if (b) lct_[b].fa = y;
    }
    void splay(uint32_t x) {
        static thread_local std::vector<uint32_t> stk;
        stk.clear();
        uint32_t y = x; stk.push_back(y);
        while (!is_root(y)) { y = lct_[y].fa; stk.push_back(y); }
        for (size_t i = stk.size(); i-- > 0;) push_down(stk[i]);
        while (!is_root(x)) {
            const uint32_t p = lct_[x].fa, g = lct_[p].fa;
            if (!is_root(p)) {
                const bool zigzig = (lct_[p].ch[0] == x) == (lct_[g].ch[0] == p);
                rotate(zigzig ? p : x);
            }
            rotate(x);
        }
    }
    void access(uint32_t x) {
        uint32_t last = 0;
        for (uint32_t y = x; y; y = lct_[y].fa) {
            splay(y);
            lct_[y].ch[1] = last;
            if (last) lct_[last].fa = y;
            last = y;
        }
        splay(x);
    }
    void lct_link(int child_state, int parent_state) {
        if (child_state < 0 || parent_state < 0) return;
        const uint32_t c = lnode(child_state), p = lnode(parent_state);
        access(c);
        lct_[c].fa = p;
    }
    void lct_cut_parent(int child_state) {
        if (child_state < 0) return;
        const uint32_t c = lnode(child_state);
        access(c);
        const uint32_t left = lct_[c].ch[0];
        if (left) {
            lct_[c].ch[0] = 0;
            lct_[left].fa = 0;
        }
    }
    void lct_path_assign(int state, int64_t v) {
        const uint32_t x = lnode(state);
        access(x);
        apply_assign(x, v);
    }
    int64_t lct_point_query(int state) {
        const uint32_t x = lnode(state);
        access(x);
        return lct_[x].val;
    }
    void lct_set_point(int state, int64_t v) {
        const uint32_t x = lnode(state);
        access(x);
        push_down(x);
        lct_[x].val = v;
    }

    void probe_repeat(int cur, int pos) {
        have_repeat_ = false; repeat_end_ = -1;
        const int v = link_of(cur);
        if (v <= 0 && len_of(v) == 0) { return; }
        if (v < 0) return;
        const uint32_t L = len_of(v);
        if (L < kCopyMin) return;
        // Latest tie is defined at the native cap, not at the uncapped length.
        int state = v;
        if (L > kCopyMax) {
            state = 0;
            for (size_t i = text_.size()-kCopyMax; i < text_.size(); ++i)
                state = int(get(state, text_[i]));
            if (state < 0) return;
        }
        const int64_t end = lct_point_query(state);
        if (end < 0 || int64_t(end) >= int64_t(pos)) return;
        // Verify the claimed longest suffix length actually matches at this end.
        // (Defensive check; exact SAM endpos should always hold.)
        const uint32_t check = std::min(L, kCopyMax);
        const uint32_t endp = uint32_t(end);
        if (check > endp + 1u) return;
        for (uint32_t i = 0; i < check; ++i)
            if (text_[pos - int(i)] != text_[int(end) - int(i)]) return;
        have_repeat_ = true; repeat_state_ = uint32_t(v); repeat_end_ = int(end);
    }
};

// Session-level selector: default-off reverts to D01 index when SAM is not enabled.
class SuffixSession {
public:
    explicit SuffixSession(uint64_t sam_max_states = 0) : sam_(sam_max_states) {}
    bool append_batch(const std::vector<uint32_t>& tokens) {
        if (!sam_.append_batch(tokens.data(), tokens.size())) return false;
        return true;
    }
    uint32_t lookup(const TrialFlags& flags, const std::vector<uint32_t>& full_text, uint32_t want, uint32_t* out, bool* used_fallback = nullptr) {
        if (used_fallback) *used_fallback = false;
        if (!flags.d05) return d01_.lookup(full_text, want, out);
        if (!sam_.overflow() && sam_.text() == full_text && sam_.lookup(want, out)) return sam_.match_length();
        // Fallback when SAM has no repeat or exceeded its configured state budget.
        if (used_fallback) *used_fallback = true;
        ++fallbacks_;
        return d01_.lookup(full_text, want, out);
    }
    // Lookup that reports SAM miss/overflow separately for metrics.
    uint32_t sam_lookup(uint32_t want, uint32_t* out, bool& fell_back) {
        fell_back = false;
        if (!sam_.overflow() && sam_.lookup(want, out)) return sam_.match_length();
        fell_back = true; ++fallbacks_;
        return 0;
    }
    const IncrementalSuffixAutomaton& sam() const { return sam_; }
    const D01CopyIndex& d01() const { return d01_; }
    uint64_t fallbacks() const { return fallbacks_; }
    bool truncated(size_t n) { d01_.reset(); return sam_.truncate(n); }
    void reset_session() { sam_.clear(); d01_.reset(); fallbacks_ = 0; }
    bool overflow() const { return sam_.overflow(); }
private:
    IncrementalSuffixAutomaton sam_;
    D01CopyIndex d01_;
    uint64_t fallbacks_ = 0;
};

// Simple deterministic draft-only baseline for D05 comparison: bigram most
// frequent next token from committed history, ties lowest token. It is an
// actual CPU predictor, not DFly2.1 and not a device result.
inline uint32_t bigram_draft(const std::vector<uint32_t>& t, uint32_t want, uint32_t* out) {
    if (t.size() < 2u || want == 0u) return 0u;
    const uint32_t ctx = t.back();
    uint32_t best_tok = UINT32_MAX, best_count = 0;
    // deterministic small scan of history
    for (size_t i = 0; i + 1u < t.size(); ++i) {
        if (t[i] != ctx) continue;
        const uint32_t tok = t[i + 1u];
        uint32_t c = 0;
        for (size_t j = 0; j + 1u < t.size(); ++j) if (t[j] == ctx && t[j + 1u] == tok) ++c;
        if (c > best_count || (c == best_count && tok < best_tok)) { best_count = c; best_tok = tok; }
    }
    if (best_count == 0 || best_tok == UINT32_MAX) return 0u;
    out[0] = best_tok;
    for (uint32_t i = 1; i < want; ++i) out[i] = best_tok; // repeat prediction
    return 1u;
}

}  // namespace vegajet::hy41::trials
