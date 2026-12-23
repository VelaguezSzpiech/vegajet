// SPDX-License-Identifier: AGPL-3.0-only
// Prefill with a prefix cache. A prompt whose beginning was computed before continues from a snapshot.
// The delta network keeps one running state per layer that cannot be cut back, so snapshots are taken at fixed places: every kSpan tokens
// and at the last multiple of kAlign before the end of the prompt. A node owns the running state at its end and the attention rows of its
// own span only; earlier rows belong to its parents. Everything stays in the memory of the card that uses it.
#pragma once
#include <functional>
#include <list>
#include <memory>

#include "tools/q4/q4_runtime.hpp"

namespace vegajet::q4 {

class PrefixCache {
public:
    static constexpr uint32_t kSpan = 512, kAlign = 32;  // kAlign: whole attention blocks (4 tokens) and whole chunks
    struct Stats { uint64_t prompts = 0, tokens = 0, reused = 0, saved = 0, evicted = 0; double restore_ms = 0, save_ms = 0; } st;

    // bytes: memory per card for snapshots; 0 turns the cache off.
    PrefixCache(Q4Instance& e, size_t bytes) : eng(e) {
        if (!bytes) return;
        for (uint32_t r = 0; r < eng.ranks; ++r) {
            size_t need = 0;
            for (const Region& x : regions(r, 0, kSpan, 2u * kSpan, eng.cfg.has_mtp)) need += x.bytes;
            slot_bytes.push_back(need);
            slots = std::min(slots, bytes / need);
        }
        if (!slots) vjhsa::die("prefix cache: smaller than one snapshot");
        for (uint32_t r = 0; r < eng.ranks; ++r) base.push_back(reinterpret_cast<uint8_t*>(eng.rs[r].q.alloc(slots * slot_bytes[r])));
        for (size_t i = slots; i-- > 0;) free_slots.push_back(uint32_t(i));
        vjhsa::check(hsa_signal_create(0, 0, nullptr, &done), "signal");
    }
    PrefixCache(const PrefixCache&) = delete;
    ~PrefixCache() { if (!base.empty()) hsa_signal_destroy(done); }

    size_t capacity() const { return base.empty() ? 0 : slots; }
    size_t bytes_per_snapshot() const { return base.empty() ? 0 : *std::max_element(slot_bytes.begin(), slot_bytes.end()); }
    size_t used() const { return nodes.size(); }
    void clear() {
        for (Node& n : nodes) free_slots.push_back(n.slot);
        nodes.clear();
    }

    // Computes the prompt into chat `sid` and returns the first new token. with_mtp also fills the cache of the draft layer and leaves the
    // last hidden row in mtp_h_saved.
    // between: called after every chunk but the last, when the step buffers are free, for example to serve other chats.
    int32_t prefill(uint32_t sid, const std::vector<int32_t>& prompt, uint32_t chunk, bool with_mtp, const std::function<void()>& between = {}) {
        const uint32_t P = uint32_t(prompt.size());
        if (!P || P > eng.max_seq) vjhsa::die("prefill: prompt is empty or too long");
        with_mtp = with_mtp && eng.cfg.has_mtp;
        ++st.prompts; st.tokens += P;
        Node* at = base.empty() ? nullptr : find(prompt, with_mtp);
        uint32_t pos = 0;
        if (at) {
            const auto t0 = std::chrono::steady_clock::now();
            restore(sid, *at, with_mtp);
            pos = at->end;
            st.reused += pos;
            st.restore_ms += ms_since(t0);
            auto& h = eng.seq_tok_hist[sid];
            h.assign(prompt.begin(), prompt.begin() + pos);
            for (auto& R : eng.rs) R.d_pend_n[sid] = 0u;
            // The draft layer's row end-1 depends on the token after the snapshot: compute it for this prompt.
            if (with_mtp) eng.mtp_step_batch({{sid, pos - 1u, prompt[pos]}}, false, nullptr, false, 1);
        } else {
            eng.reset_seq(sid);
        }
        const uint32_t last_snap = (P - 1u) / kAlign * kAlign;
        bool snapping = !base.empty();
        int32_t first = 0;
        while (pos < P) {
            // Stop at every place where a snapshot is due.
            uint32_t stop = P;
            if (snapping) {
                const uint32_t due = std::min((pos / kSpan + 1u) * kSpan, pos < last_snap ? last_snap : P);
                stop = std::min(stop, due);
            }
            const uint32_t n = std::min(chunk, stop - pos);
            std::vector<BatchToken> b;
            b.reserve(n);
            for (uint32_t i = 0; i < n; ++i) b.push_back({sid, pos + i, prompt[pos + i]});
            const bool last = pos + n == P;
            const bool snap = snapping && !last && (pos + n == last_snap || (pos + n) % kSpan == 0u);
            // Recorded while this chunk runs: its draft-layer rows, or else the next chunk of the same size.
            const uint32_t m_rows = with_mtp ? (last ? n - 1u : n) : 0u;
            if (m_rows) eng.expect = eng.refresh_shape(m_rows, pos + m_rows - 1u);
            else if (!last && !snap && pos + 2u * n < P) eng.expect = eng.chunk_shape(n, pos + 2u * n - 1u);
            if (!last) {
                uint32_t due = P;
                if (snapping) due = std::min(P, std::min(((pos + n) / kSpan + 1u) * kSpan, pos + n < last_snap ? last_snap : P));
                for (uint32_t i = pos + n; i < std::min(due, pos + n + chunk); ++i) eng.batch_ahead.push_back({sid, i, prompt[i]});
            }
            const BatchOut o = eng.step_batch(b, last);
            if (last) first = int32_t(o.tokens.back());
            if (with_mtp) {
                if (last || snap) eng.copy_res_hc_to_saved(1u, n - 1u);
                // Row i of the chunk pairs with the token after it; its hidden state is still in res_hc.
                std::vector<BatchToken> m;
                for (uint32_t i = 0; i < n && pos + i + 1u < P; ++i) m.push_back({sid, pos + i, prompt[pos + i + 1u]});
                if (!last && !snap && pos + 2u * n < P) eng.expect = eng.chunk_shape(n, pos + 2u * n - 1u);
                if (!m.empty()) eng.mtp_step_batch(m, false, nullptr, false, 0);
                eng.expect.reset();
            }
            pos += n;
            if (snap) {
                Node* n = save(sid, prompt, at, pos, with_mtp);
                snapping = n != at;  // no free place: a later node must not skip rows
                at = n;
            }
            if (between && !last) between();
        }
        return first;
    }

    // Keeps a finished turn, prompt and reply, for the next one. Call it when the chat is idle: chat `sid` is computed again from the last
    // snapshot on, because the running state after a reply seldom ends at a place where a snapshot is allowed. Returns the tokens now covered.
    uint32_t remember(uint32_t sid, const std::vector<int32_t>& turn, uint32_t chunk, bool with_mtp) {
        if (base.empty() || turn.size() <= kAlign) return 0;
        const uint32_t end = uint32_t(turn.size() - 1u) / kAlign * kAlign;
        const std::vector<int32_t> part(turn.begin(), turn.begin() + end + 1u);  // the draft layer needs the token after the snapshot
        if (const Node* n = find(part, with_mtp && eng.cfg.has_mtp); n && n->end == end) return end;
        const Stats before = st;
        prefill(sid, part, chunk, with_mtp);
        st.prompts = before.prompts, st.tokens = before.tokens, st.reused = before.reused;  // not a request of a user
        const Node* n = find(part, with_mtp && eng.cfg.has_mtp);
        return n ? n->end : 0u;
    }

private:
    struct Region { uint8_t* p; size_t bytes; bool state, draft; };
    struct Node {
        Node* parent;
        std::vector<int32_t> toks;  // tokens begin..end-1
        uint32_t begin, end, slot;
        uint32_t children = 0;
        uint64_t used = 0;
        bool mtp;
    };
    Q4Instance& eng;
    std::vector<uint8_t*> base;        // per card
    std::vector<size_t> slot_bytes;    // per card
    size_t slots = 1u << 20;
    std::vector<uint32_t> free_slots;
    std::list<Node> nodes;             // addresses stay valid
    uint64_t clock = 0;
    hsa_signal_t done{};

    static double ms_since(std::chrono::steady_clock::time_point t) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count();
    }

    // Parts of a snapshot in fixed order. The attention row at `end - 1` of the draft layer depends on the token after the snapshot, and so
    // does its block of 4. Hence a node keeps the draft layer's rows begin-4 .. end-4, which are final, and its last block apart.
    std::vector<Region> regions(uint32_t r, uint32_t sid, uint32_t begin, uint32_t end, bool mtp) const {
        const RankState& R = eng.rs[r];
        std::vector<Region> v;
        auto add = [&](uint64_t p, size_t each, size_t index, size_t count, bool state, bool draft) {
            if (count) v.push_back({reinterpret_cast<uint8_t*>(p) + index * each, count * each, state, draft});
        };
        auto rows = [&](const RankState::FullCache& c, uint32_t from, uint32_t to, bool state, bool draft) {
            const size_t row = size_t(sid) * eng.max_seq + from, n = to - from;
            add(c.k, 1024u, row, n, state, draft);
            add(c.v, 1024u, row, n, state, draft);
            add(c.idx_raw, 256u, row, n, state, draft);
            add(c.idx_pool, 256u, size_t(sid) * (eng.max_seq / 4u) + from / 4u, n / 4u, state, draft);
        };
        for (const auto& c : R.full_cache) rows(c, begin, end, false, false);
        if (mtp) {
            rows(R.mtp_cache, begin ? begin - 4u : 0u, end - 4u, false, true);
            rows(R.mtp_cache, end - 4u, end, true, true);
            add(R.mtp_h_saved, size_t(kHcDim) * 4u, 0, 1, true, true);
        }
        const size_t conv = 4u * size_t(2u * R.w.shard.lin_qk + R.w.shard.lin_v) * kLinHeadDim * 4u;
        const size_t ssm = size_t(R.w.shard.lin_v) * kLinHeadDim * kLinHeadDim * 4u;
        for (const auto& c : R.lin_cache) add(c.conv, conv, sid, 1, true, false), add(c.ssm, ssm, sid, 1, true, false);
        if (eng.cfg.has_ple) add(R.ple_conv_cache, size_t(kPleConvHist) * kHcDim * 4u, sid, 1, true, false);
        return v;
    }

    struct Copy { uint32_t rank; void *dst; const void* src; size_t bytes; };
    void run(const std::vector<Copy>& c) {
        hsa_signal_store_relaxed(done, hsa_signal_value_t(c.size()));
        for (const Copy& x : c) {
            const hsa_agent_t g = eng.sys->gpus[eng.rs[x.rank].q.dev];
            vjhsa::check(hsa_amd_memory_async_copy(x.dst, g, x.src, g, x.bytes, 0, nullptr, done), "async copy");
        }
        // An error leaves a negative value behind.
        while (hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, UINT64_MAX, HSA_WAIT_STATE_ACTIVE) > 0) {}
        if (hsa_signal_load_scacquire(done) != 0) vjhsa::die("prefix cache: copy failed");
    }
    // Appends the copies between a chat and a node. The node's layout is fixed by its own span and mtp flag.
    void plan(std::vector<Copy>& out, uint32_t sid, const Node& n, bool to_node, bool state, bool mtp) const {
        for (uint32_t r = 0; r < eng.ranks; ++r) {
            uint8_t* s = base[r] + size_t(n.slot) * slot_bytes[r];
            for (const Region& x : regions(r, sid, n.begin, n.end, n.mtp)) {
                if ((!x.state || state) && (!x.draft || mtp)) out.push_back(to_node ? Copy{r, s, x.p, x.bytes} : Copy{r, x.p, s, x.bytes});
                s += x.bytes;
            }
        }
    }
    void restore(uint32_t sid, Node& leaf, bool mtp) {
        std::vector<Copy> c;
        for (Node* n = &leaf; n; n = n->parent) {
            n->used = ++clock;
            plan(c, sid, *n, false, n == &leaf, mtp);
        }
        run(c);
    }
    Node* find(const std::vector<int32_t>& prompt, bool mtp) {
        // Follow the tree from the start; at least one token must remain to be computed.
        Node *best = nullptr, *at = nullptr;
        for (bool more = true; more;) {
            more = false;
            Node* next = nullptr;
            for (Node& n : nodes)
                if (n.parent == at && n.end < prompt.size() && (n.mtp || !mtp) && (!next || n.end > next->end) &&
                    std::equal(n.toks.begin(), n.toks.end(), prompt.begin() + n.begin)) next = &n;
            if (next) best = at = next, more = true;
        }
        return best;
    }
    Node* save(uint32_t sid, const std::vector<int32_t>& prompt, Node* parent, uint32_t end, bool mtp) {
        const auto t0 = std::chrono::steady_clock::now();
        const uint32_t begin = parent ? parent->end : 0u;
        mtp = mtp && (!parent || parent->mtp);
        for (Node& n : nodes)  // the same text again, for example without the draft layer the first time
            if (n.parent == parent && n.end == end && (n.mtp || !mtp) && std::equal(n.toks.begin(), n.toks.end(), prompt.begin() + begin)) return &n;
        if (parent) parent->used = ++clock;
        if (free_slots.empty()) {
            auto old = nodes.end();
            for (auto i = nodes.begin(); i != nodes.end(); ++i)
                if (!i->children && &*i != parent && (old == nodes.end() || i->used < old->used)) old = i;
            if (old == nodes.end()) return parent;  // one long prompt fills the cache: its later parts stay uncached
            free_slots.push_back(old->slot);
            if (old->parent) --old->parent->children;
            nodes.erase(old);
            ++st.evicted;
        }
        nodes.push_back(Node{parent, {prompt.begin() + begin, prompt.begin() + end}, begin, end, free_slots.back(), 0u, ++clock, mtp});
        free_slots.pop_back();
        if (parent) ++parent->children;
        std::vector<Copy> c;
        plan(c, sid, nodes.back(), true, true, mtp);
        run(c);
        ++st.saved;
        st.save_ms += ms_since(t0);
        return &nodes.back();
    }
};

}  // namespace vegajet::q4
