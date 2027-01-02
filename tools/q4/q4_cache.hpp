// SPDX-License-Identifier: AGPL-3.0-only
// Prefill with a prefix cache. A prompt whose beginning was computed before continues from a snapshot.
// The delta network keeps one running state per layer that cannot be cut back, so snapshots are taken at fixed places: every kSpan tokens
// and at the last multiple of kAlign before the end of the prompt. A node owns the running state at its end and the attention rows of its
// own span only; earlier rows belong to its parents. Everything stays in the memory of the card that uses it.
#pragma once
#include <functional>
#include <list>
#include <memory>

#include "tools/q4/q4_park.hpp"
#include "tools/q4/q4_runtime.hpp"

namespace vegajet::q4 {

class PrefixCache {
public:
    static constexpr uint32_t kSpan = 512, kAlign = 32;  // Keep snapshot alignment independent of prefill width.
    struct Stats { uint64_t prompts = 0, tokens = 0, reused = 0, saved = 0, evicted = 0; double restore_ms = 0, save_ms = 0; } st;

    // bytes: memory per card for snapshots; 0 turns the cache off.
    // every: tokens between two snapshots. Most of a snapshot is the running state, so long prompts need them far apart.
    PrefixCache(Q4Instance& e, size_t bytes, uint32_t every = kSpan) : base_span(every), span(every), eng(e) {
        if (every < kAlign || every % kAlign) vjhsa::die("prefix cache: bad snapshot distance");
        if (lk::enabled() && bytes) vjhsa::die("LastKV prefix snapshots have not been qualified");
        if (!bytes) return;
        for (uint32_t r = 0; r < eng.ranks; ++r) {
            size_t need = 0;
            for (const Region& x : regions(r, 0, every, 2u * every, eng.cfg.has_mtp)) need += x.bytes;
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

    std::function<void(bool)> watch;  // called before and after the copies of a pinned start, which have no time limit of their own
    ParkStore* park = nullptr;         // starts and chats kept on the SSD, see open_park()

    // Turns parking on. model: the files whose content decides the state. The key also covers the split and the cache format.
    // tag: everything outside the model files that decides what the numbers of a state are (engine build, kernels, lossy switches).
    void open_park(const std::string& folder, uint64_t budget, const std::vector<std::string>& model, uint64_t tag = 0) {
        if(lk::enabled()) vjhsa::die("LastKV forbids mutable cache parking");
        uint64_t key = ParkStore::mix(1, &tag, sizeof tag);  // raise the 1 when the file layout changes what the state means
        for (const std::string& f : model) {
            std::vector<uint8_t> b(4u << 20);
            const int fd = ::open(f.c_str(), O_RDONLY | O_CLOEXEC);
            const ssize_t n = fd < 0 ? -1 : pread(fd, b.data(), b.size(), 0);
            struct stat st_{};
            if (n <= 0 || fstat(fd, &st_)) vjhsa::die("park: cannot read " + f);
            ::close(fd);
            const uint64_t size = uint64_t(st_.st_size);
            key = ParkStore::mix(ParkStore::mix(key, b.data(), size_t(n)), &size, sizeof size);
        }
        for (const RankState& R : eng.rs) {
            const std::array<uint64_t, 12> x{R.packed, R.w.shard.kv, R.w.shard.lin_qk, R.w.shard.lin_v, kPackKey, kPackValue, kPackIdx, kRawRing,
                                             R.full_cache.size(), R.lin_cache.size(), eng.cfg.has_mtp, eng.cfg.has_ple};
            key = ParkStore::mix(key, x.data(), sizeof x);
        }
        // Ordinary memory, not registered with the cards: the drive cannot use the driver's own pools directly, and registered memory
        // lets the driver stop the queues of all cards whenever the system moves those pages. The copies go through the engine's own buffer.
        auto* two = static_cast<uint8_t*>(std::aligned_alloc(ParkStore::kPage, 2u * ParkStore::kPart));
        if (!two) vjhsa::die("park: no memory");
        own_park = std::make_unique<ParkStore>(folder, budget, key, two, [this](void* d, const void* f, size_t n) { eng.sys->from_device(d, f, n); },
                                               [this](void* d, const void* f, size_t n) { eng.sys->to_device(d, f, n); });
        park = own_park.get();
    }
    // Keeps an idle chat, prompt and reply, on the SSD. Like remember(), it computes from the last snapshot on. Returns the tokens now covered.
    uint32_t park_chat(uint32_t sid, const std::vector<int32_t>& turn, uint32_t chunk, bool with_mtp) {
        if (!park || turn.size() <= kAlign) return 0;
        const uint32_t end = uint32_t(turn.size() - 1u) / kAlign * kAlign;
        const std::vector<int32_t> part(turn.begin(), turn.begin() + end + 1u);
        const Stats before = st;
        const uint64_t files = park->st.stored;
        park_at = end;
        prefill(sid, part, chunk, with_mtp);
        park_at = 0;
        st.prompts = before.prompts, st.tokens = before.tokens, st.reused = before.reused;
        if (park->st.stored != files) return end;
        const auto* x = park->find(part, with_mtp && eng.cfg.has_mtp, 0);
        return x && x->toks.size() == end ? end : 0u;
    }
    // Tokens of this turn that a parked copy would not have to compute again: from the cards or from a file.
    uint32_t covered(const std::vector<int32_t>& turn, bool with_mtp) {
        if (turn.size() <= kAlign) return 0;
        const uint32_t end = uint32_t(turn.size() - 1u) / kAlign * kAlign;
        const std::vector<int32_t> part(turn.begin(), turn.begin() + end + 1u);
        with_mtp = with_mtp && eng.cfg.has_mtp;
        const Node* n = base.empty() ? nullptr : find(part, with_mtp);
        const auto* x = park ? park->find(part, with_mtp, 0) : nullptr;
        return std::max(n ? n->end : 0u, x ? uint32_t(x->toks.size()) : 0u);
    }
    // For checks: bytes in which the states of two chats differ, both computed up to the same place. end: rows compared, a multiple of 4.
    size_t differing(uint32_t a, uint32_t b, uint32_t end, bool mtp) const {
        size_t bad = 0;
        std::vector<uint8_t> x, y;
        eng.heads_home(a), eng.heads_home(b);
        for (uint32_t r = 0; r < eng.ranks; ++r) {
            const auto p = regions(r, a, 0, end, mtp), q = regions(r, b, 0, end, mtp);
            for (size_t i = 0; i < p.size(); ++i) {
                x.resize(p[i].bytes), y.resize(p[i].bytes);
                eng.sys->from_device(x.data(), p[i].p, x.size()), eng.sys->from_device(y.data(), q[i].p, y.size());
                size_t n = 0;
                for (size_t k = 0; k < x.size(); ++k) n += x[k] != y[k];
                if (n) std::printf("  card %u, piece %zu of %zu: %zu of %zu bytes differ\n", r, i, p.size(), n, x.size());
                bad += n;
            }
        }
        return bad;
    }
    size_t capacity() const { return base.empty() ? 0 : slots; }
    size_t bytes_per_snapshot() const { return base.empty() ? 0 : *std::max_element(slot_bytes.begin(), slot_bytes.end()); }
    size_t used() const { return nodes.size(); }
    uint32_t every() const { return base_span; }
    void clear() {
        for (auto i = nodes.begin(); i != nodes.end();) { if (!i->own.empty()) { i->children = 0; ++i; continue; } free_slots.push_back(i->slot); i = nodes.erase(i); }
    }

    // Computes the prompt into chat `sid` and returns the first new token. with_mtp also fills the cache of the draft layer and leaves the
    // last hidden row in mtp_h_saved.
    // between: called after every chunk but the last, when the step buffers are free, for example to serve other chats.
    // Reads prompt[0 .. end) once and keeps it as one block with its own memory that is never evicted, for a long start that all chats share.
    // Needs an unused chat. end: a multiple of kAlign, smaller than the prompt.
    void pin(uint32_t sid, const std::vector<int32_t>& prompt, uint32_t end) {
        if (base.empty() || !nodes.empty() || !end || end % kAlign || end >= prompt.size()) vjhsa::die("prefix cache: this start cannot be pinned");
        span = ~0u;
        const std::vector<int32_t> part(prompt.begin(), prompt.begin() + end + 1u);
        const auto* file = park ? park->find(part, eng.cfg.has_mtp, end - 1u) : nullptr;
        if (file && unpark(sid, *file)) save(sid, prompt, nullptr, end, eng.cfg.has_mtp);
        else {
            prefill(sid, part, kMaxBatch, true);
            if (park && nodes.size() == 1u) {
                ParkStore::Spans all;
                for (uint32_t r = 0; r < eng.ranks; ++r) {
                    size_t n = 0;
                    for (const Region& x : regions(r, sid, 0, end, nodes.front().mtp)) n += x.bytes;
                    all.push_back({{nodes.front().own[r], n}});
                }
                guarded([&] { return park->store(nodes.front().toks, nodes.front().mtp, all); });
            }
        }
        span = base_span;
        for (auto& r : eng.rs) if (r.index_cache.sample) r.index_cache.sample->pinned = end;
        if (nodes.size() != 1u || nodes.front().end != end) vjhsa::die("prefix cache: pinning failed");
    }
    int32_t prefill(uint32_t sid, const std::vector<int32_t>& prompt, uint32_t chunk, bool with_mtp, const std::function<void()>& between = {}) {
        const uint32_t P = uint32_t(prompt.size());
        // Legacy callers (including swarm) request the normal batch width.
        if (chunk == kMaxBatch) chunk = prefill_chunk;
        if (!chunk || chunk > prefill_chunk) vjhsa::die("prefill: invalid chunk size");
        if (!P || P > eng.max_seq) vjhsa::die("prefill: prompt is empty or too long");
        with_mtp = with_mtp && eng.cfg.has_mtp;
        // Both cold starts and restores replace the entire running state.
        for (auto& r : eng.rs) r.gdn.discard(sid);
        eng.heads_replaced(sid);
        ++st.prompts; st.tokens += P;
        Node* at = base.empty() ? nullptr : find(prompt, with_mtp);
        uint32_t pos = 0;
        const auto t0 = std::chrono::steady_clock::now();
        // A parked start is used if it covers clearly more than the snapshots on the cards.
        if (const uint32_t have = at ? at->end : 0u; park && span == base_span)
            if (const auto* file = park->find(prompt, with_mtp, size_t(have) + park->min_gain)) {
                const uint32_t end = uint32_t(file->toks.size());
                if (unpark(sid, *file)) pos = end, at = nullptr;
            }
        const bool parked = pos != 0;
        if (at || parked) {
            if (at) restore(sid, *at, with_mtp), pos = at->end;
            st.reused += pos;
            st.restore_ms += ms_since(t0);
            auto& h = eng.seq_tok_hist[sid];
            h.assign(prompt.begin(), prompt.begin() + pos);
            for (auto& R : eng.rs) R.d_pend_n[sid] = 0u;
            if (park_at == pos) keep(sid, prompt, pos, with_mtp);  // before the next line changes the draft layer
            // The draft layer's row end-1 depends on the token after the snapshot: compute it for this prompt.
            if (with_mtp) eng.mtp_step_batch({{sid, pos - 1u, prompt[pos]}}, false, nullptr, false, 1);
        } else {
            for (auto& r : eng.rs) r.index_cache.invalidate();
            eng.reset_seq(sid);
        }
        const uint32_t last_snap = (P - 1u) / kAlign * kAlign;
        bool snapping = !base.empty() && !parked;  // a later node must not skip rows, and those of a file have no node
        int32_t first = 0;
        while (pos < P) {
            // Stop at every place where a snapshot is due.
            uint32_t stop = P;
            if (snapping || park_at) {
                const uint32_t due = std::min((pos / span + 1u) * span, pos < last_snap ? last_snap : P);
                stop = std::min(stop, due);
            }
            const uint32_t n = std::min(chunk, stop - pos);
            const bool hit = park_at && pos + n == park_at;
            std::vector<BatchToken> b;
            b.reserve(n);
            for (uint32_t i = 0; i < n; ++i) b.push_back({sid, pos + i, prompt[pos + i]});
            const bool last = pos + n == P;
            const bool snap = snapping && !last && (pos + n == last_snap || (pos + n) % span == 0u);
            // Recorded while this chunk runs: its draft-layer rows, or else the next chunk of the same size.
            const uint32_t m_rows = with_mtp ? (last ? n - 1u : n) : 0u;
            if (m_rows) eng.expect = eng.refresh_shape(m_rows, pos + m_rows - 1u);
            else if (!last && !snap && !hit && pos + 2u * n < P) eng.expect = eng.chunk_shape(n, pos + 2u * n - 1u);
            if (!last) {
                uint32_t due = P;
                if (snapping || park_at) due = std::min(P, std::min(((pos + n) / span + 1u) * span, pos + n < last_snap ? last_snap : P));
                for (uint32_t i = pos + n; i < std::min(due, pos + n + chunk); ++i) eng.batch_ahead.push_back({sid, i, prompt[i]});
            }
            const BatchOut o = eng.step_batch(b, last);
            if (last) first = int32_t(o.tokens.back());
            if (with_mtp) {
                if (last || snap || hit) eng.copy_res_hc_to_saved(1u, n - 1u);
                // Row i of the chunk pairs with the token after it; its hidden state is still in res_hc.
                std::vector<BatchToken> m;
                for (uint32_t i = 0; i < n && pos + i + 1u < P; ++i) m.push_back({sid, pos + i, prompt[pos + i + 1u]});
                if (!last && !snap && !hit && pos + 2u * n < P) eng.expect = eng.chunk_shape(n, pos + 2u * n - 1u);
                if (!m.empty()) eng.mtp_step_batch(m, false, nullptr, false, 0);
                eng.expect.reset();
            }
            pos += n;
            if (snap) {
                Node* n = save(sid, prompt, at, pos, with_mtp);
                snapping = n != at;  // no free place: a later node must not skip rows
                at = n;
            }
            if (hit) keep(sid, prompt, pos, with_mtp);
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
        std::vector<uint8_t*> own{};  // pinned: its memory per card instead of a slot
    };
    std::unique_ptr<ParkStore> own_park;
    uint32_t park_at = 0;              // park_chat(): write the file when the chat is computed up to here
    uint32_t base_span, span;          // distance of the snapshots; no regular ones while pinning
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
            if (!R.w.shard.kv) {  // VJ_Q4_SCAN_SPLIT: only the index
                if (c.idx_pool) add(c.idx_pool, kPackIdx, size_t(sid) * (eng.max_seq / 4u) + from / 4u, (to - from) / 4u, state, draft);
                return;
            }
            const size_t row = size_t(sid) * eng.max_seq + from, n = to - from, heads = R.w.shard.kv;
            add(c.k, R.packed ? heads * kPackKey : 1024u, row, n, state, draft);
            add(c.v, R.packed ? heads * kPackValue : 1024u, row, n, state, draft);
            // Compressed cache: raw index keys live in a ring and only those of the last block are read again (draft layer, state part).
            if (!R.packed) add(c.idx_raw, 256u, row, n, state, draft);
            else if (state) add(c.idx_raw, 256u, size_t(sid) * kRawRing + (from & (kRawRing - 1u)), n, state, draft);
            add(c.idx_pool, R.packed ? kPackIdx : 256u, size_t(sid) * (eng.max_seq / 4u) + from / 4u, n / 4u, state, draft);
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

    template <class F> bool guarded(F f) {
        if (watch) watch(true);
        const bool ok = f();
        if (watch) watch(false);
        return ok;
    }
    ParkStore::Spans pieces(uint32_t sid, uint32_t end, bool mtp) const {
        ParkStore::Spans all(eng.ranks);
        for (uint32_t r = 0; r < eng.ranks; ++r)
            for (const Region& x : regions(r, sid, 0, end, mtp)) all[r].push_back({x.p, x.bytes});
        return all;
    }
    void keep(uint32_t sid, const std::vector<int32_t>& prompt, uint32_t end, bool mtp) {
        guarded([&] { return park->store({prompt.begin(), prompt.begin() + end}, mtp, pieces(sid, end, mtp)); });
    }
    bool unpark(uint32_t sid, const ParkStore::Entry& x) {
        for (auto& r : eng.rs) r.gdn.discard(sid), r.index_cache.invalidate();
        eng.heads_replaced(sid);
        return guarded([&] { return park->load(x, pieces(sid, uint32_t(x.toks.size()), x.mtp)); });
    }
    struct Copy { uint32_t rank; void *dst; const void* src; size_t bytes; };
    // Pinned starts are large. Asynchronous copies of about 1 MB sometimes never ended, even one per card at a time, so these are blocking ones.
    void run_in_turn(const std::vector<Copy>& c) {
        if (watch) watch(true);
        for (const Copy& x : c) eng.sys->copy(x.dst, x.src, x.bytes);
        if (watch) watch(false);
    }
    void run(const std::vector<Copy>& c) {
        hsa_signal_store_relaxed(done, hsa_signal_value_t(c.size()));
        for (const Copy& x : c) {
            const hsa_agent_t g = eng.sys->gpus[eng.rs[x.rank].q.dev];
            vjhsa::check(hsa_amd_memory_async_copy(x.dst, g, x.src, g, x.bytes, 0, nullptr, done), "async copy");
        }
        // An error leaves a negative value behind.
        const auto t0 = std::chrono::steady_clock::now();
        while (hsa_signal_wait_scacquire(done, HSA_SIGNAL_CONDITION_LT, 1, 1000000, HSA_WAIT_STATE_ACTIVE) > 0)
            if (ms_since(t0) > 10000.0) {
                size_t all = 0, big = 0;
                for (const Copy& x : c) all += x.bytes, big = std::max(big, x.bytes);
                if (c.size() <= eng.ranks) for (const Copy& x : c) std::fprintf(stderr, "copy card %u to %p from %p, %zu bytes\n", x.rank, x.dst, x.src, x.bytes);
                vjhsa::die("prefix cache: " + std::to_string(hsa_signal_load_scacquire(done)) + " of " + std::to_string(c.size()) + " copies open after 10 s, " + std::to_string(all) + " bytes, largest " + std::to_string(big));
            }
        if (hsa_signal_load_scacquire(done) != 0) vjhsa::die("prefix cache: copy failed");
    }
    // Appends the copies between a chat and a node. The node's layout is fixed by its own span and mtp flag.
    void plan(std::vector<Copy>& out, uint32_t sid, const Node& n, bool to_node, bool state, bool mtp) const {
        for (uint32_t r = 0; r < eng.ranks; ++r) {
            uint8_t* s = n.own.empty() ? base[r] + size_t(n.slot) * slot_bytes[r] : n.own[r];
            for (const Region& x : regions(r, sid, n.begin, n.end, n.mtp)) {
                if ((!x.state || state) && (!x.draft || mtp)) out.push_back(to_node ? Copy{r, s, x.p, x.bytes} : Copy{r, x.p, s, x.bytes});
                s += x.bytes;
            }
        }
    }
    void restore(uint32_t sid, Node& leaf, bool mtp) {
        for (auto& r : eng.rs) r.index_cache.invalidate();
        std::vector<Copy> c;
        for (Node* n = &leaf; n; n = n->parent) {
            n->used = ++clock;
            plan(c, sid, *n, false, n == &leaf, mtp);
        }
        bool large = false;
        for (const Node* n = &leaf; n; n = n->parent) large |= !n->own.empty();
        // Thousands of asynchronous copies at once have never been tried: long chains go one by one.
        if (large || c.size() > 1500u) run_in_turn(c);
        else run(c);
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
        if (span != base_span) {
            nodes.push_back(Node{parent, {prompt.begin() + begin, prompt.begin() + end}, begin, end, 0u, 0u, ++clock, mtp});
            for (uint32_t r = 0; r < eng.ranks; ++r) {
                size_t need = 0;
                for (const Region& x : regions(r, sid, begin, end, mtp)) need += x.bytes;
                nodes.back().own.push_back(reinterpret_cast<uint8_t*>(eng.rs[r].q.alloc(need)));
            }
            std::vector<Copy> c;
            plan(c, sid, nodes.back(), true, true, mtp);
            run_in_turn(c);
            return &nodes.back();
        }
        if (free_slots.empty()) {
            auto old = nodes.end();
            for (auto i = nodes.begin(); i != nodes.end(); ++i)
                if (!i->children && i->own.empty() && &*i != parent && (old == nodes.end() || i->used < old->used)) old = i;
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
