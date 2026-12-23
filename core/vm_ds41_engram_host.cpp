// SPDX-License-Identifier: AGPL-3.0-only
#include "core/vm_ds41_engram_host.hpp"

#include "core/engram_io.hpp"
#include "core/ds41_engram_overlay.hpp"
#include "core/vj_engram_iouring.hpp"
#include "core/vj_engram_t0_prefetch.hpp"
#include "core/vj_engram_deep_prefetch.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <sys/stat.h>

namespace vegajet::vmds41 {

struct EngramHost::Impl {
    vj::HashTables tables;
    vj::EngramStreamer streamer;
    std::vector<vj::TableSource> sources;
    std::vector<uint16_t> scalar_bf16;  // M=1 row decode scratch, allocated at open
    EngramHostConfig cfg;
    uint64_t ticket = 0;
    bool pending = false;  // streamer ticket from begin() or prefetch_batch()
    bool open = false;
    // t0 async prefetch (VJ_DS41_ENGRAM_T0=1): one batched submission for every Engram layer, joined per layer.
    vj::T0Prefetcher t0;
    bool t0_on = false;     // VJ_DS41_ENGRAM_T0=1 serves begin()/rows()
    bool t0_open = false;   // T0Prefetcher armed (env route or lazily by prefetch_batch())
    bool t0_pending = false;
    // Batch state (prefetch_batch()/rows_batch()).
    bool batch_t0 = false;
    bool batch_streamer = false;
    uint32_t batch_m = 0;
    bool speculative = false;
    uint64_t adoptions = 0;
    uint32_t ticket_rows = 0; // physical T0 extent; a verified hint prefix may be shorter
    std::vector<uint32_t> hint_rows; // actual submitted [token][layer][column] ids
    uint32_t batch_pos = 0;
    uint32_t next_pos = 0;
    uint64_t batch_tokens_total = 0;
    std::array<uint32_t, 16> batch_ids{};  // idempotent prefetch_batch(): same M/pos/ids keeps the in-flight I/O
    uint64_t batch_anc = 0;                 // W88: 0 = linear batch, else the tree topology of the in-flight batch

    // VJ_DS41_ENGRAM_DEEP_PREFETCH=1: multi-ticket (2..4 deep) prefetcher with hot L1 ring cache.
    std::unique_ptr<vj::DeepPrefetcher> deep;
    bool deep_on = false;
    bool deep_open = false;
    int deep_batch_ticket = -1;
    int deep_step_ticket = -1;
    uint32_t deep_batch_m = 0, deep_batch_pos = 0;
    uint64_t deep_batch_anc = 0;
    std::array<uint32_t, 16> deep_batch_ids{};
    struct Lookahead {
        int ticket = -1;
        uint32_t M = 0, pos = 0;
        std::vector<uint32_t> ids;
    };
    std::vector<Lookahead> lookahead;
    std::vector<int> deep_hints;
    uint64_t deep_adoptions = 0;
    // Hot-ngram next-token table (direct-mapped 4-gram + bigram) used only to prefetch the
    // predicted next token's Engram rows one step ahead.  Prediction never enters the real hash
    // history: an actual begin()/prefetch_batch() overwrites the positional cache before hashing.
    static constexpr size_t kPredSlots = size_t(1) << 18;
    std::vector<uint64_t> pred_k4_tag, pred_k2_tag;
    std::vector<int32_t> pred_k4_next, pred_k2_next;
    std::vector<int32_t> deep_seq;
    static uint64_t mix64a(uint64_t k) {
        k ^= k >> 33; k *= 0xff51afd7ed558ccdull; k ^= k >> 33; k *= 0xc4ceb9fe1a85ec53ull; k ^= k >> 33;
        return k;
    }
    void pred_clear() {
        if (!pred_k4_tag.empty()) std::fill(pred_k4_tag.begin(), pred_k4_tag.end(), 0);
        if (!pred_k2_tag.empty()) std::fill(pred_k2_tag.begin(), pred_k2_tag.end(), 0);
    }
    void pred_init() {
        if (pred_k4_tag.empty()) {
            pred_k4_tag.assign(kPredSlots, 0);
            pred_k2_tag.assign(kPredSlots, 0);
            pred_k4_next.assign(kPredSlots, -1);
            pred_k2_next.assign(kPredSlots, -1);
        }
    }
    static uint64_t pred_k4_key(const int32_t* t) {
        return mix64a((uint64_t(uint32_t(t[0])) << 32) ^ (uint64_t(uint32_t(t[1])) << 16) ^
                      uint64_t(uint32_t(t[2])) ^ mix64a(uint32_t(t[3])));
    }
    static uint64_t pred_k2_key(const int32_t* t) {
        return mix64a((uint64_t(uint32_t(t[0])) << 32) ^ uint64_t(uint32_t(t[1])));
    }
    void pred_insert(const std::vector<int32_t>& seq, int32_t tok, size_t pos) {
        pred_init();
        if (pos >= 4) {
            const uint64_t key = pred_k4_key(&seq[pos - 4]);
            const size_t idx = key & (kPredSlots - 1);
            pred_k4_tag[idx] = key + 1u;
            pred_k4_next[idx] = tok;
        }
        if (pos >= 2) {
            const uint64_t key = pred_k2_key(&seq[pos - 2]);
            const size_t idx = key & (kPredSlots - 1);
            pred_k2_tag[idx] = key + 1u;
            pred_k2_next[idx] = tok;
        }
    }
    // Commit one token at absolute position `pos` (fills gaps with -1 so a stale gap never predicts).
    void deep_commit(int32_t tok, uint32_t pos) {
        if (deep_seq.size() > pos) deep_seq.resize(pos);
        while (deep_seq.size() < pos) deep_seq.push_back(-1);
        const size_t i = deep_seq.size();
        if (i >= 4 && deep_seq[i - 1] >= 0 && deep_seq[i - 2] >= 0 && deep_seq[i - 3] >= 0 && deep_seq[i - 4] >= 0)
            pred_insert(deep_seq, tok, i);
        else if (i >= 2 && deep_seq[i - 1] >= 0 && deep_seq[i - 2] >= 0)
            pred_insert(deep_seq, tok, i);
        deep_seq.push_back(tok);
    }
    int32_t pred_next() const {
        if (deep_seq.empty() || pred_k4_tag.empty()) return -1;
        const size_t i = deep_seq.size();
        if (i >= 4 && deep_seq[i - 1] >= 0 && deep_seq[i - 2] >= 0 && deep_seq[i - 3] >= 0 && deep_seq[i - 4] >= 0) {
            const uint64_t key = pred_k4_key(&deep_seq[i - 4]);
            const size_t idx = key & (kPredSlots - 1);
            if (pred_k4_tag[idx] == key + 1u && pred_k4_next[idx] >= 0) return pred_k4_next[idx];
        }
        if (i >= 2 && deep_seq[i - 1] >= 0 && deep_seq[i - 2] >= 0) {
            const uint64_t key = pred_k2_key(&deep_seq[i - 2]);
            const size_t idx = key & (kPredSlots - 1);
            if (pred_k2_tag[idx] == key + 1u && pred_k2_next[idx] >= 0) return pred_k2_next[idx];
        }
        return -1;
    }
    bool prefetch_lookahead_impl(const uint32_t* token_ids, uint32_t M, uint32_t pos, std::string* why);
    // Release lookahead entries at positions <= `pos` that were not adopted (stale predictions).
    void drop_stale_lookahead(uint32_t pos) {
        for (auto it = lookahead.begin(); it != lookahead.end();) {
            if (it->pos <= pos || it->ticket < 0 || !deep->ticket_alive(it->ticket)) {
                if (it->ticket >= 0 && deep->ticket_alive(it->ticket)) deep->release(it->ticket);
                it = lookahead.erase(it);
            } else ++it;
        }
    }

    uint32_t max_batch() const { return std::max(1u, std::min(cfg.max_batch, 16u)); }
    bool is_deep() const { return deep_on && deep_open && deep != nullptr; }

    // End one step/chunk: release the active batch/step tickets and intra-step hints.  Lookahead
    // tickets belong to future prompt chunks and survive across end().
    void release_deep_active() {
        if (!deep) return;
        if (deep_batch_ticket >= 0) { deep->release(deep_batch_ticket); deep_batch_ticket = -1; }
        if (deep_step_ticket >= 0) { deep->release(deep_step_ticket); deep_step_ticket = -1; }
        for (int t : deep_hints) if (t >= 0) deep->release(t);
        deep_hints.clear();
        deep_batch_m = 0;
        deep_batch_pos = 0;
        deep_batch_anc = 0;
        deep->poll();
    }
    void release_deep_lookahead() {
        if (!deep) return;
        for (auto& l : lookahead) if (l.ticket >= 0) deep->release(l.ticket);
        lookahead.clear();
        deep->poll();
    }
    void release_deep_all() {
        release_deep_active();
        release_deep_lookahead();
    }

    bool ensure_deep(std::string* why, bool preload_scales) {
        if (deep_open) return true;
        if (sources.empty() || sources.size() > 2) {
            if (why) *why = "the deep Engram prefetcher supports one or two Engram layers";
            return false;
        }
        vj::DeepConfig dc;
        dc.max_positions = max_batch();
        dc.depth = vegajet::vmengine::ds41_engram_deep_depth();
        dc.lru_bytes = cfg.lru_bytes;
        dc.hot_l1_rows = vegajet::vmengine::ds41_engram_hot_l1_rows();
        dc.hot_other_rows = std::max<size_t>(512, dc.hot_l1_rows / 4);
        dc.io_fold_rows = cfg.io_fold_rows;
        dc.submit_on_thread = true;
        dc.preload_scales = preload_scales;
        dc.sector_weights = vegajet::vmengine::ds41_verify_env_truthy("VJ_DS41_ENGRAM_SECTOR_WEIGHTS");
        std::string err;
        if (!deep->open(sources, tables, dc, &err)) {
            if (why) *why = err;
            return false;
        }
        pred_init();
        deep_open = true;
        return true;
    }

    // Join any in-flight t0 step before re-arming the single ring. The T0 prefetcher requires every layer of a
    // step to be consumed before the next submit, otherwise stale CQEs would be mapped against the new batch.
    void drain_t0() {
        if (t0_open) {
            if (t0.state() == vj::T0State::InFlight)
                for (const auto& s : sources) t0.await_layer_engram(static_cast<int>(s.layer_id));
            t0.reset_step();
        }
        t0_pending = false;
        speculative = false;
        batch_t0 = false;
    }

    bool ensure_t0(std::string* why, bool preload_scales = false) {
        if (t0_open) return true;
        if (sources.empty() || sources.size() > 2) {
            if (why) *why = "the single-submission Engram prefetcher supports one or two Engram layers";
            return false;
        }
        const size_t windows_per_batch = size_t(max_batch()) * sources.size() * tables.n_hash_cols() * 2u;
        size_t ring = 2048;
        while (ring < windows_per_batch) ring <<= 1;
        vj::T0Config tc;
        tc.max_positions = max_batch();
        tc.ring_entries = ring;
        tc.lru_bytes = cfg.lru_bytes;
        tc.use_lru = cfg.lru_bytes > 0;
        tc.io_fold_rows = cfg.io_fold_rows;
        tc.preload_scales = preload_scales;
        tc.sector_weights = vegajet::vmengine::ds41_verify_env_truthy("VJ_DS41_ENGRAM_SECTOR_WEIGHTS");
        // Staged raw verify needs the first source at the first cut, not the entire ticket.
        // FAST joins both at once. T0 keeps M=1 and single-source misses on one enter.
        constexpr auto split = "VJ_DS41_ENGRAM_SPLIT_SUBMIT";
        tc.split_layer_submit = std::getenv(split) ? vegajet::vmengine::ds41_verify_env_truthy(split)
            : vegajet::vmengine::ds41_verify_zero_host_on() && !vegajet::vmengine::ds41_verify_engram_fast_on();
        tc.split_single = vegajet::vmengine::ds41_verify_env_truthy("VJ_DS41_ENGRAM_SPLIT_RAW");
        tc.trace_layer_wait = vegajet::vmengine::ds41_verify_env_truthy("VJ_DS41_ENGRAM_WAIT_MRI");
        std::string err;
        if (!t0.open(sources, tables, tc, &err)) {
            if (why) *why = err;
            return false;
        }
        t0_open = true;
        return true;
    }
};

EngramHost::EngramHost() : p_(new Impl) {}
EngramHost::~EngramHost() { end(); }
bool EngramHost::t0_active() const { return p_->t0_on || p_->deep_on; }
bool EngramHost::batch_path_active() const { return p_->t0_open || p_->deep_open; }
bool EngramHost::deep_active() const { return p_->is_deep(); }
uint64_t EngramHost::deep_lookahead_adoptions() const { return p_->deep_adoptions; }
bool EngramHost::is_open() const { return p_->open; }
uint32_t EngramHost::n_cols() const { return p_->tables.n_hash_cols(); }
uint32_t EngramHost::head_dim() const { return p_->tables.head_dim(); }
uint32_t EngramHost::row_bytes() const { return p_->tables.row_bytes(); }
size_t EngramHost::layers() const { return p_->sources.size(); }
uint32_t EngramHost::max_batch() const { return p_->max_batch(); }

bool EngramHost::open(const std::string& path, const std::vector<EngramSource>& src, std::string* why,
                      const EngramHostConfig& cfg) {
    const auto fail = [&](const std::string& m) { if (why) *why = "Engram host: " + m; return false; };
    std::string err;
    if (!p_->tables.load(path, &err)) return fail(path + ": " + err);
    if (src.empty() || src.size() != p_->tables.n_layers()) return fail("the hash tables carry " + std::to_string(p_->tables.n_layers()) + " layer(s), the pack " + std::to_string(src.size()));
    p_->sources.clear();
    for (size_t i = 0; i < src.size(); ++i) {
        if (src[i].layer != p_->tables.layer_id(uint32_t(i))) return fail("table " + std::to_string(i) + " is layer " + std::to_string(src[i].layer) + ", the hash tables expect " + std::to_string(p_->tables.layer_id(uint32_t(i))));
        if (src[i].rows != p_->tables.n_rows(uint32_t(i))) return fail("layer " + std::to_string(src[i].layer) + ": " + std::to_string(src[i].rows) + " rows in the pack, " + std::to_string(p_->tables.n_rows(uint32_t(i))) + " in the hash tables");
        vj::TableSource t;
        t.path = src[i].shard_path;
        if (const char* ov = std::getenv("VJ_DS41_ENGRAM_DIR"); ov && *ov) {
            const size_t sl = t.path.find_last_of('/');
            const std::string base = sl == std::string::npos ? t.path : t.path.substr(sl + 1);
            std::string cand = std::string(ov) + (ov[std::strlen(ov) - 1] == '/' ? "" : "/") + base;
            // An explicit override never falls back to the pack mirror and never serves a short copy.
            struct stat mirror {};
            if (::stat(t.path.c_str(), &mirror) != 0 || !S_ISREG(mirror.st_mode))
                return fail("VJ_DS41_ENGRAM_DIR: cannot validate mirror " + t.path);
            SafetensorsSet shard;
            uint64_t bytes = 0;
            if (!shard.open_overlay_file(cand, bytes))
                return fail("VJ_DS41_ENGRAM_DIR: " + cand + ": " + shard.error());
            if (bytes != static_cast<uint64_t>(mirror.st_size))
                return fail("VJ_DS41_ENGRAM_DIR: " + cand + " and " + t.path + " differ in size");
            if (!matches_engram_overlay(shard, src[i]))
                return fail("VJ_DS41_ENGRAM_DIR: " + cand + " does not match packed weight/scale descriptors");
            std::fprintf(stderr, "[ds41-engram] VJ_DS41_ENGRAM_DIR override L%u: %s -> %s\n",
                         src[i].layer, t.path.c_str(), cand.c_str());
            t.path = std::move(cand);
        }
        t.layer_id = src[i].layer;
        t.n_rows = src[i].rows;
        t.two_region = true;
        t.weight_offset = src[i].weight_offset;
        t.scale_offset = src[i].scale_offset;
        t.weight_row_bytes = 256;
        t.scale_row_bytes = 8;
        t.row_bytes = 264;
        p_->sources.push_back(t);
    }
    p_->speculative = false;
    p_->adoptions = 0;
    p_->cfg = cfg;
    p_->cfg.lru_bytes = vegajet::vmengine::ds41_verify_engram_lru_bytes(cfg.lru_bytes);
    p_->release_deep_all();
    p_->deep.reset();
    p_->deep_on = false;
    p_->deep_open = false;
    if (p_->t0_open) {
        p_->t0.close();
        p_->t0_open = false;
        p_->t0_on = false;
    }
    p_->pending = false;
    p_->t0_pending = false;
    p_->batch_t0 = false;
    p_->batch_streamer = false;
    p_->batch_m = 0;
    p_->batch_pos = 0;
    p_->next_pos = 0;
    p_->batch_tokens_total = 0;
    p_->deep_seq.clear();
    p_->pred_clear();
    p_->deep_adoptions = 0;
    vj::EngramStreamer::Config scfg;  // plain IORING_OP_READ + O_DIRECT; READ_FIXED is not implemented
    if (!p_->streamer.open(p_->sources, p_->tables, scfg, &err)) return fail(err);
    p_->scalar_bf16.resize(p_->tables.head_dim());
    p_->open = true;
    const char* t0e = std::getenv("VJ_DS41_ENGRAM_T0");
    const char* async = std::getenv("VJ_DS41_ENGRAM_ASYNC_STAGE");
    const bool scalar_t0 = (cfg.prefer_t0 && (!t0e || std::strcmp(t0e, "0"))) || (async && !std::strcmp(async, "1")) ||
        vegajet::vmengine::ds41_verify_env_truthy("VJ_DS41_VERIFY_ENGRAM_ASYNC") ||
        (t0e && std::strcmp(t0e, "0") != 0 && *t0e);
    // Preload at model open, never in the first verify step. Don't change the scalar route.
    const bool preload = vegajet::vmengine::ds41_verify_env_truthy("VJ_DS41_ENGRAM_PRELOAD_SCALES");
    if (vegajet::vmengine::ds41_engram_deep_prefetch_on()) {
        p_->deep = std::make_unique<vj::DeepPrefetcher>();
        std::string derr;
        if (p_->ensure_deep(&derr, preload)) {
            p_->deep_on = true;
            std::fprintf(stderr, "[ds41-engram] deep prefetch armed: %s depth=%zu max_pos=%zu (hot L1 rows=%zu)\n",
                         p_->deep->backend_name(), p_->deep->depth(), p_->deep->max_positions(),
                         vegajet::vmengine::ds41_engram_hot_l1_rows());
        } else {
            std::fprintf(stderr, "[ds41-engram] deep prefetch requested but not armed (%s); using the stock T0/streamer path\n",
                         derr.c_str());
            p_->deep.reset();
        }
    }
    if (!p_->deep_open && (scalar_t0 || preload)) {
        std::string terr;
        if (p_->ensure_t0(&terr, preload)) p_->t0_on = scalar_t0;
        else std::fprintf(stderr, "[ds41-engram] T0 requested but not armed (%s); using the streamer path\n",
                          terr.empty() ? "more than two Engram layers" : terr.c_str());
    }
    return true;
}

bool EngramHost::seed_history(const int32_t* tokens, uint32_t n, std::string* why) {
    if (!p_->open) { if (why) *why = "Engram host: not open"; return false; }
    if (n == 0u) return true;
    if (!tokens) { if (why) *why = "Engram host: seed_history() needs tokens"; return false; }
    if (p_->pending) { p_->streamer.release(p_->ticket); p_->pending = false; }
    if (p_->t0_pending || p_->batch_t0) p_->drain_t0();
    if (p_->is_deep()) p_->release_deep_all();
    p_->batch_t0 = false;
    p_->batch_streamer = false;
    p_->batch_m = 0;
    p_->batch_pos = n;
    p_->next_pos = n;
    if (p_->is_deep()) {
        p_->deep_seq.assign(tokens, tokens + n);
        p_->pred_clear();
        if (n >= 2) {
            // Build the predictor from the prompt tail only (O(1) on a 1M restore).
            const size_t lo = n > 64 ? n - 64 : 0;
            for (size_t i = lo; i < n; ++i) p_->pred_insert(p_->deep_seq, tokens[i], i);
        }
    }
    std::vector<uint32_t> ids(tokens, tokens + n);
    std::string err;
    if (!p_->streamer.seed_history(ids.data(), ids.size(), 0, &err)) { if (why) *why = "Engram host: " + err; return false; }
    return true;
}

bool EngramHost::seed_slot_history(const int32_t* tokens, uint32_t n, std::string* why) {
    if (!p_->open || (n && !tokens)) {
        if (why) *why = "Engram slot: invalid history";
        return false;
    }
    end();
    p_->batch_pos = p_->next_pos = n;
    const uint32_t count = std::min(n, p_->tables.max_ngram_size() - 1u);
    uint32_t ids[vj::kMaxNgram];
    for (uint32_t j = 0; j < count; ++j) ids[j] = uint32_t(tokens[n - count + j]);
    return !count || p_->streamer.seed_history(ids, count, n - count, why);
}

bool EngramHost::begin(int32_t tok, uint32_t pos, std::string* why) {
    if (!p_->open) { if (why) *why = "Engram host: not open"; return false; }
    if (p_->pending) { p_->streamer.release(p_->ticket); p_->pending = false; }
    if (p_->t0_pending || p_->batch_t0) p_->drain_t0();
    p_->batch_t0 = false;
    p_->batch_streamer = false;
    p_->batch_m = 0;
    p_->batch_pos = pos;
    p_->next_pos = pos + 1u;
    const uint32_t id = static_cast<uint32_t>(tok);
    std::string err;
    if (p_->is_deep()) {
        if (p_->deep_step_ticket >= 0) { p_->deep->release(p_->deep_step_ticket); p_->deep_step_ticket = -1; }
        const auto* ids = p_->streamer.plan_ids(&id, 1, pos, nullptr, &err);
        if (!ids) { if (why) *why = "Engram host: " + err; return false; }
        const size_t count = size_t(1) * p_->tables.n_layers() * n_cols();
        int t = -1;
        for (auto it = p_->lookahead.begin(); it != p_->lookahead.end(); ++it) {
            if (it->ticket >= 0 && p_->deep->ticket_alive(it->ticket) && it->M == 1 && it->pos == pos &&
                it->ids.size() == count &&
                std::memcmp(it->ids.data(), ids, count * sizeof(uint32_t)) == 0) {
                t = it->ticket;
                p_->lookahead.erase(it);
                ++p_->deep_adoptions;
                break;
            }
        }
        p_->drop_stale_lookahead(pos);
        if (t < 0) {
            t = p_->deep->submit_ids(ids, 1, &err);
            if (t < 0) { if (why) *why = "Engram deep begin: " + (err.empty() ? p_->deep->last_error() : err); return false; }
        }
        p_->deep_step_ticket = t;
        // Commit this token to the hot-ngram predictor, then prefetch the predicted next token's
        // rows one step ahead (0 new NVMe reads when the prediction is adopted at pos+1).
        p_->deep_commit(tok, pos);
        const int32_t guess = p_->pred_next();
        if (guess >= 0) {
            const int32_t g = guess;
            std::string perr;
            (void)p_->prefetch_lookahead_impl(reinterpret_cast<const uint32_t*>(&g), 1, pos + 1, &perr);
        }
        return true;
    }
    if (p_->t0_on) {
        const auto* ids = p_->streamer.plan_ids(&id, 1, pos, nullptr, &err);
        if (!ids) { if (why) *why = "Engram host: " + err; return false; }
        p_->t0.submit_t0_prefetch_ids(ids, 1);
        if (p_->t0.state() == vj::T0State::Idle) { if (why) *why = "Engram host: t0 submit refused: " + p_->t0.last_error(); return false; }
        p_->t0_pending = true;
        return true;
    }
    if (!p_->streamer.prefetch(&id, 1, pos, nullptr, &p_->ticket, &err)) { if (why) *why = "Engram host: " + err; return false; }
    p_->pending = true;
    return true;
}

bool EngramHost::rows(size_t slot, float* out, std::string* why) {
    if (p_->is_deep() && p_->deep_step_ticket >= 0) {
        std::string err;
        if (slot >= p_->sources.size()) { if (why) *why = "Engram host: layer slot out of range"; return false; }
        if (!p_->deep->wait_layer(p_->deep_step_ticket, slot, &err)) {
            if (why) *why = err.empty() ? "Engram host: deep layer not landed" : err;
            return false;
        }
        const uint8_t* rr = nullptr;
        size_t np = 0, nc = 0;
        if (!p_->deep->layer_rows(p_->deep_step_ticket, slot, &rr, &np, &nc) || np != 1 ||
            nc != p_->tables.n_hash_cols()) {
            if (why) *why = "Engram host: deep layer " + std::to_string(slot) + " not landed";
            return false;
        }
        const uint32_t dim = p_->tables.head_dim();
        const size_t rb = p_->tables.row_bytes();
        auto& bf = p_->scalar_bf16;
        for (size_t c = 0; c < nc; ++c) {
            if (!vj::decode_row_bf16(rr + c * rb, rb, bf.data(), dim)) { if (why) *why = "Engram host: deep row decode failed"; return false; }
            for (uint32_t d = 0; d < dim; ++d) {
                const uint32_t u = uint32_t(bf[d]) << 16;
                std::memcpy(out + c * dim + d, &u, 4);
            }
        }
        return true;
    }
    if (p_->t0_on && p_->t0_pending) {
        if (slot >= p_->sources.size()) { if (why) *why = "Engram host: layer slot out of range"; return false; }
        const int layer = static_cast<int>(p_->sources[slot].layer_id);
        p_->t0.await_layer_engram(layer);  // returns as soon as THIS layer's windows landed
        const uint8_t* rr = nullptr;
        size_t np = 0, nc = 0;
        if (!p_->t0.layer_rows(layer, &rr, &np, &nc) || np != 1 || nc != p_->tables.n_hash_cols()) {
            if (why) *why = "Engram host: t0 layer " + std::to_string(layer) + " not landed: " + p_->t0.last_error();
            return false;
        }
        const uint32_t dim = p_->tables.head_dim();
        const size_t rb = p_->tables.row_bytes();
        auto& bf = p_->scalar_bf16;
        for (size_t c = 0; c < nc; ++c) {
            if (!vj::decode_row_bf16(rr + c * rb, rb, bf.data(), dim)) { if (why) *why = "Engram host: t0 row decode failed"; return false; }
            for (uint32_t d = 0; d < dim; ++d) {
                const uint32_t u = uint32_t(bf[d]) << 16;
                std::memcpy(out + c * dim + d, &u, 4);
            }
        }
        return true;
    }
    if (p_->batch_streamer && p_->batch_m > 0) { if (why) *why = "Engram host: rows() called after prefetch_batch(); use rows_batch()"; return false; }
    if (!p_->pending) { if (why) *why = "Engram host: rows() without begin()"; return false; }
    if (slot >= p_->sources.size()) { if (why) *why = "Engram host: layer slot out of range"; return false; }
    std::string err;
    if (!p_->streamer.wait(p_->ticket, &err)) { if (why) *why = "Engram host: " + err; return false; }
    const uint32_t dim = p_->tables.head_dim(), cols = p_->tables.n_hash_cols();
    auto& bf = p_->scalar_bf16;
    for (uint32_t c = 0; c < cols; ++c) {
        if (!p_->streamer.row_bf16(p_->ticket, 0, slot, c, bf.data(), dim, &err)) { if (why) *why = "Engram host: " + err; return false; }
        for (uint32_t d = 0; d < dim; ++d) {
            const uint32_t u = uint32_t(bf[d]) << 16;
            std::memcpy(out + size_t(c) * dim + d, &u, 4);
        }
    }
    return true;
}

const uint32_t* EngramHost::plan_ids(const uint32_t* token_ids, uint32_t M, uint32_t pos, std::string* why) {
    if (!p_->open) { if (why) *why = "Engram host: not open"; return nullptr; }
    if (token_ids == nullptr || M == 0u) { if (why) *why = "Engram host: plan_ids() needs token_ids and M >= 1"; return nullptr; }
    if (M > p_->max_batch()) {
        if (why) *why = "Engram host: plan_ids() M=" + std::to_string(M) + " exceeds max_batch=" + std::to_string(p_->max_batch());
        return nullptr;
    }
    std::string err;
    const uint32_t* ids = p_->streamer.plan_ids(token_ids, M, pos, nullptr, &err);
    if (!ids) { if (why) *why = "Engram host: " + err; return nullptr; }
    return ids;
}

bool EngramHost::plan_ids_speculative(const uint32_t* history_tokens, size_t history_len,
                                      const uint32_t* pred_tokens, uint32_t M, uint32_t start_pos,
                                      uint32_t* out_ids, size_t out_cap, size_t* out_count,
                                      std::string* why) const {
    if (out_count) *out_count = 0;
    if (!p_->open) { if (why) *why = "Engram host: not open"; return false; }
    if (!pred_tokens || M == 0u || !out_ids) {
        if (why) *why = "Engram host: plan_ids_speculative() invalid args";
        return false;
    }
    const size_t total = size_t(M) * p_->tables.n_layers() * p_->tables.n_hash_cols();
    if (total > out_cap) {
        if (why) *why = "Engram host: plan_ids_speculative() output buffer too small";
        return false;
    }
    // Immutable tables after open(): safe to read concurrently from the async speculation worker.
    vj::HashPlanner local_planner;
    std::string err;
    // Hashes depend only on the last ng-1 predecessors. Rebase that window at zero.
    const size_t lookback = std::min<size_t>(start_pos, p_->tables.max_ngram_size() - 1u);
    if (M > p_->max_batch() || history_len < lookback || (lookback && !history_tokens)) return false;
    const size_t need_len = lookback + M;
    if (!local_planner.init(p_->tables, need_len, &err)) {
        if (why) *why = "Engram host: " + err;
        return false;
    }
    if (lookback) local_planner.seed(history_tokens + (history_len - lookback), lookback, 0, nullptr);
    local_planner.plan(pred_tokens, M, lookback, nullptr, out_ids);
    if (out_count) *out_count = total;
    return true;
}

bool EngramHost::prefetch_batch(const uint32_t* token_ids, uint32_t M, uint32_t pos, std::string* why) {
    return prefetch_tree(token_ids, M, pos, 0, why);
}

bool EngramHost::prefetch_root(uint32_t root, uint32_t pos, const std::vector<int32_t>& hints, std::string* why) {
    if (p_->is_deep()) {
        const uint32_t id = root;
        std::string err;
        if (hints.empty() || max_batch() < 2) {
            const auto* ids = p_->streamer.plan_ids(&id, 1, pos, nullptr, &err);
            if (!ids) { if (why) *why = "Engram host: " + err; return false; }
            const int t = p_->deep->submit_ids(ids, 1, &err);
            if (t < 0) { if (why) *why = "Engram deep root: " + (err.empty() ? p_->deep->last_error() : err); return false; }
            p_->deep_hints.push_back(t);
            return true;
        }
        uint32_t ids[6] = {root};
        const uint32_t n = static_cast<uint32_t>(std::min<size_t>({hints.size(), 5u, max_batch() - 1u}));
        uint64_t anc = 1;
        for (uint32_t j = 1; j <= n; ++j) {
            ids[j] = static_cast<uint32_t>(hints[j - 1]);
            anc |= ((1ull << (j + 1)) - 1) << (8 * j);
        }
        const auto* planned = p_->streamer.plan_tree_ids(ids, n + 1, pos, anc, &err);
        if (!planned) { if (why) *why = "Engram host: " + err; return false; }
        const int t = p_->deep->submit_ids(planned, n + 1, &err);
        if (t < 0) { if (why) *why = "Engram deep root: " + (err.empty() ? p_->deep->last_error() : err); return false; }
        p_->deep_hints.push_back(t);
        return true;
    }
    if (hints.empty() || !p_->t0_open || !p_->t0.using_lru() || max_batch() < 2)
        return prefetch_batch(&root, 1, pos, why);
    // Use the host tree planner's root-only commit, not a provisional linear
    // write. Legacy ancestor masks 001,011,111 encode a chain, so all hashes
    // match a linear continuation. A real linear verify has anc=0 and MUST
    // replan (even on a perfect prediction) before considering ticket reuse.
    uint32_t ids[6] = {root}; // six legacy mask bytes, never the wide flag
    const uint32_t n = std::min<size_t>({hints.size(), 5u, max_batch() - 1u});
    uint64_t anc = 1;
    for (uint32_t j = 1; j <= n; ++j) {
        ids[j] = static_cast<uint32_t>(hints[j - 1]);
        anc |= ((1ull << (j + 1)) - 1) << (8 * j);
    }
    return prefetch_tree(ids, n + 1, pos, anc, why);
}

bool EngramHost::seed_path(const int32_t* tokens, uint32_t n, uint32_t pos, std::string* why) {
    if (!p_->open) { if (why) *why = "Engram host: not open"; return false; }
    if (n == 0u) return true;
    if (!tokens) { if (why) *why = "Engram host: seed_path() needs tokens"; return false; }
    if (p_->is_deep()) {
        if (p_->deep_seq.size() > pos) p_->deep_seq.resize(pos);
        for (uint32_t j = 0; j < n; ++j) p_->deep_commit(tokens[j], pos + j);
    }
    std::vector<uint32_t> ids(tokens, tokens + n);
    std::string err;
    if (!p_->streamer.seed_history(ids.data(), ids.size(), pos, &err)) { if (why) *why = "Engram host: " + err; return false; }
    if (pos + n > p_->next_pos) p_->next_pos = pos + n;
    return true;
}

uint64_t EngramHost::plan_adoptions() const {
    return p_->adoptions + p_->deep_adoptions;
}

bool EngramHost::can_warm_plan() const {
    if (p_->is_deep()) return p_->deep_batch_ticket < 0 && !p_->pending;
    return p_->t0_open && !p_->pending && !p_->batch_t0 && !p_->t0_pending &&
        p_->t0.state() == vj::T0State::Idle;
}

bool EngramHost::warm_plan(const int32_t* tokens, uint32_t M, uint32_t pos, const uint32_t* rows,
                           size_t count, std::string* why) {
    // Never evict another owner's ticket, initialize T0 or mutate linear history for a hint.
    if (!can_warm_plan() || !tokens || !rows || M < 2 || M > max_batch() ||
        count != size_t(M) * p_->tables.n_layers() * n_cols()) return true;
    if (p_->is_deep()) {
        for (uint32_t m = 0; m < M; ++m) {
            if (tokens[m] < 0) return true;
            for (uint32_t l = 0; l < p_->tables.n_layers(); ++l)
                for (uint32_t c = 0; c < n_cols(); ++c) {
                    const auto base = p_->tables.col_offset(l, c);
                    const uint32_t v = rows[(size_t(m) * p_->tables.n_layers() + l) * n_cols() + c];
                    if (v < base || v - base >= p_->tables.col_prime(l, c)) return true;
                }
        }
        std::string err;
        const int t = p_->deep->submit_ids(rows, M, &err);
        if (t < 0) { if (why) *why = "Engram deep warm_plan: " + (err.empty() ? p_->deep->last_error() : err); return false; }
        p_->deep_hints.push_back(t);
        return true;
    }
    size_t i = 0;
    for (uint32_t m = 0; m < M; ++m) {
        if (tokens[m] < 0) return true;
        for (uint32_t l = 0; l < p_->tables.n_layers(); ++l)
            for (uint32_t c = 0; c < n_cols(); ++c, ++i) {
                const auto base = p_->tables.col_offset(l, c);
                if (rows[i] < base || rows[i] - base >= p_->tables.col_prime(l, c)) return true;
            }
    }
    p_->hint_rows.assign(rows, rows + count);
    std::copy_n(tokens, M, p_->batch_ids.begin());
    p_->batch_pos = pos;
    p_->batch_anc = 0;
    p_->ticket_rows = M;
    p_->batch_m = 0; // not accessible to rows_batch until live adoption
    p_->speculative = p_->batch_t0 = true;
    p_->t0.submit_t0_prefetch_ids(p_->hint_rows.data(), M);
    if (p_->t0.state() == vj::T0State::Idle || !p_->t0.last_error().empty()) {
        if (why) *why = "Engram speculative T0 submit: " + p_->t0.last_error();
        end();
        return false;
    }
    return true;
}

bool EngramHost::prefetch_tree(const uint32_t* token_ids, uint32_t M, uint32_t pos, uint64_t anc, std::string* why) {
    if (!p_->open) { if (why) *why = "Engram host: not open"; return false; }
    if (token_ids == nullptr || M == 0u) { if (why) *why = "Engram host: prefetch_batch() needs token_ids and M >= 1"; return false; }
    if (M > p_->max_batch()) {
        if (why) *why = "Engram host: prefetch_batch() M=" + std::to_string(M) + " exceeds max_batch=" + std::to_string(p_->max_batch());
        return false;
    }
    if (p_->is_deep()) {
        // Idempotent within one step: identical (M, pos, anc, tokens) keeps the live ticket.
        if (p_->deep_batch_ticket >= 0 && p_->deep_batch_m == M && p_->deep_batch_pos == pos &&
            p_->deep_batch_anc == anc) {
            bool same = true;
            for (uint32_t m = 0; m < M; ++m)
                if (p_->deep_batch_ids[m] != token_ids[m]) { same = false; break; }
            if (same) return true;
            p_->deep->release(p_->deep_batch_ticket);
            p_->deep_batch_ticket = -1;
        } else if (p_->deep_batch_ticket >= 0) {
            p_->deep->release(p_->deep_batch_ticket);
            p_->deep_batch_ticket = -1;
        }
        std::string err;
        const auto* ids = anc ? p_->streamer.plan_tree_ids(token_ids, M, pos, anc, &err)
                              : p_->streamer.plan_ids(token_ids, M, pos, nullptr, &err);
        if (!ids) { if (why) *why = "Engram host: " + err; return false; }
        const size_t count = size_t(M) * p_->tables.n_layers() * n_cols();
        int ticket = -1;
        // Adopt an exact lookahead ticket (prefill multi-chunk pipelining / explicit pre-arm).
        for (auto it = p_->lookahead.begin(); it != p_->lookahead.end(); ++it) {
            if (it->ticket >= 0 && it->M == M && it->pos == pos && it->ids.size() == count &&
                std::memcmp(it->ids.data(), ids, count * sizeof(uint32_t)) == 0) {
                ticket = it->ticket;
                p_->lookahead.erase(it);
                ++p_->deep_adoptions;
                break;
            }
        }
        if (ticket < 0) {
            ticket = p_->deep->submit_ids(ids, M, &err);
            if (ticket < 0) { if (why) *why = "Engram deep batch: " + (err.empty() ? p_->deep->last_error() : err); return false; }
        }
        p_->deep_batch_ticket = ticket;
        p_->deep_batch_m = M;
        p_->deep_batch_pos = pos;
        p_->deep_batch_anc = anc;
        for (uint32_t m = 0; m < M; ++m) p_->deep_batch_ids[m] = token_ids[m];
        p_->next_pos = anc ? pos + 1u : pos + M;
        p_->batch_m = M;
        p_->batch_pos = pos;
        p_->batch_tokens_total += M;
        return true;
    }
    // A caller may arm the batch early (right after draft tokens are known) and the verify
    // entry point then repeats the same prefetch. Keep the already-in-flight batch instead of
    // draining/re-submitting it.
    if ((p_->batch_t0 || p_->batch_streamer) && p_->batch_m == M && p_->batch_pos == pos && p_->batch_anc == anc) {
        bool same = true;
        for (uint32_t m = 0; m < M; ++m)
            if (p_->batch_ids[m] != token_ids[m]) { same = false; break; }
        if (same) return true;
    }
    // Replan to commit only the real linear history. Compare *every* row ID
    // (not just tokens) before adopting a prefix. Never adopt a tree target.
    const size_t count = size_t(M) * p_->tables.n_layers() * n_cols();
    if (!anc && p_->batch_t0 && (p_->batch_anc || p_->speculative) && p_->batch_pos == pos &&
        M <= (p_->speculative ? p_->ticket_rows : p_->batch_m) &&
        count && p_->hint_rows.size() >= count && std::equal(token_ids, token_ids + M, p_->batch_ids.begin())) {
        const auto* actual = plan_ids(token_ids, M, pos, why);
        if (!actual) return false;
        if (std::equal(actual, actual + count, p_->hint_rows.begin())) {
            if (p_->speculative) ++p_->adoptions;
            p_->speculative = false;
            p_->batch_m = M;
            p_->batch_anc = 0;
            p_->next_pos = pos + M;
            p_->hint_rows.clear();
            return true; // normal per-layer await + error checks still required
        }
    }
    p_->hint_rows.clear();
    if (p_->pending) { p_->streamer.release(p_->ticket); p_->pending = false; }
    if (p_->t0_pending || p_->batch_t0) p_->drain_t0();
    p_->batch_t0 = false;
    p_->batch_streamer = false;
    p_->batch_m = 0;
    p_->batch_pos = pos;
    p_->t0_pending = false;

    // A single position-addressed planner serves both routes, including lazy T0 start after serial
    // prefill and a serial overwrite at the first rejected position after batch verify.
    std::string err, terr;
    const auto* ids = anc ? p_->streamer.plan_tree_ids(token_ids, M, pos, anc, &err)
                          : p_->streamer.plan_ids(token_ids, M, pos, nullptr, &err);
    if (!ids) { if (why) *why = "Engram host: " + err; return false; }
    if (p_->ensure_t0(&terr)) {
        p_->t0.submit_t0_prefetch_ids(ids, M);  // one ticket for all M tokens and both layers
        if (p_->t0.state() == vj::T0State::Idle) {
            if (why) *why = "Engram host: t0 batch submit refused: " + p_->t0.last_error();
            return false;
        }
        p_->batch_t0 = true;
        p_->ticket_rows = M;
        // Only a linear chain of legacy masks can be a root hint.
        if (anc && M >= 2 && M <= 6) {
            uint64_t chain = 0;
            for (unsigned j = 0; j < M; ++j) chain |= ((1ull << (j + 1)) - 1) << (8 * j);
            if (anc == chain) p_->hint_rows.assign(ids, ids + count);
        }
    } else {
        // T0 unavailable: the streamer still tries the whole M-position fetch, without the T0 LRU.
        if (!p_->streamer.prefetch_ids(ids, M, &p_->ticket, &err)) {
            if (why) *why = "Engram host: " + err + (terr.empty() ? "" : " (single-submission prefetcher: " + terr + ")");
            return false;
        }
        p_->pending = p_->batch_streamer = true;
    }
    p_->batch_m = M;
    p_->batch_pos = pos;
    p_->batch_anc = anc;
    p_->next_pos = anc ? pos + 1u : pos + M;  // a tree commits only its root until seed_path()
    p_->batch_tokens_total += M;
    for (uint32_t m = 0; m < M; ++m) p_->batch_ids[m] = token_ids[m];
    return true;
}

bool EngramHost::prefetch_batch(const uint32_t* token_ids, uint32_t M, std::string* why) {
    return prefetch_batch(token_ids, M, p_->next_pos, why);
}

bool EngramHost::batch_layer_ready(size_t slot) const {
    if (p_->is_deep())
        return p_->deep_batch_ticket >= 0 && p_->deep_batch_m && slot < p_->sources.size() &&
               p_->deep->layer_complete_now(p_->deep_batch_ticket, slot);
    return p_->batch_t0 && p_->batch_m && slot < p_->sources.size() &&
           p_->t0.layer_complete_now(static_cast<int>(p_->sources[slot].layer_id));
}

bool EngramHost::batch_ready() const {
    if (p_->is_deep()) {
        if (p_->deep_batch_ticket < 0 || !p_->deep_batch_m) return false;
        for (size_t k = 0; k < p_->sources.size(); ++k)
            if (!p_->deep->layer_complete_now(p_->deep_batch_ticket, k)) return false;
        return true;
    }
    if (!p_->batch_t0 || !p_->batch_m) return false;
    if (p_->t0.state() == vj::T0State::Ready) return true; // all LRU hits
    for (const auto& source : p_->sources)
        if (!p_->t0.layer_complete_now(static_cast<int>(source.layer_id))) return false;
    return true; // completions landed during schedule construction; rows_batch still checks errors
}

bool EngramHost::step_ready() const {
    if (p_->is_deep()) {
        if (p_->deep_step_ticket < 0) return false;
        for (size_t k = 0; k < p_->sources.size(); ++k)
            if (!p_->deep->layer_complete_now(p_->deep_step_ticket, k)) return false;
        return true;
    }
    if (!p_->t0_on || !p_->t0_pending) return false;
    if (p_->t0.state() == vj::T0State::Ready) return true;  // all host-LRU hits (or every read already reaped)
    for (const auto& source : p_->sources)
        if (!p_->t0.layer_complete_now(static_cast<int>(source.layer_id))) return false;
    return true;
}

bool EngramHost::rows_batch(size_t slot, uint32_t m, float* out, std::string* why) {
    if (!p_->open) { if (why) *why = "Engram host: not open"; return false; }
    if (p_->batch_m == 0u) { if (why) *why = "Engram host: rows_batch() without prefetch_batch()"; return false; }
    if (m >= p_->batch_m) { if (why) *why = "Engram host: rows_batch() token " + std::to_string(m) + " outside batch M=" + std::to_string(p_->batch_m); return false; }
    if (slot >= p_->sources.size()) { if (why) *why = "Engram host: layer slot out of range"; return false; }
    if (out == nullptr) { if (why) *why = "Engram host: rows_batch() null output"; return false; }
    const uint32_t dim = p_->tables.head_dim(), cols = p_->tables.n_hash_cols();
    const size_t rb = p_->tables.row_bytes();
    if (p_->is_deep()) {
        if (p_->deep_batch_ticket < 0 || p_->deep_batch_m != p_->batch_m) {
            if (why) *why = "Engram host: rows_batch() without a deep batch ticket";
            return false;
        }
        std::string err;
        if (!p_->deep->wait_layer(p_->deep_batch_ticket, slot, &err)) {
            if (why) *why = err.empty() ? "Engram host: deep layer not landed" : err;
            return false;
        }
        const uint8_t* rr = nullptr;
        size_t np = 0, nc = 0;
        if (!p_->deep->layer_rows(p_->deep_batch_ticket, slot, &rr, &np, &nc) || np != p_->deep_batch_m || nc != cols) {
            if (why) *why = "Engram host: deep layer " + std::to_string(slot) + " not landed";
            return false;
        }
        const uint8_t* base = rr + size_t(m) * nc * rb;
        auto& bf = p_->scalar_bf16;
        for (size_t c = 0; c < nc; ++c) {
            if (!vj::decode_row_bf16(base + c * rb, rb, bf.data(), dim)) { if (why) *why = "Engram host: deep row decode failed"; return false; }
            for (uint32_t d = 0; d < dim; ++d) {
                const uint32_t u = uint32_t(bf[d]) << 16;
                std::memcpy(out + c * dim + d, &u, 4);
            }
        }
        return true;
    }
    std::vector<uint16_t> bf(dim);
    if (p_->batch_t0) {
        const int layer = static_cast<int>(p_->sources[slot].layer_id);
        p_->t0.await_layer_engram(layer);
        const uint8_t* rr = nullptr;
        size_t np = 0, nc = 0;
        if (!p_->t0.layer_rows(layer, &rr, &np, &nc) || np != p_->ticket_rows || nc != cols) {
            if (why) *why = "Engram host: t0 layer " + std::to_string(layer) + " not landed: " + p_->t0.last_error();
            return false;
        }
        const uint8_t* base = rr + size_t(m) * nc * rb;
        for (size_t c = 0; c < nc; ++c) {
            if (!vj::decode_row_bf16(base + c * rb, rb, bf.data(), dim)) { if (why) *why = "Engram host: t0 row decode failed"; return false; }
            for (uint32_t d = 0; d < dim; ++d) {
                const uint32_t u = uint32_t(bf[d]) << 16;
                std::memcpy(out + c * dim + d, &u, 4);
            }
        }
        return true;
    }
    if (!p_->batch_streamer || !p_->pending) { if (why) *why = "Engram host: rows_batch() without prefetch_batch()"; return false; }
    std::string err;
    if (!p_->streamer.wait(p_->ticket, &err)) { if (why) *why = "Engram host: " + err; return false; }
    for (uint32_t c = 0; c < cols; ++c) {
        if (!p_->streamer.row_bf16(p_->ticket, m, slot, c, bf.data(), dim, &err)) { if (why) *why = "Engram host: " + err; return false; }
        for (uint32_t d = 0; d < dim; ++d) {
            const uint32_t u = uint32_t(bf[d]) << 16;
            std::memcpy(out + size_t(c) * dim + d, &u, 4);
        }
    }
    return true;
}

const uint8_t* EngramHost::batch_raw_view(size_t slot, uint32_t M, std::string* why) {
    if (p_->is_deep()) {
        if (p_->deep_batch_ticket < 0 || !M || M != p_->deep_batch_m || slot >= p_->sources.size()) {
            if (why) *why = "Engram host: invalid deep raw layer view";
            return nullptr;
        }
        std::string err;
        if (!p_->deep->wait_layer(p_->deep_batch_ticket, slot, &err)) {
            if (why) *why = err.empty() ? "Engram host: deep layer not landed" : err;
            return nullptr;
        }
        const uint8_t* rr = nullptr;
        size_t np = 0, nc = 0;
        if (!p_->deep->layer_rows(p_->deep_batch_ticket, slot, &rr, &np, &nc) || np != M || nc != n_cols()) {
            if (why) *why = "Engram host: deep layer " + std::to_string(slot) + " not landed";
            return nullptr;
        }
        return rr;
    }
    if (!p_->batch_t0 || !M || M != p_->batch_m || slot >= p_->sources.size()) {
        if (why) *why = "Engram host: invalid T0 raw layer view";
        return nullptr;
    }
    const int layer = static_cast<int>(p_->sources[slot].layer_id);
    p_->t0.await_layer_engram(layer);
    const uint8_t* rr = nullptr;
    size_t np = 0, nc = 0;
    if (!p_->t0.layer_rows(layer, &rr, &np, &nc) || np != p_->ticket_rows || nc != n_cols()) {
        if (why) *why = "Engram host: t0 layer " + std::to_string(layer) + " not landed: " + p_->t0.last_error();
        return nullptr;
    }
    return rr;
}

bool EngramHost::rows_batch_raw(size_t slot, uint32_t m, uint8_t* out, std::string* why) {
    if (!p_->open) { if (why) *why = "Engram host: not open"; return false; }
    if (p_->batch_m == 0u) { if (why) *why = "Engram host: rows_batch_raw() without prefetch_batch()"; return false; }
    if (m >= p_->batch_m) { if (why) *why = "Engram host: rows_batch_raw() token " + std::to_string(m) + " outside batch M=" + std::to_string(p_->batch_m); return false; }
    if (slot >= p_->sources.size()) { if (why) *why = "Engram host: layer slot out of range"; return false; }
    if (out == nullptr) { if (why) *why = "Engram host: rows_batch_raw() null output"; return false; }
    const uint32_t cols = p_->tables.n_hash_cols();
    const size_t rb = p_->tables.row_bytes();
    if (p_->is_deep()) {
        const uint8_t* rr = batch_raw_view(slot, p_->batch_m, why);
        if (!rr) return false;
        std::memcpy(out, rr + size_t(m) * cols * rb, cols * rb);
        return true;
    }
    if (p_->batch_t0) {
        const uint8_t* rr = batch_raw_view(slot, p_->batch_m, why);
        if (!rr) return false;
        std::memcpy(out, rr + size_t(m) * cols * rb, cols * rb);
        return true;
    }
    if (!p_->batch_streamer || !p_->pending) { if (why) *why = "Engram host: rows_batch_raw() without prefetch_batch()"; return false; }
    std::string err;
    if (!p_->streamer.wait(p_->ticket, &err)) { if (why) *why = "Engram host: " + err; return false; }
    for (uint32_t c = 0; c < cols; ++c)
        if (!p_->streamer.row_assembled(p_->ticket, m, slot, c, out + size_t(c) * rb, rb, &err)) {
            if (why) *why = "Engram host: " + err;
            return false;
        }
    return true;
}

bool EngramHost::lookup_batch(size_t slot, uint32_t m, float* out, std::string* why) {
    return rows_batch(slot, m, out, why);
}

bool EngramHost::lookup_batch(const uint32_t* token_ids, uint32_t M, uint32_t pos, size_t slot, float* out,
                              std::string* why) {
    if (!prefetch_batch(token_ids, M, pos, why)) return false;
    const size_t n = size_t(M) * n_cols() * head_dim();
    for (uint32_t m = 0; m < M; ++m) {
        if (!rows_batch(slot, m, out + size_t(m) * n_cols() * head_dim(), why)) { end(); return false; }
    }
    (void)n;
    end();
    return true;
}

bool EngramHost::lookup_batch(const uint32_t* token_ids, uint32_t M, uint32_t pos, std::vector<float>* out,
                              std::string* why) {
    if (out == nullptr) { if (why) *why = "Engram host: lookup_batch() null output"; return false; }
    const size_t row = size_t(n_cols()) * head_dim();
    const size_t nlayers = layers();
    out->assign(size_t(M) * nlayers * row, 0.0f);
    if (!prefetch_batch(token_ids, M, pos, why)) return false;
    for (uint32_t m = 0; m < M; ++m) {
        for (size_t s = 0; s < nlayers; ++s) {
            float* dst = out->data() + (size_t(m) * nlayers + s) * row;
            if (!rows_batch(s, m, dst, why)) { end(); return false; }
        }
    }
    end();
    return true;
}

bool EngramHost::lookup_batch(const uint32_t* token_ids, uint32_t M, std::vector<float>* out, std::string* why) {
    return lookup_batch(token_ids, M, p_->next_pos, out, why);
}

EngramBatchStats EngramHost::batch_stats() const {
    EngramBatchStats s;
    s.tokens = p_->batch_tokens_total;
    if (p_->is_deep()) {
        const auto st = p_->deep->stats_snapshot();
        s.steps = st.tickets;
        s.reads_issued = st.reads_issued;
        s.submits = st.submits;
        s.no_io_batches = st.no_io_tickets;
        s.bytes_read = st.bytes_issued;
        s.batch_bytes = st.bytes_issued;
        for (size_t k = 0; k < 2; ++k) {
            s.lookups += st.layer[k].lookups;
            s.unique_rows += st.layer[k].unique_rows;
            s.lru_hits += st.layer[k].lru_hits;
            s.windows += st.layer[k].windows;
        }
        return s;
    }
    if (p_->t0_open) {
        const auto t = p_->t0.stats_snapshot();
        s.steps = t.steps;
        s.reads_issued = t.reads_issued;
        s.submits = t.submit_calls;
        s.no_io_batches = t.no_io_steps;
        s.bytes_read = t.bytes_issued;
        for (size_t k = 0; k < 2; ++k) {
            s.lookups += t.layer[k].lookups;
            s.unique_rows += t.layer[k].unique_rows;
            s.lru_hits += t.layer[k].lru_hits;
            s.windows += t.layer[k].windows;
            s.batch_bytes += t.layer[k].bytes;
        }
    }
    return s;
}

void EngramHost::reset_batch_stats() {
    if (p_->is_deep()) {
        p_->deep->reset_stats();
        p_->batch_tokens_total = 0;
        return;
    }
    if (p_->t0_open) p_->t0.reset_stats();
    p_->batch_tokens_total = 0;
}

void EngramHost::end() {
    if (p_->is_deep()) p_->release_deep_active();
    if (p_->t0_pending || p_->batch_t0) p_->drain_t0();
    p_->hint_rows.clear();
    if (p_->pending) { p_->streamer.release(p_->ticket); p_->pending = false; }
    p_->batch_t0 = false;
    p_->batch_streamer = false;
    p_->batch_m = 0;
}

// ---------------------------------------------------------------------------------------------
// Deep multi-ticket helpers (VJ_DS41_ENGRAM_DEEP_PREFETCH=1).
// ---------------------------------------------------------------------------------------------
bool EngramHost::Impl::prefetch_lookahead_impl(const uint32_t* token_ids, uint32_t M, uint32_t pos, std::string* why) {
    if (!is_deep()) return true;
    if (token_ids == nullptr || M == 0u || M > max_batch()) {
        if (why) *why = "Engram host: invalid lookahead batch";
        return false;
    }
    std::string err;
    const auto* ids = streamer.plan_ids(token_ids, M, pos, nullptr, &err);
    if (!ids) { if (why) *why = "Engram host: " + err; return false; }
    const size_t count = size_t(M) * tables.n_layers() * tables.n_hash_cols();
    for (auto it = lookahead.begin(); it != lookahead.end();) {
        if (it->ticket < 0 || !deep->ticket_alive(it->ticket)) { it = lookahead.erase(it); continue; }
        if (it->M == M && it->pos == pos && it->ids.size() == count &&
            std::memcmp(it->ids.data(), ids, count * sizeof(uint32_t)) == 0)
            return true;
        ++it;
    }
    const int t = deep->submit_ids(ids, M, &err);
    if (t < 0) { if (why) *why = "Engram deep lookahead: " + (err.empty() ? deep->last_error() : err); return false; }
    while (lookahead.size() >= deep->depth() - 1) {
        if (deep->ticket_alive(lookahead.front().ticket)) deep->release(lookahead.front().ticket);
        lookahead.erase(lookahead.begin());
    }
    Lookahead l;
    l.ticket = t;
    l.M = M;
    l.pos = pos;
    l.ids.assign(ids, ids + count);
    lookahead.push_back(std::move(l));
    return true;
}

bool EngramHost::prefetch_lookahead(const uint32_t* token_ids, uint32_t M, uint32_t pos, std::string* why) {
    if (!p_->open) { if (why) *why = "Engram host: not open"; return false; }
    if (!p_->is_deep()) return true;  // stock path: no separate lookahead tickets
    if (token_ids == nullptr || M == 0u || M > max_batch()) {
        if (why) *why = "Engram host: invalid lookahead batch";
        return false;
    }
    std::string err;
    const auto* ids = p_->streamer.plan_ids(token_ids, M, pos, nullptr, &err);
    if (!ids) { if (why) *why = "Engram host: " + err; return false; }
    const size_t count = size_t(M) * p_->tables.n_layers() * n_cols();
    // Exact duplicates are already in flight: keep the existing entry.
    for (const auto& l : p_->lookahead)
        if (l.M == M && l.pos == pos && l.ids.size() == count && std::memcmp(l.ids.data(), ids, count * sizeof(uint32_t)) == 0)
            return true;
    const int t = p_->deep->submit_ids(ids, M, &err);
    if (t < 0) { if (why) *why = "Engram deep lookahead: " + (err.empty() ? p_->deep->last_error() : err); return false; }
    if (p_->lookahead.size() >= p_->deep->depth()) {
        p_->deep->release(p_->lookahead.front().ticket);
        p_->lookahead.erase(p_->lookahead.begin());
    }
    EngramHost::Impl::Lookahead l;
    l.ticket = t;
    l.M = M;
    l.pos = pos;
    l.ids.assign(ids, ids + count);
    p_->lookahead.push_back(std::move(l));
    return true;
}

int EngramHost::deep_submit_tokens(const int32_t* tokens, uint32_t M, uint32_t pos, std::string* why) {
    if (!p_->is_deep()) return -1;
    if (!tokens || M == 0u || M > max_batch()) {
        if (why) *why = "Engram host: invalid deep token batch";
        return -1;
    }
    std::string err;
    std::vector<uint32_t> t32(M);
    for (uint32_t m = 0; m < M; ++m) {
        if (tokens[m] < 0) { if (why) *why = "Engram host: negative token in deep batch"; return -1; }
        t32[m] = static_cast<uint32_t>(tokens[m]);
    }
    const auto* ids = p_->streamer.plan_ids(t32.data(), M, pos, nullptr, &err);
    if (!ids) { if (why) *why = "Engram host: " + err; return -1; }
    const int t = p_->deep->submit_ids(ids, M, &err);
    if (t < 0 && why) *why = "Engram deep submit: " + (err.empty() ? p_->deep->last_error() : err);
    return t;
}

bool EngramHost::deep_rows_raw(int ticket, size_t slot, uint32_t M, const uint8_t** rows, std::string* why) {
    if (!p_->is_deep() || ticket < 0) { if (why) *why = "Engram host: deep rows_raw without deep"; return false; }
    if (slot >= p_->sources.size() || !rows) { if (why) *why = "Engram host: invalid deep row request"; return false; }
    std::string err;
    if (!p_->deep->wait_layer(ticket, slot, &err)) { if (why) *why = err; return false; }
    const uint8_t* rr = nullptr;
    size_t np = 0, nc = 0;
    if (!p_->deep->layer_rows(ticket, slot, &rr, &np, &nc) || np != M || nc != n_cols()) {
        if (why) *why = "Engram host: deep raw view geometry mismatch";
        return false;
    }
    *rows = rr;
    return true;
}

bool EngramHost::deep_rows_fp32(int ticket, size_t slot, uint32_t M, float* out, std::string* why) {
    if (!p_->is_deep() || ticket < 0) { if (why) *why = "Engram host: deep rows_fp32 without deep"; return false; }
    if (slot >= p_->sources.size() || !out) { if (why) *why = "Engram host: invalid deep row request"; return false; }
    std::string err;
    if (!p_->deep->wait_layer(ticket, slot, &err)) { if (why) *why = err; return false; }
    const uint8_t* rr = nullptr;
    size_t np = 0, nc = 0;
    if (!p_->deep->layer_rows(ticket, slot, &rr, &np, &nc) || np != M || nc != n_cols()) {
        if (why) *why = "Engram host: deep fp32 view geometry mismatch";
        return false;
    }
    const uint32_t dim = p_->tables.head_dim();
    const size_t rb = p_->tables.row_bytes();
    auto& bf = p_->scalar_bf16;
    for (uint32_t m = 0; m < M; ++m)
        for (size_t c = 0; c < nc; ++c) {
            const uint8_t* src = rr + (size_t(m) * nc + c) * rb;
            if (!vj::decode_row_bf16(src, rb, bf.data(), dim)) { if (why) *why = "Engram host: deep row decode failed"; return false; }
            float* dst = out + (size_t(m) * nc + c) * dim;
            for (uint32_t d = 0; d < dim; ++d) {
                const uint32_t u = uint32_t(bf[d]) << 16;
                std::memcpy(dst + d, &u, 4);
            }
        }
    return true;
}

void EngramHost::deep_release(int ticket) {
    if (p_->is_deep() && ticket >= 0) p_->deep->release(ticket);
}

}  // namespace vegajet::vmds41
