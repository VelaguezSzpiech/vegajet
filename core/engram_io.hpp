// SPDX-License-Identifier: AGPL-3.0-only
// Host-side I/O helpers for the DS41 verify fast path.
//
// VJ_DS41_VERIFY_HOST_ZERO=1 turns on the coalesced/parallel host-input uploader used by
// prefill_chunk() and the full-batch verify template replay path.  Each verify step used to
// issue ~15 synchronous host->device copies serially over ranks 0..2 (IoBlock, $x/$res/$hc/$pe,
// Engram $en rows, premade/AR descriptors, fallback programs ...).  CoalescedUploadBatch
// snapshots every request into host memory, applies last-writer-wins semantics at byte
// granularity, coalesces adjacent VA runs into sorted disjoint segments, and flushes all ranks
// concurrently (one backend upload_ranges() call per rank; KFD batches all copied ranges into a
// single AQL submit/wait per rank).
//
// VJ_DS41_VERIFY_ENGRAM_ASYNC=1 is the overlap knob for the Engram io_uring gather.  The
// measured 3-6 ms gather_ms spikes on novel tokens are the NVMe O_DIRECT service time of random
// rows when the 64 MiB host LRU misses: on ext4 the kernel issues plain IORING_OP_READ SQEs
// inline in the submitting thread.  The async path therefore (a) arms the single-submission
// T0 prefetcher for both Engram layers and all M tokens in one io_uring_enter (already offloaded
// to its helper thread), (b) grows the host LRU to 512 MiB (override with
// VJ_DS41_VERIFY_ENGRAM_LRU_MB=<n>), and (c) lets prefill_chunk() submit the verify slices
// before layer 1 / layer 14 and gather+upload each layer while the preceding GPU slice runs.
#pragma once

#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>

#include "core/vm_ds41_engram_host.hpp"

namespace vegajet::vmengine {

inline bool ds41_verify_env_truthy(const char* name) {
    const char* v = std::getenv(name);
    if (!v || !*v) return false;
    return std::strcmp(v, "1") == 0 || std::strcmp(v, "on") == 0 || std::strcmp(v, "true") == 0 ||
           std::strcmp(v, "yes") == 0;
}

inline bool ds41_batch_prefetch_on(uint32_t M) {
    return M > 1 && ds41_verify_env_truthy("VJ_ENGRAM_VERIFY_BATCH_PREFETCH");
}

// Fast prefill can exceed the reader's ring capacity. Keep one ticket live at a
// time and preserve token-major publication, including the final partial group.
template<class Host, class Publish>
bool ds41_prefill_engram_rows(Host& host, const int32_t* tokens, uint32_t pos, uint32_t M,
                              Publish publish, std::string* why) {
    const bool batch = ds41_batch_prefetch_on(M);
    const uint32_t cap = batch ? host.max_batch() : 1u; // EngramHost guarantees [1,16]
    std::vector<uint32_t> ids(batch ? cap : 0u);
    std::vector<float> row(size_t(host.n_cols()) * host.head_dim());
    for (uint32_t base = 0; base < M;) {
        const uint32_t n = std::min(cap, M - base);
        if (batch) {
            for (uint32_t i = 0; i < n; ++i) ids[i] = static_cast<uint32_t>(tokens[base + i]);
            if (!host.prefetch_batch(ids.data(), n, pos + base, why)) return false;
        } else if (!host.begin(tokens[base], pos + base, why)) return false;
        struct Ticket { Host& h; ~Ticket() { h.end(); } } ticket{host};
        for (uint32_t i = 0; i < n; ++i) {
            for (size_t e = 0; e < host.layers(); ++e) {
                if (!(batch ? host.rows_batch(e, i, row.data(), why) : host.rows(e, row.data(), why)) ||
                    !publish(base + i, e, row)) return false;
            }
        }
        base += n;
    }
    return true;
}

inline bool ds41_verify_host_zero_on() { return ds41_verify_env_truthy("VJ_DS41_VERIFY_HOST_ZERO"); }
inline bool ds41_verify_engram_fast_on() { return ds41_verify_env_truthy("VJ_DS41_VERIFY_ENGRAM_FAST"); }
// VJ_DS41_ENGRAM_DEEP_PREFETCH=1 (default OFF): route Engram lookups through the multi-ticket
// (2..4 deep) io_uring prefetcher (core/vj_engram_deep_prefetch.hpp) instead of the single-ticket
// T0 engine.  When OFF, every existing path is byte-identical and no protected object changes.
inline bool ds41_engram_deep_prefetch_on() { return ds41_verify_env_truthy("VJ_DS41_ENGRAM_DEEP_PREFETCH"); }
inline size_t ds41_engram_deep_depth() {
    if (const char* v = std::getenv("VJ_DS41_ENGRAM_PREFETCH_DEPTH"); v && *v) {
        char* end = nullptr;
        const unsigned long n = std::strtoul(v, &end, 10);
        if (end && *end == 0 && n >= 2 && n <= 4) return size_t(n);
    }
    return 3;
}
inline size_t ds41_engram_hot_l1_rows() {
    if (const char* v = std::getenv("VJ_DS41_ENGRAM_HOT_L1_ROWS"); v && *v) {
        char* end = nullptr;
        const unsigned long n = std::strtoul(v, &end, 10);
        if (end && *end == 0) return size_t(n);
    }
    return 8192;
}
inline bool ds41_verify_engram_async_on() { return ds41_verify_env_truthy("VJ_DS41_VERIFY_ENGRAM_ASYNC"); }
// VJ_DS41_VERIFY_ZERO_HOST=1 (default OFF): zero-host verify uploads (raw Q8 embedding rows +
// raw Engram fp8 rows decoded on GPU), 3-chunk async Engram replay with per-chunk prebaked
// reuse, and multi-M template caching. Explicit 1/on/true/yes arms it.
inline bool ds41_verify_zero_host_on() { return ds41_verify_env_truthy("VJ_DS41_VERIFY_ZERO_HOST"); }

// VJ_DS41_VERIFY_ENGRAM_WARM=1 (default OFF): fix the 2.2-8.2 ms warm verify gather_ms bug.
// With zero flags prefill_chunk() only arms the batched EngramHost reader under
// HOST_FAST/ENGRAM_ASYNC; a default verify step takes the serial begin()/rows() fallback on the
// raw EngramStreamer, which has NO host row LRU and issues blocking O_DIRECT reads per token even
// though setup prints "DS41 Engram row LRU: 8.00 GiB" (sized by host_cache_budget). The warm
// knob (host-only, bit-exact) (1) always uses the batched single-submission T0 prefetcher (+ the
// host row LRU) for verify M>=2, (2) keeps a step-keyed pinned buffer of the decoded
// [layer][m][cols*dim] fp32 rows so a repeated identical step does 0 NVMe reads, 0 row memcpy and
// 0 allocation and uploads straight from that buffer, (3) exposes the draft-token prefetch hook
// ds41_engram_prefetch_draft() callable from the DSpark draft window before verify starts.
inline bool ds41_verify_engram_warm_on() { return ds41_verify_env_truthy("VJ_DS41_VERIFY_ENGRAM_WARM"); }

// Pinned decoded-row step cache budget (bytes). Default 64 MiB; override VJ_DS41_VERIFY_ENGRAM_PIN_MB.
inline size_t ds41_verify_engram_pin_bytes() {
    if (const char* v = std::getenv("VJ_DS41_VERIFY_ENGRAM_PIN_MB"); v && *v) {
        char* end = nullptr;
        const unsigned long long mb = std::strtoull(v, &end, 10);
        if (end && *end == 0 && mb > 0 && mb <= 1024ull) return size_t(mb) << 20;
    }
    return size_t(64) << 20;
}

// Host LRU bytes for the Engram reader.  Under the async verify knob the production default is
// raised from 64 MiB to 512 MiB so repeated draft/verify n-gram rows stop re-reading NVMe.
// Under VJ_DS41_VERIFY_ENGRAM_WARM=1 the Engram row cache (LRU + pinned step buffers) stays inside
// the 8 GiB joint host row-cache cap: the pinned budget is reserved out of the LRU request.
inline size_t ds41_verify_engram_lru_bytes(size_t fallback) {
    constexpr size_t kRowCacheCap = size_t(8) << 30;
    if (const char* v = std::getenv("VJ_DS41_VERIFY_ENGRAM_LRU_MB"); v && *v) {
        char* end = nullptr;
        const unsigned long long mb = std::strtoull(v, &end, 10);
        if (end && *end == 0 && mb > 0 && mb <= 16384ull) {
            size_t bytes = size_t(mb) << 20;
            if (ds41_verify_engram_warm_on() && bytes > kRowCacheCap) bytes = kRowCacheCap;
            return bytes;
        }
    }
    size_t bytes = fallback;
    if ((ds41_verify_engram_async_on() || ds41_verify_zero_host_on()) && bytes <= (size_t(64) << 20))
        bytes = size_t(512) << 20;
    if (ds41_verify_engram_warm_on()) {
        const size_t pin = ds41_verify_engram_pin_bytes();
        const size_t lru_cap = kRowCacheCap > pin ? kRowCacheCap - pin : 0;
        if (bytes > lru_cap) bytes = lru_cap;
    }
    return bytes;
}

struct UploadSegment {
    uint64_t va = 0;
    std::vector<uint8_t> bytes;
};

struct UploadFlushStats {
    size_t raw_requests = 0;       // add() calls before coalescing
    size_t raw_bytes = 0;          // sum of add() byte counts
    size_t coalesced_segments = 0; // disjoint sorted VA segments handed to the backend
    size_t rank_batches = 0;       // active ranks flushed
    size_t bytes = 0;              // payload bytes actually transferred after coalescing
};

class CoalescedUploadBatch {
public:
    using UploadRangesFn =
        std::function<bool(uint32_t rank, const std::vector<UploadSegment>& segments, std::string* why)>;

    struct RankPlan {
        uint32_t rank = 0;
        std::vector<UploadSegment> segments;
    };

    void add(uint32_t rank, uint64_t va, const void* src, size_t bytes) {
        if (!bytes) return;
        Raw r;
        r.rank = rank;
        r.va = va;
        r.seq = seq_++;
        const auto* p = static_cast<const uint8_t*>(src);
        r.bytes.assign(p, p + bytes);
        raw_.push_back(std::move(r));
        finalized_ = false;
    }
    bool empty() const { return raw_.empty(); }
    void clear() {
        raw_.clear();
        plans_.clear();
        finalized_ = false;
    }

    // Exact staged layout: for every rank, sort every write boundary and materialise the latest
    // write covering each elementary interval (last-writer-wins), then merge adjacent intervals
    // into disjoint sorted segments.  Overlapping/repeated same-VA writes therefore collapse to
    // one correct segment with the latest bytes.
    void finalize() {
        plans_.clear();
        std::vector<uint32_t> ranks;
        for (const auto& r : raw_)
            if (std::find(ranks.begin(), ranks.end(), r.rank) == ranks.end()) ranks.push_back(r.rank);
        std::sort(ranks.begin(), ranks.end());
        for (const uint32_t rank : ranks) {
            std::vector<const Raw*> rs;
            std::vector<uint64_t> bounds;
            for (const auto& r : raw_)
                if (r.rank == rank && !r.bytes.empty()) {
                    rs.push_back(&r);
                    bounds.push_back(r.va);
                    bounds.push_back(r.va + r.bytes.size());
                }
            if (rs.empty()) continue;
            std::sort(bounds.begin(), bounds.end());
            bounds.erase(std::unique(bounds.begin(), bounds.end()), bounds.end());
            RankPlan plan;
            plan.rank = rank;
            for (size_t i = 0; i + 1u < bounds.size(); ++i) {
                const uint64_t a = bounds[i], b = bounds[i + 1u];
                if (a == b) continue;
                const Raw* win = nullptr;
                for (const Raw* r : rs)
                    if (r->va <= a && r->va + r->bytes.size() >= b &&
                        (!win || r->seq > win->seq))
                        win = r;
                if (!win) continue;
                const size_t off = static_cast<size_t>(a - win->va);
                const size_t len = static_cast<size_t>(b - a);
                if (!plan.segments.empty()) {
                    auto& last = plan.segments.back();
                    if (last.va + last.bytes.size() == a) {
                        last.bytes.insert(last.bytes.end(), win->bytes.begin() + static_cast<std::ptrdiff_t>(off),
                                          win->bytes.begin() + static_cast<std::ptrdiff_t>(off + len));
                        continue;
                    }
                }
                UploadSegment seg;
                seg.va = a;
                seg.bytes.assign(win->bytes.begin() + static_cast<std::ptrdiff_t>(off),
                                 win->bytes.begin() + static_cast<std::ptrdiff_t>(off + len));
                plan.segments.push_back(std::move(seg));
            }
            if (!plan.segments.empty()) plans_.push_back(std::move(plan));
        }
        finalized_ = true;
    }

    const std::vector<RankPlan>& plans() const { return plans_; }

    bool flush(const UploadRangesFn& fn, UploadFlushStats* stats, std::string* why, bool parallel_ranks = true) {
        if (!finalized_) finalize();
        UploadFlushStats s;
        s.raw_requests = raw_.size();
        for (const auto& r : raw_) s.raw_bytes += r.bytes.size();
        s.rank_batches = plans_.size();
        for (const auto& p : plans_) {
            s.coalesced_segments += p.segments.size();
            for (const auto& seg : p.segments) s.bytes += seg.bytes.size();
        }
        if (plans_.empty()) {
            if (stats) *stats = s;
            clear();
            return true;
        }
        std::vector<char> ok(plans_.size(), 0);
        std::vector<std::string> errs(plans_.size());
        if (parallel_ranks && plans_.size() > 1u) {
            std::vector<std::thread> threads;
            threads.reserve(plans_.size());
            for (size_t i = 0; i < plans_.size(); ++i)
                threads.emplace_back([&, i] {
                    ok[i] = fn(plans_[i].rank, plans_[i].segments, &errs[i]) ? 1 : 0;
                });
            for (auto& th : threads) th.join();
        } else {
            for (size_t i = 0; i < plans_.size(); ++i)
                ok[i] = fn(plans_[i].rank, plans_[i].segments, &errs[i]) ? 1 : 0;
        }
        bool all_ok = true;
        for (size_t i = 0; i < plans_.size(); ++i)
            if (!ok[i]) {
                all_ok = false;
                if (why && why->empty()) *why = errs[i].empty() ? "coalesced upload rank batch failed" : errs[i];
            }
        if (stats) *stats = s;
        clear();
        return all_ok;
    }

private:
    struct Raw {
        uint32_t rank = 0;
        uint64_t va = 0;
        uint64_t seq = 0;
        std::vector<uint8_t> bytes;
    };
    std::vector<Raw> raw_;
    std::vector<RankPlan> plans_;
    uint64_t seq_ = 0;
    bool finalized_ = false;
};


// ================================================================================================
// W84 Lane A -- per-step [ds41-verify-mri] Engram counters and the warm verify gather cache.
// ================================================================================================

// Per-step Engram counters printed on the [ds41-verify-mri] line:
//   lru_hits/lru_misses  unique (layer,row) probes served from host RAM / sent to NVMe
//   reads/bytes_read     NVMe aligned read windows completed / their byte total
//   memcpy_bytes         decoded row bytes written into the step staging buffer (0 on a pinned hit)
//   upload_bytes         row bytes handed to the device upload (identical on every pass)
//   pinned_hit           1 when the step was served from the pinned decode cache (0 I/O, 0 copy)
//   path/async           none | serial-sync | batch-streamer-sync | batch-t0-async | pinned-hit
struct EngramStepMri {
    uint64_t lru_hits = 0, lru_misses = 0, reads = 0, bytes_read = 0;
    uint64_t memcpy_bytes = 0, upload_bytes = 0;
    uint64_t pinned_hit = 0;
    const char* path = "none";
    bool async = false;
    double gather_cpu_ms = 0;
};

struct EngramWarmCounters {
    uint64_t lru_hits = 0, lru_misses = 0, nvme_reads = 0, nvme_bytes = 0;
    uint64_t row_memcpy_bytes = 0, upload_bytes = 0;
    uint64_t pinned_hits = 0, batch_steps = 0, sync_steps = 0, async_steps = 0;
    uint64_t draft_prefetches = 0, draft_pinned_skips = 0;
    uint64_t pinned_entries = 0, pinned_bytes = 0, pinned_evictions = 0;
    double gather_cpu_us = 0;
};

// Step-keyed pinned decode cache for the DS41 verify Engram gather.
//
// Hot path (repeated identical step at the same positions/token history):
//   begin_step() plans the n-gram row ids on the host (pure CPU, ~1 us at M=12), hashes them
//   together with (M, pos, geometry) and finds the pinned entry without copying or allocating.
//   rows() then returns the 4096-aligned pinned fp32 buffer [layer][m][cols*dim] filled by the
//   first pass, and the caller uploads from it in place: 0 NVMe reads, 0 row memcpy, 0 alloc.
// Miss path:
//   begin_step() allocates a fresh 4096-aligned staging buffer; the caller runs the batched
//   prefetch_batch()+rows_batch() decode into rows_mutable() (one write pass, no extra copy) and
//   calls finish_step(), which records the host batch counters and publishes the buffer into the
//   pinned cache (evicting the oldest entries past the pin byte budget).
class EngramWarmGather {
public:
    using Clock = std::chrono::steady_clock;

    EngramWarmGather() : pin_budget_(ds41_verify_engram_pin_bytes()) {}
    ~EngramWarmGather() { clear(); }
    EngramWarmGather(const EngramWarmGather&) = delete;
    EngramWarmGather& operator=(const EngramWarmGather&) = delete;

    // Process-local registry keyed by the EngramHost instance (one engine per process).
    static EngramWarmGather& for_host(vmds41::EngramHost* host) {
        static std::mutex mu;
        static std::unordered_map<const vmds41::EngramHost*, std::unique_ptr<EngramWarmGather>> reg;
        std::lock_guard<std::mutex> g(mu);
        auto& p = reg[host];
        if (!p) p.reset(new EngramWarmGather());
        return *p;
    }

    // Returns true when the step is served from the pinned decode cache (rows() valid; no I/O,
    // no copy, no allocation). Returns false on a miss: rows_mutable() is the staging buffer the
    // caller fills through prefetch_batch()+rows_batch() and then publishes with finish_step().
    bool begin_step(vmds41::EngramHost* host, const uint32_t* token_ids, uint32_t M, uint32_t pos,
                    std::string* why = nullptr) {
        const auto t0 = Clock::now();
        cur_ = nullptr;
        cur_step_ = EngramStepMri{};
        hit_this_step_ = false;
        step_t0_ = t0;
        if (!host || !host->is_open() || !token_ids || M == 0u) {
            if (why) *why = "engram warm gather: host not open / bad step arguments";
            return false;
        }
        const uint32_t layers = static_cast<uint32_t>(host->layers());
        const uint32_t cols = host->n_cols(), dim = host->head_dim(), rb = host->row_bytes();
        const size_t n_ids = size_t(M) * layers * cols;
        const uint32_t* plan = host->plan_ids(token_ids, M, pos, why);
        if (!plan) return false;
        if (Entry* e = find(M, pos, layers, cols, dim, rb, plan, n_ids)) {
            live_.reset();  // release any uncached over-budget staging buffer
            e->age = ++tick_;
            cur_ = e;
            hit_this_step_ = true;
            cur_step_.pinned_hit = 1;
            cur_step_.path = "pinned-hit";
            cur_step_.async = true;
            const double us = std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
            cur_step_.gather_cpu_ms = us / 1000.0;
            counters_.pinned_hits++;
            counters_.gather_cpu_us += us;
            return true;
        }
        live_.reset(new Entry());
        Entry* e = live_.get();
        e->M = M; e->pos = pos; e->layers = layers; e->cols = cols; e->dim = dim; e->row_bytes = rb;
        e->ids.assign(plan, plan + n_ids);
        e->floats = n_ids * dim;
        e->bytes = e->floats * sizeof(float);
        void* p = nullptr;
        if (posix_memalign(&p, 4096, e->bytes ? e->bytes : 4096) != 0 || !p) {
            live_.reset();
            if (why) *why = "engram warm gather: pinned row buffer allocation failed";
            return false;
        }
        e->data = static_cast<float*>(p);
        cur_ = e;
        return false;
    }

    float* rows_mutable() { return cur_ ? cur_->data : nullptr; }
    const float* rows() const { return cur_ ? cur_->data : nullptr; }
    size_t rows_floats() const { return cur_ ? cur_->floats : 0; }
    size_t rows_bytes() const { return cur_ ? cur_->bytes : 0; }
    bool pinned_hit_this_step() const { return hit_this_step_; }

    // Finalize a miss step: snapshot the host batch counters, record timings and publish the
    // decoded buffer into the pinned cache (evicting the oldest entries past the byte budget).
    void finish_step(vmds41::EngramHost* host) {
        if (!cur_ || hit_this_step_) return;
        Entry* e = cur_;
        if (host) {
            const vmds41::EngramBatchStats st = host->batch_stats();
            const uint64_t d_reads = st.reads_issued > seen_reads_ ? st.reads_issued - seen_reads_ : 0;
            const uint64_t d_bytes = st.bytes_read > seen_bytes_ ? st.bytes_read - seen_bytes_ : 0;
            seen_steps_ = st.steps;
            seen_reads_ = st.reads_issued;
            seen_bytes_ = st.bytes_read;
            const bool t0 = host->batch_path_active();
            cur_step_.lru_hits = st.lru_hits;  // per-last-step layer counters (reset per submit)
            cur_step_.lru_misses = st.unique_rows >= st.lru_hits ? st.unique_rows - st.lru_hits : 0;
            cur_step_.reads = d_reads;
            cur_step_.bytes_read = d_bytes;
            cur_step_.memcpy_bytes = e->bytes;  // decoded rows written into the step buffer
            cur_step_.path = t0 ? "batch-t0-async" : "batch-streamer-sync";
            cur_step_.async = t0;
            counters_.batch_steps++;
            if (t0) counters_.async_steps++; else counters_.sync_steps++;
            counters_.lru_hits += cur_step_.lru_hits;
            counters_.lru_misses += cur_step_.lru_misses;
            counters_.nvme_reads += d_reads;
            counters_.nvme_bytes += d_bytes;
            counters_.row_memcpy_bytes += e->bytes;
        }
        const double us = std::chrono::duration<double, std::micro>(Clock::now() - step_t0_).count();
        cur_step_.gather_cpu_ms = us / 1000.0;
        counters_.gather_cpu_us += us;
        if (e->bytes <= pin_budget_) {
            while (pinned_bytes_ + e->bytes > pin_budget_ && !buckets_.empty())
                if (!evict_oldest(e)) break;
            const uint64_t h = hash_key(e->M, e->pos, e->layers, e->cols, e->dim, e->row_bytes,
                                        e->ids.data(), e->ids.size());
            e->age = ++tick_;
            Entry* raw = e;
            buckets_[h].push_back(std::move(live_));
            pinned_bytes_ += raw->bytes;
            pinned_entries_++;
            cur_ = raw;
        }
        counters_.pinned_bytes = pinned_bytes_;
        counters_.pinned_entries = pinned_entries_;
        counters_.pinned_evictions = pinned_evictions_;
    }

    // Draft-token prefetch hook (call from the DSpark draft window, before the verify step).
    // Already-pinned steps are a no-op (no I/O). Otherwise arms the batched single-submission
    // prefetch for (token_ids, M, pos); prefill_chunk's own prefetch_batch() for the same step
    // adopts the in-flight batch instead of resubmitting.
    bool prefetch_draft(vmds41::EngramHost* host, const uint32_t* token_ids, uint32_t M, uint32_t pos,
                        std::string* why = nullptr) {
        if (!host || !host->is_open() || !token_ids || M == 0u) return false;
        if (M > host->max_batch()) return false;
        const uint32_t layers = static_cast<uint32_t>(host->layers());
        const uint32_t cols = host->n_cols();
        const uint32_t* plan = host->plan_ids(token_ids, M, pos, why);
        if (!plan) return false;
        if (find(M, pos, layers, cols, host->head_dim(), host->row_bytes(), plan,
                 size_t(M) * layers * cols)) {
            counters_.draft_pinned_skips++;
            return true;
        }
        const bool ok = host->prefetch_batch(token_ids, M, pos, why);
        if (ok) counters_.draft_prefetches++;
        return ok;
    }

    void note_upload(uint64_t bytes) {
        cur_step_.upload_bytes += bytes;
        counters_.upload_bytes += bytes;
    }
    const EngramWarmCounters& counters() const { return counters_; }
    const EngramStepMri& step_mri() const { return cur_step_; }
    void reset_stats() { counters_ = EngramWarmCounters{}; }
    size_t pinned_bytes() const { return pinned_bytes_; }
    size_t pin_budget_bytes() const { return pin_budget_; }
    void clear() {
        buckets_.clear();
        live_.reset();
        cur_ = nullptr;
        pinned_bytes_ = 0;
        pinned_entries_ = 0;
        pinned_evictions_ = 0;
    }

private:
    struct Entry {
        Entry() = default;
        ~Entry() { std::free(data); }
        Entry(const Entry&) = delete;
        Entry& operator=(const Entry&) = delete;
        uint32_t M = 0, pos = 0, layers = 0, cols = 0, dim = 0, row_bytes = 0;
        std::vector<uint32_t> ids;
        float* data = nullptr;
        size_t floats = 0, bytes = 0;
        uint64_t age = 0;
    };
    static uint64_t mix64(uint64_t k) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdull;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ull;
        k ^= k >> 33;
        return k;
    }
    static uint64_t hash_key(uint32_t M, uint32_t pos, uint32_t layers, uint32_t cols, uint32_t dim,
                             uint32_t row_bytes, const uint32_t* ids, size_t n) {
        uint64_t h = mix64(0x9e3779b97f4a7c15ull ^ (uint64_t(M) << 32) ^ uint64_t(pos));
        h = mix64(h ^ (uint64_t(layers) << 40) ^ (uint64_t(cols) << 16) ^ (uint64_t(dim) << 5) ^
                   uint64_t(row_bytes));
        for (size_t i = 0; i < n; ++i) h = mix64(h ^ uint64_t(ids[i])) ^ (uint64_t(i) * 0x100000001b3ull);
        return h;
    }
    Entry* find(uint32_t M, uint32_t pos, uint32_t layers, uint32_t cols, uint32_t dim,
                uint32_t row_bytes, const uint32_t* ids, size_t n) const {
        const uint64_t h = hash_key(M, pos, layers, cols, dim, row_bytes, ids, n);
        const auto it = buckets_.find(h);
        if (it == buckets_.end()) return nullptr;
        for (const auto& up : it->second) {
            Entry* e = up.get();
            if (e->M == M && e->pos == pos && e->layers == layers && e->cols == cols &&
                e->dim == dim && e->row_bytes == row_bytes && e->ids.size() == n &&
                std::memcmp(e->ids.data(), ids, n * sizeof(uint32_t)) == 0)
                return e;
        }
        return nullptr;
    }
    bool evict_oldest(const Entry* keep) {
        auto best_b = buckets_.end();
        size_t best_i = 0;
        uint64_t best_age = UINT64_MAX;
        for (auto b = buckets_.begin(); b != buckets_.end(); ++b)
            for (size_t i = 0; i < b->second.size(); ++i) {
                const Entry* e = b->second[i].get();
                if (e == keep) continue;
                if (e->age < best_age) { best_age = e->age; best_b = b; best_i = i; }
            }
        if (best_b == buckets_.end()) return false;
        pinned_bytes_ -= best_b->second[best_i]->bytes;
        pinned_entries_--;
        pinned_evictions_++;
        best_b->second.erase(best_b->second.begin() + static_cast<std::ptrdiff_t>(best_i));
        if (best_b->second.empty()) buckets_.erase(best_b);
        return true;
    }

    std::unordered_map<uint64_t, std::vector<std::unique_ptr<Entry>>> buckets_;
    std::unique_ptr<Entry> live_;
    Entry* cur_ = nullptr;
    bool hit_this_step_ = false;
    Clock::time_point step_t0_{};
    uint64_t tick_ = 0;
    size_t pin_budget_ = 0;
    size_t pinned_bytes_ = 0, pinned_entries_ = 0, pinned_evictions_ = 0;
    uint64_t seen_steps_ = 0, seen_reads_ = 0, seen_bytes_ = 0;
    EngramStepMri cur_step_;
    EngramWarmCounters counters_;
};

// Draft-token prefetch hook for the DSpark draft window (host-only, idempotent with verify's
// own prefetch_batch). Safe to call with M == 0 or a null host: returns false and does nothing.
inline bool ds41_engram_prefetch_draft(vmds41::EngramHost* host, const uint32_t* draft_tokens,
                                       uint32_t M, uint32_t pos, std::string* why = nullptr) {
    if (!host || !host->is_open() || !draft_tokens || M == 0u) return false;
    if (M > host->max_batch()) return false;
    return EngramWarmGather::for_host(host).prefetch_draft(host, draft_tokens, M, pos, why);
}

}  // namespace vegajet::vmengine
