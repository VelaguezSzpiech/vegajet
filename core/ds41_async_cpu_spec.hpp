// SPDX-License-Identifier: AGPL-3.0-only
// Async CPU Speculation Overlap Worker (opt-in behind VJ_DS41_ASYNC_CPU_SPEC=1, default OFF).
//
// Overlaps CPU suffix/N-gram matching + speculative Engram row pre-lookup while the GPU executes
// the 22-40 ms verify pass:
//   * SPSC submit never waits for space or work; waking an idle reader can briefly take sleep_mu_.
//   * Hot-path result handoff -> wait-free triple-buffered atomic mailbox (std::atomic::exchange,
//     acquire/release, zero mutex, zero ABA, always delivers the freshest completed result).
//   * Idle wait uses a lightweight condition_variable so the worker burns 0% CPU between verify steps
//     while never holding a lock during job execution or result handoff.
//   * Clean epoch-based cancellation (`cancel()`), bounded/blocking `drain()`, and RAII `shutdown()`
//     reject stale results on take (publication can race cancellation) and join before releasing callbacks.
//   * Strictly lossless: callers MUST verify (epoch, pos, exact accepted token prefix) before using
//     any speculative suffix/Engram result; mismatches are discarded cleanly.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace vegajet::async_spec {

constexpr const char* kEnvVar = "VJ_DS41_ASYNC_CPU_SPEC";
constexpr size_t kReqQueueCap = 16u;          // power of two; SPSC ring capacity
constexpr size_t kMaxHistoryWindow = 2048u;   // bounded committed-history snapshot copied per job
constexpr size_t kMaxPredictedTokens = 12u;   // max root + draft tokens speculated during verify
constexpr size_t kMaxDraftTokens = 12u;       // max suffix continuation tokens emitted
constexpr size_t kMaxEngramRows = kMaxDraftTokens * 2u * 24u; // [bonus + tail][layer][column]

// A speculative ticket never spans iterations: submit only after the next live decision.
template<class Host> struct StepTicket {
    Host* host = nullptr;
    StepTicket() = default;
    StepTicket(const StepTicket&) = delete;
    StepTicket& operator=(const StepTicket&) = delete;
    ~StepTicket() { if (host) host->end(); }
};

// Stable capability only: an in-flight batch can own T0 during speculation.
// can_warm_plan() is the separate, transient test when consuming the result.
template<class Host>
bool has_plan_consumer(const Host* host) {
    return host && host->is_open() && host->max_batch() >= 2 && host->batch_path_active();
}

inline bool can_predict(uint32_t pos, uint32_t capacity, uint32_t remaining, uint32_t k) {
    // Current root already emitted. Need k accepted tokens, the bonus, and at least one draft.
    return k && k < kMaxPredictedTokens && pos < capacity && capacity - pos >= k + 3 && remaining >= k + 2;
}

struct CommittedHistory {
    std::vector<int32_t> ids;
    size_t end = 0;

    void seed(const std::vector<int32_t>& prompt) {
        end = prompt.size();
        ids.assign(prompt.end() - std::min(end, kMaxHistoryWindow), prompt.end());
    }
    // Never bridge a gap with old tokens. Return false to invalidate derived plans.
    bool advance(size_t pos, int32_t root, const std::vector<int32_t>& accepted = {}) {
        const bool contiguous = end == pos;
        if (!contiguous) ids.clear();
        ids.push_back(root);
        ids.insert(ids.end(), accepted.begin(), accepted.end());
        if (ids.size() > kMaxHistoryWindow) ids.erase(ids.begin(), ids.end() - kMaxHistoryWindow);
        end = pos + 1 + accepted.size();
        return contiguous;
    }
};

inline bool env_enabled() {
    static const bool on = [] {
        const char* e = std::getenv(kEnvVar);
        return e && std::strcmp(e, "1") == 0;
    }();
    return on;
}

struct SuffixMatchResult {
    uint32_t match_length = 0u;
    uint32_t draft_len = 0u;
    uint32_t confident = 0u;
    std::array<int32_t, kMaxDraftTokens> draft{};
};

// Fast, deterministic, allocation-free suffix/N-gram matcher over a bounded token history.
// Finds the longest suffix of history[0..n_hist-1] (length >= min_match, capped at max_match)
// that appeared earlier in history[0..n_hist-2], and copies up to max_draft continuation tokens.
// Computes per-step follower confidence via distinct-branch degree (1 / degree) and exact support.
inline SuffixMatchResult match_suffix_ngram(const int32_t* history,
                                            size_t n_hist,
                                            uint32_t min_match,
                                            uint32_t max_draft,
                                            float min_confidence = 0.30f,
                                            uint32_t max_match = 32u) {
    SuffixMatchResult out;
    if (!history || n_hist < 2u || max_draft == 0u) return out;
    const uint32_t capped_draft = std::min<uint32_t>(max_draft, static_cast<uint32_t>(kMaxDraftTokens));
    const uint32_t capped_min = std::max<uint32_t>(min_match, 1u);
    const size_t lim_match = std::min<size_t>({max_match, n_hist - 1u});
    if (lim_match < capped_min) return out;

    size_t best_len = 0u;
    size_t best_end = 0u;  // exclusive index in history where the matched earlier occurrence ends
    // Scan from most-recent to oldest so ties favor recency (matching adaptive suffix heuristics).
    for (size_t end = n_hist - 1u; end >= capped_min; --end) {
        size_t len = 0u;
        const size_t max_here = std::min(lim_match, end);
        while (len < max_here && history[end - 1u - len] == history[n_hist - 1u - len]) {
            ++len;
        }
        if (len >= capped_min && len > best_len) {
            best_len = len;
            best_end = end;
            if (best_len == lim_match) break;  // cannot beat max_match
        }
    }
    if (best_len == 0u || best_end >= n_hist) return out;

    out.match_length = static_cast<uint32_t>(best_len);
    const size_t avail = std::min<size_t>(capped_draft, n_hist - 1u - best_end);
    // Actually allow reading continuations up to n_hist (earlier occurrences end before n_hist - best_len).
    const size_t max_cont = std::min<size_t>(capped_draft, n_hist - best_end);
    (void)avail;
    for (size_t j = 0u; j < max_cont; ++j) {
        out.draft[j] = history[best_end + j];
    }
    out.draft_len = static_cast<uint32_t>(max_cont);

    // Simple deterministic confidence estimate: count distinct followers for the matched suffix tail.
    const size_t ctx_len = std::min<size_t>(best_len, 4u);
    float cum_conf = 1.0f;
    uint32_t confident = 0u;
    for (size_t j = 0u; j < max_cont; ++j) {
        const size_t pos = best_end + j;
        if (pos < ctx_len) break;
        uint32_t support = 0u;
        uint32_t hits = 0u;
        const int32_t target = out.draft[j];
        for (size_t e = ctx_len; e < n_hist - 1u; ++e) {
            bool eq = true;
            for (size_t k = 0u; k < ctx_len; ++k) {
                if (history[e - 1u - k] != history[pos - 1u - k]) { eq = false; break; }
            }
            if (!eq) continue;
            ++support;
            if (history[e] == target) ++hits;
        }
        const float p = support > 0u ? (static_cast<float>(hits) / static_cast<float>(support + 1u)) : 0.0f;
        cum_conf *= p;
        if (cum_conf >= min_confidence && confident == static_cast<uint32_t>(j)) {
            ++confident;
        }
    }
    out.confident = confident;
    return out;
}

struct SpecJob {
    uint64_t epoch = 0u;
    uint32_t pos = 0u;                    // predicted next position after verify finishes
    uint32_t history_len = 0u;            // committed tokens in history[0..history_len-1]
    uint32_t n_predicted = 0u;            // predicted accepted tokens appended to history snapshot
    uint32_t min_match = 4u;
    uint32_t max_draft = 5u;
    float    min_confidence = 0.30f;
    std::array<int32_t, kMaxPredictedTokens> predicted{};
    std::array<int32_t, kMaxHistoryWindow>   history{};
};

struct SpecResult {
    uint64_t epoch = 0u;
    uint32_t pos = 0u;
    uint32_t n_predicted = 0u;
    uint32_t suffix_match_len = 0u;
    uint32_t suffix_len = 0u;
    uint32_t suffix_confident = 0u;
    uint32_t engram_n_rows = 0u;
    bool     engram_ok = false;
    uint64_t work_ns = 0u;
    std::array<int32_t, kMaxPredictedTokens> predicted{};
    std::array<int32_t, kMaxDraftTokens>     suffix_draft{};
    std::array<uint32_t, kMaxEngramRows>     engram_rows{};

    // Strict lossless parity validation: caller may consume this result ONLY when epoch, position,
    // and every predicted token match the actual verified outcome.
    bool matches_verified(uint64_t expected_epoch,
                          uint32_t actual_pos,
                          const int32_t* actual_tokens,
                          uint32_t n_actual) const {
        if (!expected_epoch || epoch != expected_epoch || pos != actual_pos || n_predicted != n_actual ||
            n_actual > predicted.size()) return false;
        if (n_actual == 0u) return true;
        if (!actual_tokens) return false;
        for (uint32_t i = 0u; i < n_actual; ++i) {
            if (predicted[i] != actual_tokens[i]) return false;
        }
        return true;
    }
};

// Main-thread consumption helper for a verified-hit cache entry (VJ_DS41_ASYNC_CPU_SPEC=1).
// A cached SpecResult is only valid for the exact next decode cycle: the caller stores the verified-hit
// position and next token, then calls this helper on the next cycle. On a position/token mismatch or an
// invalidated MISS the helper returns false and leaves out_len == 0, guaranteeing zero stale reuse.
// Index zero predicts the bonus, not a draft. The tail is a hint only: use the live cascade
// for shifted confidence, governor, hybrid/tree policy and accounting.
inline bool consume_cached_suffix(const SpecResult& cached_res,
                                  bool cached_valid,
                                  uint32_t cached_pos,
                                  int32_t cached_next,
                                  uint32_t current_pos,
                                  int32_t current_next,
                                  uint32_t max_draft,
                                  std::array<int32_t, kMaxDraftTokens>* out_tokens,
                                  uint32_t* out_len) {
    if (out_len) *out_len = 0u;
    if (!cached_valid || !out_tokens || !out_len) return false;
    if (cached_pos != current_pos || cached_res.pos != current_pos) return false;
    if (cached_next != current_next || current_next < 0 || cached_res.suffix_draft[0] != current_next ||
        cached_res.suffix_len < 2u || cached_res.suffix_len > kMaxDraftTokens) return false;
    const uint32_t n = std::min<uint32_t>({cached_res.suffix_len - 1u, max_draft,
                                            static_cast<uint32_t>(kMaxDraftTokens)});
    if (n == 0u) return false;
    for (uint32_t j = 0u; j < n; ++j) (*out_tokens)[j] = cached_res.suffix_draft[j + 1u];
    *out_len = n;
    return true;
}

inline size_t policy_plan_rows(const SpecResult& hint, bool suffix_only, uint32_t pos, int32_t root,
                               const std::vector<int32_t>& decided, uint32_t room) {
    if (!suffix_only || !hint.engram_ok || decided.empty() || decided.size() > room ||
        decided.size() >= kMaxDraftTokens || !hint.engram_n_rows || hint.engram_n_rows > kMaxEngramRows) return 0;
    std::array<int32_t, kMaxDraftTokens> tail{};
    uint32_t n = 0;
    if (!consume_cached_suffix(hint, true, hint.pos, hint.suffix_draft[0], pos, root,
                               static_cast<uint32_t>(decided.size()), &tail, &n) ||
        n != decided.size() || !std::equal(decided.begin(), decided.end(), tail.begin()) ||
        hint.engram_n_rows % hint.suffix_len) return 0;
    return (hint.engram_n_rows / hint.suffix_len) * (n + 1);
}

struct WorkerStats {
    uint64_t submitted = 0u;
    uint64_t executed = 0u;
    uint64_t skipped_stale = 0u;
    uint64_t cancelled = 0u;
    uint64_t published = 0u;
    uint64_t consumed = 0u;
    uint64_t dropped_full = 0u;
    uint64_t total_work_ns = 0u;
};

// Optional hook for speculative Engram row pre-lookup (MUST be thread-safe against the live EngramHost;
// e.g. uses immutable HashTables + local HashPlanner snapshot, never mutates the live io_uring ring).
// Returns true on success and fills out_rows[0..*out_count-1] (capped at max_rows).
using EngramPreLookupFn = std::function<bool(const SpecJob& job,
                                             const SuffixMatchResult& suffix,
                                             uint32_t* out_rows,
                                             size_t max_rows,
                                             size_t* out_count)>;

// Optional custom suffix matcher (e.g. a worker-owned SuffixIndex snapshot).
using SuffixMatchFn = std::function<SuffixMatchResult(const SpecJob& job)>;

class AsyncCpuSpecWorker {
public:
    AsyncCpuSpecWorker() = default;
    ~AsyncCpuSpecWorker() { shutdown(); }
    AsyncCpuSpecWorker(const AsyncCpuSpecWorker&) = delete;
    AsyncCpuSpecWorker& operator=(const AsyncCpuSpecWorker&) = delete;

    // Starts the background worker thread. Idempotent if already running.
    void start(EngramPreLookupFn engram_fn = {}, SuffixMatchFn suffix_fn = {}) {
        if (running_.load(std::memory_order_acquire)) return;
        engram_fn_ = std::move(engram_fn);
        suffix_fn_ = std::move(suffix_fn);
        stop_.store(false, std::memory_order_release);
        cancel_epoch_.store(0u, std::memory_order_release);
        head_.store(0u, std::memory_order_release);
        tail_.store(0u, std::memory_order_release);
        middle_.store(2u, std::memory_order_release);
        write_idx_ = 0u;
        read_idx_ = 1u;
        active_.store(false, std::memory_order_release);
        running_.store(true, std::memory_order_release);
        thread_ = std::thread([this] { run_loop(); });
    }

    bool running() const { return running_.load(std::memory_order_acquire); }

    // Single producer. Bounded queue, no space wait; idle wakeup synchronizes via sleep_mu_.
    bool submit(const SpecJob& job) {
        if (!running_.load(std::memory_order_acquire) || stop_.load(std::memory_order_acquire)) return false;
        if (is_cancelled(job.epoch) || job.history_len > job.history.size() ||
            job.n_predicted > job.predicted.size()) return false;
        const uint64_t tail = tail_.load(std::memory_order_relaxed);
        const uint64_t head = head_.load(std::memory_order_acquire);
        if (tail - head >= kReqQueueCap) {
            dropped_full_.fetch_add(1u, std::memory_order_relaxed);
            return false;
        }
        req_ring_[tail & (kReqQueueCap - 1u)] = job;
        tail_.store(tail + 1u, std::memory_order_seq_cst);
        submitted_.fetch_add(1u, std::memory_order_relaxed);
        if (sleeping_.load(std::memory_order_seq_cst)) {
            std::lock_guard<std::mutex> lk(sleep_mu_);
            sleep_cv_.notify_one();
        }
        return true;
    }

    // Convenience helper that snapshots the tail of a committed history vector + predicted tokens.
    bool submit_snapshot(uint64_t epoch,
                         uint32_t pos,
                         const int32_t* committed_hist,
                         size_t committed_len,
                         const int32_t* pred_tokens,
                         uint32_t n_pred,
                         uint32_t min_match = 4u,
                         uint32_t max_draft = 5u,
                         float min_confidence = 0.30f) {
        if (!running_.load(std::memory_order_acquire)) return false;
        if (n_pred > kMaxPredictedTokens || (n_pred && !pred_tokens) || (committed_len && !committed_hist)) return false;
        SpecJob job;
        job.epoch = epoch;
        job.pos = pos;
        job.min_match = min_match;
        job.max_draft = std::min<uint32_t>(max_draft, static_cast<uint32_t>(kMaxDraftTokens));
        job.min_confidence = min_confidence;
        const uint32_t np = std::min<uint32_t>(n_pred, static_cast<uint32_t>(kMaxPredictedTokens));
        job.n_predicted = np;
        if (pred_tokens && np > 0u) {
            std::copy_n(pred_tokens, np, job.predicted.begin());
        }
        const size_t max_keep = kMaxHistoryWindow - np;
        const size_t keep = committed_hist ? std::min(committed_len, max_keep) : 0u;
        if (keep > 0u) {
            std::copy_n(committed_hist + (committed_len - keep), keep, job.history.begin());
        }
        for (uint32_t i = 0u; i < np; ++i) {
            job.history[keep + i] = job.predicted[i];
        }
        job.history_len = static_cast<uint32_t>(keep + np);
        return submit(job);
    }

    // Lock-free wait-free result handoff (triple buffer). Returns true iff a fresh result was taken.
    bool try_take(SpecResult& out) {
        if ((middle_.load(std::memory_order_acquire) & 4u) == 0u) return false;
        const uint32_t prev = middle_.exchange(read_idx_, std::memory_order_acq_rel);
        read_idx_ = prev & 3u;
        if ((prev & 4u) == 0u) return false;
        if (is_cancelled(res_buf_[read_idx_].epoch)) return false;
        out = res_buf_[read_idx_];
        consumed_.fetch_add(1u, std::memory_order_relaxed);
        return true;
    }

    // Marks all jobs with epoch <= `up_to_epoch` cancelled. Safe from producer thread at any time.
    void cancel(uint64_t up_to_epoch = UINT64_MAX) {
        uint64_t cur = cancel_epoch_.load(std::memory_order_acquire);
        while (cur < up_to_epoch &&
               !cancel_epoch_.compare_exchange_weak(cur, up_to_epoch, std::memory_order_acq_rel,
                                                    std::memory_order_acquire)) {}
        // Only try_take owns read_idx_; it checks the watermark after acquiring the buffer.
    }

    // Wait until all submitted jobs have been drained (completed or cancelled) and worker is idle.
    bool drain(uint64_t timeout_ms = 5000u) {
        if (!running_.load(std::memory_order_acquire)) return true;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
        for (;;) {
            const uint64_t h = head_.load(std::memory_order_acquire);
            const uint64_t t = tail_.load(std::memory_order_acquire);
            if (h == t && !active_.load(std::memory_order_acquire)) return true;
            if (std::chrono::steady_clock::now() >= deadline) return false;
            std::this_thread::yield();
        }
    }

    // Cancel pending work, wake worker, join cleanly, and release callbacks.
    void shutdown() {
        const bool was_running = running_.exchange(false, std::memory_order_acq_rel);
        stop_.store(true, std::memory_order_release);
        cancel_epoch_.store(UINT64_MAX, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(sleep_mu_);
            sleep_cv_.notify_all();
        }
        if (was_running && thread_.joinable()) {
            thread_.join();
        }
        engram_fn_ = {};
        suffix_fn_ = {};
    }

    WorkerStats stats() const {
        WorkerStats s;
        s.submitted = submitted_.load(std::memory_order_relaxed);
        s.executed = executed_.load(std::memory_order_relaxed);
        s.skipped_stale = skipped_stale_.load(std::memory_order_relaxed);
        s.cancelled = cancelled_.load(std::memory_order_relaxed);
        s.published = published_.load(std::memory_order_relaxed);
        s.consumed = consumed_.load(std::memory_order_relaxed);
        s.dropped_full = dropped_full_.load(std::memory_order_relaxed);
        s.total_work_ns = total_work_ns_.load(std::memory_order_relaxed);
        return s;
    }

private:
    bool is_cancelled(uint64_t epoch) const {
        return stop_.load(std::memory_order_acquire) || epoch <= cancel_epoch_.load(std::memory_order_acquire);
    }

    void publish_result(const SpecResult& r) {
        res_buf_[write_idx_] = r;
        const uint32_t prev = middle_.exchange(write_idx_ | 4u, std::memory_order_acq_rel);
        write_idx_ = prev & 3u;
        published_.fetch_add(1u, std::memory_order_relaxed);
    }

    void run_loop() {
        for (;;) {
            if (stop_.load(std::memory_order_acquire)) break;
            const uint64_t head = head_.load(std::memory_order_relaxed);
            const uint64_t tail = tail_.load(std::memory_order_acquire);
            if (head == tail) {
                sleeping_.store(true, std::memory_order_seq_cst);
                // Re-check after setting sleeping_ to avoid lost wakeup.
                if (stop_.load(std::memory_order_acquire) || head_.load(std::memory_order_relaxed) != tail_.load(std::memory_order_seq_cst)) {
                    sleeping_.store(false, std::memory_order_relaxed);
                    continue;
                }
                std::unique_lock<std::mutex> lk(sleep_mu_);
                sleep_cv_.wait_for(lk, std::chrono::milliseconds(5), [&] {
                    return stop_.load(std::memory_order_acquire) ||
                           head_.load(std::memory_order_relaxed) != tail_.load(std::memory_order_acquire);
                });
                sleeping_.store(false, std::memory_order_relaxed);
                continue;
            }

            // Mark active before advancing head_ so drain() never returns while a job is executing.
            active_.store(true, std::memory_order_seq_cst);
            // Coalesce stale queued jobs: jump to the newest job in the ring.
            const uint64_t latest = tail - 1u;
            if (latest > head) {
                skipped_stale_.fetch_add(latest - head, std::memory_order_relaxed);
            }
            const SpecJob job = req_ring_[latest & (kReqQueueCap - 1u)];
            head_.store(tail, std::memory_order_release);

            if (is_cancelled(job.epoch)) {
                cancelled_.fetch_add(1u, std::memory_order_relaxed);
                active_.store(false, std::memory_order_release);
                continue;
            }

            const auto t0 = std::chrono::steady_clock::now();
            SuffixMatchResult sfx = suffix_fn_
                ? suffix_fn_(job)
                : match_suffix_ngram(job.history.data(), job.history_len,
                                     job.min_match, job.max_draft, job.min_confidence);

            if (is_cancelled(job.epoch)) {
                cancelled_.fetch_add(1u, std::memory_order_relaxed);
                active_.store(false, std::memory_order_release);
                continue;
            }

            SpecResult res;
            res.epoch = job.epoch;
            res.pos = job.pos;
            res.n_predicted = job.n_predicted;
            std::copy_n(job.predicted.begin(), job.n_predicted, res.predicted.begin());
            res.suffix_match_len = sfx.match_length;
            res.suffix_len = sfx.draft_len;
            res.suffix_confident = sfx.confident;
            res.suffix_draft = sfx.draft;

            if (engram_fn_ && sfx.draft_len >= 2 && sfx.draft_len <= kMaxDraftTokens) {
                size_t nrows = 0u;
                res.engram_ok = engram_fn_(job, sfx, res.engram_rows.data(), kMaxEngramRows, &nrows);
                res.engram_ok = res.engram_ok && nrows && nrows <= kMaxEngramRows;
                if (res.engram_ok) res.engram_n_rows = static_cast<uint32_t>(nrows);
            }

            const uint64_t ns = static_cast<uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count());
            res.work_ns = ns;
            total_work_ns_.fetch_add(ns, std::memory_order_relaxed);
            executed_.fetch_add(1u, std::memory_order_relaxed);

            if (!is_cancelled(job.epoch)) {
                publish_result(res);
            } else {
                cancelled_.fetch_add(1u, std::memory_order_relaxed);
            }
            active_.store(false, std::memory_order_release);
        }
    }

    // SPSC request ring
    std::array<SpecJob, kReqQueueCap> req_ring_{};
    alignas(64) std::atomic<uint64_t> head_{0u};
    alignas(64) std::atomic<uint64_t> tail_{0u};

    // Wait-free triple-buffered result mailbox: bit 2 = fresh flag, bits 1:0 = middle index.
    std::array<SpecResult, 3> res_buf_{};
    alignas(64) std::atomic<uint32_t> middle_{2u};
    uint32_t write_idx_ = 0u;  // worker-exclusive
    uint32_t read_idx_ = 1u;   // consumer-exclusive

    // Lifecycle & cancellation
    alignas(64) std::atomic<bool> running_{false};
    std::atomic<bool> stop_{false};
    std::atomic<bool> active_{false};
    std::atomic<bool> sleeping_{false};
    std::atomic<uint64_t> cancel_epoch_{0u};

    // Idle wait only (never held during job execution or handoff)
    std::mutex sleep_mu_;
    std::condition_variable sleep_cv_;
    std::thread thread_;

    // Callbacks (set before thread start, cleared after join)
    EngramPreLookupFn engram_fn_;
    SuffixMatchFn suffix_fn_;

    // Telemetry
    std::atomic<uint64_t> submitted_{0u};
    std::atomic<uint64_t> executed_{0u};
    std::atomic<uint64_t> skipped_stale_{0u};
    std::atomic<uint64_t> cancelled_{0u};
    std::atomic<uint64_t> published_{0u};
    std::atomic<uint64_t> consumed_{0u};
    std::atomic<uint64_t> dropped_full_{0u};
    std::atomic<uint64_t> total_work_ns_{0u};
};

}  // namespace vegajet::async_spec
