// SPDX-License-Identifier: AGPL-3.0-only
// Host side of the DS41 Engram residual (Opus MLA_VK_SEAM_SPEC s4): per token, hash the n-grams, fetch the 24 rows of each Engram layer
// from the two external regions (fp8 payload + E8M0 scales) with plain IORING_OP_READ + O_DIRECT (never READ_FIXED), decode them
// (e4m3 * 2^(e8m0 - 127), rounded to bf16) and hand back fp32 [n_cols][head_dim] images for the token-global $en<L> values.
// begin() issues the reads as soon as the token is known (the t0 prefetch); finish() waits and decodes just before the upload.
//
// Batched M=2..6 speculative/draft lookups (prefetch_batch()/lookup_batch()): every drafted token's Layer 1 + Layer 14 n-gram
// lookups are hashed together and submitted in ONE overlapped async io_uring batch (plain IORING_OP_READ + O_DIRECT through
// split_address(); IORING_OP_READ_FIXED is never used because the ntfs3 Engram volume returns -EFAULT for it). Repeated n-gram
// rows across the M tokens are deduplicated before submission and host-RAM LRU hits issue zero SQEs/system calls.
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace vegajet::vmds41 {

// Smart verify Engram split policy:
//   * batch_ready() && EN_HIT_UNIFIED=1 -> true: every row is already resident/reaped, so the
//     verify path keeps the single-submission (ONE_SUBMIT) zero-sync fast path (no cuts).
//   * cold miss (batch_ready()==false) or EN_HIT_UNIFIED=0 -> false: stage the layer reads at the
//     Engram layer cuts so ONE_SUBMIT never blocks on both layers before Layer 0.  Layer 1's
//     gather overlaps the verify prefix and Layer 14's reads hide behind GPU Layers 1..13.
inline bool verify_engram_ready_unified(bool batch_ready, bool en_hit_unified) {
    return batch_ready && en_hit_unified;
}

// Empty cuts select a single unified verify submission. Splitting only hides
// outstanding reads and must preserve identical submission boundaries on all ranks.
inline std::vector<uint32_t> verify_engram_cuts(bool ready, size_t layers, size_t dispatches,
                                                const std::vector<std::vector<uint32_t>>& ranks) {
    if (ready || ranks.empty() || ranks.front().size() != layers) return {};
    for (auto cut : ranks.front())
        if (cut == UINT32_MAX || cut >= dispatches) return {};
    for (const auto& cuts : ranks)
        if (cuts != ranks.front()) return {};
    return ranks.front();
}

// One external two-region table, as pack.json `external` + the checkpoint config describe it.
struct EngramSource {
    uint32_t layer = 0;
    std::string shard_path;         // <mirror>/<shard>
    uint64_t weight_offset = 0;     // absolute file offset of weight row 0
    uint64_t scale_offset = 0;      // absolute file offset of scale row 0
    uint64_t rows = 0;
};

// Tunables for the host reader. The defaults are the production values; synthetic offline tests may fold the
// physical I/O row into a small file (`io_fold_rows`, same convention as vj::T0Config) and size the host LRU.
struct EngramHostConfig {
    uint32_t max_batch = 8;               // largest M accepted by prefetch_batch()/lookup_batch()
    size_t lru_bytes = size_t(64) << 20;  // host-RAM LRU row cache; 0 disables it
    // I/O row = real hash id % io_fold_rows[layer_slot] (0 = identity). Dedup/LRU keys always use the real id.
    std::vector<uint64_t> io_fold_rows;
    bool prefer_t0 = false;              // raw M=1 staged replay can overlap the first layer prefix
};

// Counters for the batched path (aggregated from the single-ticket prefetcher).
struct EngramBatchStats {
    uint64_t steps = 0;          // prefetch_batch() batches that reached the I/O planner
    uint64_t tokens = 0;         // tokens requested across those batches
    uint64_t lookups = 0;        // M * layers * n_cols before dedup
    uint64_t unique_rows = 0;    // unique (layer,row) pairs after in-batch dedup
    uint64_t lru_hits = 0;       // unique rows served from host RAM (zero I/O)
    uint64_t windows = 0;        // aligned read windows submitted (payload + scale)
    uint64_t reads_issued = 0;   // windows that actually completed from the device
    uint64_t submits = 0;        // io_uring_enter submission calls (0 for an all-LRU batch)
    uint64_t no_io_batches = 0;  // batches whose rows were all LRU hits (0 SQEs / 0 syscalls)
    uint64_t bytes_read = 0;     // NVMe window bytes actually completed (cumulative)
    uint64_t batch_bytes = 0;    // completed bytes for the latest T0 batch only
    uint64_t duplicate_lookups() const { return lookups > unique_rows ? lookups - unique_rows : 0; }
};

class EngramHost {
public:
    EngramHost();
    ~EngramHost();
    EngramHost(const EngramHost&) = delete;
    EngramHost& operator=(const EngramHost&) = delete;
    // `sources` in ascending layer order; every one must match the hash tables' layer id / row count (fail closed).
    bool open(const std::string& hash_tables_path, const std::vector<EngramSource>& sources, std::string* why,
              const EngramHostConfig& cfg = EngramHostConfig{});
    bool is_open() const;
    uint32_t n_cols() const;
    uint32_t head_dim() const;
    uint32_t row_bytes() const;
    size_t layers() const;
    uint32_t max_batch() const;
    // True when the t0 async prefetcher (core/vj_engram_t0_prefetch.hpp, VJ_DS41_ENGRAM_T0=1) serves begin()/rows() instead of the
    // EngramStreamer ticket path. Same rows, same decode (e4m3 * 2^(e8m0 - 127) -> bf16 -> fp32); only the submit/join shape differs.
    bool t0_active() const;
    // True once prefetch_batch() is able to route through the single-ticket + host-LRU prefetcher (always armed lazily
    // for <= 2 Engram layers).
    bool batch_path_active() const;
    // VJ_DS41_ENGRAM_DEEP_PREFETCH=1: the multi-ticket (2..4 deep) DeepPrefetcher serves the same
    // begin()/rows(), prefetch_batch()/prefetch_tree()/rows_batch()/batch_raw_view() calls without
    // draining the previous ticket.  False = stock single-ticket path is byte-identical.
    bool deep_active() const;
    // Submit an additional lookahead ticket (exact token/pos key).  A later prefetch_batch/tree at
    // the same (pos, tokens, M) adopts it instead of resubmitting; otherwise end() releases it.
    bool prefetch_lookahead(const uint32_t* token_ids, uint32_t M, uint32_t pos, std::string* why);
    // Independent deep-ticket helpers (used by the batched prefill path): plan from tokens, consume
    // one layer as fp32 or raw bytes, then release.  Return -1 / false when deep is not active.
    int deep_submit_tokens(const int32_t* tokens, uint32_t M, uint32_t pos, std::string* why);
    bool deep_rows_fp32(int ticket, size_t slot, uint32_t M, float* out, std::string* why);
    bool deep_rows_raw(int ticket, size_t slot, uint32_t M, const uint8_t** rows, std::string* why);
    void deep_release(int ticket);
    uint64_t deep_lookahead_adoptions() const;
    // Start the reads for token `tok` at position `pos` (new sequence: pos == 0 restarts the history). One outstanding ticket.
    bool begin(int32_t tok, uint32_t pos, std::string* why);
    // Prefix-KV-cache restore: seed the n-gram planner history with tokens[0, n) (positions 0..n-1) without
    // planning or I/O, and drop any in-flight lookup. The next begin()/prefetch_batch() at position n then hashes
    // exactly the n-grams an uncached prefill of the same prompt would have hashed.
    bool seed_history(const int32_t* tokens, uint32_t n, std::string* why);
    // Serial slot switch: invalidate pending lookups and seed only the next token's lookback.
    bool seed_slot_history(const int32_t* tokens, uint32_t n, std::string* why);
    // Wait for the reads and decode layer slot `slot` into out[n_cols * head_dim] fp32. Row ids past the table fail closed.
    bool rows(size_t slot, float* out, std::string* why);
    // Plan (hash) the n-gram row ids for token_ids[M] at positions pos..pos+M-1 without any I/O,
    // ticket or batch-state change, and return a borrowed pointer to [M][layers][n_cols] uint32 ids
    // (valid until the next plan/prefetch/begin/seed call on this host). Bit-exact with the planner
    // prefetch_batch() uses, so a step-keyed host cache can be validated without touching the reader.
    const uint32_t* plan_ids(const uint32_t* token_ids, uint32_t M, uint32_t pos, std::string* why = nullptr);

    // Thread-safe read-only speculative Engram row planner (VJ_DS41_ASYNC_CPU_SPEC=1):
    // Hashes `pred_tokens[0..M-1]` at `start_pos` using a worker-local HashPlanner over the immutable
    // HashTables loaded at open(), seeded with `history_tokens[0..history_len-1]`. Never mutates the
    // live streamer, io_uring ring, or LRU cache, so it is safe to run concurrently while the GPU
    // executes the verify pass.
    bool plan_ids_speculative(const uint32_t* history_tokens, size_t history_len,
                              const uint32_t* pred_tokens, uint32_t M, uint32_t start_pos,
                              uint32_t* out_ids, size_t out_cap, size_t* out_count,
                              std::string* why = nullptr) const;

    // Batched path (root and drafts, up to max_batch()): hash all M tokens at positions pos..pos+M-1 and submit every Engram
    // layer's n-gram rows on one async ticket (one or two submits). Repeated n-gram rows across the M tokens are
    // deduplicated and host-RAM LRU hits issue zero SQEs. pos == 0 restarts the hash history.
    bool prefetch_batch(const uint32_t* token_ids, uint32_t M, uint32_t pos, std::string* why = nullptr);
    // Pre-DSpark I/O only. At most five continuation hints (legacy chain); only the root may enter history.
    // The caller bounds hints by remaining vocabulary-valid positions in this request.
    bool prefetch_root(uint32_t root, uint32_t pos, const std::vector<int32_t>& hints, std::string* why);
    // W88 tree verify (VJ_DS41_VERIFY_TREE=1): the batch rows are a token tree `anc` (ops/kernels/vj_ds41_verify_tree.hpp)
    // rooted at pos. Every row hashes its own ancestor chain (HashPlanner::plan_tree); only the root enters the
    // planner history. Idempotent like prefetch_batch for the same (ids, M, pos, anc).
    bool prefetch_tree(const uint32_t* token_ids, uint32_t M, uint32_t pos, uint64_t anc, std::string* why = nullptr);

    // Owner-thread only. Optional T0 hint; caller must guard end() through verify.
    bool can_warm_plan() const;
    bool warm_plan(const int32_t* tokens, uint32_t M, uint32_t pos, const uint32_t* rows,
                   size_t count, std::string* why);
    uint64_t plan_adoptions() const;
    // After tree acceptance: write the accepted path (positions pos..pos+n-1) into the planner history, exactly the
    // entries serial decoding would hold. No I/O, no batch-state change.
    bool seed_path(const int32_t* tokens, uint32_t n, uint32_t pos, std::string* why = nullptr);
    // Nonblocking: true only when every layer of the active batch has landed (straight off the
    // shared CQ ring; per-layer completion is tracked from layer-tagged user_data).
    bool batch_ready() const;
    bool batch_layer_ready(size_t slot) const;  // scheduling hint; still join/check before publishing
    // M=1 counterpart: true when the begin() lookup of the t0 route is already complete (every row was a host-LRU hit,
    // or every read landed). The engine then folds Engram into the single unified submission instead of splitting the
    // token program at each Engram layer (no per-layer wait/drain, no extra submissions on the 100%-hit path).
    bool step_ready() const;
    // Same, at the next position tracked by begin()/prefetch_batch() (starts at 0).
    bool prefetch_batch(const uint32_t* token_ids, uint32_t M, std::string* why = nullptr);
    // Wait for the batch's reads and decode token `m`, layer `slot` into out[n_cols * head_dim] fp32.
    bool rows_batch(size_t slot, uint32_t m, float* out, std::string* why = nullptr);
    // VJ_DS41_VERIFY_ZERO_HOST=1: the same wait + row selection, but copy the raw assembled
    // [n_cols][row_bytes] bytes (fp8 payload + e8m0 scales) without host decoding.
    bool rows_batch_raw(size_t slot, uint32_t m, uint8_t* out, std::string* why = nullptr);
    // T0 only: checked contiguous [M][cols][row_bytes] view, borrowed until end/re-arm.
    const uint8_t* batch_raw_view(size_t slot, uint32_t M, std::string* why = nullptr);
    // Alias of rows_batch() for callers that name the decode step a lookup.
    bool lookup_batch(size_t slot, uint32_t m, float* out, std::string* why = nullptr);
    // Synchronous convenience: prefetch_batch() + rows for every token of one layer, out[M][n_cols * head_dim].
    bool lookup_batch(const uint32_t* token_ids, uint32_t M, uint32_t pos, size_t slot, float* out,
                      std::string* why = nullptr);
    // Synchronous convenience for every layer: out[M][layers][n_cols * head_dim].
    bool lookup_batch(const uint32_t* token_ids, uint32_t M, uint32_t pos, std::vector<float>* out,
                      std::string* why = nullptr);
    // Same, at the next tracked position.
    bool lookup_batch(const uint32_t* token_ids, uint32_t M, std::vector<float>* out, std::string* why = nullptr);

    // Batched-path counters; reset_batch_stats() clears them (e.g. before timing one batch).
    EngramBatchStats batch_stats() const;
    void reset_batch_stats();
    void end();

private:
    struct Impl;
    std::unique_ptr<Impl> p_;
};

}  // namespace vegajet::vmds41
