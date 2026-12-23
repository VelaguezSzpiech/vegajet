// SPDX-License-Identifier: AGPL-3.0-only
// Single-copy chunk-hashed / radix Prefix KV cache for DeepSeek-V4.1-Flash-1214 (DS4.1).
//
// The DS4.1 token plan keeps its long-context KV state in four position-addressed CSA source regions per
// source layer (cmp FP4 rows, ikey E8M0/FP32 rows, small pool state) plus the 128-slot SWA window ring on every
// backbone layer (and on the DSpark draft layer). All of that state is replicated bit-identically on every TP
// rank, so the host cache stores ONE copy and uploads the same source bytes to all ranks on a restore
// (Backend::upload_many_same in the engine).
//
// This module is deliberately CPU-only and backend-agnostic: it owns chunk hashing, the radix chunk trie,
// LRU eviction under a hard <= 12 GiB host-RAM cap, the persistent NVMe spill (checksummed, reloaded across
// restarts) and the exact byte layout of every 128-token chunk. Callers provide StateIO read/write callbacks.
// That makes the whole cache testable with plain host vectors (tests/test_prefix_cache_12g.cpp,
// tests/test_caching_trifecta_cpu.cpp) and keeps the GPU engine integration to two callbacks.
//
// Layout contract (canonical order = Layout::regions):
//   * Window : full fixed ring bytes per layer (128 slots, slot = pos % 128).
//   * Cmp    : row_stride-byte rows, one completed row per `ratio` tokens, ABSOLUTE row index pos / ratio.
//              Chunk [S, S+C) owns rows [S/ratio, (S+C)/ratio).
//   * Ikey   : same geometry as Cmp.
//   * Pool   : full fixed per-source compressor pool bytes (the partial group of the current position).
//
// Every chunk node stores the Cmp/Ikey rows of its own 128 tokens (absolute rows: they never change once the
// committed position passed the chunk end). Position-dependent FIXED state (Window rings + Pools) lives in an
// optional per-node ANCHOR captured at a committed position P with E <= P < E + 128 (E = node end):
//   * non-cone prefill stores rows every 128 tokens but fixed state only at stride, turn and end boundaries;
//   * decode captures a "late" anchor at the first committed position P >= E (MTP verify advances 1..M tokens
//     per step, so P == E is not guaranteed); the anchor then carries the tail tokens [E, P) and the completed
//     Cmp/Ikey tail rows [E/ratio, P/ratio).
//   * chat turn anchors coexist at arbitrary positions (including the first chunk). They share the trie and
//     borrow completed rows from a longer matching partial tail or a full child once that chunk is complete.
// A restore walks the longest matched chunk path, picks the deepest anchor whose tail also matches the request,
// uploads the chunk rows up to E (coalesced, one write per region per batch), the tail rows, then the anchor's
// Window + Pool. The caller resumes at P: everything in [0, P) is the exact byte image of the original run.
#pragma once

#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace vegajet::prefix12g {

inline constexpr uint32_t kChunkTokens = 128;
inline constexpr uint32_t kAnchorStride = 4096;
static_assert(kAnchorStride % kChunkTokens == 0);
inline constexpr uint64_t kGiB = 1024ull * 1024ull * 1024ull;
inline constexpr uint64_t kHardCapBytes = 12ull * kGiB;   // never exceed 12 GiB of pinned host RAM
inline constexpr uint64_t kDefaultCapBytes = 12ull * kGiB;
// Default spill root for a provisioned service. Overridden by $VJ_PREFIX_CACHE_DIR; the spill is
// silently RAM-only when the directory cannot be created or its volume has no free headroom.
inline constexpr const char* kDefaultSpillDir = "/var/cache/vegajet/prefix";
inline constexpr uint64_t kDefaultDiskCapBytes = 64ull * kGiB;   // persistent spill budget (also bounded by free space)
inline constexpr uint64_t kDiskFreeReserveBytes = 16ull * kGiB;  // never fill the spill volume past this headroom

// Anchor flags (opaque to the cache, interpreted by the engine).
inline constexpr uint32_t kAnchorDsparkSeeded = 1u;  // DSpark committed window was contiguous at capture time

enum class RegionKind : uint8_t {
    Window = 0,
    Cmp = 1,
    Ikey = 2,
    Pool = 3,
    Hidden = 4,  // boundary hidden row (scalar destination, possibly batched source)
};
const char* region_kind_name(RegionKind kind);

struct RegionSpec {
    RegionKind kind = RegionKind::Window;
    uint32_t layer = 0;
    uint32_t ratio = 1;       // tokens per compressed row (Cmp/Ikey)
    uint32_t row_stride = 0;  // bytes per compressed row (Cmp/Ikey)
    uint32_t win_slots = 0;   // Window ring slots
    uint64_t bytes = 0;       // full VRAM allocation of this region
};

// Geometry of the DS4.1 KV state. `regions` order must match the engine's per-rank region table.
struct Layout {
    std::vector<RegionSpec> regions;
    uint32_t chunk_tokens = kChunkTokens;
    bool validate(std::string* err = nullptr) const;
    bool has_window() const;
    bool has_anchor_state() const { return anchor_state_bytes() != 0; }
    uint64_t compressed_per_token_bytes() const;  // Cmp + Ikey
    uint64_t fixed_state_bytes() const;           // Window + Pool + Hidden
    uint64_t bytes_at(uint64_t tokens) const;     // full state bytes for `tokens` (compressed rows + fixed)
    uint64_t chunk_data_bytes() const;            // Cmp/Ikey rows of one chunk (per-node payload)
    uint64_t window_bytes() const;                // sum of all Window regions
    uint64_t pool_bytes() const;                  // sum of all Pool regions
    uint64_t anchor_state_bytes() const { return fixed_state_bytes(); }  // Window + Pool + Hidden at P
    uint64_t tail_rows_bytes(uint32_t chunk_end, uint32_t pos) const;  // Cmp/Ikey rows [E/r, P/r)
    uint64_t chunk_bytes_with_window() const { return chunk_data_bytes() + anchor_state_bytes(); }
    uint64_t fingerprint() const;                 // geometry hash (persistent spill namespace)
    std::string summary() const;
};

// One destination range of a batched restore. `src` points straight at the cached host image: the
// batched path never copies the payload into an intermediate staging vector.
struct RestoreWrite {
    size_t region_index = 0;
    uint64_t offset = 0;
    const uint8_t* src = nullptr;
    size_t bytes = 0;
};
struct RestoreRead {
    size_t region_index = 0;
    uint64_t offset = 0;
    uint8_t* dst = nullptr;
    size_t bytes = 0;
};

// Byte-level backend callbacks.
//   read(region_index, byte_offset_in_region, dst, bytes): read from the canonical single copy (e.g. rank 0).
//   write(region_index, byte_offset_in_region, src, bytes): write to every TP rank (single host source upload).
struct StateIO {
    std::function<bool(size_t region_index, uint64_t offset, uint8_t* dst, size_t bytes, std::string* why)> read;
    std::function<bool(size_t region_index, uint64_t offset, const uint8_t* src, size_t bytes, std::string* why)> write;
    // Single-copy contract guard (optional). The cache stores ONE copy read from rank 0 and broadcasts it to every rank
    // on a restore, which is only exact while every rank holds bit-identical bytes. With `ranks` > 1 and `read_rank`
    // set, every capture (save_chunk / save_committed) re-reads the same byte ranges from ranks 1..ranks-1 and refuses
    // the capture on any difference (Stats::rank_mismatches; nothing is stored, so no restore can ever broadcast
    // rank 0's bytes over a rank whose state differs). With `verify_restore`, restore() also reads every written range
    // back from every rank and fails (caller prefills from 0) unless all ranks now hold the exact host image.
    // `verify_capture=false` skips only the capture-side cross-rank comparison; a restore read-back still covers every
    // rank in [0, ranks).
    uint32_t ranks = 1;
    std::function<bool(uint32_t rank, size_t region_index, uint64_t offset, uint8_t* dst, size_t bytes,
                       std::string* why)> read_rank;
    bool verify_restore = false;
    bool verify_capture = true;
    // Optional broadcast of a contiguous prefix of fixed regions [first, limit)
    // from one pinned image. Return the first unwritten index, or 0 on failure.
    std::function<size_t(const Layout&, size_t first, size_t limit, const uint8_t* src,
                         std::string* why)> write_fixed_run;
    // Optional zero-copy multi-range broadcast (all source ranges to every rank in one backend
    // round trip). Preferred over write_fixed_run / write when present.
    std::function<bool(const Layout&, const RestoreWrite* ranges, size_t n, std::string* why)> write_batch;
    // Optional batched per-rank read-back; called with every range written by one batch.
    std::function<bool(uint32_t rank, const Layout&, const RestoreRead* ranges, size_t n,
                       std::string* why)> read_rank_batch;
};

// Bound to one committed checkpoint, never to a token hash alone. Session-local:
// spill v2 has no strong weight identity, so a restart must re-derive the prediction.
struct ExactPrediction {
    uint64_t fingerprint = 0;
    uint32_t exact_n_tokens = 0;
    int32_t exact_next_token = -1;
    bool exact_valid = false;
};

// Zero disables both capture and admission. Namespace covers model/plan/codec;
// exact metadata never leaves the owning model's cache instance.
uint64_t exact_policy(const char* opt_in, float temperature, bool sampled, bool needs_logits,
                      const std::string& model_namespace, uint64_t layout, bool spec_off);

struct Match {
    uint32_t chunks = 0;  // matched full 128-token chunks
    uint32_t tokens = 0;  // longest matched chunk or exact anchor, including its partial tail
};

// Unset identity fields bind to this cache. Seeded means contiguous coverage at P;
// never infer seed coverage from suffix length alone. The caller owns the destination
// for the entire call; an optional generation fence additionally detects invalidation.
struct RestoreRequirements {
    std::optional<std::string> namespace_tag;
    std::optional<uint64_t> layout_fingerprint;
    bool require_dspark_seed = false;
    uint32_t prompt_tokens = 0;  // full prompt length if lookup is limited to a canonical raw prefix
    uint32_t max_replay_tokens = UINT32_MAX;  // remaining prefill, including the final logits step
    const std::atomic<uint64_t>* slot_generation = nullptr;
    uint64_t expected_generation = 0;
    uint64_t exact_fingerprint = 0, vocab_size = 0;
};

struct RestorePlan {
    uint32_t matched_chunks = 0;
    uint32_t matched_tokens = 0;
    uint32_t anchor_chunks = 0;  // chunk depth E / chunk_tokens of the used anchor (may be 0; check anchor_tokens)
    uint32_t anchor_tokens = 0;  // resume position P (>= anchor_chunks * chunk_tokens): engine prefills from here
    uint32_t anchor_flags = 0;   // kAnchor* flags recorded at capture
    bool has_window_anchor = false;
    uint32_t write_calls = 0;    // broadcasts issued (including coalesced runs/batches)
    uint32_t net_skipped_tokens = 0, replay_tokens = 0;
    uint64_t lineage = 0;  // deepest cached chunk that the restored state holds and the replay leaves alone (SaveCursor)
    int32_t exact_next_token = -1;  // published only on committed full-prompt restore
};

struct Stats {
    uint64_t lookups = 0, hits = 0, hit_tokens = 0, miss_tokens = 0;
    uint64_t saved_chunks = 0, saved_tokens = 0, saved_windows = 0, saved_late_anchors = 0;
    uint64_t save_hashes = 0;  // chunk hashes evaluated by captures, including parent lookups
    uint64_t evicted_chunks = 0, evicted_win = 0, spilled_chunks = 0, spill_reads = 0;
    uint64_t restored_chunks = 0, restored_tokens = 0, restore_misses = 0;
    uint64_t net_skipped_tokens = 0, replay_tokens = 0;
    uint64_t restore_reserved_bytes = 0;  // live pins + staging/read-back upper bound
    uint64_t persisted_records = 0, loaded_records = 0, checksum_failures = 0, disk_evictions = 0;
    uint64_t data_bytes = 0, win_bytes = 0, logical_bytes = 0, capacity_bytes = 0;
    uint64_t disk_bytes = 0, disk_cap_bytes = 0;
    uint64_t rank_mismatches = 0;          // captures refused: a rank's bytes differ from rank 0 (single-copy guard)
    uint64_t restore_verify_failures = 0;  // restores whose read-back differed from the host image on some rank
    uint32_t nodes = 0;
    uint64_t protected_entries = 0, protected_bytes = 0;  // resident segment, excluding sentinel root
};

struct PersistOptions {
    // Namespace tag mixed into the on-disk namespace together with the layout fingerprint: the engine passes a
    // model/plan identity so two different packs of identical geometry never share KV bytes.
    std::string namespace_tag;
    uint64_t disk_cap_bytes = kDefaultDiskCapBytes;  // further bounded by free space - kDiskFreeReserveBytes
    uint64_t disk_free_reserve_bytes = kDiskFreeReserveBytes;
    bool load_existing = true;   // reload validated records from a previous process
    bool async_writer = true;    // background write-through with bounded queue and synchronous backpressure
};

// One cursor per immutable prompt or append-only committed sequence. The vector must
// outlive the cursor; never edit a previously submitted prefix or reuse across requests.
// A cursor does not pin RAM. Eviction or clear falls back to exact root validation.
class SaveCursor {
public:
    // `lineage`: RestorePlan::lineage of the state this run continues, or lineage() of the cursor before it; 0 = nothing known.
    explicit SaveCursor(const std::vector<int32_t>& tokens, uint64_t lineage = 0) : tokens_(tokens), id_(lineage) {}
    SaveCursor(std::vector<int32_t>&&) = delete;
    uint64_t lineage() const { return id_; }
private:
    friend struct PrefixCacheImpl;
    const std::vector<int32_t>& tokens_;
    uint64_t id_;
};

class PrefixCache {
public:
    // Capacity is clamped strictly to kHardCapBytes (12 GiB). `spill_dir` empty = RAM only (no NVMe spill).
    // VJ_PREFIX_CACHE_PROTECTED_LRU=1 at construction enables segmented RAM eviction. A successful
    // restore starts a new request/turn; match probes and repeated captures never promote entries.
    // At most half the live entries (chunks and partial turns) and half the RAM budget are protected.
    PrefixCache(Layout layout, uint64_t capacity_bytes, std::string spill_dir = {}, PersistOptions persist = {});
    ~PrefixCache();
    PrefixCache(const PrefixCache&) = delete;
    PrefixCache& operator=(const PrefixCache&) = delete;

    static uint64_t clamp_capacity(uint64_t requested) {
        return requested < kHardCapBytes ? requested : kHardCapBytes;
    }

    uint64_t capacity_bytes() const { return capacity_bytes_; }
    const Layout& layout() const { return layout_; }
    // Effective namespace directory (<spill_root>/<namespace hex>) or empty when the spill is off/broken.
    std::string spill_dir() const;
    bool persistent() const;

    // Longest cached chunk or anchor prefix of tokens[0, n_tokens). O(chunks) with 128-bit per-chunk hashes and an
    // exact token compare per chunk (a hash collision can never return a wrong prefix).
    Match match(const int32_t* tokens, uint32_t n_tokens);

    // All callbacks run unlocked. before_write resets once after admission. finish must drain
    // uploads and seed history; only then can the candidate be promoted and published to out.
    // Miss: true with anchor_tokens=0. Error/invalidation: false; if reset was attempted the
    // caller must reset again before using the destination. Writes consume their input synchronously.
    using FinishRestore = std::function<bool(const RestorePlan&, std::string*)>;
    bool restore(const int32_t* tokens, uint32_t n_tokens, StateIO& io,
                 const std::function<bool(std::string*)>& before_write, RestorePlan* out, std::string* why,
                 const RestoreRequirements& requirements = {}, const FinishRestore& finish = {});

    // Saves the 128-token chunk starting at `chunk_start` (multiple of chunk_tokens) of prompt[0, prompt_len).
    // The parent chain must already be cached. Reads the chunk's Cmp/Ikey rows; if capture_window, also captures
    // an exact anchor (Window + Pool at P = chunk end). An already-cached node is touched (LRU refresh); a
    // missing or late anchor is replaced by the exact one. Pass a request-local cursor
    // for amortized O(1) consecutive appends; arbitrary mutable inputs revalidate parents.
    bool save_chunk(const int32_t* prompt, uint32_t prompt_len, uint32_t chunk_start, StateIO& io,
                    bool capture_window, std::string* why, uint32_t anchor_flags = 0, SaveCursor* cursor = nullptr);

    // Decode-side capture at committed position P = n_tokens (KV of tokens[0, P) is final on the device):
    // fills every missing chunk of the chain [0, floor(P/C)*C) from the absolute Cmp/Ikey rows, then captures a
    // (possibly late) anchor at P on the deepest chunk when it has none. With turn_boundary, preserve an exact
    // snapshot even alongside other anchors in the same chunk (including P < chunk_tokens). Non-aligned turn
    // snapshots are RAM-only; full chunks and regular anchors retain the persistent record format.
    bool save_committed(const int32_t* tokens, uint32_t n_tokens, StateIO& io, uint32_t anchor_flags,
                        std::string* why, bool turn_boundary = false, SaveCursor* cursor = nullptr,
                        ExactPrediction exact = {});

    // Blocks until every queued persistent write finished (tests, orderly shutdown).
    void flush();
    // Drops every node and deletes this namespace's spill files.
    void clear();
    Stats stats() const;
    uint64_t rank_mismatches() const;  // O(1) capture guard, no resident stats scan
    uint64_t bytes_used() const;
    bool check_invariants() const;

private:
    friend struct PrefixCacheImpl;
    std::unique_ptr<struct PrefixCacheImpl> impl_;
    Layout layout_;
    uint64_t capacity_bytes_ = 0;
    mutable std::mutex mu_;
};

// Parse helpers for the engine's environment contract. Pure functions (no globals mutated).
//   VEGAJET_PREFIX_CACHE_GIB : requested GiB, default 12, clamped to <= 12. Invalid/non-positive -> default.
//   VEGAJET_PREFIX_CACHE_SPILL : unset/empty = default ON at kDefaultSpillDir; "0"/"off"/"false"/"no" = RAM only;
//                                "1"/"on"/"true"/"yes"/"auto" = kDefaultSpillDir; any other value = explicit path.
//   VJ_PREFIX_CACHE_DIR      : explicit spill root (wins over VEGAJET_PREFIX_CACHE_SPILL paths, not over "off").
uint64_t parse_cache_gib_bytes(const char* value);
std::string parse_spill_dir(const char* value);  // legacy semantics: unset/empty = disabled (kept for callers/tests)
std::string resolve_spill_dir(const char* vj_prefix_cache_dir, const char* vegajet_prefix_cache_spill);
// Free bytes on the volume holding `dir` (nearest existing ancestor); 0 when unknown.
uint64_t volume_free_bytes(const std::string& dir);
// Effective disk budget: min(requested, free + already-used - reserve), 0 when there is no headroom.
uint64_t effective_disk_cap(uint64_t requested, uint64_t free_bytes, uint64_t used_bytes, uint64_t reserve);

// ---- Engine-side resume contract (shared by core/vm_engine.cpp and the CPU tests) -------------------------------
// Official DS4.1 tokenizer.json added-token IDs. The tools template itself contains think markers;
// anchor the Assistant header, not arbitrary instances of <think> in the system prompt.
inline constexpr int32_t kSystem = 128799, kUser = 128803, kAssistant = 128804;
inline constexpr int32_t kThink = 128821, kEndThink = 128822, kEos = 1;
// P is a count, not the index of the last token. Also handles mid-chat systems and EOS-less turns.
inline bool turn_boundary(const int32_t* ids, size_t n, size_t p) {
    if (!ids || !p || p > n) return false;
    return ids[p - 1] == kAssistant || ids[p - 1] == kEos ||
           (p < n && (ids[p] == kUser || (ids[p] == kSystem && p > 1)));
}
// Rows have a separate cadence. Never round a turn (even an aligned one) to a stride.
inline bool prefill_anchor_due(const int32_t* ids, size_t n, size_t p) {
    return p && p <= n && (p == n || p % kAnchorStride == 0 || turn_boundary(ids, n, p));
}
// Limit a prefill dispatch to the first anchor, before its ring slots can be overwritten.
size_t prefill_span(const int32_t* ids, size_t n, size_t pos, size_t limit);
// Number of verified drafts to commit, inclusive of the first stop. Decide BEFORE undo / tree commit.
size_t committed_count(const int32_t* ids, size_t accepted, int32_t eos, const std::vector<int32_t>& stop);

// A committed stop belongs to KV lineage but not to streamed text. Return true to stop emission.
bool record_accepted(std::vector<int32_t>* lineage, int32_t token, int32_t eos, const std::vector<int32_t>& stop);

// After a restore with plan.anchor_tokens = P > 0 for a prompt of N tokens, the engine prefills from
// `prefix_start` (unless a committed exact prediction is present, a full hit re-runs N-1 for logits,
// which rewrites the same ring slot / pool slot / compressed row bit-identically). The DSpark committed window is
// re-seeded at `prefix_start` only when the anchor was captured with a contiguous DSpark window; otherwise it
// stays unseeded and the first DSpark cycle waits for the next contiguous target step (never stale state).
struct ResumePoint {
    uint32_t prefix_start = 0;
    bool seed_dspark = false;
    uint32_t dspark_end = 0;
    int32_t dspark_consumed = -1;
    int32_t exact_next_token = -1;
};
ResumePoint resume_after_restore(const RestorePlan& plan, const int32_t* prompt, uint32_t prompt_len, bool dspark_plan);
// True when committed position `pos` crossed a chunk boundary not captured yet (last_captured_pos = previous P).
inline bool decode_capture_due(uint32_t last_captured_pos, uint32_t pos, uint32_t chunk = kChunkTokens) {
    return chunk && pos >= chunk && (pos / chunk) > (last_captured_pos / chunk);
}

}  // namespace vegajet::prefix12g
