// SPDX-License-Identifier: AGPL-3.0-only
// Opt-in multi-slot continuous batching scheduler for DS4.1 (VJ_DS41_MULTI_SLOT=1, default OFF).
// Pure CPU, zero GPU/KFD dependency:
//   - Partitions total KV context budget cleanly across S = 1..8 slots (ctx_per_slot = total_ctx / S).
//   - Tracks per-slot position, EOS/stop tokens, prefix state, token history, and hidden buffer independently.
//   - Plans one root per ready slot plus optional suffix drafts within the common verify width.
//   - Handles dynamic arrival/completion, generation-guarded commits (stale in-flight rows cannot corrupt a
//     reused slot), host-only rollback, eviction/cancellation, and disjoint KV slices.
#pragma once

#include "core/suffix_trie.hpp"
#include <algorithm>
#include <array>
#include <cstdint>
#include <deque>
#include <limits>
#include <string>
#include <unordered_set>
#include <vector>

namespace vegajet::ds41slots {

constexpr uint32_t kMinSlots = 1u;
constexpr uint32_t kMaxSlots = 8u;
constexpr uint32_t kMaxVerifyRows = 12u;
constexpr uint32_t kDefaultWinSlots = 128u;
constexpr uint64_t kDefaultAlign = 256ull;

inline uint64_t align_up(uint64_t n, uint64_t align) {
    if (align <= 1u) return n;
    const uint64_t rem = n % align;
    return rem ? (n + (align - rem)) : n;
}

inline uint32_t ceil_div(uint32_t num, uint32_t den) {
    const uint32_t d = den ? den : 1u;
    return (num + d - 1u) / d;
}

// Matches IoBlock::reserved[m] encoding in core/vm_engine.cpp (step_decode_batch).
inline uint32_t encode_slot_pos_tag(uint32_t slot, uint32_t pos) {
    return ((slot & 0xffu) << 24) | (pos & 0x00ffffffu);
}

inline void decode_slot_pos_tag(uint32_t tag, uint32_t* slot_out, uint32_t* pos_out) {
    if (slot_out) *slot_out = (tag >> 24) & 0xffu;
    if (pos_out) *pos_out = tag & 0x00ffffffu;
}

enum class RegionKind : uint8_t {
    Window = 0,        // circular sliding-window ring (fixed win_slots rows per slot)
    Compressed = 1,    // position-addressed compressed KV rows (ctx_per_slot / ratio)
    IndexKey = 2,      // position-addressed indexer keys (ctx_per_slot / ratio)
    Pool = 3,          // compression pooling ring (ratio rows per slot)
    Select = 4,        // per-slot top-k selection buffer (fixed bytes per slot)
    CandidateMask = 5, // candidate mask (ctx_per_slot / ratio bytes per slot)
    ScoreScratch = 6,  // indexer score scratch (ctx_per_slot / ratio * 4 bytes per slot)
    Hidden = 7,        // independent per-slot hidden/residual state buffer
};

struct SlotKvSlice {
    uint32_t slot = 0;
    uint64_t base_va = 0;
    uint64_t offset_bytes = 0;
    uint64_t slot_va = 0;
    uint64_t stride_bytes = 0;
    uint64_t usable_bytes = 0;
    uint32_t row_begin = 0;
    uint32_t row_count = 0;
    uint32_t ratio = 1;
    RegionKind kind = RegionKind::Window;
};

struct KvPartitionPlan {
    uint32_t total_ctx = 0;
    uint32_t slots = 1;
    uint32_t ctx_per_slot = 0;
    uint32_t leftover_ctx = 0;
    uint64_t align_bytes = kDefaultAlign;
    bool valid = false;

    static KvPartitionPlan make(uint32_t total_ctx, uint32_t slots,
                                uint32_t ctx_granularity = 1u,
                                uint64_t align_bytes = kDefaultAlign) {
        KvPartitionPlan p{};
        if (slots < kMinSlots || slots > kMaxSlots || total_ctx < slots || align_bytes == 0u) return p;
        const uint32_t gran = ctx_granularity ? ctx_granularity : 1u;
        uint32_t per_slot = total_ctx / slots;
        if (gran > 1u && per_slot >= gran) per_slot = (per_slot / gran) * gran;
        if (per_slot == 0u) return p;
        p.total_ctx = total_ctx;
        p.slots = slots;
        p.ctx_per_slot = per_slot;
        p.leftover_ctx = total_ctx - per_slot * slots;
        p.align_bytes = align_bytes;
        p.valid = true;
        return p;
    }

    uint32_t rows_per_slot(RegionKind kind, uint32_t ratio = 1u, uint32_t fixed_rows = 0u) const {
        if (!valid) return 0u;
        const uint32_t r = ratio ? ratio : 1u;
        switch (kind) {
            case RegionKind::Window:
                return fixed_rows ? fixed_rows : kDefaultWinSlots;
            case RegionKind::Compressed:
            case RegionKind::IndexKey:
            case RegionKind::CandidateMask:
            case RegionKind::ScoreScratch:
                return ceil_div(ctx_per_slot, r);
            case RegionKind::Pool:
                return fixed_rows ? fixed_rows : r;
            case RegionKind::Select:
            case RegionKind::Hidden:
                return fixed_rows ? fixed_rows : 1u;
        }
        return 0u;
    }

    SlotKvSlice slice(uint32_t slot, uint64_t base_va, RegionKind kind,
                      uint32_t row_stride, uint32_t ratio = 1u,
                      uint32_t fixed_rows = 0u) const {
        SlotKvSlice out{};
        if (!valid || slot >= slots) return out;
        const uint32_t r = ratio ? ratio : 1u;
        const uint32_t rps = rows_per_slot(kind, r, fixed_rows);
        const uint64_t usable = uint64_t(rps) * uint64_t(row_stride);
        const uint64_t stride = align_up(usable, align_bytes);
        const uint64_t off = uint64_t(slot) * stride;
        out.slot = slot;
        out.base_va = base_va;
        out.offset_bytes = off;
        out.slot_va = base_va + off;
        out.stride_bytes = stride;
        out.usable_bytes = usable;
        out.row_begin = slot * rps;
        out.row_count = rps;
        out.ratio = r;
        out.kind = kind;
        return out;
    }

    uint64_t total_region_bytes(RegionKind kind, uint32_t row_stride, uint32_t ratio = 1u,
                                uint32_t fixed_rows = 0u) const {
        if (!valid) return 0u;
        const SlotKvSlice s0 = slice(0u, 0u, kind, row_stride, ratio, fixed_rows);
        return s0.stride_bytes * uint64_t(slots);
    }

    // Map a slot-local token position to its global row inside a contiguous [S][rows_per_slot] table.
    // Fails closed if slot >= slots or local_pos is outside [0, ctx_per_slot).
    bool map_pos(uint32_t slot, uint32_t local_pos, uint32_t ratio, uint32_t* global_row) const {
        if (!valid || slot >= slots || local_pos >= ctx_per_slot || !global_row) return false;
        const uint32_t r = ratio ? ratio : 1u;
        const uint32_t rps = ceil_div(ctx_per_slot, r);
        const uint32_t local_row = local_pos / r;
        if (local_row >= rps) return false;
        *global_row = slot * rps + local_row;
        return true;
    }

    // Map a slot-local sliding-window position to its global row inside [S][win_slots].
    bool map_window_pos(uint32_t slot, uint32_t local_pos, uint32_t win_slots, uint32_t* global_row) const {
        if (!valid || slot >= slots || local_pos >= ctx_per_slot || !global_row) return false;
        const uint32_t w = win_slots ? win_slots : kDefaultWinSlots;
        *global_row = slot * w + (local_pos % w);
        return true;
    }

    // Verify strict pairwise byte and row non-overlap across all S slots (overflow-safe).
    bool verify_isolation(uint64_t base_va, RegionKind kind, uint32_t row_stride,
                          uint32_t ratio = 1u, uint32_t fixed_rows = 0u) const {
        if (!valid || row_stride == 0u) return false;
        uint64_t prev_end_va = 0u;
        uint32_t prev_end_row = 0u;
        for (uint32_t s = 0; s < slots; ++s) {
            const SlotKvSlice sl = slice(s, base_va, kind, row_stride, ratio, fixed_rows);
            if (sl.row_count == 0u || sl.usable_bytes == 0u || sl.usable_bytes > sl.stride_bytes) return false;
            if (sl.slot_va < base_va) return false; // overflow
            if (std::numeric_limits<uint64_t>::max() - sl.slot_va < sl.stride_bytes) return false;
            if (s > 0u) {
                if (sl.slot_va < prev_end_va) return false;
                if (sl.row_begin < prev_end_row) return false;
            }
            prev_end_va = sl.slot_va + sl.stride_bytes;
            prev_end_row = sl.row_begin + sl.row_count;
        }
        return true;
    }
};

enum class SlotState : uint8_t {
    Free = 0,
    Prefill = 1,
    Decode = 2,
};

enum class FinishKind : uint8_t {
    None = 0,
    Eos = 1,
    Length = 2,
    Cancelled = 3,
    ContextFull = 4,
    Error = 5,
};

inline const char* finish_kind_name(FinishKind k) {
    switch (k) {
        case FinishKind::None: return "none";
        case FinishKind::Eos: return "eos";
        case FinishKind::Length: return "length";
        case FinishKind::Cancelled: return "cancelled";
        case FinishKind::ContextFull: return "context_full";
        case FinishKind::Error: return "error";
    }
    return "unknown";
}

struct SlotConfig {
    uint32_t slots = 1u;                 // 1..8 concurrent sequence slots
    uint32_t total_ctx = 8192u;          // total KV context budget partitioned across slots
    uint32_t ctx_granularity = 1u;       // optional rounding granularity for ctx_per_slot
    uint64_t align_bytes = kDefaultAlign;// byte alignment for per-slot KV/hidden strides
    uint32_t hidden_bytes = 0u;          // logical per-slot hidden buffer bytes (0 allowed for CPU control tests)
    uint32_t max_verify_rows = kMaxVerifyRows; // cap on M for packed decode batches (1..12)
    uint32_t prefill_chunk = 256u;       // max prefill tokens per chunk step
    int32_t default_eos = -1;
    std::vector<int32_t> default_stop_tokens;
    bool speculate = false;
    bool resident_prefix = false;
};

struct SlotRequest {
    uint64_t id = 0;
    std::vector<int32_t> prompt;
    uint32_t max_new = 16u;
    int32_t eos = -1;                    // >= 0 overrides default_eos
    std::vector<int32_t> stop_tokens;    // merged with default_stop_tokens
    uint64_t prefix_hash = 0;
    uint32_t prefix_hit_tokens = 0;      // caller-validated cached prefix (< prompt.size())
};

struct SlotSnapshot {
    uint64_t revision = 0;
    bool needs_kv_reset = false;
    uint32_t slot = 0;
    uint64_t req_id = 0;
    uint64_t generation = 0;
    SlotState state = SlotState::Free;
    uint32_t pos = 0;
    uint32_t prefill_done = 0;
    int32_t pending_tok = 0;
    size_t generated_count = 0;
    size_t history_count = 0;
    // Host-only ancestry witness. History is the immutable prompt followed by
    // these predictions (except the final, still pending token).
    std::vector<int32_t> predictions;
    uint64_t prefix_hash = 0;
    uint32_t prefix_cached_len = 0;
    std::vector<uint8_t> hidden;
    bool valid = false;
};

struct PrefillWork {
    uint64_t revision = 0;
    uint32_t slot = 0;
    uint64_t req_id = 0;
    uint64_t generation = 0;
    uint32_t pos0 = 0;
    uint32_t count = 0;
    bool needs_kv_reset = false;
    const int32_t* tokens = nullptr;
};

struct PackedDecodeRow {
    uint64_t revision = 0;
    uint32_t row = 0;
    uint32_t slot = 0;
    uint64_t req_id = 0;
    uint64_t generation = 0;
    uint32_t pos = 0;
    int32_t tok = 0;
    uint64_t hidden_offset = 0;
};

// The index contains exactly history + pending_tok at decode boundaries.
// A resident prefix is a ticket for the unchanged physical slice, not a
// transferable host image. Never rewind a wrapped ring by shortening a hit.
struct Ds41SlotSpecState {
    sfx::SuffixIndex suffix;
    std::vector<int32_t> resident;
};

struct VerifySpan {
    uint32_t base_m = 0;
    uint32_t count = 0; // root + K_slot
};

struct DecodeBatchPlan {
    static constexpr uint32_t root = UINT32_MAX;
    std::array<VerifySpan, kMaxSlots> spans{};
    std::array<uint32_t, kMaxVerifyRows> parent_row{};
    uint32_t M = 0;
    uint32_t planned_M = 0;
    uint32_t max_pos = 0;
    bool combined_pass = false;           // set only after successful shared-trunk dispatch
    std::array<PackedDecodeRow, kMaxVerifyRows> rows{};
    std::array<uint32_t, kMaxVerifyRows> slot_ids{};
    std::array<uint32_t, kMaxVerifyRows> slot_pos{};
    std::array<int32_t, kMaxVerifyRows> tokens{};
    std::array<uint32_t, kMaxVerifyRows> io_tags{};

    bool empty() const { return M == 0u; }

    uint32_t packed_slot_mask() const {
        uint32_t mask = 0u;
        if (M > rows.size()) return 0;
        for (uint32_t i = 0; i < M; ++i) {
            if (rows[i].slot >= kMaxSlots) return 0;
            mask |= (1u << rows[i].slot);
        }
        return mask;
    }
};

struct SlotRecord {
    uint64_t revision = 0;
    uint32_t slot = 0;
    uint64_t generation = 0;
    SlotState state = SlotState::Free;
    uint64_t req_id = 0;
    std::vector<int32_t> prompt;
    std::vector<int32_t> history;
    std::vector<int32_t> generated;
    uint32_t max_new = 0;
    uint32_t pos = 0;
    uint32_t prefill_done = 0;
    uint32_t prefix_hit_tokens = 0;
    uint64_t prefix_hash = 0;
    uint32_t prefix_cached_len = 0;
    int32_t pending_tok = 0;
    int32_t eos = -1;
    std::vector<int32_t> stop_tokens;
    std::vector<uint8_t> hidden;
    uint64_t hidden_offset = 0;
    uint64_t kv_reset_epoch = 0;
    bool needs_kv_reset = false;
    uint64_t prefill_steps = 0;
    uint64_t decode_steps = 0;
    uint64_t rollbacks = 0;
};

struct CompletedRequest {
    uint64_t req_id = 0;
    uint32_t slot = 0;
    uint64_t generation = 0;
    FinishKind finish = FinishKind::None;
    std::vector<int32_t> tokens;
    uint32_t prompt_tokens = 0;
    uint32_t prefix_hit_tokens = 0;
    uint32_t final_pos = 0;
    uint64_t prefill_steps = 0;
    uint64_t decode_steps = 0;
    uint64_t rollbacks = 0;
};

struct SchedulerStats {
    uint64_t submitted = 0;
    uint64_t admitted = 0;
    uint64_t completed = 0;
    uint64_t evicted = 0;
    uint64_t cancelled = 0;
    uint64_t rejected = 0;
    uint64_t stale_commits_dropped = 0;
    uint64_t batch_steps = 0;
    uint64_t packed_rows = 0;
    uint64_t weight_reads_saved = 0;
    uint64_t kv_resets = 0;
    uint64_t rollbacks = 0;
    uint32_t peak_active_slots = 0;
    uint32_t peak_batch_M = 0;

    double avg_batch_M() const {
        return batch_steps ? static_cast<double>(packed_rows) / static_cast<double>(batch_steps) : 0.0;
    }
};

class Ds41SlotScheduler {
public:
    explicit Ds41SlotScheduler(SlotConfig cfg) : cfg_(std::move(cfg)) {
        if (cfg_.slots < kMinSlots || cfg_.slots > kMaxSlots) {
            error_ = "slots must be in 1..8";
            return;
        }
        if (cfg_.max_verify_rows < cfg_.slots || cfg_.max_verify_rows > kMaxVerifyRows) {
            error_ = "max_verify_rows must cover all slots and not exceed 12";
            return;
        }
        if (cfg_.prefill_chunk == 0u) {
            error_ = "prefill_chunk must be >= 1";
            return;
        }
        cfg_.prefill_chunk = std::min(cfg_.prefill_chunk, cfg_.max_verify_rows);
        part_ = KvPartitionPlan::make(cfg_.total_ctx, cfg_.slots, cfg_.ctx_granularity, cfg_.align_bytes);
        if (!part_.valid) {
            error_ = "invalid KV partition parameters";
            return;
        }
        hidden_stride_ = cfg_.hidden_bytes ? align_up(cfg_.hidden_bytes, cfg_.align_bytes) : 0u;
        slots_.resize(cfg_.slots);
        if (cfg_.speculate) spec_.resize(cfg_.slots);
        for (uint32_t s = 0; s < cfg_.slots; ++s) {
            slots_[s].slot = s;
            slots_[s].hidden_offset = uint64_t(s) * hidden_stride_;
            if (cfg_.hidden_bytes) slots_[s].hidden.assign(cfg_.hidden_bytes, 0u);
        }
        valid_ = true;
    }

    bool valid() const { return valid_; }
    const std::string& error() const { return error_; }
    const SlotConfig& config() const { return cfg_; }
    const KvPartitionPlan& partition() const { return part_; }
    uint64_t hidden_stride_bytes() const { return hidden_stride_; }
    uint32_t max_slots() const { return cfg_.slots; }
    uint32_t ctx_per_slot() const { return part_.ctx_per_slot; }
    const SchedulerStats& stats() const { return stats_; }
    const SlotRecord& slot(uint32_t s) const { return slots_.at(s); }

    uint32_t active_slots() const {
        uint32_t n = 0u;
        for (const auto& s : slots_) n += (s.state != SlotState::Free);
        return n;
    }

    uint32_t free_slots() const {
        return cfg_.slots - active_slots();
    }

    uint32_t decoding_slots() const {
        uint32_t n = 0u;
        for (const auto& s : slots_) n += (s.state == SlotState::Decode);
        return n;
    }

    uint32_t prefilling_slots() const {
        uint32_t n = 0u;
        for (const auto& s : slots_) n += (s.state == SlotState::Prefill);
        return n;
    }

    uint32_t waiting_count() const {
        return static_cast<uint32_t>(waiting_.size());
    }

    bool is_idle() const {
        return active_slots() == 0u && waiting_.empty();
    }

    bool submit(SlotRequest req, std::string* why = nullptr) {
        auto fail = [&](const std::string& msg) {
            ++stats_.rejected;
            if (why) *why = msg;
            return false;
        };
        if (!valid_) return fail(error_.empty() ? "scheduler invalid" : error_);
        if (req.id == 0u) return fail("request id must be non-zero");
        if (!req.max_new) return fail("max_new must be positive");
        if (req.prompt.empty()) return fail("empty prompt");
        if (req.prompt.size() > part_.ctx_per_slot) {
            return fail("prompt length " + std::to_string(req.prompt.size()) +
                        " exceeds ctx_per_slot " + std::to_string(part_.ctx_per_slot));
        }
        if (req.prefix_hit_tokens) return fail(cfg_.speculate ? "external prefix length is not a slot KV ticket"
                                                             : "multi-slot KV restore is not implemented");
        if (has_request_id(req.id)) {
            return fail("duplicate request id " + std::to_string(req.id));
        }
        waiting_.push_back(std::move(req));
        ++stats_.submitted;
        return true;
    }

    std::vector<uint32_t> admit_waiting() {
        std::vector<uint32_t> admitted;
        if (!valid_) return admitted;
        while (!waiting_.empty()) {
            uint32_t sid = cfg_.slots;
            size_t hit = 0;
            for (const auto& candidate : slots_) {
                if (candidate.state != SlotState::Free) continue;
                if (sid == cfg_.slots) sid = candidate.slot;
                if (!cfg_.speculate || !cfg_.resident_prefix) break;
                const auto& cached = spec_[candidate.slot].resident;
                const auto& prompt = waiting_.front().prompt;
                if (cached.size() > hit && cached.size() < prompt.size() &&
                    std::equal(cached.begin(), cached.end(), prompt.begin())) {
                    sid = candidate.slot;
                    hit = cached.size();
                }
            }
            if (sid == cfg_.slots) break;
            SlotRecord& s = slots_[sid];
            SlotRequest req = std::move(waiting_.front());
            waiting_.pop_front();

            ++s.generation;
            ++s.kv_reset_epoch;
            s.req_id = req.id;
            s.prompt = std::move(req.prompt);
            s.history.clear();
            s.history.reserve(std::min<size_t>(part_.ctx_per_slot, s.prompt.size() + req.max_new));
            s.generated.clear();
            s.max_new = req.max_new;
            if (cfg_.speculate) {
                auto& state = spec_[sid];
                state.suffix.clear();
                if (hit) {
                    s.history.swap(state.resident);
                    state.suffix.extend(s.history);
                }
                state.resident.clear();
                req.prefix_hit_tokens = static_cast<uint32_t>(hit);
            }
            s.prefix_hit_tokens = req.prefix_hit_tokens;
            s.prefix_hash = req.prefix_hash;
            s.prefix_cached_len = req.prefix_hit_tokens;
            s.pos = req.prefix_hit_tokens;
            s.prefill_done = req.prefix_hit_tokens;
            s.eos = (req.eos >= 0) ? req.eos : cfg_.default_eos;
            s.stop_tokens = cfg_.default_stop_tokens;
            for (int32_t st : req.stop_tokens) {
                if (std::find(s.stop_tokens.begin(), s.stop_tokens.end(), st) == s.stop_tokens.end())
                    s.stop_tokens.push_back(st);
            }
            if (!s.hidden.empty()) std::fill(s.hidden.begin(), s.hidden.end(), uint8_t{0});
            s.needs_kv_reset = !hit;
            s.prefill_steps = 0u;
            s.decode_steps = 0u;
            s.rollbacks = 0u;

            const size_t pf_n = s.prompt.size() > 1u ? (s.prompt.size() - 1u) : 0u;
            if (s.prefill_done >= pf_n) {
                s.state = SlotState::Decode;
                s.pending_tok = s.prompt.back();
                if (cfg_.speculate) spec_[sid].suffix.push(s.pending_tok);
            } else {
                s.state = SlotState::Prefill;
                s.pending_tok = 0;
            }
            admitted.push_back(sid);
            ++stats_.admitted;
        }
        const uint32_t act = active_slots();
        if (act > stats_.peak_active_slots) stats_.peak_active_slots = act;
        return admitted;
    }

    bool mark_kv_reset_done(const SlotSnapshot& ticket) {
        if (!valid_ || !ticket.valid || ticket.slot >= slots_.size()) return false;
        auto& s = slots_[ticket.slot];
        if (!ticket.needs_kv_reset || !s.needs_kv_reset || s.state == SlotState::Free ||
            s.req_id != ticket.req_id || s.generation != ticket.generation ||
            s.pos != ticket.pos || s.revision != ticket.revision) return false;
        s.needs_kv_reset = false;
        ++s.revision;
        ++stats_.kv_resets;
        return true;
    }

    std::vector<PrefillWork> plan_prefill_chunks(bool interleave_single_when_decoding = true) const {
        std::vector<PrefillWork> out;
        if (!valid_) return out;
        const bool any_decoding = decoding_slots() > 0u;
        for (const auto& s : slots_) {
            if (s.state != SlotState::Prefill || s.needs_kv_reset) continue;
            const size_t pf_n = s.prompt.size() > 1u ? (s.prompt.size() - 1u) : 0u;
            if (s.prefill_done >= pf_n) continue;
            const uint32_t rem = static_cast<uint32_t>(pf_n - s.prefill_done);
            const uint32_t chunk = std::min(cfg_.prefill_chunk, rem);
            PrefillWork w{};
            w.slot = s.slot;
            w.req_id = s.req_id;
            w.generation = s.generation;
            w.revision = s.revision;
            w.pos0 = s.pos;
            w.count = chunk;
            w.needs_kv_reset = s.needs_kv_reset;
            w.tokens = s.prompt.data() + s.prefill_done;
            out.push_back(w);
            if (any_decoding && interleave_single_when_decoding) break;
        }
        return out;
    }

    bool commit_prefill(const PrefillWork& w, std::string* why = nullptr) {
        const uint32_t sid = w.slot, consumed = w.count;
        auto fail = [&](const std::string& msg) {
            if (why) *why = msg;
            return false;
        };
        if (!valid_ || sid >= cfg_.slots) return fail("invalid slot id");
        SlotRecord& s = slots_[sid];
        if (s.state != SlotState::Prefill || s.needs_kv_reset || s.generation != w.generation ||
            s.revision != w.revision || s.req_id != w.req_id || s.pos != w.pos0) {
            ++stats_.stale_commits_dropped;
            return fail("stale prefill commit");
        }
        const size_t pf_n = s.prompt.size() > 1u ? (s.prompt.size() - 1u) : 0u;
        if (!consumed || s.prefill_done > pf_n || consumed != std::min<size_t>(cfg_.prefill_chunk, pf_n - s.prefill_done) ||
            w.tokens != s.prompt.data() + s.prefill_done) {
            return fail("invalid prefill consumed count");
        }
        if (s.pos > part_.ctx_per_slot || consumed > part_.ctx_per_slot - s.pos) {
            return fail("prefill would overflow ctx_per_slot");
        }
        s.history.insert(s.history.end(),
                         s.prompt.begin() + static_cast<std::ptrdiff_t>(s.prefill_done),
                         s.prompt.begin() + static_cast<std::ptrdiff_t>(s.prefill_done + consumed));
        if (cfg_.speculate) {
            auto& index = spec_[sid].suffix;
            for (uint32_t j = 0; j < consumed; ++j) index.push(w.tokens[j]);
            if (s.prefill_done + consumed == pf_n) index.push(s.prompt.back());
        }
        s.prefill_done += consumed;
        s.pos += consumed;
        s.needs_kv_reset = false;
        ++s.revision;
        ++s.prefill_steps;
        if (s.prefill_done >= pf_n) {
            s.state = SlotState::Decode;
            s.pending_tok = s.prompt.back();
        }
        return true;
    }

    DecodeBatchPlan pack_decode_batch() const {
        DecodeBatchPlan plan{};
        if (!valid_) return plan;
        const uint32_t active = decoding_slots();
        if (!active) return plan;
        const uint32_t width = cfg_.speculate ? cfg_.max_verify_rows / active : 1u;
        for (const auto& s : slots_) {
            if (s.state != SlotState::Decode || s.needs_kv_reset) continue;
            if (s.pos >= part_.ctx_per_slot) continue;
            const uint32_t room = std::min({width, part_.ctx_per_slot - s.pos,
                                          s.max_new - uint32_t(s.generated.size())});
            std::vector<int32_t> draft;
            if (room > 1) draft = spec_[s.slot].suffix.draft(room - 1);
            auto& span = plan.spans[s.slot];
            span = {plan.M, 1u + uint32_t(draft.size())};
            for (uint32_t j = 0; j < span.count; ++j) {
                const uint32_t m = plan.M++;
                const int32_t tok = j ? draft[j-1] : s.pending_tok;
                plan.rows[m] = {s.revision, m, s.slot, s.req_id, s.generation, s.pos+j, tok, s.hidden_offset};
                plan.slot_ids[m] = s.slot;
                plan.slot_pos[m] = s.pos+j;
                plan.tokens[m] = tok;
                plan.parent_row[m] = j ? m-1 : DecodeBatchPlan::root;
                plan.io_tags[m] = encode_slot_pos_tag(s.slot, s.pos+j);
                plan.max_pos = std::max(plan.max_pos, s.pos+j);
            }
        }
        plan.planned_M = plan.M;
        return plan;
    }

    // Check structure before indexing a span; stale roots can then be dropped
    // independently without discarding unrelated siblings in the same pass.
    bool valid_spans(const DecodeBatchPlan& b) const {
        if (!valid_ || !b.M || b.M != b.planned_M || b.M > cfg_.max_verify_rows) return false;
        uint32_t seen = 0;
        for (uint32_t i = 0; i < b.M;) {
            const auto& root = b.rows[i];
            if (root.slot >= cfg_.slots || (seen & (1u << root.slot))) return false;
            seen |= 1u << root.slot;
            const auto span = b.spans[root.slot];
            if (span.base_m != i || !span.count || span.count > b.M-i || (!cfg_.speculate && span.count > 1) ||
                root.pos >= ctx_per_slot() || span.count > ctx_per_slot()-root.pos) return false;
            for (uint32_t j = 0; j < span.count; ++j, ++i) {
                const auto& p = b.rows[i];
                if (p.row != i || p.slot != root.slot || p.slot != b.slot_ids[i] || p.tok != b.tokens[i] ||
                    p.pos != root.pos+j || p.pos != b.slot_pos[i] || p.generation != root.generation ||
                    p.req_id != root.req_id || p.revision != root.revision ||
                    b.parent_row[i] != (j ? i-1 : DecodeBatchPlan::root)) return false;
            }
        }
        return true;
    }

    // One prediction per kept input, including the first mismatch (bonus).
    // Stop rows consume their input but never publish the stop token.
    uint32_t keep_rows(const DecodeBatchPlan& b, uint32_t sid, const int32_t* preds) const {
        if (!preds || sid >= slots_.size() || b.M > kMaxVerifyRows) return 0;
        const auto& s = slots_[sid];
        const auto span = b.spans[sid];
        if (!span.count || span.base_m >= b.M || span.count > b.M-span.base_m) return 0;
        const auto& root = b.rows[span.base_m];
        if (s.state != SlotState::Decode || s.needs_kv_reset || s.generation != root.generation ||
            s.req_id != root.req_id || s.revision != root.revision || s.pos != root.pos ||
            s.pending_tok != root.tok) return 0;
        uint32_t n = 1;
        while (n < span.count && n < s.max_new-s.generated.size() &&
               !is_stop_token(s, preds[span.base_m+n-1]) && preds[span.base_m+n-1] == b.tokens[span.base_m+n]) ++n;
        return n;
    }

    // Optional writable hidden buffer pointer for slot s (independent per-slot storage).
    uint8_t* mutable_hidden(uint32_t sid) {
        return sid < cfg_.slots ? slots_[sid].hidden.data() : nullptr;
    }
    const uint8_t* hidden(uint32_t sid) const {
        return sid < cfg_.slots ? slots_[sid].hidden.data() : nullptr;
    }

    // Commits one packed M-row decode batch. Rows whose generation no longer matches their slot
    // (because the slot was cancelled/evicted and possibly reused while the batch ran) are dropped safely.
    std::vector<CompletedRequest> commit_decode_batch(const DecodeBatchPlan& plan,
                                                      const int32_t* predicted_tokens) {
        std::vector<CompletedRequest> finished;
        if (!predicted_tokens || !valid_spans(plan)) return finished;

        bool counted = false;

        uint32_t end = 0;
        for (uint32_t i = 0; i < plan.M; ++i) {
            const PackedDecodeRow& pr = plan.rows[i];
            SlotRecord& s = slots_[pr.slot];
            if (plan.parent_row[i] == DecodeBatchPlan::root) {
                const auto keep = keep_rows(plan, pr.slot, predicted_tokens);
                end = i + keep;
                if (!keep) ++stats_.stale_commits_dropped;
                else if (keep < plan.spans[pr.slot].count) {
                    ++s.rollbacks;
                    ++stats_.rollbacks;
                }
            }
            if (i >= end) continue;
            if (!counted) {
                counted = true;
                ++stats_.batch_steps;
                stats_.packed_rows += plan.M;
                if (plan.combined_pass) stats_.weight_reads_saved += plan.M - 1u;
                stats_.peak_batch_M = std::max(stats_.peak_batch_M, plan.M);
            }
            if (s.pos >= part_.ctx_per_slot) {
                finished.push_back(release_slot_locked(s, FinishKind::ContextFull));
                continue;
            }
            const int32_t out_tok = predicted_tokens[i];
            // Record the consumed input token (last prompt token or previous output) into slot-local history.
            s.history.push_back(pr.tok);
            s.pos += 1u;
            ++s.revision;
            ++s.decode_steps;

            if (is_stop_token(s, out_tok)) {
                finished.push_back(release_slot_locked(s, FinishKind::Eos));
                continue;
            }
            s.generated.push_back(out_tok);
            if (s.generated.size() >= s.max_new) {
                finished.push_back(release_slot_locked(s, FinishKind::Length));
                continue;
            }
            if (s.pos >= part_.ctx_per_slot) {
                finished.push_back(release_slot_locked(s, FinishKind::ContextFull));
                continue;
            }
            s.pending_tok = out_tok;
            if (cfg_.speculate) spec_[pr.slot].suffix.push(out_tok);
        }
        return finished;
    }

    SlotSnapshot snapshot_slot(uint32_t sid) const {
        SlotSnapshot snap{};
        if (!valid_ || sid >= cfg_.slots) return snap;
        const SlotRecord& s = slots_[sid];
        if (s.state == SlotState::Free) return snap;
        snap.slot = sid;
        snap.req_id = s.req_id;
        snap.generation = s.generation;
        snap.revision = s.revision;
        snap.needs_kv_reset = s.needs_kv_reset;
        snap.state = s.state;
        snap.pos = s.pos;
        snap.prefill_done = s.prefill_done;
        snap.pending_tok = s.pending_tok;
        snap.generated_count = s.generated.size();
        snap.predictions = s.generated;
        snap.history_count = s.history.size();
        snap.prefix_hash = s.prefix_hash;
        snap.prefix_cached_len = s.prefix_cached_len;
        snap.hidden = s.hidden;
        snap.valid = true;
        return snap;
    }

    // Host-only simulation. The serving worker never rolls back committed device writes.
    bool rollback_slot(uint32_t sid, const SlotSnapshot& snap, std::string* why = nullptr) {
        auto fail = [&](const std::string& msg) {
            if (why) *why = msg;
            return false;
        };
        if (!valid_ || sid >= cfg_.slots) return fail("invalid slot id");
        if (!snap.valid || snap.slot != sid) return fail("invalid snapshot");
        SlotRecord& s = slots_[sid];
        if (s.state == SlotState::Free || s.req_id != snap.req_id || s.generation != snap.generation) {
            return fail("snapshot does not match active slot occupant");
        }
        if (snap.pos > s.pos || snap.generated_count > s.generated.size() ||
            snap.history_count > s.history.size()) {
            return fail("snapshot is ahead of current slot state");
        }
        if (snap.revision > s.revision || snap.history_count != snap.pos || snap.prefill_done > snap.pos ||
            snap.prefill_done >= s.prompt.size() || (snap.needs_kv_reset && snap.pos) ||
            (snap.state != SlotState::Prefill && snap.state != SlotState::Decode) ||
            (snap.state == SlotState::Decode) != (snap.prefill_done == s.prompt.size() - 1) ||
            snap.pos - snap.prefill_done != snap.generated_count || snap.hidden.size() != s.hidden.size())
            return fail("malformed snapshot");
        if (snap.predictions.size() != snap.generated_count ||
            !std::equal(snap.predictions.begin(), snap.predictions.end(), s.generated.begin()) ||
            (snap.state == SlotState::Decode && snap.pending_tok !=
                (snap.predictions.empty() ? s.prompt.back() : snap.predictions.back())))
            return fail("snapshot is not on current prediction branch");
        ++s.revision;
        s.needs_kv_reset = snap.needs_kv_reset;
        s.state = snap.state;
        s.pos = snap.pos;
        s.prefill_done = snap.prefill_done;
        s.pending_tok = snap.pending_tok;
        s.generated.resize(snap.generated_count);
        if (cfg_.speculate) {
            auto& idx = spec_[sid].suffix;
            idx.clear();
            if (snap.state == SlotState::Decode) {
                idx.extend(s.prompt);
                idx.extend(s.generated);
            } else {
                for (uint32_t i = 0; i < snap.prefill_done; ++i) idx.push(s.prompt[i]);
            }
        }
        s.history.resize(snap.history_count);
        s.prefix_hash = snap.prefix_hash;
        s.prefix_cached_len = snap.prefix_cached_len;
        if (s.hidden.size() == snap.hidden.size()) s.hidden = snap.hidden;
        ++s.rollbacks;
        ++stats_.rollbacks;
        return true;
    }

    bool evict_slot(uint32_t sid, FinishKind reason, CompletedRequest* out = nullptr) {
        if (!valid_ || sid >= cfg_.slots) return false;
        SlotRecord& s = slots_[sid];
        if (s.state == SlotState::Free) return false;
        CompletedRequest cr = release_slot_locked(s, reason);
        if (reason == FinishKind::Cancelled) ++stats_.cancelled;
        else ++stats_.evicted;
        if (out) *out = std::move(cr);
        return true;
    }

    bool cancel_request(uint64_t req_id, CompletedRequest* out = nullptr) {
        if (!valid_ || req_id == 0u) return false;
        for (auto it = waiting_.begin(); it != waiting_.end(); ++it) {
            if (it->id == req_id) {
                if (out) {
                    out->req_id = it->id;
                    out->finish = FinishKind::Cancelled;
                    out->prompt_tokens = static_cast<uint32_t>(it->prompt.size());
                    out->prefix_hit_tokens = it->prefix_hit_tokens;
                }
                waiting_.erase(it);
                ++stats_.cancelled;
                ++stats_.completed;
                return true;
            }
        }
        for (uint32_t s = 0; s < cfg_.slots; ++s) {
            if (slots_[s].state != SlotState::Free && slots_[s].req_id == req_id) {
                return evict_slot(s, FinishKind::Cancelled, out);
            }
        }
        return false;
    }

    bool check_invariants() const {
        if (!valid_ || slots_.size() != cfg_.slots || !part_.valid) return false;
        // Audit KV isolation for all DS4.1 region types (representative strides).
        if (!part_.verify_isolation(0x100000ull, RegionKind::Window, 528u, 1u, kDefaultWinSlots)) return false;
        if (!part_.verify_isolation(0x200000ull, RegionKind::Compressed, 288u, 4u)) return false;
        if (!part_.verify_isolation(0x300000ull, RegionKind::IndexKey, 512u, 4u)) return false;
        if (!part_.verify_isolation(0x400000ull, RegionKind::Pool, 512u, 4u)) return false;
        if (!part_.verify_isolation(0x500000ull, RegionKind::Select, 2048u, 1u)) return false;
        if (cfg_.hidden_bytes &&
            !part_.verify_isolation(0x600000ull, RegionKind::Hidden, cfg_.hidden_bytes, 1u)) return false;

        std::unordered_set<uint64_t> seen_ids;
        for (const auto& s : slots_) {
            if (s.hidden.size() != cfg_.hidden_bytes) return false;
            if (s.hidden_offset != uint64_t(s.slot) * hidden_stride_) return false;
            if (s.state == SlotState::Free) {
                if (s.req_id != 0u || s.pos != 0u || s.prefill_done != 0u ||
                    !s.generated.empty() || !s.history.empty() || !s.prompt.empty())
                    return false;
            } else {
                if (s.req_id == 0u || !seen_ids.insert(s.req_id).second) return false;
                if (s.pos > part_.ctx_per_slot) return false;
                if (s.prompt.empty() || s.prompt.size() > part_.ctx_per_slot) return false;
                if (s.state == SlotState::Decode && s.prefill_done != (s.prompt.size() > 1u ? s.prompt.size() - 1u : 0u))
                    return false;
            }
        }
        for (const auto& w : waiting_) {
            if (w.id == 0u || !seen_ids.insert(w.id).second) return false;
            if (w.prompt.empty() || w.prompt.size() > part_.ctx_per_slot) return false;
        }
        return true;
    }

private:
    bool has_request_id(uint64_t id) const {
        for (const auto& s : slots_)
            if (s.state != SlotState::Free && s.req_id == id) return true;
        for (const auto& w : waiting_)
            if (w.id == id) return true;
        return false;
    }

    static bool is_stop_token(const SlotRecord& s, int32_t tok) {
        if (s.eos >= 0 && tok == s.eos) return true;
        return std::find(s.stop_tokens.begin(), s.stop_tokens.end(), tok) != s.stop_tokens.end();
    }

    CompletedRequest release_slot_locked(SlotRecord& s, FinishKind reason) {
        CompletedRequest cr{};
        cr.req_id = s.req_id;
        cr.slot = s.slot;
        cr.generation = s.generation;
        cr.finish = reason;
        cr.tokens = std::move(s.generated);
        cr.prompt_tokens = static_cast<uint32_t>(s.prompt.size());
        cr.prefix_hit_tokens = s.prefix_hit_tokens;
        cr.final_pos = s.pos;
        cr.prefill_steps = s.prefill_steps;
        cr.decode_steps = s.decode_steps;
        cr.rollbacks = s.rollbacks;

        if (cfg_.speculate) {
            auto& state = spec_[s.slot];
            state.suffix.clear();
            if (cfg_.resident_prefix && !s.needs_kv_reset &&
                (reason == FinishKind::Eos || reason == FinishKind::Length || reason == FinishKind::ContextFull))
                state.resident.swap(s.history);
        }

        // Clear all occupant state and invalidate generation so late completions cannot corrupt the next tenant.
        ++s.generation;
        ++s.kv_reset_epoch;
        s.state = SlotState::Free;
        s.req_id = 0u;
        s.prompt.clear();
        s.history.clear();
        s.generated.clear();
        s.max_new = 0u;
        s.pos = 0u;
        s.prefill_done = 0u;
        s.prefix_hit_tokens = 0u;
        s.prefix_hash = 0u;
        s.prefix_cached_len = 0u;
        s.pending_tok = 0;
        s.eos = -1;
        s.stop_tokens.clear();
        if (!s.hidden.empty()) std::fill(s.hidden.begin(), s.hidden.end(), uint8_t{0});
        s.needs_kv_reset = true;
        s.prefill_steps = 0u;
        s.decode_steps = 0u;
        s.rollbacks = 0u;

        ++stats_.completed;
        return cr;
    }

    SlotConfig cfg_;
    KvPartitionPlan part_;
    uint64_t hidden_stride_ = 0u;
    std::vector<SlotRecord> slots_;
    std::vector<Ds41SlotSpecState> spec_;
    std::deque<SlotRequest> waiting_;
    SchedulerStats stats_;
    std::string error_;
    bool valid_ = false;
};

} // namespace vegajet::ds41slots
