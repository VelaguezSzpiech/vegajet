// SPDX-License-Identifier: AGPL-3.0-only
// Dynamic prompt-injected 32K DSpark draft-head shortlist (VJ_DS41_DSPARK_DYN_SHORTLIST=1, default OFF).
//
// A static FR-Spec 32K table covers ~98-99% of token mass but only ~67% of unique English prose ids: domain
// words / proper nouns / code identifiers missing from the table can never be proposed by the draft head, so
// every occurrence is an automatic draft miss (verification is unchanged and full-vocabulary, hence lossless).
//
// At prompt prefill, collect the unique prompt ids missing from the loaded shortlist and swap them into the
// lowest-frequency non-protected tail slots of the SAME 32,768-row table:
//   * all byte ids 0..258 and all added/control/EOS ids 128000..129279 are never evicted;
//   * row slots stay fixed, so only the swapped rows' lm_head / Markov-bias weights and id-map entries change
//     (no extra VRAM, no re-shard, 10,944/10,944/10,880 stripes remain exact);
//   * the table length, vocabulary, rank offsets and rank counts are identical to the static image.
//
// The static file loader in core/dspark_shortlist.cpp keeps its strict sorted/unique file invariants; a dynamic
// plan is a row-order layout validated by validate_plan() (ids/inverse bijection, exact rank slices, protected
// set retention, requested prompt ids covered).
#pragma once

#include "core/dspark_shortlist.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::dspark {

inline constexpr const char* kDynEnvVar = "VJ_DS41_DSPARK_DYN_SHORTLIST";
inline constexpr const char* kDynMaxInjectEnvVar = "VJ_DS41_DSPARK_DYN_MAX_INJECT";
inline constexpr uint32_t kProtectByteMax = 258u;        // 3 specials + 256 byte-level BPE ids
inline constexpr uint32_t kProtectCtrlMin = 128000u;     // added / special / tool / EOS ids
inline constexpr uint32_t kProtectCtrlMax = 129279u;
inline constexpr uint32_t kDynDefaultBudget = 8192u;     // 25% of the 32K table (never evicts more)

inline bool protected_id(uint32_t id) {
    return id <= kProtectByteMax || (id >= kProtectCtrlMin && id <= kProtectCtrlMax);
}

struct DynConfig {
    bool enabled = false;
    uint32_t max_inject = kDynDefaultBudget;   // cap on rows swapped per rebuild (<= evictable slots)
    uint32_t prefer_budget_pct = 25;           // documented share of the 32K table
};

// VJ_DS41_DSPARK_DYN_SHORTLIST parsed: only an explicit 1/on/true/yes enables it (default off).
DynConfig dyn_config_from_env(const char* (*getenv_fn)(const char*) = nullptr);

// Row indices (in eviction priority: least frequent first) of base slots that may be replaced. Uses the
// text-table frequency order when available; falls back to descending row index (high token ids first).
std::vector<uint32_t> eviction_slots(const Shortlist& base);

struct RowSwap {
    uint32_t row = 0;        // global shortlist row [0, n)
    uint32_t rank = 0;       // rank stripe owning row
    uint32_t local_row = 0;  // row - rank_offset[rank]
    uint32_t old_id = 0;     // id currently in the slot
    uint32_t new_id = 0;     // desired id in the slot
};

struct DynPlan {
    uint32_t vocab = 0, n = 0, n_ranks = 0;
    std::vector<uint32_t> ids;                        // row order
    std::vector<uint32_t> inverse;                    // id -> row, 0xFFFFFFFF absent
    std::vector<uint32_t> rank_offset, rank_count;    // identical to base
    std::vector<std::vector<uint32_t>> rank_rows;     // slice of ids per rank stripe
    std::vector<RowSwap> swaps;                       // desired vs base row ids
    std::vector<uint32_t> requested;                  // unique prompt ids missing from base
    std::vector<uint32_t> injected;                   // requested ids inserted (priority order)
    std::vector<uint32_t> dropped;                    // requested ids over the budget
    uint32_t prompt_tokens = 0, prompt_unique = 0, prompt_missing = 0;
    uint32_t prompt_newly_covered = 0;                // unique prompt ids in the resulting shortlist
    uint32_t evicted_non_protected = 0;
    uint32_t protected_evicted = 0;                   // must stay 0
};

// Build the desired row-order layout from the static base and the prompt/context token ids.
bool build_plan(const Shortlist& base, const std::vector<int32_t>& context, const DynConfig& cfg,
                DynPlan* out, std::string* err);

// Hot path: cached eviction_slots(base), previous base-relative swaps. Only swaps,
// request lists and counters are materialized. Delta includes restorations.
bool plan_delta(const Shortlist& base, const std::vector<uint32_t>& slots,
                const std::vector<RowSwap>& resident, const std::vector<int32_t>& context,
                const DynConfig& cfg, DynPlan* plan, std::vector<RowSwap>* delta, std::string* err);

// Per-sequence policy, separate from the resident GPU layout (which survives resets).
// Retain at most max_inject unique requests plus fixed-size base-hit and miss bitmaps.
struct DynHistory {
    // Exact token identity at arbitrary cache anchors (including N-1 replay).
    std::vector<int32_t> sequence;
    uint32_t resume_position(uint32_t restored, const std::vector<int32_t>& prompt) const;

    std::vector<uint32_t> retained;  // highest priority first
    std::vector<bool> base_hits;
    std::vector<uint8_t> misses;     // 0 unseen, 1 seen once, 2 queued
    std::vector<int32_t> pending;

    void observe(int32_t token, const std::vector<uint8_t>& present, const DynConfig& cfg);
    // Merge a prompt suffix and any queued decode misses. Position zero starts a new sequence.
    bool plan(const Shortlist& base, const std::vector<uint32_t>& slots, const std::vector<RowSwap>& resident,
              uint32_t pos, const std::vector<int32_t>& prompt, const DynConfig& cfg,
              DynPlan* out, std::vector<RowSwap>* delta, std::string* err);
};

// Validate a dynamic plan against its static base (all file invariants except global id sortedness).
bool validate_plan(const Shortlist& base, const DynPlan& plan, std::string* err);

// Diff two row-order layouts into exact row swaps (ascending row order, so rank/local rows group).
bool diff_swaps(const Shortlist& base, const std::vector<uint32_t>& desired_ids,
                const std::vector<uint32_t>& current_ids, std::vector<RowSwap>* out, std::string* err);

// Gather ONLY the swapped rows' lm_head code + scale bytes from the full-vocabulary source planes.
// The source plane convention is the one dspark::RowPlane / gather_plane already use (global row ranges).
struct RowUpdate {
    uint32_t row = 0, rank = 0, local_row = 0, old_id = 0, new_id = 0;
    std::vector<uint8_t> code;   // code_rb bytes, bit-identical to the source row
    std::vector<uint8_t> scale;  // scale_rb bytes, bit-identical to the source row
};
bool gather_swapped_rows(const std::vector<RowPlane>& code_planes,
                         const std::vector<RowPlane>& scale_planes, uint64_t code_rb, uint64_t scale_rb,
                         const std::vector<RowSwap>& swaps, std::vector<RowUpdate>* out, std::string* err);

// Markov-bias compact row (mtp_markov_head.weight) update in the encoding the engine settled for this plan:
// Wave64/raw F32, exact BF16 (all low 16 bits zero), or vjdsparkv2::kQ8Exact (one int8 code per element plus
// one FP32 scale per 32-element block in the trailing scale plane). src_f32 holds cols floats.
struct BiasRowUpdate {
    unsigned format = 0;          // effective vjdsparkstraight::F32Format / vjdsparkv2::kQ8Exact
    uint64_t code_off = 0;        // byte offset of this row's codes inside the compact bias image
    uint64_t scale_off = 0;       // byte offset of this row's scale plane (Q8Exact only)
    std::vector<uint8_t> code;
    std::vector<uint8_t> scale;
};
bool pack_bias_row(const uint8_t* src_f32, uint32_t cols, uint32_t local_row, uint32_t rank_rows,
                   unsigned format, BiasRowUpdate* out, std::string* err);

// Immutable, global-id indexed sources captured during static gather. Bias images
// are shared across ranks; the destination rank determines their encoding.
struct CachedHead {
    uint32_t code_rb = 0, scale_rb = 0;
    std::vector<uint8_t> codes, scales;
};
struct BiasTarget {
    uint64_t va;
    uint32_t cols, format;
    const std::vector<uint8_t>* source;
};
struct CompactTarget {
    uint64_t code_va = 0, scale_va = 0, map_va = 0;
    uint32_t rows = 0;
    std::vector<BiasTarget> biases;
};
struct RowWrite {
    uint32_t rank;
    uint64_t va;
    std::vector<uint8_t> bytes;
};
bool stage_rows(const CachedHead& head, const std::vector<CompactTarget>& targets,
                const std::vector<RowSwap>& delta, std::vector<RowWrite>* writes, std::string* err);

}  // namespace vegajet::dspark
