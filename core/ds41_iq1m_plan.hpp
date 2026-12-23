// SPDX-License-Identifier: AGPL-3.0-only
// Execution plan, 3-card VRAM/RAM budget solver, 1M CSA KV geometry, M=2..6 batch deduplicator,
// and chunked prefill scheduler for DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_M on 3x MI50 + RAM tier.
#pragma once

#include "core/ds41_iq1m_loader.hpp"
#include "core/offload/ram_routes.hpp"
#include "ops/kernels/vj_ds41_iq1m_abi.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace vegajet::ds41_iq1m {

struct PlanOptions {
    uint64_t vram_ceiling_bytes_per_card = static_cast<uint64_t>(30.2 * 1024.0 * 1024.0 * 1024.0);
    uint64_t max_context = 1048576;   // full 1M context default
    uint64_t scratch_and_slots_per_card = static_cast<uint64_t>(0.95 * 1024.0 * 1024.0 * 1024.0);
    uint64_t draft_vram_per_card = 0; // 0 for raw/DSpark-off, ~2.73 GiB/card for uncompressed DFly2
    uint32_t prefill_chunk_m = 6;     // max tokens per batched prefill/verify step (matches M=2..6 kernels)
    std::string placement_path;       // optional hot-expert placement file (ram::load_placement format)
};

// Exact 1M CSA KV cache geometry per card (replicated across cards per COMMON.md recall rules).
// Main cache: 288 B/slot (FP4_E4M3_16), indexer keys: 68 B/slot (FP4_E8M0_32), 128-token FP8 window.
struct CsaKvBudget {
    uint64_t max_context = 0;
    uint64_t total_compressed_slots = 0;
    uint64_t latent_bytes = 0;
    uint64_t indexer_key_bytes = 0;
    uint64_t window_fp8_bytes = 0;
    uint64_t total_bytes_per_card = 0;
};

struct LayerPlan {
    uint32_t layer = 0;
    uint32_t hidden = 0;
    uint32_t gate_type = 0;
    uint32_t up_type = 0;
    uint32_t down_type = 0;
    float    swiglu_clamp_exp = 0.0f;
    float    swiglu_clamp_shexp = 0.0f;
    bool     has_kv_source = false;
    bool     has_indexer = false;
    bool     has_compressor = false;
    bool     has_engram = false;
    uint64_t expert_full_bytes = 0;
    uint64_t resident_shard_bytes[kTpWorld] = {0, 0, 0};
    uint64_t cold_even_shard_bytes[kTpWorld] = {0, 0, 0};
    uint64_t cold_odd_shard_bytes[kTpWorld] = {0, 0, 0};
    std::string gu_m1_symbol;
    std::string down_m1_symbol;
    std::string gu_m1_f32_symbol;
    std::string down_m1_f32_symbol;
    std::string gu_batch_symbol;
    std::string down_batch_symbol;
};

struct Ds41Iq1mPlan {
    ModelMeta meta;
    PlanOptions opt;
    CsaKvBudget kv;
    DenseSplitReport dense;
    std::vector<LayerPlan> layers;

    // Flat resident mask: resident_mask[layer * n_experts + expert] == 1 iff permanently in VRAM (3/3/3).
    std::vector<uint8_t> resident_mask;
    uint32_t resident_expert_count = 0;
    uint32_t cold_expert_count = 0;

    uint64_t resident_vram_per_card[kTpWorld] = {0, 0, 0};
    uint64_t cold_ram_total_bytes = 0;
    uint64_t cold_slot_min_bytes[kTpWorld] = {0, 0, 0}; // max single cold shard size per rank
    uint64_t total_vram_per_card[kTpWorld] = {0, 0, 0};

    bool is_resident(uint32_t layer, uint32_t expert) const {
        const size_t idx = static_cast<size_t>(layer) * meta.n_experts + expert;
        return idx < resident_mask.size() && resident_mask[idx] != 0;
    }

    std::string summary() const;
};

// Symbol name suffix for a GGML IQ type ("iq1s", "iq1m", "iq2xxs", "iq2xs", "iq2s", or nullptr).
const char* iq_type_symbol_suffix(uint32_t ggml_type);

// Computes exact CSA KV cache budget per card for `max_context` (no precision loss, no dropped rows).
CsaKvBudget compute_csa_kv_budget(const ModelMeta& meta, uint64_t max_context);

// Builds a validated 3-card execution plan from opened GGUF shards (or synthetic metadata + layer types).
bool build_plan(const GgufShardSet& shards, const PlanOptions& opt, Ds41Iq1mPlan& out, std::string* err = nullptr);

// Routing entry for one (token, top_k_slot) pair before batch deduplication.
struct RoutedPick {
    uint32_t token_idx = 0;   // 0..M-1
    uint32_t slot_idx = 0;    // 0..M*top_k-1 (unique output slot for ea/ed)
    uint32_t expert_id = 0;   // 0..n_experts-1
    float    weight = 0.0f;
};

// Deduplicated batch task group (split into resident vs cold for SDMA overlap!).
struct DeduplicatedBatch {
    struct TaskRef {
        uint32_t expert_id = 0;
        bool     resident = false;
        ds41_iq1m_abi::IqBatchTask task{}; // ptrs filled after Tier::fetch/wait
    };
    std::vector<TaskRef> resident_tasks;
    std::vector<TaskRef> cold_tasks;
    std::vector<uint32_t> unique_cold_experts; // deduplicated list for Tier::fetch()
};

// Groups up to M*top_k routed picks into deduplicated unique-expert tasks (each <= 6 rows),
// partitioned into resident_tasks (run while cold SDMA copies are in flight) and cold_tasks.
DeduplicatedBatch deduplicate_batch_routes(const Ds41Iq1mPlan& plan, uint32_t layer,
                                           const std::vector<RoutedPick>& picks);

struct PrefillChunk {
    uint32_t start = 0;
    uint32_t count = 0; // <= prefill_chunk_m (1..6)
};

// Slices a prompt of length `prompt_len` (up to max_context = 1,048,576) into bounded M<=6 chunks.
std::vector<PrefillChunk> plan_prefill_chunks(uint32_t prompt_len, uint32_t chunk_m = 6);

} // namespace vegajet::ds41_iq1m
