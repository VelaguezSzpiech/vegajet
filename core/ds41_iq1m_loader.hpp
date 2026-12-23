// SPDX-License-Identifier: AGPL-3.0-only
// Streaming multi-shard GGUF loader and TP3 split planner for DeepSeek-V4.1-Flash-1214 GSQ-RCO IQ1_M.
//
// Design:
//   * Reads shard 1..N directly via bounded pread() -- never creates a repacked 100 GiB copy on disk
//     and never grows RSS by mapping whole shards.
//   * Refuses incomplete shards (sibling .aria2 file or truncated tensor ranges).
//   * Agreed TP3 routed-expert split:
//       - Permanent resident experts (VRAM): 3/3/3 blocks of 256 (768 / 768 / 768 for inter=2304).
//       - Cold RAM-tier experts: alternating 4/2/3 (even expert id: 1024 / 512 / 768) and
//         3/2/4 (odd expert id: 768 / 512 / 1024), keeping exact 256-element IQ block granularity
//         with zero padding and matching the measured 14.06 / 7.16 / 14.07 GB/s H2D link ratio.
//       - Each (layer, expert, rank) shard is packed into one contiguous [gate | up | down] blob
//         (64-byte aligned planes) so one Tier::fetch() moves the entire expert shard in one SDMA.
//   * Dense split: token_embd stays in CPU RAM; attn_q_b / attn_output_a / attn_output_b split
//     3/2/3 across the 8 output groups; shexp splits 3/3/3; output splits 1/3 rows; engram_kv
//     splits 1/3 columns. Every byte replicated on >1 card is explicitly audited by dense_report().
#pragma once

#include "core/ggml_types.hpp"
#include "core/gguf_reader.hpp"
#include "core/offload/ram_tier.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace vegajet::ds41_iq1m {

constexpr uint32_t kTpWorld = 3;
constexpr uint32_t kIqBlockElems = 256;
constexpr uint64_t kBlobPlaneAlign = 64;

inline uint64_t align_up(uint64_t x, uint64_t a) { return (x + a - 1) & ~(a - 1); }

inline bool is_supported_expert_iq_type(uint32_t t) {
    switch (static_cast<GgmlType>(t)) {
        case GgmlType::IQ1_S:
        case GgmlType::IQ1_M:
        case GgmlType::IQ2_XXS:
        case GgmlType::IQ2_XS:
        case GgmlType::IQ2_S:
            return true;
        default:
            return false;
    }
}

struct ModelMeta {
    std::string arch;
    std::string name;
    uint32_t split_no = 0;
    uint32_t split_count = 1;
    uint64_t split_tensors_count = 0;

    uint32_t n_layers = 0;
    uint64_t context_length = 0;
    uint32_t hidden = 0;
    uint32_t vocab_size = 0;
    uint32_t n_heads = 0;
    uint32_t n_kv_heads = 0;
    uint32_t key_len = 0;
    uint32_t val_len = 0;
    uint32_t q_lora_rank = 0;
    uint32_t rope_dim = 0;
    double rope_freq_base = 0.0;
    std::string rope_scaling_type;
    double rope_factor = 1.0;
    uint64_t rope_orig_ctx = 0;
    double yarn_beta_fast = 0.0;
    double yarn_beta_slow = 0.0;
    double rms_eps = 0.0;
    uint32_t sliding_window = 0;

    uint32_t n_experts = 0;
    uint32_t top_k = 0;
    uint32_t expert_gating_func = 0;
    uint32_t expert_ff = 0;
    uint32_t shared_count = 0;
    double expert_weights_scale = 1.0;
    bool expert_weights_norm = false;
    std::vector<float> swiglu_clamp_exp;
    std::vector<float> swiglu_clamp_shexp;

    uint32_t idx_heads = 0;
    uint32_t idx_key_len = 0;
    uint32_t idx_top_k = 0;
    uint32_t idx_cand_block = 0;
    uint32_t idx_cand_topk_blocks = 0;
    uint32_t idx_cand_src_layer = 0;
    uint32_t o_groups = 0;
    uint32_t o_lora_rank = 0;
    double compress_rope_base = 0.0;
    std::vector<int64_t> compress_ratios;
    std::vector<uint32_t> kv_source_layers;
    std::vector<uint32_t> idx_source_layers;

    uint32_t hc_count = 0;
    uint32_t hc_sinkhorn_iters = 0;
    double hc_eps = 0.0;

    std::vector<uint32_t> ple_layers;
    uint32_t ple_ngram_size = 0;
    uint32_t ple_heads_per_ngram = 0;
    uint32_t ple_dim = 0;
    uint32_t engram_pad_id = 0;
};

struct ExpertShardSlice {
    uint32_t inter_start = 0;
    uint32_t inter_len = 0;
};

// Computes the exact TP3 intermediate slice [inter_start, inter_start + inter_len) for one expert.
//   resident == true:  3/3/3 blocks of 256 (for inter_total == 2304 -> 768 / 768 / 768)
//   resident == false, even expert: 4/2/3 blocks of 256 (1024 / 512 / 768)
//   resident == false, odd  expert: 3/2/4 blocks of 256 (768 / 512 / 1024)
// Returns false if inter_total is not a valid multiple of 256 or rank >= 3.
bool compute_expert_slice(uint32_t inter_total, uint32_t expert_id, uint32_t rank, bool resident,
                          ExpertShardSlice& out);

// Byte layout of one contiguous (layer, expert, rank) shard blob:
//   [0, gate_bytes):               gate rows [inter_start, inter_start + inter_len), width = hidden
//   [up_off, up_off + up_bytes):   up   rows [inter_start, inter_start + inter_len), width = hidden
//   [down_off, down_off + down_bytes): down all `hidden` rows, column blocks [inter_start, inter_start + inter_len)
struct ExpertBlobLayout {
    uint32_t gate_type = 0;
    uint32_t up_type = 0;
    uint32_t down_type = 0;
    uint32_t hidden = 0;
    uint32_t inter_start = 0;
    uint32_t inter_len = 0;
    uint64_t gate_off = 0;
    uint64_t gate_bytes = 0;
    uint64_t up_off = 0;
    uint64_t up_bytes = 0;
    uint64_t down_off = 0;
    uint64_t down_bytes = 0;
    uint64_t total_bytes = 0;

    bool valid() const { return total_bytes > 0; }
};

ExpertBlobLayout compute_expert_blob_layout(uint32_t hidden, uint32_t inter_start, uint32_t inter_len,
                                            uint32_t gate_type, uint32_t up_type, uint32_t down_type);

// Dense tensor placement across the 3 cards (TP3) and CPU RAM.
enum class DenseSplitMode : uint32_t {
    CpuRam = 0,         // token_embd.weight: lives in CPU RAM only (0 bytes on GPUs)
    RowSplitEven = 1,   // output.weight, ffn_{gate,up}_shexp: rows split evenly across 3 ranks
    ColSplitEven = 2,   // ffn_down_shexp, engram_kv: cols split evenly across 3 ranks (block-aligned)
    GroupSplit323 = 3,  // attn_q_b (rows), attn_output_a (3rd dim groups), attn_output_b (cols): 3/2/3 of 8 groups
    Replicated = 4,     // small tensors / tensors whose split would add an extra exchange (audited explicitly)
};

const char* dense_split_mode_name(DenseSplitMode m);
DenseSplitMode classify_dense_split(const std::string& tensor_name);

struct DenseSlice {
    DenseSplitMode mode = DenseSplitMode::Replicated;
    uint64_t offset_elems = 0;  // start along split axis (or 0 for Replicated/CpuRam)
    uint64_t count_elems = 0;   // extent along split axis
    uint64_t bytes = 0;         // exact payload bytes for this rank (0 for CpuRam on GPU)
};

struct DenseTensorAudit {
    std::string name;
    uint32_t type = 0;
    DenseSplitMode mode = DenseSplitMode::Replicated;
    uint64_t full_bytes = 0;
    uint64_t card_bytes[kTpWorld] = {0, 0, 0};
    bool replicated = false;  // true iff stored on >1 card
};

struct DenseSplitReport {
    std::vector<DenseTensorAudit> tensors;
    uint64_t total_full_bytes = 0;
    uint64_t cpu_ram_bytes = 0;
    uint64_t card_total_bytes[kTpWorld] = {0, 0, 0};
    uint64_t replicated_unique_bytes = 0;      // sum of full_bytes of tensors present on >1 card
    uint64_t replicated_extra_vram_bytes = 0;  // (kTpWorld - 1) * replicated_unique_bytes
};

// Multi-shard streaming GGUF reader (reads metadata from shard 1 and streams payloads from shards 1..N).
class GgufShardSet {
public:
    GgufShardSet() = default;
    ~GgufShardSet();
    GgufShardSet(const GgufShardSet&) = delete;
    GgufShardSet& operator=(const GgufShardSet&) = delete;

    // Opens shard 1 only and parses all deepseek41 metadata (safe while shards 2..N are downloading).
    bool open_metadata_only(const std::string& shard1_path, std::string* err = nullptr);

    // Opens shard 1 and all sibling shards 2..split_count. Refuses any shard with a sibling .aria2 file.
    bool open_all_shards(const std::string& shard1_path, std::string* err = nullptr);

    void close();

    const ModelMeta& meta() const { return meta_; }
    bool has_all_shards() const { return all_shards_open_; }
    uint32_t opened_shard_count() const { return static_cast<uint32_t>(shards_.size()); }

    const std::vector<GgufTensorInfo>& tensors() const { return tensors_; }
    const GgufTensorInfo* find_tensor(const std::string& name) const;

    // Reads [rel_off, rel_off + bytes) from tensor `t` using pread() (no mmap, bounded RSS, thread-safe).
    bool pread_tensor_range(const GgufTensorInfo& t, uint64_t rel_off, uint64_t bytes,
                            void* dst, std::string* err = nullptr) const;

    // Streams one routed expert shard (layer, expert, rank, resident) directly into `dst` as a contiguous
    // [gate | up | down] blob matching `out_layout`.
    bool stream_expert_blob(uint32_t layer, uint32_t expert, uint32_t rank, bool resident,
                            void* dst, size_t dst_cap, ExpertBlobLayout* out_layout,
                            std::string* err = nullptr) const;

    // Streams one dense tensor slice for `rank` (or full tensor when CpuRam / Replicated).
    // Returns false on error or if rank >= 3.
    bool stream_dense_slice(const std::string& name, uint32_t rank, std::vector<uint8_t>& out,
                            DenseSlice* out_slice = nullptr, std::string* err = nullptr) const;

    // Computes exact TP3 dense split accounting, listing every byte present on >1 card.
    DenseSplitReport build_dense_report() const;

    // Decodes one token embedding row from a CPU-RAM token_embd.weight buffer into FP32 [hidden].
    static bool decode_embedding_row(uint32_t token_id, uint32_t vocab_size, uint32_t hidden,
                                     uint32_t embd_type, const uint8_t* cpu_embd_base,
                                     float* dst_f32, std::string* err = nullptr);

private:
    struct OpenShard {
        std::string path;
        int fd = -1;
        uint64_t file_size = 0;
        uint64_t data_offset = 0;
        uint32_t split_no = 0;
        std::unique_ptr<GgufFile> reader;
    };

    bool parse_metadata(const GgufFile& primary, std::string* err);
    void index_shard_tensors(uint32_t shard_slot, const GgufFile& gf);

    ModelMeta meta_;
    std::vector<OpenShard> shards_;
    std::vector<GgufTensorInfo> tensors_;
    std::vector<uint32_t> tensor_shard_slot_;  // parallel to tensors_
    std::unordered_map<std::string, size_t> tensor_by_name_;
    bool all_shards_open_ = false;
};

// Registers a loaded expert blob (resident on rank `rank`, or cold in pinned RAM with rank=any_rank)
// in vegajet::ram::Tier using Key{layer, expert, shard=rank}.
ram::Result register_expert_blob(ram::Tier& tier, uint32_t layer, uint32_t expert, uint32_t rank,
                                 const void* blob_ptr, size_t blob_bytes, bool resident);

} // namespace vegajet::ds41_iq1m
