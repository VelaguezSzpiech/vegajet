#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace mi50 {

// ============================================================================
// GGUF v2/v3 Minimal Zero-Copy Reader
// ============================================================================
enum class GgmlType : uint32_t {
    F32     = 0,
    F16     = 1,
    Q4_0    = 2,
    Q4_1    = 3,
    Q5_0    = 6,
    Q5_1    = 7,
    Q8_0    = 8,
    Q8_1    = 9,
    Q2_K    = 10,
    Q3_K    = 11,
    Q4_K    = 12,
    Q5_K    = 13,
    Q6_K    = 14,
    Q8_K    = 15,
    IQ2_XXS = 16,
    IQ2_XS  = 17,
    IQ3_XXS = 18,
    IQ1_S   = 19,
    IQ4_NL  = 20,
    IQ3_S   = 21,
    IQ2_S   = 22,
    IQ4_XS  = 23,
    BF16    = 30,
};

struct GgufTensorInfo {
    std::string name;
    uint32_t    n_dims = 0;
    uint64_t    ne[4] = {1, 1, 1, 1};
    GgmlType    type = GgmlType::F32;
    uint64_t    offset = 0; // relative to tensor_data_offset
};

struct GgufFile {
    uint32_t version = 0;
    uint64_t tensor_count = 0;
    uint64_t kv_count = 0;
    uint64_t alignment = 32;
    uint64_t tensor_data_offset = 0;
    size_t   file_size = 0;
    void*    mapped = nullptr;
    int      fd = -1;

    std::unordered_map<std::string, uint64_t> kv_uint;
    std::unordered_map<std::string, std::string> kv_str;
    std::vector<GgufTensorInfo> tensors;
    std::unordered_map<std::string, size_t> tensor_index;

    bool open(const std::string& path);
    void close();
    const uint8_t* tensor_data(const GgufTensorInfo& info) const;
    ~GgufFile() { close(); }
};

// ============================================================================
// b=32 Micro-Block Format for gfx906 Half-Wave Cooperative DP4A / DOT8
// ============================================================================
// Each micro-block covers 32 consecutive K elements (b = 32):
// - INT8 (DP4A): 32 x int8 (8 x uint32_t) + 1 fp32 scale -> 36 bytes (packed SoA for coalesced loads)
// - INT4 (DOT8): 32 x int4 (4 x uint32_t) + 1 fp32 scale -> 20 bytes (packed SoA)
constexpr uint32_t kMicroBlockK = 32;

struct PackedInt8Shard {
    uint32_t rows_orig   = 0;  // original unpadded rows on this shard
    uint32_t rows_padded = 0;  // padded rows (divisible for uniform grid launch)
    uint32_t k_orig      = 0;  // original unpadded K on this shard
    uint32_t k_padded    = 0;  // padded K (multiple of b=32)
    uint32_t num_kblocks = 0;  // k_padded / 32

    // SoA layout for coalesced half-wave (32-lane) global_load_dwordx4 glc slc:
    // q_words[row * num_kblocks * 8 + kb * 8 + w]  (8 x uint32 = 32 int8s per kblock)
    std::vector<uint32_t> q_words;
    // scales[row * num_kblocks + kb]
    std::vector<float>    scales;
};

struct PackedInt4Shard {
    uint32_t rows_orig   = 0;
    uint32_t rows_padded = 0;
    uint32_t k_orig      = 0;
    uint32_t k_padded    = 0;
    uint32_t num_kblocks = 0;

    // q_words[row * num_kblocks * 4 + kb * 4 + w] (4 x uint32 = 32 signed 4-bit nibbles)
    std::vector<uint32_t> q_words;
    std::vector<float>    scales;
};

// ============================================================================
// Dynamic TP=N Sharding Strategy (N in {2, 3, ...})
// ============================================================================
enum class ShardAxis {
    kReplicated,  // Norms, router gates, small biases, or indivisible KV heads
    kRowSplit,    // Column-parallel linear (W is [N_out, K] -> shard N_out across N GPUs)
    kColSplit,    // Row-parallel linear    (W is [N_out, K] -> shard K across N GPUs; needs AllReduce)
};

struct AttentionShardPlan {
    uint32_t n_gpus = 2;
    uint32_t num_q_heads = 0;
    uint32_t num_kv_heads = 0;
    uint32_t head_dim = 0;
    bool     shard_kv = false;     // true if num_kv_heads % n_gpus == 0, else replicated
    uint32_t q_heads_per_gpu = 0;  // ceil(num_q_heads / n_gpus) with zero-padding on last rank
    uint32_t kv_heads_per_gpu = 0; // num_kv_heads / n_gpus if shard_kv else num_kv_heads
    uint32_t q_pad_heads = 0;
};

// Compute selective-sharded Attention / GDN plan for any N in {2, 3}
AttentionShardPlan plan_attention_sharding(uint32_t n_gpus, uint32_t num_q_heads,
                                           uint32_t num_kv_heads, uint32_t head_dim);

// Shard an FP32 weight matrix W [rows, cols] along RowSplit or ColSplit for rank r in [0, n_gpus)
// Zero-pads rows and cols for exact divisibility by n_gpus and b=32 micro-blocks.
void shard_fp32_matrix(const float* src, uint32_t rows, uint32_t cols,
                       ShardAxis axis, uint32_t rank, uint32_t n_gpus,
                       std::vector<float>& dst,
                       uint32_t& out_rows_orig, uint32_t& out_rows_padded,
                       uint32_t& out_cols_orig, uint32_t& out_cols_padded);

// Quantize & pack an FP32 shard into b=32 micro-block INT8 (for gfx906 v_dot4_i32_i8)
PackedInt8Shard pack_int8_b32(const float* shard_fp32,
                              uint32_t rows_orig, uint32_t rows_padded,
                              uint32_t cols_orig, uint32_t cols_padded);

// Quantize & pack an FP32 shard into b=32 micro-block INT4 (for gfx906 v_dot8_i32_i4)
PackedInt4Shard pack_int4_b32(const float* shard_fp32,
                              uint32_t rows_orig, uint32_t rows_padded,
                              uint32_t cols_orig, uint32_t cols_padded);

// CPU reference GEMV for PackedInt8Shard (used for exact GPU vs CPU parity checks)
void cpu_gemv_int8_b32(const PackedInt8Shard& w, const float* x, float* y);

// CPU reference FWHT (size 64) for prefill Hadamard parity
void cpu_fwht64(float* x, size_t n_blocks);

// CPU reference 6-slot FP32 GDN ring buffer (O(1) rollback)
struct GdnRingBuffer {
    static constexpr uint32_t kSlots = 6;
    uint32_t state_elems = 0;
    uint32_t head = 0;
    uint32_t count = 0;
    std::vector<float> slots; // kSlots * state_elems

    void init(uint32_t elems);
    float* push_slot();         // advances head modulo 6, returns writable slot ptr
    const float* current() const;
    void rollback(uint32_t k);  // O(1) rollback by k drafted tokens
};

// CPU reference EVICT router-union prefix pruner
std::vector<uint32_t> cpu_evict_router_union(
    const uint32_t* token_topk_experts, // [num_tokens, top_k]
    uint32_t num_tokens, uint32_t top_k, uint32_t num_experts,
    uint32_t budget_experts);

} // namespace mi50
